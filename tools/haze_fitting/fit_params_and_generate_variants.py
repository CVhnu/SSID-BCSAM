#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fit haze-generator-compatible parameters from one paired real clear/hazy image,
then use the existing pseudo-haze generator to synthesize many haze variants
from the same clear image for visual inspection.

Designed for the user's current generator stack:
  - base_script: make_lhid_v24_multidomain_dataset_final.py
  - generator_py: data/aligned_dataset_rs_airlight_v23_graydark.py

Outputs:
  out_dir/
    fitted_params.json
    fitted_range.json
    variants_summary.csv
    variants/
    maps/                         optional
    preview_clear_real_generated_grid.jpg

Usage example:
python fit_params_and_generate_variants.py \
  --clear ./examples/input/PRSHID/thin_fog/val/GT/xxx.png \
  --hazy  ./examples/input/PRSHID/thin_fog/val/hazy/xxx.png \
  --base_script ./make_lhid_v24_multidomain_dataset_final.py \
  --generator_py ./data/aligned_dataset_rs_airlight_v23_graydark.py \
  --out_dir ./examples/output/fit_generate_rrshid_thin_xxx \
  --profile rrshid_thin \
  --target_haze_level thin \
  --num_variants 24 \
  --save_maps \
  --device cpu
"""

from __future__ import print_function

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageDraw

try:
    import torch
except Exception:
    torch = None

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

TINT_VECTORS = {
    "neutral":  np.array([0.00, 0.00, 0.00], dtype=np.float32),
    "warm":     np.array([0.78, 0.12, -0.24], dtype=np.float32),
    "yellow":   np.array([0.78, 0.42, -0.18], dtype=np.float32),
    "pink":     np.array([0.78, -0.04, 0.14], dtype=np.float32),
    "red":      np.array([0.86, -0.22, -0.14], dtype=np.float32),
    "dust_red": np.array([0.80, 0.02, -0.18], dtype=np.float32),
    "cool":     np.array([-0.22, 0.06, 0.72], dtype=np.float32),
    "blue":     np.array([-0.28, -0.03, 0.92], dtype=np.float32),
}

# These are the color_family names used by make_v25_realstyle_rrshid_lhid_mix.py.
MODE_TO_COLOR_FAMILY = {
    "neutral": "neutral_gray",
    "warm": "warm_light",
    "yellow": "warm_light",
    "pink": "pink_light",
    "red": "pink_light",
    "dust_red": "warm_light",
    "cool": "gray_cool",
    "blue": "gray_cool",
}


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_rgb(path):
    return Image.open(str(path)).convert("RGB")


def resize_pair(clear_img, hazy_img, max_size=768):
    # Resize both to hazy size if mismatched, then optionally downscale.
    if clear_img.size != hazy_img.size:
        clear_img = clear_img.resize(hazy_img.size, Image.BICUBIC)

    w, h = clear_img.size
    scale = 1.0
    if max_size and max(w, h) > max_size:
        scale = float(max_size) / float(max(w, h))
        w2 = max(8, int(round(w * scale)))
        h2 = max(8, int(round(h * scale)))
        # keep multiples of 8, compatible with current generator style
        w2 = max(8, w2 - (w2 % 8))
        h2 = max(8, h2 - (h2 % 8))
        clear_img = clear_img.resize((w2, h2), Image.BICUBIC)
        hazy_img = hazy_img.resize((w2, h2), Image.BICUBIC)
    return clear_img, hazy_img


def pil_to_np01(img):
    return np.asarray(img).astype(np.float32) / 255.0


def np01_to_pil(arr):
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def rgb_to_luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def rgb_saturation(x):
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    return (mx - mn) / np.maximum(mx, 1e-6)


def normalize01(x):
    x = x.astype(np.float32)
    return (x - float(x.min())) / (float(x.max() - x.min()) + 1e-6)


def smooth_gray(arr, radius=5):
    img = Image.fromarray((np.clip(arr, 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L")
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(img).astype(np.float32) / 255.0


def estimate_airlight(clear, hazy):
    """Estimate an RGB airlight vector from bright, low-saturation, haze-affected pixels."""
    lum_h = rgb_to_luma(hazy)
    sat_h = rgb_saturation(hazy)
    delta_lum = rgb_to_luma(hazy - clear)
    # High score = bright + low saturation + likely haze-affected.
    score = 0.62 * normalize01(lum_h) + 0.20 * (1.0 - normalize01(sat_h)) + 0.18 * normalize01(delta_lum)
    thresh = np.percentile(score, 98.0)
    mask = score >= thresh
    if mask.sum() < 32:
        mask = score >= np.percentile(score, 95.0)
    A = hazy[mask].mean(axis=0)
    # Keep it in the legal airlight range used by current generator.
    A = np.clip(A, 0.42, 0.96)
    return A.astype(np.float32), mask


def estimate_t_map(clear, hazy, A):
    """
    Estimate t from paired clear/hazy image using I = J*t + A*(1-t).
    Rearranged: t = (I-A)/(J-A).
    Median over valid RGB channels is used for robustness.
    """
    denom = clear - A.reshape(1, 1, 3)
    numer = hazy - A.reshape(1, 1, 3)
    valid = np.abs(denom) > 0.04
    ratio = np.where(valid, numer / np.maximum(np.abs(denom), 1e-6) * np.sign(denom), np.nan)

    # Robust median across RGB channels.
    t = np.nanmedian(ratio, axis=2)
    if not np.isfinite(t).any():
        # fallback from brightness change
        t = 1.0 - np.clip(rgb_to_luma(hazy - clear) + 0.2, 0.0, 0.8)
    med = float(np.nanmedian(t[np.isfinite(t)]))
    t = np.where(np.isfinite(t), t, med)
    t = np.clip(t, 0.03, 0.98)
    t = smooth_gray(t, radius=7)
    t = np.clip(t, 0.03, 0.98)
    return t.astype(np.float32)


def estimate_haze_level(t_mean, target=None):
    if target in ["thin", "medium", "thick"]:
        return target
    if t_mean >= 0.66:
        return "thin"
    if t_mean >= 0.42:
        return "medium"
    return "thick"


def estimate_beta(t_map, haze_level):
    # Current generator uses density_prior roughly [0.05,0.95].
    # For a broad average, use density_mean around 0.55.
    t_mean = float(np.clip(np.mean(t_map), 0.05, 0.97))
    beta = -math.log(t_mean) / 0.55
    if haze_level == "thin":
        beta = float(np.clip(beta, 0.25, 0.85))
    elif haze_level == "medium":
        beta = float(np.clip(beta, 0.70, 1.70))
    else:
        beta = float(np.clip(beta, 1.40, 3.00))
    return beta


def make_direction_templates(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / max(1.0, float(w - 1))
    yy = yy / max(1.0, float(h - 1))
    templates = {
        1: yy,
        2: xx,
        3: 1.0 - xx,
        4: 1.0 - yy,
        5: (xx + yy) / 2.0,
        6: (2.0 - xx - yy) / 2.0,
        7: (xx + 1.0 - yy) / 2.0,
        8: (1.0 - xx + yy) / 2.0,
        9: np.ones((h, w), dtype=np.float32) * 0.5,
    }
    return templates


def corr2(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = a - float(a.mean())
    b = b - float(b.mean())
    denom = float(np.sqrt((a * a).mean() * (b * b).mean()) + 1e-8)
    return float((a * b).mean() / denom)


def estimate_direction_id(t_map):
    h, w = t_map.shape
    haze_density = normalize01(1.0 - t_map)
    spatial_std = float(haze_density.std())
    if spatial_std < 0.055:
        return 9, {"9": 0.90}
    templates = make_direction_templates(h, w)
    raw = {}
    for k, temp in templates.items():
        if k == 9:
            raw[k] = max(0.0, 0.25 - spatial_std)
        else:
            raw[k] = max(0.0, corr2(haze_density, normalize01(temp)))
    # Soft probability-like scores.
    vals = np.array([raw[k] for k in range(1, 10)], dtype=np.float32)
    vals = np.exp(4.0 * vals)
    vals = vals / max(float(vals.sum()), 1e-6)
    probs = {str(k): float(vals[k - 1]) for k in range(1, 10)}
    best = int(max(probs.keys(), key=lambda x: probs[x]))
    if probs.get("9", 0.0) > 0.35:
        best = 9
    return best, probs


def nearest_tint_mode(color_vec):
    vec = color_vec.astype(np.float32)
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    if norm < 0.012:
        return "neutral", 0.0, {"neutral": 1.0}
    vec = vec / (norm + 1e-8)
    sims = {}
    for name, tv in TINT_VECTORS.items():
        tv2 = tv - tv.mean()
        n2 = float(np.linalg.norm(tv2))
        if n2 < 1e-8:
            sims[name] = 0.0
        else:
            sims[name] = float(np.dot(vec, tv2 / n2))
    best = max(sims.keys(), key=lambda k: sims[k])
    confidence = max(0.0, sims[best])
    return best, confidence, sims


def estimate_tint(clear, hazy, t_map, A):
    haze_density = normalize01(1.0 - t_map)
    strong = haze_density >= np.percentile(haze_density, 70.0)
    if strong.sum() < 32:
        strong = np.ones_like(haze_density, dtype=bool)

    # Color shift in haze-affected areas, plus airlight chroma.
    delta = (hazy - clear)[strong].mean(axis=0)
    air_chroma = A - A.mean()
    color_vec = 0.65 * delta + 0.35 * air_chroma
    mode, conf, sims = nearest_tint_mode(color_vec)

    color_family = MODE_TO_COLOR_FAMILY.get(mode, "neutral_gray")
    # Scale values are intended to match current style dictionaries, not raw generator strengths.
    chroma_strength = float(np.linalg.norm(color_vec - color_vec.mean()))
    base_scale = float(np.clip(chroma_strength * 0.55, 0.0, 0.09))

    if mode == "neutral" or conf < 0.12:
        return {
            "color_family": "neutral_gray",
            "tint_mode": "neutral",
            "global_tint_mode": "neutral",
            "local_tint_mode": "neutral",
            "global_tint_scale": 0.0,
            "local_tint_scale": 0.0,
            "tint_confidence": conf,
            "tint_similarity": sims,
        }

    # For thin haze, local tint should usually be no stronger than global tint.
    return {
        "color_family": color_family,
        "tint_mode": mode,
        "global_tint_mode": mode,
        "local_tint_mode": "neutral" if base_scale < 0.025 else mode,
        "global_tint_scale": float(np.clip(base_scale, 0.005, 0.08)),
        "local_tint_scale": float(np.clip(base_scale * 0.65, 0.0, 0.06)),
        "tint_confidence": conf,
        "tint_similarity": sims,
    }


def estimate_postprocess_probs(clear, hazy, t_map, haze_level):
    haze_density = normalize01(1.0 - t_map)
    high = haze_density >= np.percentile(haze_density, 65.0)

    lum_c = rgb_to_luma(clear)
    lum_h = rgb_to_luma(hazy)
    sat_c = rgb_saturation(clear)
    sat_h = rgb_saturation(hazy)

    sat_drop = float(np.mean(sat_c[high] - sat_h[high]))
    lum_drop = float(np.mean(lum_c[high] - lum_h[high]))

    # simple edge strength with finite differences
    def edge_strength(x):
        l = rgb_to_luma(x)
        gx = np.diff(l, axis=1, append=l[:, -1:])
        gy = np.diff(l, axis=0, append=l[-1:, :])
        return np.sqrt(gx * gx + gy * gy)

    e_c = edge_strength(clear)
    e_h = edge_strength(hazy)
    edge_ratio = float(np.mean(e_h) / (np.mean(e_c) + 1e-6))

    graydark_score = 0.55 * max(0.0, sat_drop) + 0.45 * max(0.0, lum_drop)
    if haze_level == "thin":
        graydark_prob = float(np.clip(graydark_score * 2.0, 0.0, 0.18))
        detail_prob = float(np.clip((1.0 - edge_ratio) * 1.8, 0.05, 0.40))
    elif haze_level == "medium":
        graydark_prob = float(np.clip(graydark_score * 2.5, 0.0, 0.35))
        detail_prob = float(np.clip((1.0 - edge_ratio) * 2.0, 0.10, 0.65))
    else:
        graydark_prob = float(np.clip(graydark_score * 3.0, 0.05, 0.55))
        detail_prob = float(np.clip((1.0 - edge_ratio) * 2.2, 0.20, 0.90))

    # Dense veil should reflect broad smooth brightening, not local texture loss.
    low_delta = smooth_gray(np.clip(lum_h - lum_c + 0.5, 0, 1), radius=15) - 0.5
    smooth_veil_score = float(np.std(low_delta) + max(0.0, np.mean(low_delta)))
    if haze_level == "thin":
        dense_prob = float(np.clip(smooth_veil_score * 1.1, 0.02, 0.20))
    elif haze_level == "medium":
        dense_prob = float(np.clip(smooth_veil_score * 1.6, 0.05, 0.45))
    else:
        dense_prob = float(np.clip(smooth_veil_score * 2.0, 0.10, 0.70))

    return {
        "graydark_prob": graydark_prob,
        "detail_attenuation_prob": detail_prob,
        "dense_veil_prob": dense_prob,
        "sat_drop": sat_drop,
        "lum_drop": lum_drop,
        "edge_ratio_hazy_over_clear": edge_ratio,
        "smooth_veil_score": smooth_veil_score,
    }


def make_range(center, rel=0.15, abs_min=None, abs_max=None, min_width=0.02):
    c = float(center)
    lo = c * (1.0 - rel)
    hi = c * (1.0 + rel)
    if hi - lo < min_width:
        mid = 0.5 * (lo + hi)
        lo = mid - min_width / 2.0
        hi = mid + min_width / 2.0
    if abs_min is not None:
        lo = max(float(abs_min), lo)
    if abs_max is not None:
        hi = min(float(abs_max), hi)
    if lo > hi:
        lo, hi = hi, lo
    return [float(lo), float(hi)]


def fit_params_from_pair(clear_path, hazy_path, out_dir, profile, target_haze_level, max_size=768):
    clear_img = load_rgb(clear_path)
    hazy_img = load_rgb(hazy_path)
    clear_img_fit, hazy_img_fit = resize_pair(clear_img, hazy_img, max_size=max_size)
    clear = pil_to_np01(clear_img_fit)
    hazy = pil_to_np01(hazy_img_fit)

    A, A_mask = estimate_airlight(clear, hazy)
    t_map = estimate_t_map(clear, hazy, A)
    t_mean = float(np.mean(t_map))
    t_min = float(np.min(t_map))
    t_max = float(np.max(t_map))
    haze_density = 1.0 - t_map

    haze_level = estimate_haze_level(t_mean, target=target_haze_level)
    beta = estimate_beta(t_map, haze_level)
    direction_id, direction_probs = estimate_direction_id(t_map)
    tint = estimate_tint(clear, hazy, t_map, A)
    post = estimate_postprocess_probs(clear, hazy, t_map, haze_level)

    A_mean = float(A.mean())
    if haze_level == "thin":
        a_half_width = 0.045
    elif haze_level == "medium":
        a_half_width = 0.055
    else:
        a_half_width = 0.065
    base_airlight_min = float(np.clip(A_mean - a_half_width, 0.42, 0.96))
    base_airlight_max = float(np.clip(A_mean + a_half_width, 0.42, 0.96))
    if base_airlight_max < base_airlight_min + 0.04:
        base_airlight_max = min(0.96, base_airlight_min + 0.04)

    params = {
        "profile": profile,
        "source_clear": str(clear_path),
        "source_hazy": str(hazy_path),
        "haze_level": haze_level,
        "direction_id": int(direction_id),
        "direction_id_probs": direction_probs,
        "beta": float(beta),
        "t_mean": t_mean,
        "t_min": t_min,
        "t_max": t_max,
        "haze_density_mean": float(np.mean(haze_density)),
        "haze_density_std": float(np.std(haze_density)),
        "airlight_rgb": [float(x) for x in A.tolist()],
        "airlight_mean": A_mean,
        "base_airlight_min": base_airlight_min,
        "base_airlight_max": base_airlight_max,
    }
    params.update(tint)
    params.update(post)

    # Ranges for sampling variants. Keep ranges compatible with current generator semantics.
    if haze_level == "thin":
        beta_range = make_range(beta, rel=0.22, abs_min=0.20, abs_max=0.90, min_width=0.08)
    elif haze_level == "medium":
        beta_range = make_range(beta, rel=0.18, abs_min=0.65, abs_max=1.80, min_width=0.12)
    else:
        beta_range = make_range(beta, rel=0.16, abs_min=1.30, abs_max=3.10, min_width=0.18)

    # Direction sampling: keep best direction dominant; if fitted map is almost homogeneous, use 9 mostly.
    if int(direction_id) == 9:
        direction_id_prob = {"9": 0.85}
        # add top two non-9 alternatives with small probabilities
        non9 = [(k, v) for k, v in direction_probs.items() if k != "9"]
        non9 = sorted(non9, key=lambda kv: kv[1], reverse=True)[:2]
        for k, _ in non9:
            direction_id_prob[k] = 0.075
    else:
        direction_id_prob = {str(direction_id): 0.65, "9": 0.20}
        non = [(k, v) for k, v in direction_probs.items() if k not in [str(direction_id), "9"]]
        non = sorted(non, key=lambda kv: kv[1], reverse=True)[:2]
        for k, _ in non:
            direction_id_prob[k] = 0.075

    # Color family probabilities around the estimated mode.
    fam = params["color_family"]
    color_family_prob = {
        "neutral_gray": 0.10,
        "gray_cool": 0.05,
        "warm_light": 0.05,
        "pink_light": 0.02,
    }
    color_family_prob[fam] = max(color_family_prob.get(fam, 0.0), 0.78)
    s = sum(color_family_prob.values())
    color_family_prob = {k: float(v / s) for k, v in color_family_prob.items()}

    fitted_range = {
        "profile": profile,
        "haze_level": haze_level,
        "beta_range": beta_range,
        "direction_id_prob": direction_id_prob,
        "base_airlight_min_range": make_range(base_airlight_min, rel=0.04, abs_min=0.42, abs_max=0.96, min_width=0.03),
        "base_airlight_max_range": make_range(base_airlight_max, rel=0.04, abs_min=0.42, abs_max=0.96, min_width=0.03),
        "color_family_prob": color_family_prob,
        "tint_mode": params["tint_mode"],
        "global_tint_mode": params["global_tint_mode"],
        "local_tint_mode": params["local_tint_mode"],
        "global_tint_scale_range": make_range(params["global_tint_scale"], rel=0.35, abs_min=0.0, abs_max=0.10, min_width=0.01),
        "local_tint_scale_range": make_range(params["local_tint_scale"], rel=0.35, abs_min=0.0, abs_max=0.08, min_width=0.01),
        "dense_veil_prob": float(params["dense_veil_prob"]),
        "detail_attenuation_prob": float(params["detail_attenuation_prob"]),
        "graydark_prob": float(params["graydark_prob"]),
    }

    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    # Save diagnostic maps from the actual fitted real pair.
    diag = out_dir / "fit_diagnostics"
    ensure_dir(diag)
    clear_img_fit.save(diag / "clear_resized.png")
    hazy_img_fit.save(diag / "real_hazy_resized.png")
    Image.fromarray((np.clip(t_map, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").save(diag / "estimated_t_map.png")
    Image.fromarray((np.clip(1.0 - t_map, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").save(diag / "estimated_haze_density.png")
    mask_img = Image.fromarray((A_mask.astype(np.uint8) * 255), mode="L")
    mask_img.save(diag / "airlight_pixels_mask.png")

    with open(out_dir / "fitted_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False, sort_keys=True)
    with open(out_dir / "fitted_range.json", "w", encoding="utf-8") as f:
        json.dump(fitted_range, f, indent=2, ensure_ascii=False, sort_keys=True)

    return params, fitted_range


def import_module_from_path(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weighted_choice_dict(d, rng):
    items = list(d.items())
    total = sum(float(v) for _, v in items)
    r = rng.random() * max(total, 1e-8)
    acc = 0.0
    for k, v in items:
        acc += float(v)
        if r <= acc:
            return k
    return items[-1][0]


def sample_uniform_range(rng, r):
    return rng.uniform(float(r[0]), float(r[1]))


def sample_style_from_range(fitted_range, seed):
    rng = random.Random(seed)
    color_family = weighted_choice_dict(fitted_range["color_family_prob"], rng)
    direction_id = int(weighted_choice_dict(fitted_range["direction_id_prob"], rng))

    return {
        "profile": fitted_range.get("profile", "fit_style"),
        "haze_level": fitted_range["haze_level"],
        "direction_id": direction_id,
        "beta": sample_uniform_range(rng, fitted_range["beta_range"]),
        "color_family": color_family,
        "tint_mode": fitted_range["tint_mode"],
        "global_tint_mode": fitted_range["global_tint_mode"],
        "local_tint_mode": fitted_range["local_tint_mode"],
        "global_tint_scale": sample_uniform_range(rng, fitted_range["global_tint_scale_range"]),
        "local_tint_scale": sample_uniform_range(rng, fitted_range["local_tint_scale_range"]),
        "base_airlight_min": sample_uniform_range(rng, fitted_range["base_airlight_min_range"]),
        "base_airlight_max": sample_uniform_range(rng, fitted_range["base_airlight_max_range"]),
        "dense_veil": rng.random() < float(fitted_range["dense_veil_prob"]),
        "detail_attenuation": rng.random() < float(fitted_range["detail_attenuation_prob"]),
        "graydark": rng.random() < float(fitted_range["graydark_prob"]),
        # These values match the style dict expected by base.generate_one().
        "graydark_desat": rng.choice([0.00, 0.01, 0.02]),
        "graydark_darken": rng.choice([0.00, 0.01]),
        "graydark_gamma": rng.choice([1.00, 1.01]),
    }


def save_preview_grid(clear_path, hazy_path, variant_paths, out_path, thumb=192, max_variants=24):
    clear = load_rgb(clear_path)
    hazy = load_rgb(hazy_path)
    shown = list(variant_paths)[:max_variants]
    items = [("clear", clear), ("real_hazy", hazy)]
    for p in shown:
        items.append((Path(p).stem, load_rgb(p)))

    cols = 4
    label_h = 28
    gap = 8
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb + (cols + 1) * gap, rows * (thumb + label_h) + (rows + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x = gap + c * (thumb + gap)
        y = gap + r * (thumb + label_h + gap)
        draw.text((x, y), label[:26], fill=(0, 0, 0))
        img2 = img.resize((thumb, thumb), Image.BICUBIC)
        canvas.paste(img2, (x, y + label_h))
    canvas.save(str(out_path), quality=95)


def generate_variants(clear_path, hazy_path, fitted_range, base_script, generator_py, out_dir, num_variants, seed, save_maps, device):
    if torch is None:
        raise RuntimeError("PyTorch is required because the existing generator uses torch.")

    out_dir = Path(out_dir)
    variants_dir = out_dir / "variants"
    maps_root = out_dir / "maps"
    ensure_dir(variants_dir)
    if save_maps:
        ensure_dir(maps_root)

    base = import_module_from_path(base_script, "v24_base_for_fit_generate")
    gen = base.load_generator_module(str(generator_py))
    dev = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")

    summary_path = out_dir / "variants_summary.csv"
    rows = []
    variant_paths = []
    for i in range(int(num_variants)):
        seed_i = int(seed) + i + 1
        random.seed(seed_i)
        if torch is not None:
            torch.manual_seed(seed_i)
        style = sample_style_from_range(fitted_range, seed_i)
        out_name = "variant_{:04d}_seed{}.png".format(i, seed_i)
        map_dir = maps_root / out_name.replace(".png", "") if save_maps else None

        hazy_01, clear_01, meta = base.generate_one(
            gen=gen,
            clear_img_path=Path(clear_path),
            style=style,
            seed=seed_i,
            save_maps=save_maps,
            map_dir=map_dir,
            device=dev,
        )
        out_path = variants_dir / out_name
        base.tensor_to_pil01(hazy_01).save(out_path)
        variant_paths.append(out_path)

        row = {"index": i, "out_name": out_name, "seed": seed_i}
        row.update(style)
        # keep key generated meta values too
        for k in ["direction_id_actual", "haze_level_actual", "beta_actual", "transmission_mean", "transmission_min", "transmission_max", "haze_density_mean", "airlight_mean", "global_tint_strength", "local_tint_strength"]:
            if k in meta:
                row[k] = meta[k]
        rows.append(row)

    # write CSV with union of fields
    fieldnames = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    preview = out_dir / "preview_clear_real_generated_grid.jpg"
    save_preview_grid(clear_path, hazy_path, variant_paths, preview)
    return variant_paths, summary_path, preview


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clear", required=True, help="Real clear/GT image path")
    parser.add_argument("--hazy", required=True, help="Real hazy image path paired with --clear")
    parser.add_argument("--base_script", default="data_generation/make_lhid_v24_multidomain_dataset_final.py")
    parser.add_argument("--generator_py", default="data/aligned_dataset_rs_airlight_v23_graydark.py")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--profile", default="rrshid_thin_fit")
    parser.add_argument("--target_haze_level", default="thin", choices=["auto", "thin", "medium", "thick"])
    parser.add_argument("--num_variants", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2040)
    parser.add_argument("--max_size", type=int, default=768, help="Downscale only for parameter fitting diagnostics. Generation uses original clear size.")
    parser.add_argument("--save_maps", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--override_range_json", default="", help="Use manually corrected fitted_range JSON for generation.")
    args = parser.parse_args()

    clear_path = Path(args.clear)
    hazy_path = Path(args.hazy)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    target = None if args.target_haze_level == "auto" else args.target_haze_level
    params, fitted_range = fit_params_from_pair(
        clear_path=clear_path,
        hazy_path=hazy_path,
        out_dir=out_dir,
        profile=args.profile,
        target_haze_level=target,
        max_size=args.max_size,
    )

    if args.override_range_json:
        with open(args.override_range_json, "r", encoding="utf-8") as f:
            fitted_range = json.load(f)
        with open(out_dir / "fitted_range_used_for_generation.json", "w", encoding="utf-8") as f:
            json.dump(fitted_range, f, indent=2, ensure_ascii=False, sort_keys=True)
        print("Override fitted_range for generation:", args.override_range_json)

    variant_paths, summary_path, preview_path = generate_variants(
        clear_path=clear_path,
        hazy_path=hazy_path,
        fitted_range=fitted_range,
        base_script=Path(args.base_script),
        generator_py=Path(args.generator_py),
        out_dir=out_dir,
        num_variants=args.num_variants,
        seed=args.seed,
        save_maps=args.save_maps,
        device=args.device,
    )

    print("Done.")
    print("Fitted params:", out_dir / "fitted_params.json")
    print("Fitted range:", out_dir / "fitted_range.json")
    print("Variants:", out_dir / "variants")
    print("Variants summary:", summary_path)
    print("Preview grid:", preview_path)
    print("Estimated key params:")
    print("  haze_level =", params.get("haze_level"))
    print("  beta = {:.4f}".format(params.get("beta", 0.0)))
    print("  direction_id =", params.get("direction_id"))
    print("  airlight_mean = {:.4f}".format(params.get("airlight_mean", 0.0)))
    print("  tint =", params.get("tint_mode"), params.get("global_tint_mode"), params.get("local_tint_mode"))
    print("  dense_veil_prob = {:.4f}".format(params.get("dense_veil_prob", 0.0)))
    print("  detail_attenuation_prob = {:.4f}".format(params.get("detail_attenuation_prob", 0.0)))
    print("  graydark_prob = {:.4f}".format(params.get("graydark_prob", 0.0)))


if __name__ == "__main__":
    main()
