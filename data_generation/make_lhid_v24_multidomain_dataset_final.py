#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 公共 generate_one，必须保留
"""
主要作用：

从 LHID 训练集中划出 500 对真实雾图/清晰图作为验证集；
使用剩余的 LHID 清晰图生成四种域风格：
LHID 风格
Haze1K 风格
RICE1 风格
RRSHID/PRSHID 风格
同时整理 LHID 的 TestA、TestB；
提供后续其他脚本调用的 generate_one()、风格参数构造、图片保存等基础函数。
"""
"""
Build LHID-source v24 multidomain pseudo-haze dataset.

Function:
1. Read LHID TrainingSet paired hazy/clear images.
2. Randomly split 500 non-overlapping pairs as validation set.
3. From the remaining training pool, sample 16000 non-overlapping clear images.
4. Generate pseudo hazy images with 4 domain-style profiles:
   - LHID-style
   - Haze1K-style
   - RICE1-style
   - RRSHID-style
5. Copy or symlink LHID TestA and TestB into the new dataset folder.

Output:
    out_root/
    ├── trainA/
    ├── trainB/
    ├── val/hazy/
    ├── val/clear/
    ├── test/TestA/hazy/
    ├── test/TestA/clear/
    ├── test/TestB/hazy/
    ├── test/TestB/clear/
    ├── meta/
    ├── generation_summary.csv
    ├── split_train_selected.csv
    ├── split_val_pairs.csv
    └── README.txt
"""

import argparse
import csv
import importlib.util
import random
import re
import shutil
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# -----------------------------
# Basic utilities
# -----------------------------
def is_image(path: Path):
    return path.suffix.lower() in IMG_EXTS


def list_images(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    return sorted([p for p in root.rglob("*") if p.is_file() and is_image(p)])


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def normalize_stem(stem):
    """
    Normalize common pair names.

    Supports:
      xxx_hazy -> xxx
      xxx_clear -> xxx
      xxx-inputs -> xxx
      xxx-targets -> xxx
      000_0.9444_0.6217 -> 000          # LHID original style
      0985698_0.8524_0.5910 -> 0985698  # LHID original style
    """
    s = stem
    suffixes = [
        "-inputs", "_inputs", "-input", "_input",
        "-hazy", "_hazy", "-foggy", "_foggy",
        "-targets", "_targets", "-target", "_target",
        "-clear", "_gt", "-clear", "_clear",
        "-label", "_label",
    ]

    changed = True
    while changed:
        changed = False
        lower = s.lower()
        for suf in suffixes:
            if lower.endswith(suf):
                s = s[:-len(suf)]
                changed = True
                break

    # LHID original naming:
    #   000_0.9444_0.6217 -> 000
    #   0985698_0.8524_0.5910 -> 0985698
    s = re.sub(r'_\d+\.\d+_\d+\.\d+$', '', s)

    return s

def build_clear_lookup(clear_dir):
    lookup = {}
    duplicate = []

    for p in list_images(clear_dir):
        key = normalize_stem(p.stem)
        if key in lookup:
            duplicate.append((key, str(lookup[key]), str(p)))
        else:
            lookup[key] = p

    return lookup, duplicate


def make_pairs(hazy_dir, clear_dir):
    hazy_paths = list_images(hazy_dir)
    clear_lookup, duplicate_clear = build_clear_lookup(clear_dir)

    pairs = []
    missing = []

    for hp in hazy_paths:
        key = normalize_stem(hp.stem)
        cp = clear_lookup.get(key, None)
        if cp is None:
            missing.append(str(hp))
        else:
            pairs.append({
                "key": key,
                "hazy": hp,
                "clear": cp,
            })

    return pairs, missing, duplicate_clear


def copy_or_symlink(src: Path, dst: Path, symlink=False):
    ensure_dir(dst.parent)
    if dst.exists():
        return

    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_pairs_csv(path: Path, pairs):
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "key", "hazy_path", "clear_path"])
        for i, p in enumerate(pairs):
            writer.writerow([i, p["key"], str(p["hazy"]), str(p["clear"])])


def export_real_pairs(pairs, out_hazy_dir, out_clear_dir, symlink=False, prefix=""):
    """
    Export real paired images to hazy/clear folders with exactly matched names.
    """
    out_hazy_dir = Path(out_hazy_dir)
    out_clear_dir = Path(out_clear_dir)
    ensure_dir(out_hazy_dir)
    ensure_dir(out_clear_dir)

    for i, p in enumerate(pairs):
        out_name = f"{prefix}{i:06d}_{p['key']}{p['hazy'].suffix.lower()}"
        copy_or_symlink(p["hazy"], out_hazy_dir / out_name, symlink=symlink)
        copy_or_symlink(p["clear"], out_clear_dir / out_name, symlink=symlink)


def tensor_to_pil01(x):
    x = x.detach().cpu().clamp(0.0, 1.0)
    return transforms.ToPILImage()(x)


def save_single_channel(x, path: Path):
    x = x.detach().cpu().clamp(0.0, 1.0)
    img = transforms.ToPILImage()(x.unsqueeze(0))
    img.save(path)


def write_meta_txt(meta_path: Path, meta: dict):
    ensure_dir(meta_path.parent)
    with open(meta_path, "w", encoding="utf-8") as f:
        for k, v in meta.items():
            f.write(f"{k}={v}\n")


def load_generator_module(generator_py: str):
    generator_path = Path(generator_py)
    if not generator_path.exists():
        raise FileNotFoundError(f"Cannot find generator file: {generator_py}")

    spec = importlib.util.spec_from_file_location("v23_generator", str(generator_path))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def weighted_choice(items):
    r = random.random()
    acc = 0.0
    for value, prob in items:
        acc += prob
        if r <= acc:
            return value
    return items[-1][0]


# -----------------------------
# Domain style samplers
# -----------------------------
def sample_lhid_style():
    """
    LHID:
    gray-white bright veil, mostly thin/medium, mostly homogeneous.
    """
    haze_level = weighted_choice([
        ("thin", 0.35),
        ("medium", 0.50),
        ("thick", 0.15),
    ])

    direction_id = 9 if random.random() < 0.78 else random.randint(1, 8)

    if haze_level == "thin":
        beta = random.choice([0.45, 0.60, 0.75, 0.90])
        base_airlight_min, base_airlight_max = 0.72, 0.82
    elif haze_level == "medium":
        beta = random.choice([0.95, 1.10, 1.25, 1.40, 1.55])
        base_airlight_min, base_airlight_max = 0.76, 0.86
    else:
        beta = random.choice([1.60, 1.80, 2.00, 2.20])
        base_airlight_min, base_airlight_max = 0.80, 0.90

    color_family = weighted_choice([
        ("neutral_gray", 0.75),
        ("gray_cool", 0.15),
        ("warm_light", 0.10),
    ])

    if color_family == "neutral_gray":
        tint_mode = "neutral"
        global_tint_mode = "neutral"
        local_tint_mode = "neutral"
        global_tint_scale = 0.00
        local_tint_scale = 0.00
    elif color_family == "gray_cool":
        tint_mode = random.choice(["neutral", "cool"])
        global_tint_mode = random.choice(["neutral", "cool"])
        local_tint_mode = random.choice(["neutral", "cool"])
        global_tint_scale = random.choice([0.02, 0.04, 0.06, 0.08])
        local_tint_scale = random.choice([0.00, 0.02, 0.04])
    else:
        tint_mode = random.choice(["neutral", "warm"])
        global_tint_mode = random.choice(["neutral", "warm"])
        local_tint_mode = random.choice(["neutral", "warm"])
        global_tint_scale = random.choice([0.02, 0.04, 0.06])
        local_tint_scale = random.choice([0.00, 0.02, 0.04])

    return make_style_dict(
        profile="lhid",
        haze_level=haze_level,
        direction_id=direction_id,
        beta=beta,
        color_family=color_family,
        tint_mode=tint_mode,
        global_tint_mode=global_tint_mode,
        local_tint_mode=local_tint_mode,
        global_tint_scale=global_tint_scale,
        local_tint_scale=local_tint_scale,
        base_airlight_min=base_airlight_min,
        base_airlight_max=base_airlight_max,
        dense_veil_prob=0.85,
        detail_attenuation_prob=0.65,
        graydark_prob=0.00,
    )


def sample_haze1k_style():
    """
    Haze1K:
    standard synthetic haze, clear thin/medium/thick separation, thick is bright white veil.
    """
    haze_level = weighted_choice([
        ("thin", 0.30),
        ("medium", 0.40),
        ("thick", 0.30),
    ])

    direction_id = 9 if random.random() < 0.72 else random.randint(1, 8)

    if haze_level == "thin":
        beta = random.choice([0.35, 0.50, 0.65, 0.80])
        base_airlight_min, base_airlight_max = 0.78, 0.86
    elif haze_level == "medium":
        beta = random.choice([1.00, 1.20, 1.40, 1.60, 1.80])
        base_airlight_min, base_airlight_max = 0.84, 0.90
    else:
        beta = random.choice([2.00, 2.30, 2.60, 2.90, 3.10])
        base_airlight_min, base_airlight_max = 0.86, 0.93

    color_family = weighted_choice([
        ("neutral_gray", 0.85),
        ("gray_cool", 0.10),
        ("warm_light", 0.05),
    ])

    if color_family == "neutral_gray":
        tint_mode = "neutral"
        global_tint_mode = "neutral"
        local_tint_mode = "neutral"
        global_tint_scale = 0.00
        local_tint_scale = 0.00
    elif color_family == "gray_cool":
        tint_mode = random.choice(["neutral", "cool"])
        global_tint_mode = random.choice(["neutral", "cool"])
        local_tint_mode = random.choice(["neutral", "cool"])
        global_tint_scale = random.choice([0.02, 0.04, 0.06])
        local_tint_scale = random.choice([0.00, 0.02, 0.03])
    else:
        tint_mode = random.choice(["neutral", "warm"])
        global_tint_mode = random.choice(["neutral", "warm"])
        local_tint_mode = random.choice(["neutral", "warm"])
        global_tint_scale = random.choice([0.02, 0.03, 0.05])
        local_tint_scale = random.choice([0.00, 0.01, 0.02])

    return make_style_dict(
        profile="haze1k",
        haze_level=haze_level,
        direction_id=direction_id,
        beta=beta,
        color_family=color_family,
        tint_mode=tint_mode,
        global_tint_mode=global_tint_mode,
        local_tint_mode=local_tint_mode,
        global_tint_scale=global_tint_scale,
        local_tint_scale=local_tint_scale,
        base_airlight_min=base_airlight_min,
        base_airlight_max=base_airlight_max,
        dense_veil_prob=0.85,
        detail_attenuation_prob=0.75,
        graydark_prob=0.00,
    )


def sample_rice_style():
    """
    RICE1:
    low-frequency remote-sensing veil, mostly thin/medium, weak tint, detail attenuation.
    """
    haze_level = weighted_choice([
        ("thin", 0.45),
        ("medium", 0.40),
        ("thick", 0.15),
    ])

    direction_id = 9 if random.random() < 0.82 else random.randint(1, 8)

    if haze_level == "thin":
        beta = random.choice([0.25, 0.40, 0.55, 0.70])
        base_airlight_min, base_airlight_max = 0.70, 0.80
    elif haze_level == "medium":
        beta = random.choice([0.80, 1.00, 1.20, 1.40, 1.60])
        base_airlight_min, base_airlight_max = 0.74, 0.84
    else:
        beta = random.choice([1.70, 1.90, 2.10, 2.30])
        base_airlight_min, base_airlight_max = 0.78, 0.88

    color_family = weighted_choice([
        ("neutral_gray", 0.80),
        ("gray_cool", 0.15),
        ("warm_light", 0.05),
    ])

    if color_family == "neutral_gray":
        tint_mode = "neutral"
        global_tint_mode = "neutral"
        local_tint_mode = "neutral"
        global_tint_scale = 0.00
        local_tint_scale = 0.00
    elif color_family == "gray_cool":
        tint_mode = random.choice(["neutral", "cool"])
        global_tint_mode = random.choice(["neutral", "cool"])
        local_tint_mode = random.choice(["neutral", "cool"])
        global_tint_scale = random.choice([0.01, 0.03, 0.05])
        local_tint_scale = random.choice([0.00, 0.01, 0.02])
    else:
        tint_mode = random.choice(["neutral", "warm"])
        global_tint_mode = random.choice(["neutral", "warm"])
        local_tint_mode = random.choice(["neutral", "warm"])
        global_tint_scale = random.choice([0.01, 0.02, 0.04])
        local_tint_scale = random.choice([0.00, 0.01, 0.02])

    return make_style_dict(
        profile="rice",
        haze_level=haze_level,
        direction_id=direction_id,
        beta=beta,
        color_family=color_family,
        tint_mode=tint_mode,
        global_tint_mode=global_tint_mode,
        local_tint_mode=local_tint_mode,
        global_tint_scale=global_tint_scale,
        local_tint_scale=local_tint_scale,
        base_airlight_min=base_airlight_min,
        base_airlight_max=base_airlight_max,
        dense_veil_prob=0.78,
        detail_attenuation_prob=0.82,
        graydark_prob=0.00,
    )


def sample_prshid_style():
    """
    RRSHID:
    real rural/farmland haze style, medium/thick stronger uniform veil,
    mostly neutral, small cool/warm/pink.
    """
    haze_level = weighted_choice([
        ("thin", 0.30),
        ("medium", 0.55),
        ("thick", 0.15),
    ])

    direction_id = 9 if random.random() < 0.85 else random.randint(1, 8)

    if haze_level == "thin":
        beta = random.choice([0.45, 0.60, 0.75, 0.90])
        base_airlight_min, base_airlight_max = 0.72, 0.82
    elif haze_level == "medium":
        beta = random.choice([1.00, 1.25, 1.50, 1.75, 2.00])
        base_airlight_min, base_airlight_max = 0.78, 0.88
    else:
        beta = random.choice([1.70, 2.00, 2.30, 2.50])
        base_airlight_min, base_airlight_max = 0.80, 0.90

    color_family = weighted_choice([
        ("neutral_gray", 0.65),
        ("gray_cool", 0.15),
        ("warm_light", 0.15),
        ("pink_light", 0.05),
    ])

    if color_family == "neutral_gray":
        tint_mode = "neutral"
        global_tint_mode = "neutral"
        local_tint_mode = "neutral"
        global_tint_scale = 0.00
        local_tint_scale = 0.00
    elif color_family == "gray_cool":
        tint_mode = random.choice(["neutral", "cool"])
        global_tint_mode = random.choice(["neutral", "cool"])
        local_tint_mode = random.choice(["neutral", "cool"])
        global_tint_scale = random.choice([0.02, 0.04, 0.06])
        local_tint_scale = random.choice([0.00, 0.02, 0.04])
    elif color_family == "warm_light":
        tint_mode = random.choice(["neutral", "warm"])
        global_tint_mode = random.choice(["neutral", "warm"])
        local_tint_mode = random.choice(["neutral", "warm"])
        global_tint_scale = random.choice([0.02, 0.04, 0.06])
        local_tint_scale = random.choice([0.00, 0.02, 0.04])
    else:
        tint_mode = "pink"
        global_tint_mode = "pink"
        local_tint_mode = random.choice(["neutral", "pink"])
        global_tint_scale = random.choice([0.03, 0.05, 0.08])
        local_tint_scale = random.choice([0.00, 0.02, 0.04])

    return make_style_dict(
        profile="prshid",
        haze_level=haze_level,
        direction_id=direction_id,
        beta=beta,
        color_family=color_family,
        tint_mode=tint_mode,
        global_tint_mode=global_tint_mode,
        local_tint_mode=local_tint_mode,
        global_tint_scale=global_tint_scale,
        local_tint_scale=local_tint_scale,
        base_airlight_min=base_airlight_min,
        base_airlight_max=base_airlight_max,
        dense_veil_prob=0.65,
        detail_attenuation_prob=0.80,
        graydark_prob=0.03,
    )


def make_style_dict(
    profile,
    haze_level,
    direction_id,
    beta,
    color_family,
    tint_mode,
    global_tint_mode,
    local_tint_mode,
    global_tint_scale,
    local_tint_scale,
    base_airlight_min,
    base_airlight_max,
    dense_veil_prob,
    detail_attenuation_prob,
    graydark_prob,
):
    dense_veil = random.random() < dense_veil_prob
    detail_attenuation = random.random() < detail_attenuation_prob
    graydark = random.random() < graydark_prob

    if graydark:
        graydark_desat = random.choice([0.00, 0.01, 0.02])
        graydark_darken = random.choice([0.00, 0.01])
        graydark_gamma = random.choice([1.00, 1.01])
    else:
        graydark_desat = 0.0
        graydark_darken = 0.0
        graydark_gamma = 1.0

    return {
        "profile": profile,
        "haze_level": haze_level,
        "direction_id": direction_id,
        "beta": beta,
        "color_family": color_family,
        "tint_mode": tint_mode,
        "global_tint_mode": global_tint_mode,
        "local_tint_mode": local_tint_mode,
        "global_tint_scale": global_tint_scale,
        "local_tint_scale": local_tint_scale,
        "base_airlight_min": base_airlight_min,
        "base_airlight_max": base_airlight_max,
        "dense_veil": dense_veil,
        "detail_attenuation": detail_attenuation,
        "graydark": graydark,
        "graydark_desat": graydark_desat,
        "graydark_darken": graydark_darken,
        "graydark_gamma": graydark_gamma,
    }


def sample_style_by_profile(profile):
    if profile == "lhid":
        return sample_lhid_style()
    if profile == "haze1k":
        return sample_haze1k_style()
    if profile == "rice":
        return sample_rice_style()
    if profile == "prshid":
        return sample_prshid_style()
    raise ValueError(f"Unknown profile: {profile}")


def build_profile_list(num_lhid, num_haze1k, num_rice, num_prshid, seed):
    profiles = (
        ["lhid"] * num_lhid
        + ["haze1k"] * num_haze1k
        + ["rice"] * num_rice
        + ["prshid"] * num_prshid
    )
    rng = random.Random(seed)
    rng.shuffle(profiles)
    return profiles


# -----------------------------
# Haze generation
# -----------------------------
def generate_one(gen, clear_img_path: Path, style: dict, seed: int, save_maps: bool, map_dir: Path = None, device="cpu"):
    random.seed(seed)
    torch.manual_seed(seed)

    img = Image.open(clear_img_path).convert("RGB")
    size_w = img.size[0] - img.size[0] % 8
    size_h = img.size[1] - img.size[1] % 8

    if size_w <= 0 or size_h <= 0:
        raise ValueError(f"Invalid image size: {clear_img_path}, size={img.size}")

    if (size_w, size_h) != img.size:
        img = img.resize((size_w, size_h), Image.BICUBIC)

    clear_01 = transforms.ToTensor()(img).to(device)
    _, height, width = clear_01.shape

    transmission, direction_id, haze_level, density_prior, beta_value = gen._make_transmission_map(
        height,
        width,
        device=device,
        force_haze_level=style["haze_level"],
        force_direction_id=style["direction_id"],
        force_beta=style["beta"],
    )

    transmission = gen._apply_luminance_protection(transmission, clear_01, haze_level)

    airlight_map, haze_density, tint_debug = gen._make_spatial_airlight_map(
        transmission,
        density_prior=density_prior,
        haze_level=haze_level,
        return_debug=True,
        force_tint_mode=style["tint_mode"],
        force_global_tint_mode=style["global_tint_mode"],
        force_local_tint_mode=style["local_tint_mode"],
        global_tint_scale=style["global_tint_scale"],
        local_tint_scale=style["local_tint_scale"],
        force_base_airlight_min=style["base_airlight_min"],
        force_base_airlight_max=style["base_airlight_max"],
    )

    hazy_01 = clear_01 * transmission.unsqueeze(0) + airlight_map * (1.0 - transmission.unsqueeze(0))
    hazy_01 = hazy_01.clamp(0.0, 1.0)

    if style["dense_veil"]:
        hazy_01 = gen._apply_dense_haze_veil(
            hazy_01,
            airlight_map,
            haze_density,
            haze_level,
            density_prior=density_prior,
        )

    if style["graydark"]:
        hazy_01 = gen._apply_haze_aware_graydark_postprocess(
            hazy_01,
            transmission,
            desat_scale=style["graydark_desat"],
            darken_scale=style["graydark_darken"],
            gamma=style["graydark_gamma"],
        )

    if style["detail_attenuation"]:
        hazy_01 = gen._attenuate_hazy_details(hazy_01, haze_level)

    if save_maps and map_dir is not None:
        ensure_dir(map_dir)
        save_single_channel(transmission.detach().cpu(), map_dir / "t_map.png")
        save_single_channel(density_prior.detach().cpu(), map_dir / "density_prior.png")
        save_single_channel(haze_density.detach().cpu(), map_dir / "haze_density.png")
        tensor_to_pil01(airlight_map).save(map_dir / "airlight_map.png")
        if "local_tint_mask" in tint_debug:
            save_single_channel(tint_debug["local_tint_mask"].detach().cpu(), map_dir / "local_tint_mask.png")

    meta = {
        **style,
        "seed": seed,
        "direction_id_actual": direction_id,
        "haze_level_actual": haze_level,
        "beta_actual": beta_value,
        "tint_mode_actual": tint_debug["tint_mode"],
        "global_tint_mode_actual": tint_debug["global_tint_mode"],
        "local_tint_mode_actual": tint_debug["local_tint_mode"],
        "global_tint_strength": float(tint_debug["global_tint_strength"]),
        "local_tint_strength": float(tint_debug["local_tint_strength"]),
        "transmission_mean": float(transmission.mean().detach().cpu()),
        "transmission_min": float(transmission.min().detach().cpu()),
        "transmission_max": float(transmission.max().detach().cpu()),
        "haze_density_mean": float(haze_density.mean().detach().cpu()),
        "airlight_mean": float(airlight_map.mean().detach().cpu()),
    }

    return hazy_01, clear_01, meta


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--lhid_train_hazy_dir", required=True)
    parser.add_argument("--lhid_train_clear_dir", required=True)

    parser.add_argument("--testA_hazy_dir", required=True)
    parser.add_argument("--testA_clear_dir", required=True)
    parser.add_argument("--testB_hazy_dir", required=True)
    parser.add_argument("--testB_clear_dir", required=True)

    parser.add_argument("--out_root", required=True)
    parser.add_argument("--generator_py", default="./data/aligned_dataset_rs_airlight_v23_graydark.py")

    parser.add_argument("--val_num", type=int, default=500)
    parser.add_argument("--num_lhid", type=int, default=5000)
    parser.add_argument("--num_haze1k", type=int, default=5000)
    parser.add_argument("--num_rice", type=int, default=2500)
    parser.add_argument("--num_prshid", type=int, default=3500)

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save_maps", action="store_true")
    parser.add_argument("--symlink_real", action="store_true", help="Use symlink for val/test real images instead of copying.")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_root = Path(args.out_root)
    trainA = out_root / "trainA"
    trainB = out_root / "trainB"
    meta_dir = out_root / "meta"
    maps_root = out_root / "maps"

    ensure_dir(trainA)
    ensure_dir(trainB)
    ensure_dir(meta_dir)
    if args.save_maps:
        ensure_dir(maps_root)

    total_num = args.num_lhid + args.num_haze1k + args.num_rice + args.num_prshid

    # 1. Build LHID training pairs
    all_pairs, missing_train, duplicate_clear = make_pairs(args.lhid_train_hazy_dir, args.lhid_train_clear_dir)

    if len(all_pairs) < args.val_num + total_num:
        raise ValueError(
            f"Not enough LHID train pairs. matched={len(all_pairs)}, "
            f"needed val_num + total_num = {args.val_num + total_num}"
        )

    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)

    val_pairs = all_pairs[:args.val_num]
    train_pool = all_pairs[args.val_num:]
    train_selected = train_pool[:total_num]

    # 2. Export validation set
    export_real_pairs(
        val_pairs,
        out_root / "val" / "hazy",
        out_root / "val" / "clear",
        symlink=args.symlink_real,
        prefix="val_",
    )

    write_pairs_csv(out_root / "split_val_pairs.csv", val_pairs)
    write_pairs_csv(out_root / "split_train_selected.csv", train_selected)

    # 3. Export TestA and TestB
    testA_pairs, missing_testA, _ = make_pairs(args.testA_hazy_dir, args.testA_clear_dir)
    testB_pairs, missing_testB, _ = make_pairs(args.testB_hazy_dir, args.testB_clear_dir)

    export_real_pairs(
        testA_pairs,
        out_root / "test" / "TestA" / "hazy",
        out_root / "test" / "TestA" / "clear",
        symlink=args.symlink_real,
        prefix="testA_",
    )

    export_real_pairs(
        testB_pairs,
        out_root / "test" / "TestB" / "hazy",
        out_root / "test" / "TestB" / "clear",
        symlink=args.symlink_real,
        prefix="testB_",
    )

    write_pairs_csv(out_root / "testA_pairs.csv", testA_pairs)
    write_pairs_csv(out_root / "testB_pairs.csv", testB_pairs)

    # 4. Load haze generator
    gen = load_generator_module(args.generator_py)

    # 5. Build deterministic profile list
    profiles = build_profile_list(
        args.num_lhid,
        args.num_haze1k,
        args.num_rice,
        args.num_prshid,
        seed=args.seed + 999,
    )

    summary_csv = out_root / "generation_summary.csv"
    fieldnames = [
        "index", "out_name", "source_key", "source_clear_path", "source_hazy_path",
        "profile", "seed", "color_family", "haze_level", "direction_id", "beta",
        "tint_mode", "global_tint_mode", "local_tint_mode",
        "global_tint_scale", "local_tint_scale",
        "base_airlight_min", "base_airlight_max",
        "dense_veil", "detail_attenuation", "graydark",
        "graydark_desat", "graydark_darken", "graydark_gamma",
        "global_tint_strength", "local_tint_strength",
        "transmission_mean", "transmission_min", "transmission_max",
        "haze_density_mean", "airlight_mean",
    ]

    with open(summary_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        for i, pair in enumerate(train_selected):
            profile = profiles[i]
            seed_i = args.seed + i + 1

            random.seed(seed_i)
            torch.manual_seed(seed_i)

            style = sample_style_by_profile(profile)

            out_name = f"{i:05d}_{profile}_{pair['key']}.png"
            map_dir = maps_root / out_name.replace(".png", "") if args.save_maps else None

            hazy_01, clear_01, meta = generate_one(
                gen=gen,
                clear_img_path=pair["clear"],
                style=style,
                seed=seed_i,
                save_maps=args.save_maps,
                map_dir=map_dir,
                device=device,
            )

            tensor_to_pil01(hazy_01).save(trainA / out_name)
            tensor_to_pil01(clear_01).save(trainB / out_name)

            meta["source_key"] = pair["key"]
            meta["source_clear_path"] = str(pair["clear"])
            meta["source_hazy_path"] = str(pair["hazy"])
            meta["out_name"] = out_name
            meta["index"] = i

            write_meta_txt(meta_dir / out_name.replace(".png", ".txt"), meta)

            row = {k: meta.get(k, "") for k in fieldnames}
            writer.writerow(row)

            if (i + 1) % 100 == 0 or (i + 1) == total_num:
                print(f"[{i + 1}/{total_num}] generated {out_name}")

    # 6. README
    readme = out_root / "README.txt"
    with open(readme, "w", encoding="utf-8") as f:
        f.write("Dataset: LHID_v24_multidomain_gray_prshid\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"device={device}\n")
        f.write(f"total_lhid_train_pairs_matched={len(all_pairs)}\n")
        f.write(f"validation_pairs={len(val_pairs)}\n")
        f.write(f"generated_train_pairs={total_num}\n")
        f.write(f"num_lhid_style={args.num_lhid}\n")
        f.write(f"num_haze1k_style={args.num_haze1k}\n")
        f.write(f"num_rice_style={args.num_rice}\n")
        f.write(f"num_prshid_style={args.num_prshid}\n")
        f.write(f"testA_pairs={len(testA_pairs)}\n")
        f.write(f"testB_pairs={len(testB_pairs)}\n")
        f.write(f"missing_train_pairs={len(missing_train)}\n")
        f.write(f"missing_testA_pairs={len(missing_testA)}\n")
        f.write(f"missing_testB_pairs={len(missing_testB)}\n")
        f.write("\n")
        f.write("trainA: pseudo hazy images\n")
        f.write("trainB: corresponding clean images\n")
        f.write("val: real LHID validation pairs split from TrainingSet, not used for training generation\n")
        f.write("test/TestA and test/TestB: copied or symlinked original LHID testing pairs\n")

    print("Done.")
    print("Output root:", out_root)
    print("Matched LHID train pairs:", len(all_pairs))
    print("Validation pairs:", len(val_pairs))
    print("Generated train pairs:", total_num)
    print("TestA pairs:", len(testA_pairs))
    print("TestB pairs:", len(testB_pairs))
    print("Missing train pairs:", len(missing_train))
    print("Missing TestA pairs:", len(missing_testA))
    print("Missing TestB pairs:", len(missing_testB))
    print("Duplicate clear keys:", len(duplicate_clear))
    print("Summary:", summary_csv)


if __name__ == "__main__":
    main()
