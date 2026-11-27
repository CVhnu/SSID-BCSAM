#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多雾色、多雾级、8+1方向遥感雾图生成流程可视化（Luminance Protection增强版）

核心特性
--------
1. 保持原有目录结构：每种style目录下包含9个方向目录、shared、overview、
   all_directional_density_prior。
2. 每种雾色分别生成 thin / medium / thick；每级可生成多个随机变体。
3. 支持12种雾色族：
   neutral, warm, yellow, pink, red, dust_red, cool, blue,
   green_gray, cyan, purple, orange_brown。
4. 输出Luminance Protection前后的透射率；增强后的保护会真实改变最终t(x)，并送入大气散射模型。
5. 新增输出：
   - 最终透射率图 t(x)（Luminance Protection之后）
   - A_gray(x)
   - Delta A_global
   - Delta A_local(x)
6. Initial haze image严格使用：
       I0(x) = J(x)t(x) + A(x)(1-t(x))
   其中t(x)为亮度保护后的最终透射率，A(x)为空间大气光。
7. 加强雾团、不均匀性、全局/局部雾色差异和细节衰减可视化。

依赖：torch, numpy, pillow
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DIRECTION_NAMES = {
    1: "top_heavy",
    2: "left_heavy",
    3: "right_heavy",
    4: "bottom_heavy",
    5: "top_left_heavy",
    6: "bottom_right_heavy",
    7: "bottom_left_heavy",
    8: "top_right_heavy",
    9: "homogeneous",
}

# 原生成器的8种颜色族 + 4种扩展颜色族。
# neutral中的global/local delta为等通道亮度变化，不引入色相偏移，
# 但能让base/global/local三阶段肉眼可区分。
TINT_FAMILIES: Dict[str, Dict] = {
    "neutral": {
        "description": "中性灰白雾；全局与局部变化保持无色偏",
        "base_bias": [0.000, 0.000, 0.000],
        "global_delta": [0.060, 0.060, 0.060],
        "local_delta": [0.070, 0.070, 0.070],
    },
    "warm": {
        "description": "暖灰/浅橙色雾",
        "base_bias": [0.018, 0.006, -0.012],
        "global_delta": [0.145, 0.052, -0.036],
        "local_delta": [0.080, 0.018, -0.055],
    },
    "yellow": {
        "description": "黄色/黄灰雾",
        "base_bias": [0.022, 0.014, -0.020],
        "global_delta": [0.150, 0.095, -0.050],
        "local_delta": [0.075, 0.055, -0.065],
    },
    "pink": {
        "description": "粉红/粉紫雾",
        "base_bias": [0.018, -0.010, 0.012],
        "global_delta": [0.145, -0.025, 0.105],
        "local_delta": [0.090, -0.040, 0.125],
    },
    "red": {
        "description": "红灰雾",
        "base_bias": [0.022, -0.014, -0.010],
        "global_delta": [0.175, -0.060, -0.045],
        "local_delta": [0.115, -0.055, -0.060],
    },
    "dust_red": {
        "description": "尘红/红棕雾",
        "base_bias": [0.025, -0.004, -0.018],
        "global_delta": [0.155, 0.020, -0.060],
        "local_delta": [0.100, 0.005, -0.075],
    },
    "cool": {
        "description": "冷灰雾",
        "base_bias": [-0.012, 0.004, 0.020],
        "global_delta": [-0.045, 0.030, 0.145],
        "local_delta": [-0.060, 0.025, 0.110],
    },
    "blue": {
        "description": "蓝灰/蓝色雾",
        "base_bias": [-0.018, -0.004, 0.026],
        "global_delta": [-0.065, -0.010, 0.180],
        "local_delta": [-0.075, -0.020, 0.140],
    },
    "green_gray": {
        "description": "绿灰雾",
        "base_bias": [-0.015, 0.020, -0.010],
        "global_delta": [-0.060, 0.135, -0.035],
        "local_delta": [-0.055, 0.105, -0.055],
    },
    "cyan": {
        "description": "青蓝雾",
        "base_bias": [-0.018, 0.018, 0.022],
        "global_delta": [-0.075, 0.105, 0.155],
        "local_delta": [-0.080, 0.085, 0.125],
    },
    "purple": {
        "description": "紫蓝雾",
        "base_bias": [0.005, -0.018, 0.025],
        "global_delta": [0.070, -0.065, 0.165],
        "local_delta": [0.090, -0.070, 0.125],
    },
    "orange_brown": {
        "description": "橙棕/沙尘色雾",
        "base_bias": [0.030, 0.010, -0.028],
        "global_delta": [0.185, 0.075, -0.085],
        "local_delta": [0.120, 0.040, -0.095],
    },
}

LEVEL_CONFIG: Dict[str, Dict] = {
    "thin": {
        "beta_range": (0.70, 1.05),
        "t_limits": (0.16, 0.92),
        "base_airlight_range": (0.68, 0.75),
        "color_scale": 0.72,
        "veil_range": (0.035, 0.070),
        "detail_range": (0.080, 0.120),
        "desat_range": (0.070, 0.105),
        "darken_range": (0.025, 0.040),
        "gamma_range": (1.020, 1.040),
    },
    "medium": {
        "beta_range": (1.25, 1.75),
        "t_limits": (0.08, 0.86),
        "base_airlight_range": (0.72, 0.80),
        "color_scale": 0.90,
        "veil_range": (0.075, 0.125),
        "detail_range": (0.130, 0.185),
        "desat_range": (0.105, 0.145),
        "darken_range": (0.040, 0.060),
        "gamma_range": (1.040, 1.070),
    },
    "thick": {
        "beta_range": (2.00, 2.90),
        "t_limits": (0.035, 0.78),
        "base_airlight_range": (0.76, 0.84),
        "color_scale": 1.05,
        "veil_range": (0.120, 0.190),
        "detail_range": (0.190, 0.280),
        "desat_range": (0.140, 0.190),
        "darken_range": (0.055, 0.085),
        "gamma_range": (1.060, 1.105),
    },
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    name = re.sub(r"[^0-9A-Za-z._-]+", "_", name)
    return name.strip("._") or "unnamed"


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def normalize_zero_one(x: torch.Tensor) -> torch.Tensor:
    return (x - x.amin()) / (x.amax() - x.amin() + 1e-8)


def normalize_minus_one_one(x: torch.Tensor) -> torch.Tensor:
    return normalize_zero_one(x) * 2.0 - 1.0


def list_images(inputs: Sequence[str]) -> List[Path]:
    images: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)
        elif p.is_dir():
            images.extend(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            raise FileNotFoundError(f"找不到图像或目录：{p}")
    images = sorted(set(images))
    if not images:
        raise RuntimeError("没有找到清晰图像。")
    return images


def load_clear_image(image_path: Path, resize: int = 0) -> Tuple[Image.Image, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    if resize > 0:
        image = image.resize((resize, resize), Image.Resampling.BICUBIC)
    w = max(8, image.width - image.width % 8)
    h = max(8, image.height - image.height % 8)
    image = image.crop((0, 0, w, h))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return image, torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_generator(generator_py: str, project_root: str):
    path = Path(generator_py).resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到生成器：{path}")
    root = Path(project_root).resolve() if project_root else path.parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("rs_haze_generator", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入生成器：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_to_pil_rgb(x: torch.Tensor) -> Image.Image:
    x = x.detach().cpu().clamp(0.0, 1.0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def tensor_to_pil_gray(x: torch.Tensor, signed=False, normalize=False, invert=False) -> Image.Image:
    x = x.detach().cpu().float()
    if x.ndim == 3:
        x = x.squeeze(0)
    if signed:
        max_abs = x.abs().amax()
        if float(max_abs) > 1e-10:
            x = 0.5 + 0.5 * x / max_abs
        else:
            x = torch.full_like(x, 0.5)
    elif normalize:
        x = normalize_zero_one(x)
    x = x.clamp(0.0, 1.0)
    if invert:
        x = 1.0 - x
    arr = (x.numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def save_rgb(x: torch.Tensor, path: Path) -> None:
    ensure_dir(path.parent)
    tensor_to_pil_rgb(x).save(path)


def save_gray(x: torch.Tensor, path: Path, signed=False, normalize=False, invert=False) -> None:
    ensure_dir(path.parent)
    tensor_to_pil_gray(x, signed=signed, normalize=normalize, invert=invert).save(path)


def save_raw_tensors(path: Path, tensors: Dict[str, torch.Tensor]) -> None:
    ensure_dir(path.parent)
    torch.save({k: v.detach().cpu() for k, v in tensors.items()}, path)


def write_json(path: Path, data: Dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def make_contact_sheet(items: List[Tuple[str, Path]], output_path: Path, columns=3, thumb_size=320, title="") -> None:
    if not items:
        return
    rows = math.ceil(len(items) / columns)
    gap, label_height = 12, 40
    title_height = 56 if title else 0
    width = columns * thumb_size + (columns + 1) * gap
    height = title_height + rows * (thumb_size + label_height) + (rows + 1) * gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font, title_font = get_font(16), get_font(24)
    if title:
        draw.text((gap, 10), title, fill="black", font=title_font)
    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, columns)
        x = gap + c * (thumb_size + gap)
        y = title_height + gap + r * (thumb_size + label_height)
        img = Image.open(path).convert("RGB")
        img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (thumb_size, thumb_size), (245, 245, 245))
        cell.paste(img, ((thumb_size - img.width) // 2, (thumb_size - img.height) // 2))
        canvas.paste(cell, (x, y))
        draw.text((x, y + thumb_size + 6), label, fill="black", font=font)
    ensure_dir(output_path.parent)
    canvas.save(output_path, quality=95)


def signed_rgb_visualization(delta: torch.Tensor, gain: float = 5.0) -> torch.Tensor:
    if delta.ndim == 1:
        delta = delta.view(3, 1, 1)
    return (0.5 + gain * delta).clamp(0.0, 1.0)


def normalized_rgb_delta_visualization(delta: torch.Tensor) -> torch.Tensor:
    maximum = delta.abs().amax()
    if float(maximum) < 1e-10:
        return torch.full_like(delta, 0.5)
    return (0.5 + 0.5 * delta / maximum).clamp(0.0, 1.0)


def difference_visualization(a: torch.Tensor, b: torch.Tensor, gain: float = 18.0) -> torch.Tensor:
    return ((a - b).abs() * gain).clamp(0.0, 1.0)


def vector_jitter(values: Sequence[float], rng: random.Random, amount: float) -> List[float]:
    return [float(v + rng.uniform(-amount, amount)) for v in values]


def build_style_library(
    seed: int,
    tint_names: Sequence[str],
    haze_levels: Sequence[str],
    variants_per_level: int,
    neutral_extra_thick_variants: int,
) -> List[Dict]:
    styles: List[Dict] = []
    for tint_name in tint_names:
        family = TINT_FAMILIES[tint_name]
        for level in haze_levels:
            cfg = LEVEL_CONFIG[level]
            for variant in range(1, variants_per_level + 1):
                style_key = f"{tint_name}_{level}_v{variant:02d}"
                rng = random.Random(seed + stable_int(style_key))
                base_scalar = rng.uniform(*cfg["base_airlight_range"])
                base_rgb = [base_scalar + b for b in vector_jitter(family["base_bias"], rng, 0.006)]
                color_scale = cfg["color_scale"] * rng.uniform(0.88, 1.15)
                global_delta = [color_scale * v for v in vector_jitter(family["global_delta"], rng, 0.008)]
                local_delta = [color_scale * rng.uniform(0.95, 1.25) * v for v in vector_jitter(family["local_delta"], rng, 0.010)]

                # 使方向、雾团和低频项每个style都有不同占比。
                if level == "thin":
                    w_dir = rng.uniform(0.38, 0.55)
                    w_blob = rng.uniform(0.22, 0.34)
                elif level == "medium":
                    w_dir = rng.uniform(0.32, 0.48)
                    w_blob = rng.uniform(0.28, 0.42)
                else:
                    w_dir = rng.uniform(0.25, 0.42)
                    w_blob = rng.uniform(0.34, 0.50)
                w_low = max(0.14, 1.0 - w_dir - w_blob)
                total = w_dir + w_blob + w_low
                w_dir, w_blob, w_low = w_dir / total, w_blob / total, w_low / total

                styles.append({
                    "name": style_key,
                    "tint_family": tint_name,
                    "description": f"{family['description']}；{level}；随机变体{variant}",
                    "haze_level": level,
                    "beta": rng.uniform(*cfg["beta_range"]),
                    "direction_k": rng.uniform(4.6, 6.3),
                    "direction_kk": rng.uniform(4.3, 6.0),
                    "direction_m": rng.uniform(0.40, 0.53),
                    "homogeneous_density": rng.uniform(0.48, 0.78),
                    "direction_weight": w_dir,
                    "blob_weight": w_blob,
                    "low_weight": w_low,
                    "density_gamma": rng.uniform(0.88, 1.22),
                    "blob_count": rng.randint(4, 8 if level != "thick" else 10),
                    "blob_mix": rng.uniform(0.42, 0.62),
                    "blob_gamma": rng.uniform(0.62, 0.92),
                    "low_gamma": rng.uniform(0.72, 1.02),
                    "base_airlight_rgb": [min(0.90, max(0.52, v)) for v in base_rgb],
                    "airlight_low_strength": rng.uniform(0.034, 0.060),
                    "airlight_gradient_strength": rng.uniform(0.018, 0.034),
                    "airlight_density_strength": rng.uniform(0.018, 0.034),
                    "rgb_color_strength": rng.uniform(0.012, 0.024),
                    "global_tint_rgb_delta": global_delta,
                    "local_tint_rgb_delta": local_delta,
                    "local_tint_strength": rng.uniform(1.05, 1.35),
                    "local_tint_gamma": rng.uniform(0.72, 0.96),
                    "local_mask_mix": rng.uniform(0.36, 0.56),
                    "veil_strength": rng.uniform(*cfg["veil_range"]),
                    "graydark_desat": rng.uniform(*cfg["desat_range"]),
                    "graydark_darken": rng.uniform(*cfg["darken_range"]),
                    "graydark_gamma": rng.uniform(*cfg["gamma_range"]),
                    "detail_strength": rng.uniform(*cfg["detail_range"]),
                    "detail_kernel_divisor": rng.randint(54, 78),
                    "detail_density_gamma": rng.uniform(0.65, 1.00),
                    "extra_neutral_thick": False,
                })

    # 额外的neutral浓雾、不均匀雾：更低方向权重、更强团块和低频变化。
    for variant in range(1, neutral_extra_thick_variants + 1):
        style_key = f"neutral_thick_extra_uneven_v{variant:02d}"
        rng = random.Random(seed + stable_int(style_key))
        styles.append({
            "name": style_key,
            "tint_family": "neutral",
            "description": f"额外中性浓雾；强不均匀、强团块；变体{variant}",
            "haze_level": "thick",
            "beta": rng.uniform(2.45, 3.25),
            "direction_k": rng.uniform(4.3, 5.8),
            "direction_kk": rng.uniform(4.0, 5.6),
            "direction_m": rng.uniform(0.39, 0.52),
            "homogeneous_density": rng.uniform(0.66, 0.82),
            "direction_weight": rng.uniform(0.18, 0.30),
            "blob_weight": rng.uniform(0.43, 0.55),
            "low_weight": 0.27,
            "density_gamma": rng.uniform(0.78, 1.12),
            "blob_count": rng.randint(8, 13),
            "blob_mix": rng.uniform(0.58, 0.72),
            "blob_gamma": rng.uniform(0.50, 0.75),
            "low_gamma": rng.uniform(0.62, 0.88),
            "base_airlight_rgb": [rng.uniform(0.76, 0.83)] * 3,
            "airlight_low_strength": rng.uniform(0.050, 0.070),
            "airlight_gradient_strength": rng.uniform(0.024, 0.038),
            "airlight_density_strength": rng.uniform(0.026, 0.040),
            "rgb_color_strength": rng.uniform(0.010, 0.018),
            "global_tint_rgb_delta": [rng.uniform(0.055, 0.080)] * 3,
            "local_tint_rgb_delta": [rng.uniform(0.075, 0.110)] * 3,
            "local_tint_strength": rng.uniform(1.15, 1.42),
            "local_tint_gamma": rng.uniform(0.65, 0.82),
            "local_mask_mix": rng.uniform(0.48, 0.62),
            "veil_strength": rng.uniform(0.155, 0.220),
            "graydark_desat": rng.uniform(0.165, 0.215),
            "graydark_darken": rng.uniform(0.070, 0.100),
            "graydark_gamma": rng.uniform(1.075, 1.120),
            "detail_strength": rng.uniform(0.240, 0.330),
            "detail_kernel_divisor": rng.randint(46, 62),
            "detail_density_gamma": rng.uniform(0.55, 0.82),
            "extra_neutral_thick": True,
        })

    # 重新归一化额外neutral的权重。
    for style in styles:
        total = style["direction_weight"] + style["blob_weight"] + style["low_weight"]
        style["direction_weight"] /= total
        style["blob_weight"] /= total
        style["low_weight"] /= total
    return styles


def transmission_limits(level: str) -> Tuple[float, float]:
    return tuple(LEVEL_CONFIG[level]["t_limits"])


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    """Smoothly map a clamped [0, 1] mask to [0, 1]."""
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def luminance_protection_masks(clear: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build broader, smoother bright/dark masks for remote-sensing scenes.

    The previous thresholds only affected a very small number of pixels, so the
    before/after transmission maps were nearly identical. These masks still focus
    on bright roofs/roads and dark water/shadows, but cover a wider transition
    range so the protection is visible and practically effective.
    """
    luminance = (
        0.299 * clear[0]
        + 0.587 * clear[1]
        + 0.114 * clear[2]
    ).clamp(0.0, 1.0)

    bright_mask = _smoothstep01((luminance - 0.52) / 0.36)
    dark_mask = _smoothstep01((0.42 - luminance) / 0.34)
    return luminance, bright_mask, dark_mask


def apply_luminance_protection(gen, transmission: torch.Tensor, clear: torch.Tensor, haze_level: str) -> torch.Tensor:
    """
    Apply an intentionally visible scene-aware luminance protection.

    This changes the actual transmission used by the atmospheric-scattering
    model, not only its visualization. Protection is stronger in dense-haze
    regions and raises transmission around bright and dark structures so that
    those regions retain more scene information.
    """
    del gen  # Kept in the signature for compatibility with the existing pipeline.
    _, bright_mask, dark_mask = luminance_protection_masks(clear)

    if haze_level == "thin":
        bright_strength, dark_strength = 0.055, 0.040
    elif haze_level == "medium":
        bright_strength, dark_strength = 0.085, 0.060
    else:
        bright_strength, dark_strength = 0.120, 0.085

    # Dense haze receives stronger protection; clear areas remain almost unchanged.
    haze_weight = (1.0 - transmission).clamp(0.0, 1.0).pow(0.65)
    protection_delta = haze_weight * (
        bright_strength * bright_mask
        + dark_strength * dark_mask
    )

    t_min, t_max = transmission_limits(haze_level)
    return (transmission + protection_delta).clamp(t_min, t_max)


def make_directional_density_prior(
    height: int,
    width: int,
    direction_id: int,
    k: float,
    kk: float,
    m: float,
    homogeneous_density: float,
    device,
) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device),
        torch.linspace(0.0, 1.0, width, device=device),
        indexing="ij",
    )
    if direction_id == 1:
        coordinate, scale = yy, k
    elif direction_id == 2:
        coordinate, scale = xx, k
    elif direction_id == 3:
        coordinate, scale = 1.0 - xx, k
    elif direction_id == 4:
        coordinate, scale = 1.0 - yy, k
    elif direction_id == 5:
        coordinate, scale = (xx + yy) / 2.0, kk
    elif direction_id == 6:
        coordinate, scale = (2.0 - xx - yy) / 2.0, kk
    elif direction_id == 7:
        coordinate, scale = (xx + 1.0 - yy) / 2.0, kk
    elif direction_id == 8:
        coordinate, scale = (1.0 - xx + yy) / 2.0, kk
    elif direction_id == 9:
        return torch.full((height, width), homogeneous_density, device=device)
    else:
        raise ValueError("direction_id必须为1~9")
    logistic_like = 1.0 / (1.0 + torch.exp(-scale * (coordinate - m)))
    return (1.0 - normalize_zero_one(logistic_like)).clamp(0.0, 1.0)


def make_random_blob_field(gen, height: int, width: int, low_field: torch.Tensor, style: Dict, device) -> torch.Tensor:
    base_blob = gen._make_blob_density_field(height, width, device=device)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    manual = torch.zeros((height, width), device=device)
    for _ in range(int(style["blob_count"])):
        cx, cy = random.uniform(-1.10, 1.10), random.uniform(-1.10, 1.10)
        sx, sy = random.uniform(0.12, 0.48), random.uniform(0.12, 0.48)
        amp = random.uniform(0.45, 1.20)
        manual += amp * torch.exp(-(((xx - cx) ** 2) / (2.0 * sx * sx) + ((yy - cy) ** 2) / (2.0 * sy * sy)))
    manual = normalize_zero_one(manual)
    mix = float(style["blob_mix"])
    blob = normalize_zero_one((1.0 - mix) * base_blob + mix * manual + 0.12 * low_field)
    return blob.clamp(0.0, 1.0).pow(float(style["blob_gamma"]))


def make_local_gaussian_mask(height: int, width: int, count: int, device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    field = torch.zeros((height, width), device=device)
    for _ in range(count):
        cx, cy = random.uniform(-0.85, 0.85), random.uniform(-0.85, 0.85)
        sx, sy = random.uniform(0.14, 0.45), random.uniform(0.14, 0.45)
        amp = random.uniform(0.50, 1.10)
        field += amp * torch.exp(-(((xx - cx) ** 2) / (2.0 * sx * sx) + ((yy - cy) ** 2) / (2.0 * sy * sy)))
    return normalize_zero_one(field)


def make_spatial_airlight_debug(
    clear: torch.Tensor,
    transmission: torch.Tensor,
    density_prior: torch.Tensor,
    shared: Dict,
    style: Dict,
) -> Dict:
    _, h, w = clear.shape
    haze_density = (1.0 - transmission).clamp(0.0, 1.0)
    density_centered = density_prior - density_prior.mean()
    density_perturbation = style["airlight_density_strength"] * density_centered
    shared_low_contribution = style["airlight_low_strength"] * shared["airlight_low"]
    directional_contribution = style["airlight_gradient_strength"] * shared["directional_gradient"]

    gray_airlight = (
        shared["base_airlight"]
        + shared_low_contribution.unsqueeze(0).repeat(3, 1, 1)
        + directional_contribution.unsqueeze(0).repeat(3, 1, 1)
        + density_perturbation.unsqueeze(0).repeat(3, 1, 1)
        + style["rgb_color_strength"] * shared["rgb_color_field"]
    ).clamp(0.36, 0.98)

    # Delta A_global：空间常量RGB偏移。
    global_delta = torch.tensor(style["global_tint_rgb_delta"], dtype=torch.float32, device=clear.device).view(3, 1, 1)
    global_delta_field = global_delta.expand(3, h, w)
    after_global = (gray_airlight + global_delta_field).clamp(0.36, 0.98)

    # Delta A_local(x)：由雾密度、密度先验、团块场和随机局部区域共同控制。
    density_mask = (
        0.46 * haze_density.pow(float(style["local_tint_gamma"]))
        + 0.24 * normalize_zero_one(density_prior)
        + 0.30 * shared["blob_field"]
    ).clamp(0.0, 1.0)
    gaussian_mask = make_local_gaussian_mask(h, w, random.randint(3, 6), clear.device)
    mix = float(style["local_mask_mix"])
    local_mask = ((1.0 - mix) * density_mask + mix * gaussian_mask).clamp(0.0, 1.0).pow(0.72)

    local_vec = torch.tensor(style["local_tint_rgb_delta"], dtype=torch.float32, device=clear.device).view(3, 1, 1)
    local_delta = local_vec * float(style["local_tint_strength"]) * local_mask.unsqueeze(0)
    after_local = (after_global + local_delta).clamp(0.36, 0.98)

    return {
        "haze_density": haze_density,
        "density_centered": density_centered,
        "density_perturbation": density_perturbation,
        "shared_low_contribution": shared_low_contribution,
        "directional_contribution": directional_contribution,
        "gray_airlight": gray_airlight,
        "global_tint_delta": global_delta_field,
        "local_tint_delta": local_delta,
        "local_tint_mask": local_mask,
        "airlight_after_global_tint": after_global,
        "airlight_after_local_tint": after_local,
        "spatial_airlight": after_local,
    }


def apply_dense_veil_debug(
    hazy: torch.Tensor,
    airlight: torch.Tensor,
    haze_density: torch.Tensor,
    density_prior: torch.Tensor,
    blob_field: torch.Tensor,
    veil_strength: float,
):
    veil_mask = (
        0.52 * haze_density
        + 0.18 * normalize_zero_one(density_prior)
        + 0.30 * blob_field
    ).clamp(0.0, 1.0)
    veil_weight = (float(veil_strength) * veil_mask).clamp(0.0, 0.32)
    out = (hazy * (1.0 - veil_weight.unsqueeze(0)) + airlight * veil_weight.unsqueeze(0)).clamp(0.0, 1.0)
    return out, veil_mask, veil_weight


def apply_detail_attenuation_debug(
    gen,
    image: torch.Tensor,
    haze_density: torch.Tensor,
    style: Dict,
):
    _, h, w = image.shape
    desired_kernel = max(5, min(h, w) // max(1, int(style["detail_kernel_divisor"])))
    if desired_kernel % 2 == 0:
        desired_kernel += 1
    blurred = gen._blur_chw(image, desired_kernel)
    density_weight = (0.25 + 0.75 * haze_density.pow(float(style["detail_density_gamma"]))).clamp(0.0, 1.0)
    detail_weight = (float(style["detail_strength"]) * density_weight).clamp(0.0, 0.42).unsqueeze(0)
    out = (image * (1.0 - detail_weight) + blurred * detail_weight).clamp(0.0, 1.0)
    return out, blurred, detail_weight.squeeze(0), desired_kernel


def save_direction_results(
    direction_dir: Path,
    clear: torch.Tensor,
    directional_density_prior: torch.Tensor,
    blob_field: torch.Tensor,
    low_density_field: torch.Tensor,
    density_prior: torch.Tensor,
    transmission_before_protection: torch.Tensor,
    transmission_final: torch.Tensor,
    luminance: torch.Tensor,
    bright_mask: torch.Tensor,
    dark_mask: torch.Tensor,
    shared: Dict,
    air: Dict,
    initial_hazy: torch.Tensor,
    after_veil: torch.Tensor,
    after_graydark: torch.Tensor,
    after_detail: torch.Tensor,
    blurred_component: torch.Tensor,
    detail_weight: torch.Tensor,
    veil_mask: torch.Tensor,
    veil_weight: torch.Tensor,
    meta: Dict,
) -> None:
    ensure_dir(direction_dir)
    protection_delta = transmission_final - transmission_before_protection

    save_rgb(clear, direction_dir / "00_clear_image.png")
    save_gray(directional_density_prior, direction_dir / "01_directional_density_prior.png")
    save_gray(blob_field, direction_dir / "02_blob_density_field.png")
    save_gray(low_density_field, direction_dir / "03_low_frequency_density_field.png")
    save_gray(density_prior, direction_dir / "04_density_prior.png")

    # 保留原主文件名：05_transmission_map.png现在明确表示最终t(x)。
    save_gray(transmission_final, direction_dir / "05_transmission_map.png")
    save_gray(transmission_before_protection, direction_dir / "05a_transmission_before_luminance_protection.png")
    save_gray(transmission_final, direction_dir / "05b_final_transmission_t_x_after_luminance_protection.png")
    save_gray(luminance, direction_dir / "05c_clear_luminance.png")
    save_gray(bright_mask, direction_dir / "05d_luminance_bright_mask.png")
    save_gray(dark_mask, direction_dir / "05e_luminance_dark_mask.png")
    save_gray(protection_delta, direction_dir / "05f_luminance_protection_delta_amplified.png", normalize=True)

    save_rgb(shared["base_airlight"], direction_dir / "06_base_airlight.png")
    save_gray(shared["airlight_low"], direction_dir / "07_shared_low_frequency_field.png", signed=True)
    save_gray(shared["directional_gradient"], direction_dir / "08_directional_gradient.png", signed=True)
    save_gray(air["density_perturbation"], direction_dir / "09_density_centered_perturbation.png", signed=True)
    save_rgb((0.5 + 0.5 * shared["rgb_color_field"]).clamp(0.0, 1.0), direction_dir / "10_rgb_low_frequency_color_field.png")

    # A_gray(x)及两个delta的物理阶段和增强可视化。
    save_rgb(air["gray_airlight"], direction_dir / "10a_gray_airlight_Agray_x.png")

    # 11_global_tint.png仅用于展示全局雾色：
    # 使用空间常量Base airlight + 空间常量Delta A_global，整幅图RGB完全一致。
    # 这里只修改输出图，不修改后续物理计算中的airlight_after_global_tint。
    global_tint_uniform = (shared["base_airlight"] + air["global_tint_delta"]).clamp(0.0, 1.0)
    save_rgb(global_tint_uniform, direction_dir / "11_global_tint.png")
    save_rgb(signed_rgb_visualization(air["global_tint_delta"], gain=4.5), direction_dir / "11a_delta_A_global_signed_vis.png")
    save_gray((air["global_tint_delta"].abs().mean(dim=0) * 4.0).clamp(0.0, 1.0), direction_dir / "11b_delta_A_global_magnitude.png")

    save_rgb(air["airlight_after_local_tint"], direction_dir / "12_local_tint.png")
    save_rgb(normalized_rgb_delta_visualization(air["local_tint_delta"]), direction_dir / "12a_delta_A_local_x_signed_vis.png")
    save_gray(air["local_tint_delta"].abs().mean(dim=0), direction_dir / "12b_delta_A_local_x_magnitude.png", normalize=True)
    save_gray(air["local_tint_mask"], direction_dir / "13_local_tint_mask.png")
    save_rgb(air["spatial_airlight"], direction_dir / "14_spatial_airlight_Ax.png")

    # 仅物理散射模型生成、尚未后处理的初始雾图。
    save_rgb(initial_hazy, direction_dir / "15_initial_haze_image.png")
    save_gray(veil_mask, direction_dir / "16a_dense_haze_veil_mask.png")
    save_gray(veil_weight, direction_dir / "16b_dense_haze_veil_weight.png", normalize=True)
    save_rgb(after_veil, direction_dir / "16_dense_haze_veil.png")
    save_rgb(after_graydark, direction_dir / "17_graydark_haze_aware_postprocess.png")
    save_rgb(after_detail, direction_dir / "18_detail_attenuation.png")
    save_rgb(difference_visualization(after_graydark, after_detail, gain=22.0), direction_dir / "18a_detail_attenuation_difference_vis.png")
    save_rgb(blurred_component, direction_dir / "18b_detail_blurred_component.png")
    save_gray(detail_weight, direction_dir / "18c_detail_attenuation_weight.png", normalize=True)
    save_rgb(after_detail, direction_dir / "19_final_hazy_image.png")

    save_raw_tensors(direction_dir / "raw_tensors.pt", {
        "directional_density_prior": directional_density_prior,
        "blob_density_field": blob_field,
        "low_frequency_density_field": low_density_field,
        "density_prior": density_prior,
        "transmission_before_luminance_protection": transmission_before_protection,
        "transmission_final_after_luminance_protection": transmission_final,
        "luminance": luminance,
        "bright_mask": bright_mask,
        "dark_mask": dark_mask,
        "luminance_protection_delta": protection_delta,
        "base_airlight": shared["base_airlight"],
        "gray_airlight_Agray": air["gray_airlight"],
        "delta_A_global": air["global_tint_delta"],
        "delta_A_local": air["local_tint_delta"],
        "airlight_after_global_tint": air["airlight_after_global_tint"],
        "airlight_after_local_tint": air["airlight_after_local_tint"],
        "local_tint_mask": air["local_tint_mask"],
        "spatial_airlight_Ax": air["spatial_airlight"],
        "initial_hazy": initial_hazy,
        "after_dense_veil": after_veil,
        "after_graydark": after_graydark,
        "detail_weight": detail_weight,
        "after_detail": after_detail,
    })
    write_json(direction_dir / "meta.json", meta)

    stage_items = [
        ("Directional prior", direction_dir / "01_directional_density_prior.png"),
        ("Blob field", direction_dir / "02_blob_density_field.png"),
        ("Low-frequency field", direction_dir / "03_low_frequency_density_field.png"),
        ("Density prior", direction_dir / "04_density_prior.png"),
        ("t before protection", direction_dir / "05a_transmission_before_luminance_protection.png"),
        ("final t(x)", direction_dir / "05b_final_transmission_t_x_after_luminance_protection.png"),
        ("Base airlight", direction_dir / "06_base_airlight.png"),
        ("Agray(x)", direction_dir / "10a_gray_airlight_Agray_x.png"),
        ("Global tint stage", direction_dir / "11_global_tint.png"),
        ("Delta A global", direction_dir / "11a_delta_A_global_signed_vis.png"),
        ("Local tint stage", direction_dir / "12_local_tint.png"),
        ("Delta A local", direction_dir / "12a_delta_A_local_x_signed_vis.png"),
        ("Local tint mask", direction_dir / "13_local_tint_mask.png"),
        ("Spatial airlight A(x)", direction_dir / "14_spatial_airlight_Ax.png"),
        ("Initial haze image", direction_dir / "15_initial_haze_image.png"),
        ("Dense haze veil", direction_dir / "16_dense_haze_veil.png"),
        ("Gray/dark post", direction_dir / "17_graydark_haze_aware_postprocess.png"),
        ("Detail attenuation", direction_dir / "18_detail_attenuation.png"),
        ("Detail difference", direction_dir / "18a_detail_attenuation_difference_vis.png"),
        ("Final hazy image", direction_dir / "19_final_hazy_image.png"),
    ]
    make_contact_sheet(stage_items, direction_dir / "stage_contact_sheet.jpg", columns=4, thumb_size=245,
                       title="Remote-sensing haze synthesis process with luminance protection")


def save_reference_shared(style_root: Path, direction_name: str, shared: Dict, air: Dict) -> None:
    shared_dir = style_root / "shared"
    ensure_dir(shared_dir)
    write_json(shared_dir / "note.json", {
        "note": "雾团、低频场、方向梯度和颜色场按方向随机。shared目录保存第一个已生成方向的参考场。",
        "reference_direction": direction_name,
    })
    save_gray(shared["blob_field"], shared_dir / "reference_blob_density_field.png")
    save_gray(shared["low_density_field"], shared_dir / "reference_low_frequency_density_field.png")
    save_rgb(shared["base_airlight"], shared_dir / "reference_base_airlight.png")
    save_gray(shared["airlight_low"], shared_dir / "reference_shared_low_frequency_field.png", signed=True)
    save_gray(shared["directional_gradient"], shared_dir / "reference_directional_gradient.png", signed=True)
    save_rgb((0.5 + 0.5 * shared["rgb_color_field"]).clamp(0.0, 1.0), shared_dir / "reference_rgb_low_frequency_color_field.png")
    save_rgb(air["gray_airlight"], shared_dir / "reference_gray_airlight_Agray_x.png")


def process_one_image(
    gen,
    image_path: Path,
    output_root: Path,
    seed: int,
    image_index: int,
    resize: int,
    device,
    styles: List[Dict],
    directions: Sequence[int],
    writer,
) -> None:
    clear_pil, clear = load_clear_image(image_path, resize=resize)
    clear = clear.to(device)
    _, h, w = clear.shape
    image_root = output_root / safe_name(image_path.stem)
    ensure_dir(image_root)
    clear_pil.save(image_root / "00_clear_image.png")

    for style_idx, style in enumerate(styles, start=1):
        style_root = image_root / style["name"]
        ensure_dir(style_root)
        write_json(style_root / "style_used.json", style)

        prior_dir = style_root / "all_directional_density_prior"
        ensure_dir(prior_dir)
        prior_items: List[Tuple[str, Path]] = []
        final_items: List[Tuple[str, Path]] = []
        transmission_items: List[Tuple[str, Path]] = []
        shared_saved = False

        for direction_id in directions:
            direction_name = DIRECTION_NAMES[direction_id]
            direction_seed = seed + image_index * 1000003 + style_idx * 1009 + direction_id * 97
            random.seed(direction_seed)
            np.random.seed(direction_seed % (2**32 - 1))
            torch.manual_seed(direction_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(direction_seed)

            direction_dir = style_root / f"dir_{direction_id:02d}_{direction_name}"
            directional_density_prior = make_directional_density_prior(
                h, w, direction_id,
                style["direction_k"] * random.uniform(0.92, 1.08),
                style["direction_kk"] * random.uniform(0.92, 1.08),
                style["direction_m"] + random.uniform(-0.025, 0.025),
                style["homogeneous_density"] * random.uniform(0.94, 1.06),
                device,
            )
            prior_path = prior_dir / f"dir_{direction_id:02d}_{direction_name}.png"
            save_gray(directional_density_prior, prior_path)
            prior_items.append((f"{direction_id}: {direction_name}", prior_path))

            # 每个方向独立随机生成雾团和低频项。
            low_density_field = gen._make_low_frequency_field(h, w, device=device)
            low_density_field = normalize_zero_one(low_density_field).pow(float(style["low_gamma"]))
            blob_field = make_random_blob_field(gen, h, w, low_density_field, style, device)
            airlight_low = normalize_minus_one_one(gen._make_low_frequency_field(h, w, device=device))
            directional_gradient = gen._make_directional_gradient(h, w, device=device)
            rgb_color_field = gen._make_rgb_low_frequency_color_field(h, w, device=device)
            base_rgb = torch.tensor(style["base_airlight_rgb"], dtype=torch.float32, device=device)
            base_rgb = (base_rgb + torch.empty_like(base_rgb).uniform_(-0.006, 0.006)).clamp(0.48, 0.90)
            base_airlight = base_rgb.view(3, 1, 1).expand(3, h, w).clone()
            shared = {
                "blob_field": blob_field,
                "low_density_field": low_density_field,
                "base_airlight": base_airlight,
                "airlight_low": airlight_low,
                "directional_gradient": directional_gradient,
                "rgb_color_field": rgb_color_field,
            }

            if direction_id == 9:
                # 均匀方向仍保留较明显的随机不均匀成分。
                w_hom = 0.60 if style["haze_level"] != "thick" else 0.50
                density_prior = w_hom * directional_density_prior + (1.0 - w_hom) * (0.60 * blob_field + 0.40 * low_density_field)
            else:
                wd = style["direction_weight"] * random.uniform(0.88, 1.12)
                wb = style["blob_weight"] * random.uniform(0.85, 1.18)
                wl = style["low_weight"] * random.uniform(0.85, 1.18)
                total = wd + wb + wl
                density_prior = (wd / total) * directional_density_prior + (wb / total) * blob_field + (wl / total) * low_density_field
            density_prior = normalize_zero_one(density_prior)
            density_prior = density_prior.pow(float(style["density_gamma"]) * random.uniform(0.92, 1.08))
            density_prior = 0.055 + 0.925 * normalize_zero_one(density_prior)

            beta = float(style["beta"] * random.uniform(0.94, 1.08))
            t_min, t_max = transmission_limits(style["haze_level"])
            transmission_before = torch.exp(-beta * density_prior).clamp(t_min, t_max)
            luminance, bright_mask, dark_mask = luminance_protection_masks(clear)
            transmission_final = apply_luminance_protection(gen, transmission_before, clear, style["haze_level"])

            air = make_spatial_airlight_debug(clear, transmission_final, density_prior, shared, style)
            initial_hazy = (
                clear * transmission_final.unsqueeze(0)
                + air["spatial_airlight"] * (1.0 - transmission_final.unsqueeze(0))
            ).clamp(0.0, 1.0)

            after_veil, veil_mask, veil_weight = apply_dense_veil_debug(
                initial_hazy,
                air["spatial_airlight"],
                air["haze_density"],
                density_prior,
                blob_field,
                style["veil_strength"] * random.uniform(0.90, 1.12),
            )
            after_graydark = gen._apply_haze_aware_graydark_postprocess(
                after_veil,
                transmission_final,
                desat_scale=style["graydark_desat"],
                darken_scale=style["graydark_darken"],
                gamma=style["graydark_gamma"],
            )
            after_detail, blurred_component, detail_weight, kernel_size = apply_detail_attenuation_debug(
                gen, after_graydark, air["haze_density"], style
            )

            if not shared_saved:
                save_reference_shared(style_root, direction_name, shared, air)
                shared_saved = True

            protection_delta = transmission_final - transmission_before
            meta = {
                "clear_image": str(image_path),
                "style_name": style["name"],
                "style_description": style["description"],
                "tint_family": style["tint_family"],
                "haze_level": style["haze_level"],
                "direction_id": direction_id,
                "direction_name": direction_name,
                "beta": beta,
                "base_airlight_rgb": [float(x) for x in base_rgb.detach().cpu()],
                "global_tint_rgb_delta": style["global_tint_rgb_delta"],
                "local_tint_rgb_delta": style["local_tint_rgb_delta"],
                "transmission_before_mean": float(transmission_before.mean()),
                "transmission_final_mean": float(transmission_final.mean()),
                "luminance_protection_delta_mean": float(protection_delta.mean()),
                "luminance_protection_delta_max": float(protection_delta.max()),
                "haze_density_mean": float(air["haze_density"].mean()),
                "delta_A_global_abs_mean": float(air["global_tint_delta"].abs().mean()),
                "delta_A_local_abs_mean": float(air["local_tint_delta"].abs().mean()),
                "veil_weight_mean": float(veil_weight.mean()),
                "detail_kernel_size": int(kernel_size),
                "detail_weight_mean": float(detail_weight.mean()),
                "detail_difference_mean": float((after_graydark - after_detail).abs().mean()),
                "formula": "A(x)=Agray(x)+DeltaAglobal+DeltaAlocal(x); I0(x)=J(x)t(x)+A(x)(1-t(x))",
            }

            save_direction_results(
                direction_dir,
                clear,
                directional_density_prior,
                blob_field,
                low_density_field,
                density_prior,
                transmission_before,
                transmission_final,
                luminance,
                bright_mask,
                dark_mask,
                shared,
                air,
                initial_hazy,
                after_veil,
                after_graydark,
                after_detail,
                blurred_component,
                detail_weight,
                veil_mask,
                veil_weight,
                meta,
            )

            final_path = direction_dir / "19_final_hazy_image.png"
            final_t_path = direction_dir / "05b_final_transmission_t_x_after_luminance_protection.png"
            final_items.append((f"{direction_id}: {direction_name}", final_path))
            transmission_items.append((f"{direction_id}: {direction_name}", final_t_path))
            writer.writerow({
                "clear_image": str(image_path),
                "style_name": style["name"],
                "tint_family": style["tint_family"],
                "haze_level": style["haze_level"],
                "direction_id": direction_id,
                "direction_name": direction_name,
                "beta": beta,
                "transmission_before_mean": float(transmission_before.mean()),
                "transmission_final_mean": float(transmission_final.mean()),
                "luminance_protection_delta_mean": float(protection_delta.mean()),
                "haze_density_mean": float(air["haze_density"].mean()),
                "delta_A_global_abs_mean": float(air["global_tint_delta"].abs().mean()),
                "delta_A_local_abs_mean": float(air["local_tint_delta"].abs().mean()),
                "detail_difference_mean": float((after_graydark - after_detail).abs().mean()),
                "final_image": str(final_path),
            })

        overview_dir = style_root / "overview"
        make_contact_sheet(prior_items, overview_dir / "directional_density_prior_8plus1_grid.jpg", columns=3, thumb_size=360,
                           title=f"{style['name']}: directional density priors")
        make_contact_sheet(transmission_items, overview_dir / "final_transmission_after_luminance_protection_8plus1_grid.jpg", columns=3, thumb_size=360,
                           title=f"{style['name']}: final transmission t(x)")
        make_contact_sheet(final_items, overview_dir / "final_hazy_images_8plus1_grid.jpg", columns=3, thumb_size=360,
                           title=f"{style['name']}: final hazy images")
        make_contact_sheet(prior_items, prior_dir / "all_directional_density_prior_grid.jpg", columns=3, thumb_size=360,
                           title=f"{style['name']}: all directional_density_prior")


def main() -> None:
    parser = argparse.ArgumentParser(description="多雾色、多雾级、8+1方向遥感雾图流程可视化")
    parser.add_argument("--images", nargs="+", required=True, help="一张或多张清晰图，或图像目录")
    parser.add_argument("--generator_py", required=True, help="原遥感雾生成器py文件")
    parser.add_argument("--project_root", default="", help="原工程根目录")
    parser.add_argument("--output_root", required=True, help="输出目录")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resize", type=int, default=0, help="0保持原尺寸；其他值缩放为正方形")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / cuda:0")
    parser.add_argument("--tint_families", nargs="*", default=[], help="默认全部12种雾色")
    parser.add_argument("--haze_levels", nargs="*", default=[], help="默认thin medium thick")
    parser.add_argument("--variants_per_level", type=int, default=1, help="每个雾色-雾级的随机变体数")
    parser.add_argument("--neutral_extra_thick_variants", type=int, default=2, help="额外中性强不均匀浓雾变体数")
    parser.add_argument("--directions", nargs="*", type=int, default=[], help="默认1~9；调试时可指定部分方向")
    args = parser.parse_args()

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    tint_names = args.tint_families or list(TINT_FAMILIES.keys())
    unknown_tints = sorted(set(tint_names) - set(TINT_FAMILIES.keys()))
    if unknown_tints:
        raise ValueError(f"未知雾色：{unknown_tints}；可用：{list(TINT_FAMILIES.keys())}")

    haze_levels = args.haze_levels or ["thin", "medium", "thick"]
    unknown_levels = sorted(set(haze_levels) - set(LEVEL_CONFIG.keys()))
    if unknown_levels:
        raise ValueError(f"未知雾级：{unknown_levels}；可用：thin medium thick")

    directions = args.directions or list(range(1, 10))
    if any(d < 1 or d > 9 for d in directions):
        raise ValueError("--directions只能包含1~9")
    variants_per_level = max(1, int(args.variants_per_level))
    neutral_extra = max(0, int(args.neutral_extra_thick_variants))

    styles = build_style_library(args.seed, tint_names, haze_levels, variants_per_level, neutral_extra)
    gen = load_generator(args.generator_py, args.project_root)
    images = list_images(args.images)
    output_root = Path(args.output_root)
    ensure_dir(output_root)

    results_per_image = len(styles) * len(directions)
    total_final_hazy_images = len(images) * results_per_image
    total_initial_haze_images = total_final_hazy_images

    write_json(output_root / "run_config.json", {
        "images": [str(p) for p in images],
        "generator_py": args.generator_py,
        "project_root": args.project_root,
        "seed": args.seed,
        "resize": args.resize,
        "device": str(device),
        "tint_families": tint_names,
        "haze_levels": haze_levels,
        "variants_per_level": variants_per_level,
        "neutral_extra_thick_variants": neutral_extra,
        "directions": directions,
        "style_count": len(styles),
        "results_per_image": results_per_image,
        "input_image_count": len(images),
        "final_hazy_image_count": total_final_hazy_images,
        "initial_haze_image_count": total_initial_haze_images,
        "style_names": [s["name"] for s in styles],
        "notes": [
            "05_transmission_map.png为Luminance Protection后的最终t(x)。",
            "05a为保护前透射率；05b为增强亮度保护后的最终t(x)，二者应具有可见差异。",
            "10a输出Agray(x)。",
            "11a/11b输出Delta A global；12a/12b输出Delta A local(x)。",
            "15_initial_haze_image严格使用最终t(x)和A(x)进行物理散射合成。",
            "每个方向的雾团、低频场、方向梯度与颜色场独立随机。",
        ],
    })

    write_json(output_root / "generation_counts.json", {
        "input_image_count": len(images),
        "tint_family_count": len(tint_names),
        "haze_level_count": len(haze_levels),
        "style_count": len(styles),
        "direction_count": len(directions),
        "final_hazy_images_per_input": results_per_image,
        "total_final_hazy_images": total_final_hazy_images,
        "total_initial_haze_images": total_initial_haze_images,
        "count_formula": "input_image_count * style_count * direction_count",
    })

    summary_path = output_root / "generation_summary.csv"
    fieldnames = [
        "clear_image", "style_name", "tint_family", "haze_level", "direction_id", "direction_name", "beta",
        "transmission_before_mean", "transmission_final_mean", "luminance_protection_delta_mean",
        "haze_density_mean", "delta_A_global_abs_mean", "delta_A_local_abs_mean",
        "detail_difference_mean", "final_image",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, image_path in enumerate(images, start=1):
            print(f"[{idx}/{len(images)}] processing: {image_path.name}")
            process_one_image(gen, image_path, output_root, args.seed, idx, args.resize, device, styles, directions, writer)

    print("\n生成完成")
    print("输出目录：", output_root.resolve())
    print("输入清晰图数量：", len(images))
    print("雾色族数量：", len(tint_names))
    print("雾级数量：", len(haze_levels))
    print("style数量：", len(styles))
    print("方向数量：", len(directions))
    print("每张输入图生成的最终雾图数量：", results_per_image)
    print("总共生成的最终雾图数量：", total_final_hazy_images)
    print("总共生成的Initial haze image数量：", total_initial_haze_images)
    print("统计文件：", (output_root / "generation_counts.json").resolve())
    print("雾色：", ", ".join(tint_names))
    print("雾级：", ", ".join(haze_levels))


if __name__ == "__main__":
    main()
