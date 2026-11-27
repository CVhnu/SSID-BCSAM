#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Controlled haze-branch experiments for remote-sensing images.

Experiment A: fixed transmission t(x), vary atmospheric-light color A(x)
  - Randomly generate one transmission map and keep it unchanged.
  - Visualize/save the fixed density prior and transmission map.
  - Generate 8 haze colors using the same spatial airlight basis.
  - Color depth is controlled by --color-strengths.

Experiment B: fixed atmospheric-light map A(x), vary transmission direction t(x)
  - Randomly generate one atmospheric-light map and keep it unchanged.
  - Visualize/save the fixed atmospheric-light map.
  - Generate SSID-style 8+1 directional transmission maps and haze images.
  - Shared blob/low-frequency fields, beta, and airlight are fixed; only the
    directional density prior changes.

The physical synthesis is:
    I(x) = J(x) * t(x) + A(x) * (1 - t(x))

Compatible with Python 3.7+, PyTorch, NumPy, and Pillow.
"""
from __future__ import print_function

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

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

# Same 8 tint families and signed RGB directions used by the uploaded
# aligned_dataset_rs_airlight_v23_graydark.py.
TINT_VECTORS = {
    "neutral": (0.00, 0.00, 0.00),
    "warm": (0.78, 0.12, -0.24),
    "yellow": (0.78, 0.42, -0.18),
    "pink": (0.78, -0.04, 0.14),
    "red": (0.86, -0.22, -0.14),
    "dust_red": (0.80, 0.02, -0.18),
    "cool": (-0.22, 0.06, 0.72),
    "blue": (-0.28, -0.03, 0.92),
}
TINT_NAMES = list(TINT_VECTORS.keys())

LEVEL_DEFAULTS = {
    "thin": {
        "beta_range": (0.72, 1.05),
        "t_limits": (0.16, 0.92),
        "base_airlight_range": (0.76, 0.84),
        "global_strength": 0.025,
        "local_strength": 0.040,
        "detail_strength": 0.020,
    },
    "medium": {
        "beta_range": (1.25, 1.85),
        "t_limits": (0.08, 0.86),
        "base_airlight_range": (0.80, 0.89),
        "global_strength": 0.040,
        "local_strength": 0.070,
        "detail_strength": 0.065,
    },
    "thick": {
        "beta_range": (2.00, 3.05),
        "t_limits": (0.035, 0.78),
        "base_airlight_range": (0.84, 0.94),
        "global_strength": 0.058,
        "local_strength": 0.105,
        "detail_strength": 0.110,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Fixed-t / fixed-A controlled remote-sensing haze experiments.",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more image files/directories. Directories are searched recursively.",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument("--seed", type=int, default=12001)
    parser.add_argument("--resize", type=int, default=0, help="0 keeps size; positive value resizes to a square")
    parser.add_argument("--haze-level", choices=["thin", "medium", "thick"], default="medium")
    parser.add_argument(
        "--style-json",
        default="",
        help="Optional RRSHID-style JSON. Its haze_level/beta/airlight ranges initialize the experiment.",
    )
    parser.add_argument("--beta", type=float, default=None, help="Fixed beta; otherwise sampled once per experiment")
    parser.add_argument(
        "--fixed-transmission-direction",
        default="random",
        help="Direction for Experiment A: random or integer 1..9",
    )
    parser.add_argument(
        "--color-strengths",
        nargs="+",
        type=float,
        default=[1.0],
        help="Tint depth multipliers. One value gives exactly 8 color images; multiple values give 8 per value.",
    )
    parser.add_argument(
        "--base-airlight",
        type=float,
        default=None,
        help="Base atmospheric-light brightness in [0.42,0.96]. Otherwise sampled.",
    )
    parser.add_argument(
        "--global-color-ratio",
        type=float,
        default=1.0,
        help="Multiplier for whole-image atmospheric tint.",
    )
    parser.add_argument(
        "--local-color-ratio",
        type=float,
        default=1.0,
        help="Multiplier for local low-frequency tint variation.",
    )
    parser.add_argument(
        "--fixed-airlight-tint",
        choices=["random"] + TINT_NAMES,
        default="random",
        help="Tint of the fixed A(x) used in Experiment B.",
    )
    parser.add_argument(
        "--fixed-airlight-color-strength",
        type=float,
        default=1.0,
        help="Tint depth multiplier for the fixed A(x) in Experiment B.",
    )
    parser.add_argument(
        "--apply-postprocess",
        action="store_true",
        help="Apply mild haze-aware detail attenuation after the physical model.",
    )
    parser.add_argument("--contact-sheet-size", type=int, default=280)
    return parser.parse_args()


def stable_int(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def set_seed(seed, device):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))


def select_device(requested):
    requested = str(requested or "cuda")
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if requested.startswith("cuda"):
        print("[Device] CUDA unavailable; using CPU.")
    return torch.device("cpu")


def list_images(inputs):
    images = []
    for value in inputs:
        path = Path(value).expanduser()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path.resolve())
        elif path.is_dir():
            images.extend(
                p.resolve() for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        else:
            raise FileNotFoundError("Image or directory not found: {}".format(path))
    images = sorted(set(images))
    if not images:
        raise RuntimeError("No input images found.")
    return images


def safe_name(value):
    text = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(value))
    return text.strip("._") or "image"


def load_image(path, resize=0):
    image = Image.open(str(path)).convert("RGB")
    if int(resize) > 0:
        image = image.resize((int(resize), int(resize)), Image.BICUBIC)
    width = max(8, image.width - image.width % 8)
    height = max(8, image.height - image.height % 8)
    image = image.crop((0, 0, width, height))
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return image, tensor


def normalize01(x):
    return (x - x.amin()) / (x.amax() - x.amin() + 1e-6)


def normalize_m11(x):
    return normalize01(x) * 2.0 - 1.0


def safe_odd_kernel(height, width, desired):
    max_kernel = max(3, min(height, width) // 2 - 1)
    kernel = min(int(desired), max_kernel)
    if kernel % 2 == 0:
        kernel -= 1
    return max(3, kernel)


def smooth2d(x, kernel_size):
    height, width = x.shape
    kernel_size = safe_odd_kernel(height, width, kernel_size)
    pad = kernel_size // 2
    value = F.pad(x[None, None], (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(value, kernel_size=kernel_size, stride=1)[0, 0]


def blur_chw(x, kernel_size):
    _, height, width = x.shape
    kernel_size = safe_odd_kernel(height, width, kernel_size)
    pad = kernel_size // 2
    value = F.pad(x[None], (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(value, kernel_size=kernel_size, stride=1)[0]


def make_low_frequency_field(height, width, device):
    low_size = max(4, min(height, width) // random.choice([64, 80, 96]))
    low_h = max(4, min(height, low_size))
    low_w = max(4, min(width, low_size))
    field = torch.rand(1, 1, low_h, low_w, device=device)
    field = F.interpolate(field, size=(height, width), mode="bicubic", align_corners=False)[0, 0]
    field = smooth2d(field, max(15, min(height, width) // 16))
    return normalize01(field)


def make_blob_field(height, width, device):
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device),
        torch.linspace(0.0, 1.0, width, device=device),
        indexing="ij",
    )
    field = torch.zeros(height, width, device=device)
    for _ in range(random.randint(2, 5)):
        cx = random.uniform(-0.15, 1.15)
        cy = random.uniform(-0.15, 1.15)
        sx = random.uniform(0.22, 0.72)
        sy = random.uniform(0.22, 0.72)
        amp = random.uniform(0.45, 1.10)
        field = field + amp * torch.exp(
            -((xx - cx) ** 2 / (2.0 * sx ** 2) + (yy - cy) ** 2 / (2.0 * sy ** 2))
        )
    field = smooth2d(field, max(21, min(height, width) // 12))
    return normalize01(field)


def make_directional_gradient(height, width, device):
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    theta = random.uniform(0.0, 2.0 * math.pi)
    grad = math.cos(theta) * xx + math.sin(theta) * yy
    return grad / (grad.abs().max() + 1e-6)


def make_rgb_low_frequency_field(height, width, device):
    return torch.stack(
        [normalize_m11(make_low_frequency_field(height, width, device)) for _ in range(3)],
        dim=0,
    )


def make_directional_density(height, width, direction_id, k, kk, m, homogeneous_density, device):
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device),
        torch.linspace(0.0, 1.0, width, device=device),
        indexing="ij",
    )
    if direction_id == 1:
        coord, scale = yy, k
    elif direction_id == 2:
        coord, scale = xx, k
    elif direction_id == 3:
        coord, scale = 1.0 - xx, k
    elif direction_id == 4:
        coord, scale = 1.0 - yy, k
    elif direction_id == 5:
        coord, scale = (xx + yy) / 2.0, kk
    elif direction_id == 6:
        coord, scale = (2.0 - xx - yy) / 2.0, kk
    elif direction_id == 7:
        coord, scale = (xx + 1.0 - yy) / 2.0, kk
    elif direction_id == 8:
        coord, scale = (1.0 - xx + yy) / 2.0, kk
    elif direction_id == 9:
        return torch.full((height, width), float(homogeneous_density), device=device)
    else:
        raise ValueError("direction_id must be 1..9")
    logistic = 1.0 / (1.0 + torch.exp(-float(scale) * (coord - float(m))))
    return (1.0 - normalize01(logistic)).clamp(0.0, 1.0)


def apply_luminance_protection(transmission, clear, haze_level):
    luminance = (0.299 * clear[0] + 0.587 * clear[1] + 0.114 * clear[2]).clamp(0.0, 1.0)
    bright_mask = ((luminance - 0.75) / 0.20).clamp(0.0, 1.0)
    dark_mask = ((0.22 - luminance) / 0.22).clamp(0.0, 1.0)
    if haze_level == "thin":
        bright_strength, dark_strength = 0.005, 0.005
    elif haze_level == "medium":
        bright_strength, dark_strength = 0.008, 0.006
    else:
        bright_strength, dark_strength = 0.010, 0.008
    t_min, t_max = LEVEL_DEFAULTS[haze_level]["t_limits"]
    return (transmission + bright_strength * bright_mask + dark_strength * dark_mask).clamp(t_min, t_max)


def make_shared_density_components(height, width, device):
    return {
        "blob": make_blob_field(height, width, device),
        "low": make_low_frequency_field(height, width, device),
        "k": random.uniform(3.3, 6.0),
        "kk": random.uniform(3.1, 5.8),
        "m": random.uniform(0.32, 0.62),
        "homogeneous_density": random.uniform(0.48, 0.76),
        "w_direction": random.uniform(0.42, 0.58),
        "w_blob": random.uniform(0.24, 0.38),
        "density_gamma": random.uniform(0.82, 1.24),
    }


def compose_density(direction_id, shared):
    height, width = shared["blob"].shape
    directional = make_directional_density(
        height,
        width,
        direction_id,
        shared["k"],
        shared["kk"],
        shared["m"],
        shared["homogeneous_density"],
        shared["blob"].device,
    )
    if direction_id == 9:
        density = 0.72 * directional + 0.16 * shared["blob"] + 0.12 * shared["low"]
    else:
        wd = float(shared["w_direction"])
        wb = float(shared["w_blob"])
        wl = max(0.05, 1.0 - wd - wb)
        total = wd + wb + wl
        density = (wd / total) * directional + (wb / total) * shared["blob"] + (wl / total) * shared["low"]
    density = normalize01(density).pow(float(shared["density_gamma"]))
    density = 0.05 + 0.90 * normalize01(density)
    return directional, density.clamp(0.0, 1.0)


def density_to_transmission(density, clear, haze_level, beta):
    t_min, t_max = LEVEL_DEFAULTS[haze_level]["t_limits"]
    transmission_before = torch.exp(-float(beta) * density).clamp(t_min, t_max)
    transmission = apply_luminance_protection(transmission_before, clear, haze_level)
    return transmission_before, transmission


def make_airlight_basis(height, width, device, base_airlight):
    low = normalize_m11(make_low_frequency_field(height, width, device))
    grad = make_directional_gradient(height, width, device)
    rgb = make_rgb_low_frequency_field(height, width, device)
    local_mask = normalize01(
        0.58 * make_low_frequency_field(height, width, device)
        + 0.42 * make_blob_field(height, width, device)
    ).pow(random.uniform(0.72, 1.05))
    a0 = torch.full((3, 1, 1), float(base_airlight), device=device)
    a0 = a0 + torch.empty((3, 1, 1), device=device).uniform_(-0.006, 0.006)
    gray = (
        a0
        + random.uniform(0.006, 0.018) * low.unsqueeze(0)
        + random.uniform(0.002, 0.010) * grad.unsqueeze(0)
        + random.uniform(0.0002, 0.0012) * rgb
    ).clamp(0.42, 0.96)
    return {
        "gray_airlight": gray,
        "local_mask": local_mask,
        "low": low,
        "gradient": grad,
        "rgb_field": rgb,
        "base_airlight": float(base_airlight),
    }


def make_tinted_airlight(basis, tint_name, haze_level, color_strength, global_ratio, local_ratio):
    if tint_name not in TINT_VECTORS:
        raise ValueError("Unsupported tint: {}".format(tint_name))
    vec = torch.tensor(TINT_VECTORS[tint_name], dtype=torch.float32, device=basis["gray_airlight"].device)
    vec = vec.view(3, 1, 1)
    cfg = LEVEL_DEFAULTS[haze_level]
    strength = max(0.0, float(color_strength))
    global_strength = float(cfg["global_strength"]) * strength * float(global_ratio)
    local_strength = float(cfg["local_strength"]) * strength * float(local_ratio)
    if tint_name == "neutral":
        global_strength = 0.0
        local_strength = 0.0
    global_delta = global_strength * vec
    local_delta = local_strength * vec * basis["local_mask"].unsqueeze(0)
    airlight = (basis["gray_airlight"] + global_delta + local_delta).clamp(0.42, 0.96)
    return airlight, {
        "tint": tint_name,
        "color_strength": float(color_strength),
        "global_strength": global_strength,
        "local_strength": local_strength,
    }


def synthesize(clear, transmission, airlight, haze_level, apply_postprocess=False):
    hazy = clear * transmission.unsqueeze(0) + airlight * (1.0 - transmission.unsqueeze(0))
    hazy = hazy.clamp(0.0, 1.0)
    if apply_postprocess:
        detail_strength = float(LEVEL_DEFAULTS[haze_level]["detail_strength"])
        kernel = max(3, min(clear.shape[-2:]) // 80)
        blurred = blur_chw(hazy, kernel)
        haze_weight = (1.0 - transmission).clamp(0.0, 1.0).unsqueeze(0)
        weight = (detail_strength * (0.25 + 0.75 * haze_weight)).clamp(0.0, 0.30)
        hazy = (hazy * (1.0 - weight) + blurred * weight).clamp(0.0, 1.0)
    return hazy


def tensor_to_pil_rgb(x):
    x = x.detach().float().cpu().clamp(0.0, 1.0)
    array = (x.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def tensor_to_pil_gray(x, invert=False):
    x = x.detach().float().cpu()
    if x.ndim == 3:
        x = x.squeeze(0)
    x = x.clamp(0.0, 1.0)
    if invert:
        x = 1.0 - x
    array = (x.numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(array, mode="L").convert("RGB")


def save_rgb(x, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil_rgb(x).save(str(path))


def save_gray(x, path, invert=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil_gray(x, invert=invert).save(str(path))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def get_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_contact_sheet(items, output_path, columns=3, thumb_size=280, title=""):
    if not items:
        return
    rows = int(math.ceil(len(items) / float(columns)))
    gap = 12
    label_height = 42
    title_height = 52 if title else 0
    width = columns * thumb_size + (columns + 1) * gap
    height = title_height + rows * (thumb_size + label_height) + (rows + 1) * gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = get_font(16)
    title_font = get_font(22)
    if title:
        draw.text((gap, 10), title, fill="black", font=title_font)
    for index, (label, path) in enumerate(items):
        row, col = divmod(index, columns)
        x = gap + col * (thumb_size + gap)
        y = title_height + gap + row * (thumb_size + label_height)
        image = Image.open(str(path)).convert("RGB")
        image.thumbnail((thumb_size, thumb_size), Image.LANCZOS)
        cell = Image.new("RGB", (thumb_size, thumb_size), (245, 245, 245))
        cell.paste(image, ((thumb_size - image.width) // 2, (thumb_size - image.height) // 2))
        canvas.paste(cell, (x, y))
        draw.text((x, y + thumb_size + 6), label, fill="black", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path), quality=95)


def load_style_json(path):
    if not path:
        return {}
    style_path = Path(path).expanduser().resolve()
    with style_path.open("r", encoding="utf-8") as handle:
        style = json.load(handle)
    style["_path"] = str(style_path)
    return style


def choose_haze_parameters(args, style, rng):
    haze_level = str(style.get("haze_level", args.haze_level)).lower()
    if haze_level == "moderate":
        haze_level = "medium"
    if haze_level not in LEVEL_DEFAULTS:
        haze_level = args.haze_level

    if args.beta is not None:
        beta = float(args.beta)
    else:
        beta_range = style.get("beta_range", LEVEL_DEFAULTS[haze_level]["beta_range"])
        beta = rng.uniform(float(beta_range[0]), float(beta_range[1]))

    if args.base_airlight is not None:
        base_airlight = float(args.base_airlight)
    else:
        min_range = style.get("base_airlight_min_range")
        max_range = style.get("base_airlight_max_range")
        if min_range and max_range:
            lower = rng.uniform(float(min_range[0]), float(min_range[1]))
            upper = rng.uniform(float(max_range[0]), float(max_range[1]))
            if lower > upper:
                lower, upper = upper, lower
            base_airlight = rng.uniform(lower, upper)
        else:
            base_airlight = rng.uniform(*LEVEL_DEFAULTS[haze_level]["base_airlight_range"])
    base_airlight = max(0.42, min(0.96, base_airlight))
    return haze_level, beta, base_airlight


def parse_direction(value, rng):
    if str(value).lower() == "random":
        return rng.randint(1, 9)
    direction = int(value)
    if direction < 1 or direction > 9:
        raise ValueError("--fixed-transmission-direction must be random or 1..9")
    return direction


def process_one_image(image_path, output_root, args, device, style, image_index, manifest_writer):
    image_seed = int(args.seed) + image_index * 1000003 + stable_int(str(image_path)) % 1000000
    rng = random.Random(image_seed)
    set_seed(image_seed, device)

    clear_pil, clear_cpu = load_image(image_path, resize=args.resize)
    clear = clear_cpu.to(device)
    _, height, width = clear.shape
    haze_level, beta, base_airlight = choose_haze_parameters(args, style, rng)

    image_root = output_root / safe_name(image_path.stem)
    image_root.mkdir(parents=True, exist_ok=True)
    clear_path = image_root / "00_clear_image.png"
    clear_pil.save(str(clear_path))

    # ------------------------------------------------------------------
    # Experiment A: fixed t(x), vary A(x) color.
    # ------------------------------------------------------------------
    exp_a = image_root / "experiment_A_fixed_transmission_vary_8_colors"
    exp_a.mkdir(parents=True, exist_ok=True)
    seed_a = image_seed + 101
    set_seed(seed_a, device)
    shared_t = make_shared_density_components(height, width, device)
    fixed_direction = parse_direction(args.fixed_transmission_direction, rng)
    directional_a, density_a = compose_density(fixed_direction, shared_t)
    t_before_a, transmission_a = density_to_transmission(density_a, clear, haze_level, beta)

    save_gray(directional_a, exp_a / "01_fixed_directional_prior.png")
    save_gray(shared_t["blob"], exp_a / "02_fixed_blob_field.png")
    save_gray(shared_t["low"], exp_a / "03_fixed_low_frequency_field.png")
    save_gray(density_a, exp_a / "04_fixed_density_prior.png")
    save_gray(t_before_a, exp_a / "05a_fixed_transmission_before_protection.png")
    save_gray(transmission_a, exp_a / "05b_FIXED_TRANSMISSION_t_x.png")
    save_gray(1.0 - transmission_a, exp_a / "05c_fixed_haze_density_1_minus_t.png")

    # Same random spatial airlight basis for all 8 colors. Only tint name and
    # requested strength change.
    set_seed(seed_a + 1, device)
    air_basis_a = make_airlight_basis(height, width, device, base_airlight)
    save_rgb(air_basis_a["gray_airlight"], exp_a / "06_shared_gray_airlight_basis.png")
    save_gray(air_basis_a["local_mask"], exp_a / "07_shared_local_tint_mask.png")

    torch.save(
        {
            "directional_prior": directional_a.detach().cpu(),
            "blob": shared_t["blob"].detach().cpu(),
            "low": shared_t["low"].detach().cpu(),
            "density_prior": density_a.detach().cpu(),
            "transmission_before": t_before_a.detach().cpu(),
            "fixed_transmission": transmission_a.detach().cpu(),
            "shared_gray_airlight_basis": air_basis_a["gray_airlight"].detach().cpu(),
            "shared_local_tint_mask": air_basis_a["local_mask"].detach().cpu(),
        },
        str(exp_a / "fixed_branch_tensors.pt"),
    )

    exp_a_meta = {
        "experiment": "fixed transmission; vary atmospheric-light tint",
        "image": str(image_path),
        "seed": seed_a,
        "haze_level": haze_level,
        "beta": beta,
        "fixed_direction_id": fixed_direction,
        "fixed_direction_name": DIRECTION_NAMES[fixed_direction],
        "base_airlight": base_airlight,
        "color_strengths": [float(x) for x in args.color_strengths],
        "tint_names": TINT_NAMES,
        "formula": "I(x)=J(x)*t(x)+A(x)*(1-t(x))",
    }
    write_json(exp_a / "experiment_A_meta.json", exp_a_meta)

    for color_strength in args.color_strengths:
        strength_dir = exp_a / "haze_colors_strength_{:.2f}".format(float(color_strength))
        air_dir = strength_dir / "airlight_maps"
        haze_dir = strength_dir / "hazy_images"
        color_items = []
        air_items = []
        for tint_name in TINT_NAMES:
            airlight, tint_meta = make_tinted_airlight(
                air_basis_a,
                tint_name,
                haze_level,
                color_strength,
                args.global_color_ratio,
                args.local_color_ratio,
            )
            hazy = synthesize(
                clear,
                transmission_a,
                airlight,
                haze_level,
                apply_postprocess=args.apply_postprocess,
            )
            air_path = air_dir / "A_{:s}_strength_{:.2f}.png".format(tint_name, float(color_strength))
            haze_path = haze_dir / "haze_{:s}_strength_{:.2f}.png".format(tint_name, float(color_strength))
            save_rgb(airlight, air_path)
            save_rgb(hazy, haze_path)
            write_json(
                strength_dir / "meta_{:s}.json".format(tint_name),
                dict(tint_meta, fixed_transmission_path=str(exp_a / "05b_FIXED_TRANSMISSION_t_x.png")),
            )
            color_items.append(("{}  x{:.2f}".format(tint_name, float(color_strength)), haze_path))
            air_items.append(("A(x) {}".format(tint_name), air_path))
            manifest_writer.writerow({
                "image": str(image_path),
                "experiment": "A_fixed_t_vary_color",
                "variant": tint_name,
                "direction_id": fixed_direction,
                "direction_name": DIRECTION_NAMES[fixed_direction],
                "haze_level": haze_level,
                "beta": "{:.8f}".format(beta),
                "color_strength": "{:.4f}".format(float(color_strength)),
                "tint": tint_name,
                "transmission_path": str(exp_a / "05b_FIXED_TRANSMISSION_t_x.png"),
                "airlight_path": str(air_path),
                "output_path": str(haze_path),
            })
        make_contact_sheet(
            color_items,
            strength_dir / "contact_sheet_8_haze_colors.jpg",
            columns=4,
            thumb_size=args.contact_sheet_size,
            title="Fixed t(x), 8 atmospheric-light colors, strength={:.2f}".format(float(color_strength)),
        )
        make_contact_sheet(
            air_items,
            strength_dir / "contact_sheet_8_airlight_maps.jpg",
            columns=4,
            thumb_size=args.contact_sheet_size,
            title="Atmospheric-light maps A(x), shared spatial basis",
        )

    # ------------------------------------------------------------------
    # Experiment B: fixed A(x), vary 8+1 transmission directions.
    # ------------------------------------------------------------------
    exp_b = image_root / "experiment_B_fixed_airlight_vary_8plus1_directions"
    exp_b.mkdir(parents=True, exist_ok=True)
    seed_b = image_seed + 202
    set_seed(seed_b, device)

    fixed_airlight_tint = args.fixed_airlight_tint
    if fixed_airlight_tint == "random":
        fixed_airlight_tint = rng.choice(TINT_NAMES)
    air_basis_b = make_airlight_basis(height, width, device, base_airlight)
    fixed_airlight, fixed_airlight_meta = make_tinted_airlight(
        air_basis_b,
        fixed_airlight_tint,
        haze_level,
        args.fixed_airlight_color_strength,
        args.global_color_ratio,
        args.local_color_ratio,
    )
    save_rgb(air_basis_b["gray_airlight"], exp_b / "01_gray_airlight_basis.png")
    save_gray(air_basis_b["local_mask"], exp_b / "02_airlight_local_tint_mask.png")
    save_rgb(fixed_airlight, exp_b / "03_FIXED_AIRLIGHT_A_x.png")

    # Shared random nuisance fields and parameters are fixed for all directions.
    # Only the SSID directional prior changes from direction 1 to 9.
    set_seed(seed_b + 1, device)
    shared_b = make_shared_density_components(height, width, device)
    beta_b = beta
    save_gray(shared_b["blob"], exp_b / "04_shared_blob_field.png")
    save_gray(shared_b["low"], exp_b / "05_shared_low_frequency_field.png")

    torch.save(
        {
            "fixed_airlight": fixed_airlight.detach().cpu(),
            "gray_airlight_basis": air_basis_b["gray_airlight"].detach().cpu(),
            "airlight_local_mask": air_basis_b["local_mask"].detach().cpu(),
            "shared_blob": shared_b["blob"].detach().cpu(),
            "shared_low": shared_b["low"].detach().cpu(),
        },
        str(exp_b / "fixed_branch_tensors.pt"),
    )

    write_json(
        exp_b / "experiment_B_meta.json",
        {
            "experiment": "fixed atmospheric light; vary 8+1 transmission directions",
            "image": str(image_path),
            "seed": seed_b,
            "haze_level": haze_level,
            "beta": beta_b,
            "fixed_airlight_tint": fixed_airlight_tint,
            "fixed_airlight_color_strength": float(args.fixed_airlight_color_strength),
            "fixed_airlight_meta": fixed_airlight_meta,
            "base_airlight": base_airlight,
            "direction_names": DIRECTION_NAMES,
            "formula": "I(x)=J(x)*t(x)+A(x)*(1-t(x))",
        },
    )

    direction_items = []
    t_items = []
    density_items = []
    for direction_id in range(1, 10):
        direction_name = DIRECTION_NAMES[direction_id]
        direction_dir = exp_b / "dir_{:02d}_{:s}".format(direction_id, direction_name)
        directional, density = compose_density(direction_id, shared_b)
        t_before, transmission = density_to_transmission(density, clear, haze_level, beta_b)
        hazy = synthesize(
            clear,
            transmission,
            fixed_airlight,
            haze_level,
            apply_postprocess=args.apply_postprocess,
        )
        directional_path = direction_dir / "01_directional_prior.png"
        density_path = direction_dir / "02_density_prior.png"
        t_path = direction_dir / "03_transmission_t_x.png"
        haze_path = direction_dir / "04_hazy_fixed_A.png"
        save_gray(directional, directional_path)
        save_gray(density, density_path)
        save_gray(t_before, direction_dir / "03a_transmission_before_protection.png")
        save_gray(transmission, t_path)
        save_gray(1.0 - transmission, direction_dir / "03b_haze_density_1_minus_t.png")
        save_rgb(fixed_airlight, direction_dir / "03c_same_fixed_airlight_A_x.png")
        save_rgb(hazy, haze_path)
        write_json(
            direction_dir / "meta.json",
            {
                "direction_id": direction_id,
                "direction_name": direction_name,
                "haze_level": haze_level,
                "beta": beta_b,
                "fixed_airlight_path": str(exp_b / "03_FIXED_AIRLIGHT_A_x.png"),
            },
        )
        direction_items.append(("{}: {}".format(direction_id, direction_name), haze_path))
        t_items.append(("t(x) {}".format(direction_name), t_path))
        density_items.append(("D(x) {}".format(direction_name), density_path))
        manifest_writer.writerow({
            "image": str(image_path),
            "experiment": "B_fixed_A_vary_direction",
            "variant": "dir_{:02d}".format(direction_id),
            "direction_id": direction_id,
            "direction_name": direction_name,
            "haze_level": haze_level,
            "beta": "{:.8f}".format(beta_b),
            "color_strength": "{:.4f}".format(float(args.fixed_airlight_color_strength)),
            "tint": fixed_airlight_tint,
            "transmission_path": str(t_path),
            "airlight_path": str(exp_b / "03_FIXED_AIRLIGHT_A_x.png"),
            "output_path": str(haze_path),
        })

    make_contact_sheet(
        direction_items,
        exp_b / "contact_sheet_8plus1_directional_haze.jpg",
        columns=3,
        thumb_size=args.contact_sheet_size,
        title="Fixed A(x), SSID-style 8+1 transmission directions",
    )
    make_contact_sheet(
        t_items,
        exp_b / "contact_sheet_8plus1_transmission_maps.jpg",
        columns=3,
        thumb_size=args.contact_sheet_size,
        title="Transmission maps t(x), same beta/blob/low-frequency fields",
    )
    make_contact_sheet(
        density_items,
        exp_b / "contact_sheet_8plus1_density_priors.jpg",
        columns=3,
        thumb_size=args.contact_sheet_size,
        title="Directional density priors D(x)",
    )

    write_json(
        image_root / "summary.json",
        {
            "input": str(image_path),
            "clear_output": str(clear_path),
            "seed": image_seed,
            "haze_level": haze_level,
            "beta": beta,
            "base_airlight": base_airlight,
            "experiment_A": str(exp_a),
            "experiment_B": str(exp_b),
            "style_json": style.get("_path", ""),
            "notes": [
                "Experiment A uses exactly one fixed t(x) for all tint variants.",
                "Experiment B uses exactly one fixed A(x) for all 9 direction variants.",
                "The airlight branch is intentionally decoupled from t(x) so A(x) can remain numerically identical across directions.",
            ],
        },
    )
    print("[Done] {} -> {}".format(image_path, image_root))


def main():
    args = parse_args()
    for value in args.color_strengths:
        if value < 0:
            raise ValueError("--color-strengths values must be non-negative")
    if args.global_color_ratio < 0 or args.local_color_ratio < 0:
        raise ValueError("Color ratios must be non-negative")

    device = select_device(args.device)
    images = list_images(args.inputs)
    style = load_style_json(args.style_json)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    resolved = {
        "inputs": [str(p) for p in images],
        "output_root": str(output_root),
        "device": str(device),
        "seed": args.seed,
        "resize": args.resize,
        "haze_level": args.haze_level,
        "style_json": style.get("_path", ""),
        "beta": args.beta,
        "fixed_transmission_direction": args.fixed_transmission_direction,
        "color_strengths": args.color_strengths,
        "base_airlight": args.base_airlight,
        "global_color_ratio": args.global_color_ratio,
        "local_color_ratio": args.local_color_ratio,
        "fixed_airlight_tint": args.fixed_airlight_tint,
        "fixed_airlight_color_strength": args.fixed_airlight_color_strength,
        "apply_postprocess": bool(args.apply_postprocess),
    }
    write_json(output_root / "run_config.json", resolved)

    manifest_path = output_root / "generation_manifest.csv"
    fieldnames = [
        "image", "experiment", "variant", "direction_id", "direction_name",
        "haze_level", "beta", "color_strength", "tint", "transmission_path",
        "airlight_path", "output_path",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, image_path in enumerate(images):
            process_one_image(image_path, output_root, args, device, style, index, writer)

    print("\nAll experiments completed.")
    print("Output root:", output_root)
    print("Manifest:", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
