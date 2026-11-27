#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate an already-dehazed image folder against GT/target images.

This script does NOT load SSID, does NOT run inference, and does NOT need a checkpoint.
It only computes PSNR / SSIM between:

    dehazed_dir  <->  target_dir

Example:
    python eval_dehazed_folder_psnr_ssim.py \
      --dehazed_dir ./examples/output/Haze1k_moderate_eval_gen00107001 \
      --target_dir ./examples/input/Haze1k/Haze1k_moderate/dataset/test/target \
      --output_csv ./examples/output/Haze1k_moderate_eval_gen00107001/final_metrics.csv \
      --summary_txt ./examples/output/Haze1k_moderate_eval_gen00107001/final_summary.txt \
      --loadSize 256
"""

from __future__ import print_function

import argparse
import csv
from pathlib import Path

from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image_file(path):
    return Path(path).suffix.lower() in IMG_EXTS


def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and is_image_file(p)])


def normalize_stem(stem):
    """
    Normalize common Haze1k/SateHaze naming variants:
      356-inputs -> 356
      356-input  -> 356
      356_hazy   -> 356
      356-targets -> 356
      356-target  -> 356
      356_gt      -> 356
    """
    s = stem
    suffixes = [
        "-inputs", "_inputs", "-input", "_input",
        "-hazy", "_hazy", "-foggy", "_foggy",
        "-targets", "_targets", "-target", "_target",
        "-clear", "_gt", "-clear", "_clear",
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

    return s


def build_lookup(root):
    root = Path(root)
    rel_lookup = {}
    name_lookup = {}
    stem_lookup = {}
    norm_stem_lookup = {}

    for p in list_images(root):
        rel_lookup[str(p.relative_to(root))] = p
        name_lookup.setdefault(p.name, p)
        stem_lookup.setdefault(p.stem, p)
        norm_stem_lookup.setdefault(normalize_stem(p.stem), p)

    return rel_lookup, name_lookup, stem_lookup, norm_stem_lookup


def find_pair(dehazed_path, dehazed_root, target_rel_lookup, target_name_lookup, target_stem_lookup, target_norm_stem_lookup):
    rel_key = str(dehazed_path.relative_to(dehazed_root))

    # 1. exact relative path match
    if rel_key in target_rel_lookup:
        return target_rel_lookup[rel_key]

    # 2. exact filename match
    if dehazed_path.name in target_name_lookup:
        return target_name_lookup[dehazed_path.name]

    # 3. exact stem match with different suffix
    if dehazed_path.stem in target_stem_lookup:
        return target_stem_lookup[dehazed_path.stem]

    # 4. normalized stem match, e.g. 356-inputs.png <-> 356-targets.png
    norm_key = normalize_stem(dehazed_path.stem)
    if norm_key in target_norm_stem_lookup:
        return target_norm_stem_lookup[norm_key]

    return None


def calc_psnr(pred, target, eps=1e-12):
    """
    pred, target: torch.Tensor in [0, 1], shape [N, C, H, W]
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=eps))
    return psnr.mean().item()


def _gaussian_window(window_size, sigma, channel, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    window = window_2d.view(1, 1, window_size, window_size)
    return window.expand(channel, 1, window_size, window_size).contiguous()


def calc_ssim(pred, target, window_size=11, sigma=1.5):
    """
    pred, target: torch.Tensor in [0, 1], shape [N, C, H, W]
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    _, channel, _, _ = pred.size()
    window = _gaussian_window(window_size, sigma, channel, pred.device, pred.dtype)

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    return ssim_map.mean().item()


def pil_to_tensor01(img):
    return TF.to_tensor(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dehazed_dir", type=str, required=True, help="Folder of already-dehazed images.")
    parser.add_argument("--target_dir", type=str, required=True, help="Folder of GT / clear target images.")
    parser.add_argument("--output_csv", type=str, default="", help="Path to save per-image metrics CSV.")
    parser.add_argument("--summary_txt", type=str, default="", help="Path to save average metrics summary.")
    parser.add_argument(
        "--loadSize",
        type=int,
        default=0,
        help="Resize both dehazed and target to loadSize x loadSize before metrics. Use 0 to keep dehazed size."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="cuda or cpu. Metrics can run on CPU, but cuda is faster."
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    dehazed_root = Path(args.dehazed_dir)
    target_root = Path(args.target_dir)

    dehazed_paths = list_images(dehazed_root)
    if len(dehazed_paths) == 0:
        raise RuntimeError("No dehazed images found under: {}".format(dehazed_root))

    target_rel_lookup, target_name_lookup, target_stem_lookup, target_norm_stem_lookup = build_lookup(target_root)

    if args.output_csv:
        output_csv = Path(args.output_csv)
    else:
        output_csv = dehazed_root / "metrics.csv"

    if args.summary_txt:
        summary_txt = Path(args.summary_txt)
    else:
        summary_txt = dehazed_root / "summary.txt"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    psnr_values = []
    ssim_values = []
    missing_targets = []

    print("Dehazed dir:", dehazed_root)
    print("Target dir:", target_root)
    print("Images:", len(dehazed_paths))
    print("Device:", device)
    print("loadSize:", args.loadSize)

    for idx, dehazed_path in enumerate(dehazed_paths, 1):
        target_path = find_pair(
            dehazed_path,
            dehazed_root,
            target_rel_lookup,
            target_name_lookup,
            target_stem_lookup,
            target_norm_stem_lookup,
        )

        if target_path is None:
            missing_targets.append(str(dehazed_path.relative_to(dehazed_root)))
            continue

        dehazed_img = Image.open(dehazed_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")

        if args.loadSize and args.loadSize > 0:
            dehazed_img = dehazed_img.resize((args.loadSize, args.loadSize), Image.BICUBIC)
            target_img = target_img.resize((args.loadSize, args.loadSize), Image.BICUBIC)
        else:
            # Important: metrics require same size.
            # Keep dehazed size, resize target to dehazed size if needed.
            if target_img.size != dehazed_img.size:
                target_img = target_img.resize(dehazed_img.size, Image.BICUBIC)

        pred = pil_to_tensor01(dehazed_img).to(device)
        target = pil_to_tensor01(target_img).to(device)

        psnr_val = calc_psnr(pred, target)
        ssim_val = calc_ssim(pred, target)

        psnr_values.append(psnr_val)
        ssim_values.append(ssim_val)

        rel = dehazed_path.relative_to(dehazed_root)
        rows.append({
            "image": str(rel),
            "dehazed_path": str(dehazed_path),
            "target_path": str(target_path),
            "psnr": "{:.6f}".format(psnr_val),
            "ssim": "{:.6f}".format(ssim_val),
        })

        if idx % 50 == 0 or idx == len(dehazed_paths):
            print("[{}/{}] PSNR={:.4f}, SSIM={:.4f}, image={}".format(
                idx, len(dehazed_paths), psnr_val, ssim_val, rel
            ))

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "dehazed_path", "target_path", "psnr", "ssim"]
        )
        writer.writeheader()
        writer.writerows(rows)

    avg_psnr = sum(psnr_values) / len(psnr_values) if psnr_values else 0.0
    avg_ssim = sum(ssim_values) / len(ssim_values) if ssim_values else 0.0

    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("dehazed_dir={}\\n".format(dehazed_root))
        f.write("target_dir={}\\n".format(target_root))
        f.write("num_dehazed={}\\n".format(len(dehazed_paths)))
        f.write("num_matched={}\\n".format(len(rows)))
        f.write("num_missing_target={}\\n".format(len(missing_targets)))
        f.write("avg_psnr={:.6f}\\n".format(avg_psnr))
        f.write("avg_ssim={:.6f}\\n".format(avg_ssim))

    print("Done.")
    print("Matched pairs:", len(rows))
    print("Missing targets:", len(missing_targets))
    if missing_targets:
        print("First missing target:", missing_targets[0])
    print("Metrics CSV:", output_csv)
    print("Summary:", summary_txt)
    print("Average PSNR: {:.4f}".format(avg_psnr))
    print("Average SSIM: {:.4f}".format(avg_ssim))


if __name__ == "__main__":
    main()
