#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate already-saved dehazed images with training-validation PSNR/SSIM.

No model is loaded. Because images are read back from disk, 8-bit/JPEG encoding can
still create small differences from in-memory training validation, even though the
metric formulas are identical.
"""

from __future__ import print_function

import argparse
import csv
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms.functional as TF

from ssid_validation_metrics import calc_batch_psnr, calc_batch_ssim


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def normalize_stem(stem):
    suffixes = [
        "_dehazed", "_dehaze", "_output", "_out", "_pred", "_prediction",
        "_fake_b", "_real_b", "_fake", "_restored", "_result",
        "-inputs", "_inputs", "-input", "_input", "-hazy", "_hazy",
        "-targets", "_targets", "-target", "_target", "-clear", "_clear",
        "-clean", "_clean", "_gt",
    ]
    value = stem
    changed = True
    while changed:
        changed = False
        lower = value.lower()
        for suffix in suffixes:
            if lower.endswith(suffix):
                value = value[:-len(suffix)]
                changed = True
                break
    return value


def build_lookup(root):
    root = Path(root)
    rel_lookup = {}
    name_lookup = {}
    stem_lookup = {}
    norm_lookup = {}
    for path in list_images(root):
        rel_lookup[str(path.relative_to(root))] = path
        name_lookup.setdefault(path.name, path)
        stem_lookup.setdefault(path.stem, path)
        norm_lookup.setdefault(normalize_stem(path.stem), path)
    return rel_lookup, name_lookup, stem_lookup, norm_lookup


def find_pair(pred_path, pred_root, lookups):
    rel_lookup, name_lookup, stem_lookup, norm_lookup = lookups
    rel_key = str(pred_path.relative_to(pred_root))
    if rel_key in rel_lookup:
        return rel_lookup[rel_key]
    if pred_path.name in name_lookup:
        return name_lookup[pred_path.name]
    if pred_path.stem in stem_lookup:
        return stem_lookup[pred_path.stem]
    return norm_lookup.get(normalize_stem(pred_path.stem))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved dehazed images with SSID validation PSNR/SSIM.")
    parser.add_argument("--dehazed_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--summary_txt", default="")
    parser.add_argument("--loadSize", type=int, default=256, help="Use the same value as --val_loadSize during training.")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    dehazed_root = Path(args.dehazed_dir)
    target_root = Path(args.target_dir)
    dehazed_paths = list_images(dehazed_root)
    if not dehazed_paths:
        raise RuntimeError("No dehazed images found: {}".format(dehazed_root))

    lookups = build_lookup(target_root)
    output_csv = Path(args.output_csv) if args.output_csv else dehazed_root / "metrics_like_validation.csv"
    summary_txt = Path(args.summary_txt) if args.summary_txt else dehazed_root / "summary_like_validation.txt"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    psnr_values = []
    ssim_values = []
    missing_targets = []

    for index, dehazed_path in enumerate(dehazed_paths, 1):
        target_path = find_pair(dehazed_path, dehazed_root, lookups)
        if target_path is None:
            missing_targets.append(str(dehazed_path.relative_to(dehazed_root)))
            continue

        pred_img = Image.open(dehazed_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")

        if args.loadSize > 0:
            size = (args.loadSize, args.loadSize)
            pred_img = pred_img.resize(size, Image.BICUBIC)
            target_img = target_img.resize(size, Image.BICUBIC)
        elif target_img.size != pred_img.size:
            target_img = target_img.resize(pred_img.size, Image.BICUBIC)

        pred_01 = TF.to_tensor(pred_img).unsqueeze(0).to(device)
        target_01 = TF.to_tensor(target_img).unsqueeze(0).to(device)

        psnr_val = calc_batch_psnr(pred_01, target_01)[0]
        ssim_val = calc_batch_ssim(pred_01, target_01)[0]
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

        if index % 50 == 0 or index == len(dehazed_paths):
            print("[{}/{}] PSNR={:.4f}, SSIM={:.4f}, image={}".format(index, len(dehazed_paths), psnr_val, ssim_val, rel))

    with open(str(output_csv), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "dehazed_path", "target_path", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    avg_psnr = sum(psnr_values) / len(psnr_values) if psnr_values else 0.0
    avg_ssim = sum(ssim_values) / len(ssim_values) if ssim_values else 0.0
    with open(str(summary_txt), "w", encoding="utf-8") as handle:
        handle.write("dehazed_dir={}\n".format(dehazed_root))
        handle.write("target_dir={}\n".format(target_root))
        handle.write("loadSize={}\n".format(args.loadSize))
        handle.write("num_dehazed={}\n".format(len(dehazed_paths)))
        handle.write("num_matched={}\n".format(len(rows)))
        handle.write("num_missing_target={}\n".format(len(missing_targets)))
        handle.write("avg_psnr={:.6f}\n".format(avg_psnr))
        handle.write("avg_ssim={:.6f}\n".format(avg_ssim))

    print("Done. Matched={}, missing={}".format(len(rows), len(missing_targets)))
    print("Average PSNR: {:.4f}".format(avg_psnr))
    print("Average SSIM: {:.4f}".format(avg_ssim))
    print("CSV:", output_csv)
    print("Summary:", summary_txt)


if __name__ == "__main__":
    main()
