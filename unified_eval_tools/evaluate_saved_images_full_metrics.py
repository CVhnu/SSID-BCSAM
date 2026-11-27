#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate saved dehazed images with full-reference metrics.

PSNR and SSIM use exactly the same implementation as SSID training validation.
Additional optional metrics: MSE, MAE, LPIPS and CIEDE2000.
"""

from __future__ import print_function

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from ssid_validation_metrics import calc_batch_psnr, calc_batch_ssim


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Full metrics for saved dehazed images; PSNR/SSIM match training validation.")
    parser.add_argument("--dehazed_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--summary_txt", required=True)
    parser.add_argument("--metrics", nargs="+", default=["psnr", "ssim", "mse", "lpips", "ciede2000"])
    parser.add_argument("--loadSize", type=int, default=256, help="Use the same value as --val_loadSize during training.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--max_images", type=int, default=-1)
    return parser.parse_args()


def list_images(folder, recursive=False):
    folder = Path(folder)
    if recursive:
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    else:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(files)


def normalize_stem(path):
    stem = Path(path).stem
    suffixes = [
        "_dehazed", "_dehaze", "_output", "_out", "_pred", "_prediction",
        "_fake_b", "_real_b", "_fake", "_restored", "_result",
        "_hazy", "_clear", "_gt", "_clean",
        "-inputs", "_inputs", "-input", "_input",
        "-targets", "_targets", "-target", "_target",
        "-hazy", "-clear", "-clean",
    ]
    changed = True
    while changed:
        changed = False
        lower = stem.lower()
        for suffix in suffixes:
            if lower.endswith(suffix):
                stem = stem[:-len(suffix)]
                changed = True
                break
    match = re.match(r"^(\d{5,})(?:_[0-9.]+){1,3}$", stem)
    return match.group(1) if match else stem


def build_index(files):
    index = {}
    collisions = {}
    for path in files:
        key = normalize_stem(path)
        if key in index:
            collisions.setdefault(key, []).append(str(path))
        else:
            index[key] = path
    return index, collisions


def read_rgb(path, load_size):
    image = Image.open(path).convert("RGB")
    if load_size > 0:
        image = image.resize((load_size, load_size), Image.BICUBIC)
    array = np.asarray(image).astype(np.float32) / 255.0
    return image, array


def mse_metric(pred, target):
    return float(np.mean((pred - target) ** 2))


def mae_metric(pred, target):
    return float(np.mean(np.abs(pred - target)))


def rgb_to_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    mask = rgb > 0.04045
    linear = np.empty_like(rgb, dtype=np.float64)
    linear[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
    linear[~mask] = rgb[~mask] / 12.92
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = np.tensordot(linear, matrix.T, axes=1)
    xyz = xyz / np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def ciede2000_metric(pred, target):
    lab1 = rgb_to_lab(target)
    lab2 = rgb_to_lab(pred)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c1 = np.sqrt(a1 * a1 + b1 * b1)
    c2 = np.sqrt(a2 * a2 + b2 * b2)
    cbar = 0.5 * (c1 + c2)
    g = 0.5 * (1.0 - np.sqrt((cbar ** 7) / (cbar ** 7 + 25.0 ** 7 + 1e-12)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.sqrt(a1p * a1p + b1 * b1)
    c2p = np.sqrt(a2p * a2p + b2 * b2)
    h1p = (np.degrees(np.arctan2(b1, a1p)) + 360.0) % 360.0
    h2p = (np.degrees(np.arctan2(b2, a2p)) + 360.0) % 360.0
    dlp = l2 - l1
    dcp = c2p - c1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where((c1p * c2p) == 0.0, 0.0, dhp)
    dhp_term = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp) / 2.0)
    lbarp = 0.5 * (l1 + l2)
    cbarp = 0.5 * (c1p + c2p)
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where((c1p * c2p) == 0.0, hsum, np.where(hdiff <= 180.0, hsum / 2.0, np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0)))
    t = 1.0 - 0.17 * np.cos(np.radians(hbarp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hbarp)) + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0))
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    rc = 2.0 * np.sqrt((cbarp ** 7) / (cbarp ** 7 + 25.0 ** 7 + 1e-12))
    sl = 1.0 + (0.015 * ((lbarp - 50.0) ** 2)) / np.sqrt(20.0 + ((lbarp - 50.0) ** 2))
    sc = 1.0 + 0.045 * cbarp
    sh = 1.0 + 0.015 * cbarp * t
    rt = -np.sin(np.radians(2.0 * dtheta)) * rc
    delta_e = np.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dhp_term / sh) ** 2 + rt * (dcp / sc) * (dhp_term / sh))
    return float(np.mean(delta_e))


class LPIPSEvaluator(object):
    def __init__(self, device="cuda", net="alex"):
        self.enabled = False
        self.device = device
        try:
            import lpips
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            self.model = lpips.LPIPS(net=net).to(device)
            self.model.eval()
            self.device = device
            self.enabled = True
        except Exception as exc:
            print("[WARN] LPIPS unavailable: {}".format(exc))
            self.model = None

    def __call__(self, pred, target):
        if not self.enabled:
            return None
        pred_tensor = torch.from_numpy(pred.transpose(2, 0, 1)).float().unsqueeze(0) * 2.0 - 1.0
        target_tensor = torch.from_numpy(target.transpose(2, 0, 1)).float().unsqueeze(0) * 2.0 - 1.0
        with torch.no_grad():
            value = self.model(pred_tensor.to(self.device), target_tensor.to(self.device))
        return float(value.detach().cpu().item())


def safe_mean(values):
    valid = [value for value in values if value is not None and not (isinstance(value, float) and math.isnan(value))]
    return float(np.mean(valid)) if valid else None


def main():
    args = parse_args()
    metrics = [item.lower() for item in args.metrics]
    if "all" in metrics:
        metrics = ["psnr", "ssim", "mse", "mae", "lpips", "ciede2000"]
    valid_metrics = {"psnr", "ssim", "mse", "mae", "lpips", "ciede2000"}
    unknown = [item for item in metrics if item not in valid_metrics]
    if unknown:
        raise ValueError("Unknown metrics: {}".format(unknown))

    dehazed_files = list_images(args.dehazed_dir, args.recursive)
    target_files = list_images(args.target_dir, args.recursive)
    dehazed_index, dehazed_collisions = build_index(dehazed_files)
    target_index, target_collisions = build_index(target_files)
    keys = sorted(set(dehazed_index.keys()) & set(target_index.keys()))
    missing_target = sorted(set(dehazed_index.keys()) - set(target_index.keys()))
    missing_dehazed = sorted(set(target_index.keys()) - set(dehazed_index.keys()))
    if args.max_images > 0:
        keys = keys[:args.max_images]

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_txt).parent.mkdir(parents=True, exist_ok=True)
    lpips_eval = LPIPSEvaluator(args.device, args.lpips_net) if "lpips" in metrics else None

    rows = []
    totals = {metric: [] for metric in metrics}
    metric_device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    for index, key in enumerate(keys, 1):
        pred_path = dehazed_index[key]
        target_path = target_index[key]
        pred_img, pred = read_rgb(pred_path, args.loadSize)
        target_img, target = read_rgb(target_path, args.loadSize)

        if pred.shape != target.shape:
            target_img = target_img.resize((pred.shape[1], pred.shape[0]), Image.BICUBIC)
            target = np.asarray(target_img).astype(np.float32) / 255.0

        pred_tensor = TF.to_tensor(pred_img).unsqueeze(0).to(metric_device)
        target_tensor = TF.to_tensor(target_img).unsqueeze(0).to(metric_device)
        row = {"key": key, "dehazed_path": str(pred_path), "target_path": str(target_path)}

        if "psnr" in metrics:
            row["psnr"] = calc_batch_psnr(pred_tensor, target_tensor)[0]
        if "ssim" in metrics:
            row["ssim"] = calc_batch_ssim(pred_tensor, target_tensor)[0]
        if "mse" in metrics:
            row["mse"] = mse_metric(pred, target)
        if "mae" in metrics:
            row["mae"] = mae_metric(pred, target)
        if "lpips" in metrics:
            row["lpips"] = lpips_eval(pred, target) if lpips_eval is not None else None
        if "ciede2000" in metrics:
            row["ciede2000"] = ciede2000_metric(pred, target)

        for metric in metrics:
            totals[metric].append(row.get(metric))
        rows.append(row)

        if index % 50 == 0 or index == len(keys):
            print("[INFO] processed {}/{}".format(index, len(keys)))

    fieldnames = ["key", "dehazed_path", "target_path"] + metrics
    with open(args.output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = {}
            for name in fieldnames:
                value = row.get(name, "")
                if isinstance(value, float):
                    output[name] = "inf" if math.isinf(value) else "{:.8f}".format(value)
                elif value is None:
                    output[name] = ""
                else:
                    output[name] = value
            writer.writerow(output)

    summary = [
        "dehazed_dir: {}".format(args.dehazed_dir),
        "target_dir: {}".format(args.target_dir),
        "loadSize: {}".format(args.loadSize),
        "num_dehazed: {}".format(len(dehazed_files)),
        "num_target: {}".format(len(target_files)),
        "num_matched: {}".format(len(keys)),
        "num_missing_target: {}".format(len(missing_target)),
        "num_missing_dehazed: {}".format(len(missing_dehazed)),
        "",
        "Averages:",
    ]
    for metric in metrics:
        average = safe_mean(totals[metric])
        summary.append("{}: {}".format(metric, "NA" if average is None else "{:.8f}".format(average)))
    if dehazed_collisions:
        summary.append("WARNING: duplicate normalized dehazed stems: {}".format(len(dehazed_collisions)))
    if target_collisions:
        summary.append("WARNING: duplicate normalized target stems: {}".format(len(target_collisions)))

    text = "\n".join(summary) + "\n"
    with open(args.summary_txt, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print("[DONE] CSV:", args.output_csv)
    print("[DONE] Summary:", args.summary_txt)


if __name__ == "__main__":
    main()
