#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 给定结果图 + GT → 算指标
# 支持 PSNR、SSIM、MSE、MAE、LPIPS、CIEDE2000
"""
Paired dehazing metric evaluator.

Supported full-reference metrics:
  PSNR, SSIM, MSE, MAE, LPIPS, CIEDE2000

Example:
  CUDA_VISIBLE_DEVICES=0 python eval_dehazing_metrics_full.py \
    --dehazed_dir ./results/dehazed \
    --target_dir ./examples/input/LHID_v24_multidomain_gray_prshid_16000/val/clear \
    --output_csv ./metrics.csv \
    --summary_txt ./summary.txt \
    --metrics psnr ssim mse lpips ciede2000 \
    --loadSize 256 \
    --device cuda

Notes:
  - PSNR/SSIM/MSE/MAE/CIEDE2000 do not require extra packages beyond numpy/PIL.
  - LPIPS requires: pip install lpips
  - Images are matched by normalized stem. The script tolerates common suffixes
    such as _dehazed, _fake_B, _out, _pred, _hazy, _clear.
"""

from __future__ import print_function

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dehazed_dir", required=True, help="Folder containing model outputs / dehazed images.")
    parser.add_argument("--target_dir", required=True, help="Folder containing clear GT images.")
    parser.add_argument("--output_csv", required=True, help="Per-image metrics CSV.")
    parser.add_argument("--summary_txt", required=True, help="Summary text file.")
    parser.add_argument("--metrics", nargs="+", default=["psnr", "ssim", "mse", "lpips", "ciede2000"],
                        help="Metrics: psnr ssim mse mae lpips ciede2000 all")
    parser.add_argument("--loadSize", type=int, default=-1,
                        help="Resize both images to loadSize x loadSize before evaluation. Use -1 to keep original.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device for LPIPS only.")
    parser.add_argument("--recursive", action="store_true", help="Search image files recursively.")
    parser.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"],
                        help="LPIPS backbone. Common papers usually use alex unless otherwise specified.")
    parser.add_argument("--max_images", type=int, default=-1, help="Evaluate at most this many matched images.")
    return parser.parse_args()


def list_images(folder, recursive=False):
    folder = Path(folder)
    if recursive:
        files = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]
    else:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(files)


def normalize_stem(path):
    stem = Path(path).stem
    suffixes = [
        "_dehazed", "_dehaze", "_output", "_out", "_pred", "_prediction",
        "_fake_B", "_real_B", "_fake", "_restored", "_result",
        "_hazy", "_clear", "_gt", "_clean",
        "-inputs", "_inputs", "-input", "_input",
        "-targets", "_targets", "-target", "_target",
        "-hazy", "-clear", "-clear", "-clean",
    ]
    changed = True
    while changed:
        changed = False
        for suf in suffixes:
            if stem.endswith(suf):
                stem = stem[:-len(suf)]
                changed = True
    m = re.match(r"^(\d{5,})(?:_[0-9.]+){1,3}$", stem)
    if m:
        stem = m.group(1)
    return stem


def build_index(files):
    idx = {}
    collisions = {}
    for p in files:
        k = normalize_stem(p)
        if k in idx:
            collisions.setdefault(k, []).append(str(p))
        else:
            idx[k] = p
    return idx, collisions


def read_rgb(path, load_size=-1):
    img = Image.open(path).convert("RGB")
    if load_size is not None and load_size > 0:
        img = img.resize((load_size, load_size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def mse_metric(pred, gt):
    return float(np.mean((pred - gt) ** 2))


def mae_metric(pred, gt):
    return float(np.mean(np.abs(pred - gt)))


def psnr_metric(pred, gt):
    mse = mse_metric(pred, gt)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * math.log10(1.0 / mse))


def _ssim_2d(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = (0.01 ** 2)
    c2 = (0.03 ** 2)
    mux = x.mean()
    muy = y.mean()
    vx = ((x - mux) ** 2).mean()
    vy = ((y - muy) ** 2).mean()
    cov = ((x - mux) * (y - muy)).mean()
    return ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux * mux + muy * muy + c1) * (vx + vy + c2))


def ssim_metric(pred, gt):
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0))
    except TypeError:
        try:
            from skimage.metrics import structural_similarity
            return float(structural_similarity(gt, pred, multichannel=True, data_range=1.0))
        except Exception:
            pass
    except Exception:
        pass
    vals = [_ssim_2d(pred[:, :, c], gt[:, :, c]) for c in range(3)]
    return float(np.mean(vals))


def rgb_to_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    mask = rgb > 0.04045
    linear = np.empty_like(rgb, dtype=np.float64)
    linear[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
    linear[~mask] = rgb[~mask] / 12.92
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = np.tensordot(linear, M.T, axes=1)
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz = xyz / white
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000_metric(pred, gt):
    lab1 = rgb_to_lab(gt)
    lab2 = rgb_to_lab(pred)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    kL = kC = kH = 1.0
    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    Cbar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt((Cbar ** 7) / (Cbar ** 7 + 25.0 ** 7 + 1e-12)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)
    h1p = (np.degrees(np.arctan2(b1, a1p)) + 360.0) % 360.0
    h2p = (np.degrees(np.arctan2(b2, a2p)) + 360.0) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where((C1p * C2p) == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
    Lbarp = 0.5 * (L1 + L2)
    Cbarp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where(
        (C1p * C2p) == 0.0,
        hsum,
        np.where(hdiff <= 180.0, hsum / 2.0,
                 np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0))
    )
    T = (1.0
         - 0.17 * np.cos(np.radians(hbarp - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hbarp))
         + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    RC = 2.0 * np.sqrt((Cbarp ** 7) / (Cbarp ** 7 + 25.0 ** 7 + 1e-12))
    SL = 1.0 + (0.015 * ((Lbarp - 50.0) ** 2)) / np.sqrt(20.0 + ((Lbarp - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    dE = np.sqrt(
        (dLp / (kL * SL)) ** 2
        + (dCp / (kC * SC)) ** 2
        + (dHp / (kH * SH)) ** 2
        + RT * (dCp / (kC * SC)) * (dHp / (kH * SH))
    )
    return float(np.mean(dE))


class LPIPSEvaluator(object):
    def __init__(self, device="cuda", net="alex"):
        self.enabled = False
        self.device = device
        try:
            import torch
            import lpips
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            self.torch = torch
            self.model = lpips.LPIPS(net=net).to(device)
            self.model.eval()
            self.device = device
            self.enabled = True
        except Exception as e:
            print("[WARN] LPIPS is unavailable: {}".format(e))
            print("[WARN] Install with: pip install lpips")
            self.torch = None
            self.model = None

    def __call__(self, pred, gt):
        if not self.enabled:
            return None
        torch = self.torch
        p = torch.from_numpy(pred.transpose(2, 0, 1)).float().unsqueeze(0) * 2.0 - 1.0
        g = torch.from_numpy(gt.transpose(2, 0, 1)).float().unsqueeze(0) * 2.0 - 1.0
        p = p.to(self.device)
        g = g.to(self.device)
        with torch.no_grad():
            val = self.model(p, g)
        return float(val.detach().cpu().item())


def safe_mean(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None
    return float(np.mean(vals))


def main():
    args = parse_args()
    metrics = [m.lower() for m in args.metrics]
    if "all" in metrics:
        metrics = ["psnr", "ssim", "mse", "mae", "lpips", "ciede2000"]
    valid = {"psnr", "ssim", "mse", "mae", "lpips", "ciede2000"}
    unknown = [m for m in metrics if m not in valid]
    if unknown:
        raise ValueError("Unknown metrics: {}".format(unknown))

    dehazed_files = list_images(args.dehazed_dir, args.recursive)
    target_files = list_images(args.target_dir, args.recursive)
    dehazed_idx, dehazed_collisions = build_index(dehazed_files)
    target_idx, target_collisions = build_index(target_files)
    keys = sorted(set(dehazed_idx.keys()) & set(target_idx.keys()))
    missing_target = sorted(set(dehazed_idx.keys()) - set(target_idx.keys()))
    missing_dehazed = sorted(set(target_idx.keys()) - set(dehazed_idx.keys()))
    if args.max_images is not None and args.max_images > 0:
        keys = keys[:args.max_images]

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_txt).parent.mkdir(parents=True, exist_ok=True)

    lpips_eval = None
    if "lpips" in metrics:
        lpips_eval = LPIPSEvaluator(device=args.device, net=args.lpips_net)

    fieldnames = ["key", "dehazed_path", "target_path"] + metrics
    rows = []
    totals = {m: [] for m in metrics}

    print("[INFO] dehazed_dir = {}".format(args.dehazed_dir))
    print("[INFO] target_dir  = {}".format(args.target_dir))
    print("[INFO] matched images = {}".format(len(keys)))
    print("[INFO] missing target = {}".format(len(missing_target)))
    print("[INFO] missing dehazed = {}".format(len(missing_dehazed)))
    print("[INFO] metrics = {}".format(", ".join(metrics)))

    for i, k in enumerate(keys, 1):
        pred_path = dehazed_idx[k]
        gt_path = target_idx[k]
        pred = read_rgb(pred_path, args.loadSize)
        gt = read_rgb(gt_path, args.loadSize)
        if pred.shape != gt.shape:
            gt_img = Image.open(gt_path).convert("RGB").resize((pred.shape[1], pred.shape[0]), Image.BICUBIC)
            gt = np.asarray(gt_img).astype(np.float32) / 255.0
        row = {"key": k, "dehazed_path": str(pred_path), "target_path": str(gt_path)}
        if "psnr" in metrics:
            row["psnr"] = psnr_metric(pred, gt)
        if "ssim" in metrics:
            row["ssim"] = ssim_metric(pred, gt)
        if "mse" in metrics:
            row["mse"] = mse_metric(pred, gt)
        if "mae" in metrics:
            row["mae"] = mae_metric(pred, gt)
        if "lpips" in metrics:
            row["lpips"] = lpips_eval(pred, gt) if lpips_eval is not None else None
        if "ciede2000" in metrics:
            row["ciede2000"] = ciede2000_metric(pred, gt)
        for m in metrics:
            totals[m].append(row.get(m, None))
        rows.append(row)
        if i % 50 == 0 or i == len(keys):
            print("[INFO] processed {}/{}".format(i, len(keys)))

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {}
            for name in fieldnames:
                v = row.get(name, "")
                if isinstance(v, float):
                    out[name] = "inf" if math.isinf(v) else "{:.8f}".format(v)
                elif v is None:
                    out[name] = ""
                else:
                    out[name] = v
            writer.writerow(out)

    summary_lines = []
    summary_lines.append("dehazed_dir: {}".format(args.dehazed_dir))
    summary_lines.append("target_dir: {}".format(args.target_dir))
    summary_lines.append("loadSize: {}".format(args.loadSize))
    summary_lines.append("num_dehazed: {}".format(len(dehazed_files)))
    summary_lines.append("num_target: {}".format(len(target_files)))
    summary_lines.append("num_matched: {}".format(len(keys)))
    summary_lines.append("num_missing_target: {}".format(len(missing_target)))
    summary_lines.append("num_missing_dehazed: {}".format(len(missing_dehazed)))
    summary_lines.append("")
    summary_lines.append("Averages:")
    for m in metrics:
        avg = safe_mean(totals[m])
        summary_lines.append("{}: {}".format(m, "NA" if avg is None else "{:.8f}".format(avg)))
    if missing_target[:20]:
        summary_lines.append("")
        summary_lines.append("First missing target keys:")
        for k in missing_target[:20]:
            summary_lines.append("  {}".format(k))
    if missing_dehazed[:20]:
        summary_lines.append("")
        summary_lines.append("First missing dehazed keys:")
        for k in missing_dehazed[:20]:
            summary_lines.append("  {}".format(k))
    if dehazed_collisions:
        summary_lines.append("")
        summary_lines.append("WARNING: duplicate normalized dehazed stems: {}".format(len(dehazed_collisions)))
    if target_collisions:
        summary_lines.append("WARNING: duplicate normalized target stems: {}".format(len(target_collisions)))

    text = "\n".join(summary_lines) + "\n"
    with open(args.summary_txt, "w", encoding="utf-8") as f:
        f.write(text)
    print("")
    print(text)
    print("[DONE] CSV saved to: {}".format(args.output_csv))
    print("[DONE] Summary saved to: {}".format(args.summary_txt))


if __name__ == "__main__":
    main()
