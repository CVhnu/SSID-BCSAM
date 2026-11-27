#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run an SSID generator checkpoint and evaluate exactly like training validation.

This script:
  1. loads DehazeNet and a generator checkpoint;
  2. resizes hazy/GT images the same way as validation;
  3. runs model.sample();
  4. converts output from [-1, 1] to [0, 1];
  5. computes per-image PSNR/SSIM with the same functions as training validation.
"""

from __future__ import print_function

import argparse
import csv
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms.functional as TF

from model import DehazeNet
from gcl.utils.gan_utils import get_config
from ssid_validation_metrics import calc_batch_psnr, calc_batch_ssim


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def normalize_stem(stem):
    suffixes = [
        "-inputs", "_inputs", "-input", "_input",
        "-hazy", "_hazy", "-foggy", "_foggy",
        "-targets", "_targets", "-target", "_target",
        "-clear", "_clear", "-clean", "_clean", "_gt",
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


def find_pair(input_path, input_root, lookups):
    rel_lookup, name_lookup, stem_lookup, norm_lookup = lookups
    rel_key = str(input_path.relative_to(input_root))
    if rel_key in rel_lookup:
        return rel_lookup[rel_key]
    if input_path.name in name_lookup:
        return name_lookup[input_path.name]
    if input_path.stem in stem_lookup:
        return stem_lookup[input_path.stem]
    return norm_lookup.get(normalize_stem(input_path.stem))


def pil_to_norm_tensor(image):
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    return tensor.unsqueeze(0)


def tensor01_to_pil(tensor):
    return TF.to_pil_image(tensor.detach().cpu().squeeze(0).clamp(0.0, 1.0))


def strip_module_prefix(state_dict):
    if not state_dict:
        return state_dict
    if all(key.startswith("module.") for key in state_dict.keys()):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def load_generator(config_path, checkpoint_path, device):
    config = get_config(config_path)
    model = DehazeNet(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "gen" in checkpoint and isinstance(checkpoint["gen"], dict):
        state_dict = checkpoint["gen"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise RuntimeError("Unsupported checkpoint format: {}".format(checkpoint_path))

    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.gen.load_state_dict(state_dict, strict=False)
    if missing:
        print("[Checkpoint] Missing keys:", missing)
    if unexpected:
        print("[Checkpoint] Unexpected keys:", unexpected)
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an SSID checkpoint exactly like training validation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--gen_checkpoint", required=True)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--loadSize", type=int, default=256, help="Use the same value as --val_loadSize during training.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_images", action="store_true", default=True)
    parser.add_argument("--no_save_images", dest="save_images", action="store_false")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    input_root = Path(args.input_dir)
    target_root = Path(args.target_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    input_paths = list_images(input_root)
    if not input_paths:
        raise RuntimeError("No input images found: {}".format(input_root))

    target_lookups = build_lookup(target_root)
    model = load_generator(args.config, args.gen_checkpoint, device)

    rows = []
    psnr_values = []
    ssim_values = []
    missing_targets = []

    with torch.no_grad():
        for index, input_path in enumerate(input_paths, 1):
            target_path = find_pair(input_path, input_root, target_lookups)
            if target_path is None:
                missing_targets.append(str(input_path.relative_to(input_root)))
                continue

            hazy_img = Image.open(input_path).convert("RGB")
            target_img = Image.open(target_path).convert("RGB")

            if args.loadSize > 0:
                size = (args.loadSize, args.loadSize)
                hazy_img = hazy_img.resize(size, Image.BICUBIC)
                target_img = target_img.resize(size, Image.BICUBIC)
            elif target_img.size != hazy_img.size:
                target_img = target_img.resize(hazy_img.size, Image.BICUBIC)

            hazy_norm = pil_to_norm_tensor(hazy_img).to(device)
            target_01 = TF.to_tensor(target_img).unsqueeze(0).to(device)

            dehazed_norm = model.sample(hazy_norm)
            dehazed_01 = ((dehazed_norm + 1.0) / 2.0).clamp(0.0, 1.0)

            psnr_val = calc_batch_psnr(dehazed_01, target_01)[0]
            ssim_val = calc_batch_ssim(dehazed_01, target_01)[0]
            psnr_values.append(psnr_val)
            ssim_values.append(ssim_val)

            rel = input_path.relative_to(input_root)
            output_path = output_root / rel
            if args.save_images:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                tensor01_to_pil(dehazed_01).save(str(output_path))

            rows.append({
                "image": str(rel),
                "input_path": str(input_path),
                "target_path": str(target_path),
                "output_path": str(output_path) if args.save_images else "",
                "psnr": "{:.6f}".format(psnr_val),
                "ssim": "{:.6f}".format(ssim_val),
            })

            if index % 50 == 0 or index == len(input_paths):
                print("[{}/{}] PSNR={:.4f}, SSIM={:.4f}, image={}".format(index, len(input_paths), psnr_val, ssim_val, rel))

    metrics_csv = output_root / "metrics_like_validation.csv"
    with open(str(metrics_csv), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "input_path", "target_path", "output_path", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    avg_psnr = sum(psnr_values) / len(psnr_values) if psnr_values else 0.0
    avg_ssim = sum(ssim_values) / len(ssim_values) if ssim_values else 0.0
    summary_path = output_root / "summary_like_validation.txt"
    with open(str(summary_path), "w", encoding="utf-8") as handle:
        handle.write("checkpoint={}\n".format(args.gen_checkpoint))
        handle.write("input_dir={}\n".format(input_root))
        handle.write("target_dir={}\n".format(target_root))
        handle.write("loadSize={}\n".format(args.loadSize))
        handle.write("num_input={}\n".format(len(input_paths)))
        handle.write("num_matched={}\n".format(len(rows)))
        handle.write("num_missing_target={}\n".format(len(missing_targets)))
        handle.write("avg_psnr={:.6f}\n".format(avg_psnr))
        handle.write("avg_ssim={:.6f}\n".format(avg_ssim))

    print("Done. Matched={}, missing={}".format(len(rows), len(missing_targets)))
    print("Average PSNR: {:.4f}".format(avg_psnr))
    print("Average SSIM: {:.4f}".format(avg_ssim))
    print("CSV:", metrics_csv)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
