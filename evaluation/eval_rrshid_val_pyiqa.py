""""
针对 RRSHID thin / moderate / thick validation results 的 PyIQA 评价脚本。
除了 PSNR、SSIM，还算 MS-SSIM、LPIPS、DISTS、FSIM、VIF、GMSD，
以及 NIQE、BRISQUE、MUSIQ、CLIPIQA、TOPIQ-NR
"""
from __future__ import print_function, absolute_import

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

VAL_SETS = {
    "thin": {
        "hazy": "examples/input/RRSHID/thin_fog/val/hazy",
        "gt": "examples/input/RRSHID/thin_fog/val/GT",
    },
    "moderate": {
        "hazy": "examples/input/RRSHID/moderate_fog/val/hazy",
        "gt": "examples/input/RRSHID/moderate_fog/val/GT",
    },
    "thick": {
        "hazy": "examples/input/RRSHID/thick_fog/val/hazy",
        "gt": "examples/input/RRSHID/thick_fog/val/GT",
    },
}

DEFAULT_FR_METRICS = [
    "ms_ssim",
    "lpips",
    "dists",
    "fsim",
    "vif",
    "gmsd",
]

DEFAULT_NR_METRICS = [
    "niqe",
    "brisque",
    "musiq",
    "clipiqa",
    "topiq_nr",
]


def is_image(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def image_map(directory):
    mapping = {}
    for path in Path(directory).iterdir():
        if is_image(path):
            mapping[path.stem] = path
    return mapping


def load_image_01(path, size=None):
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.BICUBIC)
    tensor = TF.to_tensor(image).unsqueeze(0)
    return tensor, image.size


def scalar(value):
    if isinstance(value, (list, tuple)):
        value = value[0]
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu().item())
    return float(value)


def manual_psnr(pred, target):
    mse = torch.mean((pred.float() - target.float()) ** 2).item()
    if mse <= 1e-12:
        return 120.0
    return 10.0 * math.log10(1.0 / mse)


def manual_ssim(pred, target):
    from skimage.metrics import structural_similarity

    pred_np = pred.squeeze(0).permute(1, 2, 0).cpu().numpy()
    target_np = target.squeeze(0).permute(1, 2, 0).cpu().numpy()
    try:
        return float(
            structural_similarity(
                target_np,
                pred_np,
                channel_axis=2,
                data_range=1.0,
            )
        )
    except TypeError:
        return float(
            structural_similarity(
                target_np,
                pred_np,
                multichannel=True,
                data_range=1.0,
            )
        )


def create_metrics(names, device, failure_lines, role):
    import pyiqa

    metrics = {}
    available = set(pyiqa.list_models())
    for name in names:
        if name not in available:
            failure_lines.append("[{}] {} unavailable in pyiqa.list_models()".format(role, name))
            continue
        try:
            metrics[name] = pyiqa.create_metric(name, device=device)
            print("[{}] loaded {}".format(role, name))
        except Exception as error:
            failure_lines.append("[{}] {} creation failed: {}".format(role, name, repr(error)))
    return metrics


def summarize(rows, metric_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["checkpoint"], row["subset"])].append(row)

    summary_rows = []
    for (checkpoint, subset), subset_rows in sorted(grouped.items()):
        result = {
            "checkpoint": checkpoint,
            "subset": subset,
            "num_images": len(subset_rows),
        }
        for key in metric_keys:
            values = [
                float(row[key])
                for row in subset_rows
                if row.get(key, "") not in ("", None)
                and np.isfinite(float(row[key]))
            ]
            result[key] = float(np.mean(values)) if values else ""
        summary_rows.append(result)

    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        checkpoint_rows = [row for row in rows if row["checkpoint"] == checkpoint]
        result = {
            "checkpoint": checkpoint,
            "subset": "combined",
            "num_images": len(checkpoint_rows),
        }
        for key in metric_keys:
            values = [
                float(row[key])
                for row in checkpoint_rows
                if row.get(key, "") not in ("", None)
                and np.isfinite(float(row[key]))
            ]
            result[key] = float(np.mean(values)) if values else ""
        summary_rows.append(result)

    return summary_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generated RRSHID validation results with PyIQA."
    )
    parser.add_argument(
        "--result-root",
        default="examples/output/RRSHID_val/FinalDCT_L1",
    )
    parser.add_argument(
        "--output-dir",
        default="examples/output/RRSHID_val/FinalDCT_L1/pyiqa_metrics",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoints",
        default="best_psnr,best_ssim",
        help="Comma-separated result subdirectories.",
    )
    parser.add_argument(
        "--fr-metrics",
        default=",".join(DEFAULT_FR_METRICS),
    )
    parser.add_argument(
        "--nr-metrics",
        default=",".join(DEFAULT_NR_METRICS),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    device = torch.device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    failure_lines = []
    fr_names = [x.strip() for x in args.fr_metrics.split(",") if x.strip()]
    nr_names = [x.strip() for x in args.nr_metrics.split(",") if x.strip()]

    fr_metrics = create_metrics(fr_names, device, failure_lines, "FR")
    nr_metrics = create_metrics(nr_names, device, failure_lines, "NR")

    checkpoint_labels = [
        x.strip() for x in args.checkpoints.split(",") if x.strip()
    ]

    metric_keys = ["psnr", "ssim"]
    metric_keys += list(fr_metrics.keys())
    for name in nr_metrics:
        metric_keys.extend([
            "{}_dehazed".format(name),
            "{}_hazy".format(name),
            "{}_gt".format(name),
        ])

    rows = []

    for checkpoint in checkpoint_labels:
        for subset, paths in VAL_SETS.items():
            result_dir = Path(args.result_root) / checkpoint / subset
            if not result_dir.exists():
                raise FileNotFoundError("Result directory not found: {}".format(result_dir))

            dehazed_map = image_map(result_dir)
            hazy_map = image_map(paths["hazy"])
            gt_map = image_map(paths["gt"])
            common = sorted(set(dehazed_map) & set(hazy_map) & set(gt_map))

            if not common:
                raise RuntimeError(
                    "No matched images for {}:{}.".format(checkpoint, subset)
                )

            print(
                "\n[{}:{}] evaluating {} matched images".format(
                    checkpoint, subset, len(common)
                )
            )

            for stem in tqdm(common, desc="{}:{}".format(checkpoint, subset)):
                dehazed, output_size = load_image_01(dehazed_map[stem])
                hazy, _ = load_image_01(hazy_map[stem], size=output_size)
                gt, _ = load_image_01(gt_map[stem], size=output_size)

                row = {
                    "checkpoint": checkpoint,
                    "subset": subset,
                    "image": stem,
                    "dehazed_path": str(dehazed_map[stem]),
                    "hazy_path": str(hazy_map[stem]),
                    "gt_path": str(gt_map[stem]),
                    "psnr": manual_psnr(dehazed, gt),
                    "ssim": manual_ssim(dehazed, gt),
                }

                dehazed_device = dehazed.to(device)
                hazy_device = hazy.to(device)
                gt_device = gt.to(device)

                for name, metric in fr_metrics.items():
                    try:
                        row[name] = scalar(metric(dehazed_device, gt_device))
                    except Exception as error:
                        row[name] = ""
                        failure_lines.append(
                            "[FR] {} failed on {}:{}:{}: {}".format(
                                name, checkpoint, subset, stem, repr(error)
                            )
                        )

                for name, metric in nr_metrics.items():
                    for domain, tensor in (
                        ("dehazed", dehazed_device),
                        ("hazy", hazy_device),
                        ("gt", gt_device),
                    ):
                        key = "{}_{}".format(name, domain)
                        try:
                            row[key] = scalar(metric(tensor))
                        except Exception as error:
                            row[key] = ""
                            failure_lines.append(
                                "[NR] {} failed on {}:{}:{}:{}: {}".format(
                                    name,
                                    checkpoint,
                                    subset,
                                    stem,
                                    domain,
                                    repr(error),
                                )
                            )

                rows.append(row)

    per_image_path = output_dir / "per_image_metrics.csv"
    all_fields = [
        "checkpoint",
        "subset",
        "image",
        "dehazed_path",
        "hazy_path",
        "gt_path",
    ] + metric_keys

    with per_image_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = summarize(rows, metric_keys)
    summary_path = output_dir / "summary_by_subset.csv"
    summary_fields = ["checkpoint", "subset", "num_images"] + metric_keys
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    failure_path = output_dir / "skipped_or_failed_metrics.txt"
    failure_path.write_text(
        "\n".join(failure_lines) if failure_lines else "No failures.\n",
        encoding="utf-8",
    )

    print("\nEvaluation completed.")
    print("Per-image CSV: {}".format(per_image_path))
    print("Summary CSV: {}".format(summary_path))
    print("Failures: {}".format(failure_path))


if __name__ == "__main__":
    main()
