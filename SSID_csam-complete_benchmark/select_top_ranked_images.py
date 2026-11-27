#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Select top-ranked dehazed samples into a new dataset.

Selection supports:
1. One metric: use that metric's per-image rank.
2. Two metrics: use the arithmetic mean of their ranks.

The ranking CSV is produced by evaluate_dehazing_benchmarks.py at:
    <output_root>/metrics/image_rankings.csv
"""

from __future__ import print_function

import argparse
import csv
import math
import os
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Select top images from one dataset/checkpoint using one metric "
            "rank or the mean rank of two metrics."
        ),
    )
    parser.add_argument(
        "--rankings",
        required=True,
        help="Path to metrics/image_rankings.csv.",
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint label.")
    parser.add_argument("--dataset", required=True, help="Dataset name.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        required=True,
        help=(
            "One or two ranking metrics, e.g. psnr or psnr fsim. "
            "Available names normally include psnr, ssim, lpips, fsim, "
            "niqe, brisque and musiq."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        required=True,
        help="Number of top samples to select.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for the new selected dataset.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Copy files or create absolute symbolic links.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before selection.",
    )
    return parser.parse_args()


def read_csv(path):
    with Path(path).expanduser().open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(value, label):
    try:
        number = float(value)
    except Exception:
        raise ValueError("Invalid {} value: {!r}".format(label, value))
    if not math.isfinite(number):
        raise ValueError("Non-finite {} value: {!r}".format(label, value))
    return number


def safe_name(value):
    text = str(value).strip()
    cleaned = []
    for char in text:
        cleaned.append(char if char.isalnum() or char in "._-" else "_")
    result = "".join(cleaned).strip("._")
    return result or "image"


def copy_or_link(source, destination, mode):
    source = Path(source).expanduser().resolve()
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError("Source image not found: {}".format(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "symlink":
        destination.symlink_to(source)
    else:
        shutil.copy2(str(source), str(destination))


def main():
    args = parse_args()
    metric_names = [str(value).strip().lower() for value in args.metrics]
    if len(metric_names) not in (1, 2):
        raise ValueError("--metrics must contain exactly one or two metric names.")
    if len(set(metric_names)) != len(metric_names):
        raise ValueError("The two metrics must be different.")
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive.")

    ranking_path = Path(args.rankings).expanduser().resolve()
    rows = read_csv(ranking_path)
    selected_rows = [
        row for row in rows
        if row.get("checkpoint") == args.checkpoint
        and row.get("dataset") == args.dataset
        and str(row.get("metric", "")).lower() in metric_names
    ]
    if not selected_rows:
        raise RuntimeError(
            "No ranking rows found for checkpoint={!r}, dataset={!r}, "
            "metrics={!r} in {}".format(
                args.checkpoint, args.dataset, metric_names, ranking_path
            )
        )

    by_metric = {}
    for metric in metric_names:
        metric_rows = [
            row for row in selected_rows
            if str(row.get("metric", "")).lower() == metric
        ]
        if not metric_rows:
            raise RuntimeError(
                "Metric {!r} has no ranking for dataset {!r}. "
                "Full-reference metrics are unavailable on unpaired datasets.".format(
                    metric, args.dataset
                )
            )
        by_metric[metric] = {
            row.get("input_path", ""): row for row in metric_rows
        }

    common_inputs = set.intersection(
        *(set(index.keys()) for index in by_metric.values())
    )
    common_inputs.discard("")
    if not common_inputs:
        raise RuntimeError("The selected metric rankings have no common images.")

    combined = []
    for input_path in common_inputs:
        metric_rows = [by_metric[name][input_path] for name in metric_names]
        ranks = [as_float(row["rank"], "rank") for row in metric_rows]
        percentiles = [
            as_float(row.get("rank_percentile", 0), "rank_percentile")
            for row in metric_rows
        ]
        base = metric_rows[0]
        item = {
            "checkpoint": args.checkpoint,
            "dataset": args.dataset,
            "metrics": "+".join(metric_names),
            "mean_rank": sum(ranks) / len(ranks),
            "mean_rank_percentile": sum(percentiles) / len(percentiles),
            "input_path": input_path,
            "target_path": base.get("target_path", ""),
            "output_path": base.get("output_path", ""),
        }
        for metric, row, rank in zip(metric_names, metric_rows, ranks):
            item["{}_rank".format(metric)] = rank
            item["{}_score".format(metric)] = as_float(
                row.get("score"), "{} score".format(metric)
            )
            item["{}_direction".format(metric)] = row.get("direction", "")
        combined.append(item)

    # Smaller rank and percentile are always better because each source
    # ranking has already accounted for higher-better/lower-better direction.
    combined.sort(
        key=lambda row: (
            row["mean_rank"],
            row["mean_rank_percentile"],
            row["input_path"],
        )
    )
    chosen = combined[: min(args.top_k, len(combined))]

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                "Output directory already exists. Use --overwrite: {}".format(
                    output_dir
                )
            )
        shutil.rmtree(output_dir)

    (output_dir / "hazy").mkdir(parents=True)
    (output_dir / "dehazed").mkdir(parents=True)
    has_any_gt = any(row.get("target_path") for row in chosen)
    if has_any_gt:
        (output_dir / "gt").mkdir(parents=True)

    manifest_rows = []
    for selection_rank, row in enumerate(chosen, 1):
        input_source = Path(row["input_path"])
        output_source = Path(row["output_path"])
        stem = safe_name(input_source.stem)
        unique = "{:04d}_{}".format(selection_rank, stem)

        hazy_destination = (
            output_dir / "hazy" / (unique + input_source.suffix.lower())
        )
        dehazed_destination = output_dir / "dehazed" / (unique + ".png")
        copy_or_link(input_source, hazy_destination, args.copy_mode)
        copy_or_link(output_source, dehazed_destination, args.copy_mode)

        gt_destination = ""
        target_path = row.get("target_path", "")
        if target_path:
            target_source = Path(target_path)
            gt_path = output_dir / "gt" / (
                unique + target_source.suffix.lower()
            )
            copy_or_link(target_source, gt_path, args.copy_mode)
            gt_destination = str(gt_path)

        manifest = dict(row)
        manifest.update({
            "selection_rank": selection_rank,
            "selected_hazy_path": str(hazy_destination),
            "selected_dehazed_path": str(dehazed_destination),
            "selected_gt_path": gt_destination,
        })
        manifest_rows.append(manifest)

    fieldnames = []
    for row in manifest_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    manifest_path = output_dir / "selection_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("=" * 72)
    print("Selection completed")
    print("Checkpoint:", args.checkpoint)
    print("Dataset:", args.dataset)
    print("Metrics:", ", ".join(metric_names))
    print("Requested top-k:", args.top_k)
    print("Selected:", len(chosen))
    print("Output:", output_dir)
    print("Manifest:", manifest_path)
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
