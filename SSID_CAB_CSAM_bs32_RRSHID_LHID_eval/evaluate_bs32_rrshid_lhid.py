#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSID CAB+CSAM: only PSNR / SSIM / FSIM on 5 paired TEST subsets.

This is the ONE entrypoint to run; it uses the user's original evaluator and
inference-only evalfix model bundled alongside this file, preserving the old
benchmark's pre/postprocessing, native-size inference, tiling and PyIQA metrics.

From SSID/Code:
    python -u SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py
    python -u SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
      --weights best=examples/output/training_runs/checkpoints/SSID_CAB_CSAM_h24_g005_bs32/checkpoints/gen_best_val_psnr.pt \
                another=examples/output/training_runs/checkpoints/ANOTHER/checkpoints/gen_best_val_psnr.pt \
      --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHT = (
    "examples/output/training_runs/checkpoints/"
    "SSID_CAB_CSAM_h24_g005_bs32/checkpoints/gen_best_val_psnr.pt"
)
DEFAULT_OUTPUT = (
    "examples/output/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM"
)
DATASET_DEFS = [
    ("RRSHID_thin", "RRSHID", "thin", "RRSHID/thin_fog/test"),
    ("RRSHID_moderate", "RRSHID", "moderate", "RRSHID/moderate_fog/test"),
    ("RRSHID_thick", "RRSHID", "thick", "RRSHID/thick_fog/test"),
    ("LHID_TestA", "LHID", "TestA", "LHID_paired_same_name/TestingSet/TestA"),
    ("LHID_TestB", "LHID", "TestB", "LHID_paired_same_name/TestingSet/TestB"),
]
METRIC_COLS = {"PSNR": "fr__pyiqa_psnr", "SSIM": "fr__pyiqa_ssim", "FSIM": "fr__pyiqa_fsim"}


def resolve(value: str, root: Path) -> Path:
    p = Path(value).expanduser()
    return (p if p.is_absolute() else root / p).resolve()


def safe_label(label: str) -> str:
    sanitized = re.sub(r"[^0-9A-Za-z_.-]+", "_", label).strip("_.")
    if not sanitized:
        raise ValueError("Empty/invalid checkpoint label: {!r}".format(label))
    return sanitized


def parse_weights(specs, root):
    result = []
    used_labels = set()
    for idx, spec in enumerate(specs):
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            p = Path(path)
            label = p.stem
            # Same generic basename (e.g. gen_best_val_psnr) is common.
            if label == "gen_best_val_psnr":
                label = p.parent.parent.name or "weight_{}".format(idx + 1)
        label = safe_label(label)
        if label in used_labels:
            raise ValueError("Duplicate weight label '{}'; use label=path for each checkpoint".format(label))
        path_obj = resolve(path, root)
        if not path_obj.is_file():
            raise FileNotFoundError("Checkpoint not found: {}".format(path_obj))
        used_labels.add(label)
        result.append({"label": label, "model": "ssid_cab_csam", "path": str(path_obj), "enabled": True})
    return result


def make_datasets(names):
    selected = set(names or [entry[0] for entry in DATASET_DEFS])
    valid = {entry[0] for entry in DATASET_DEFS}
    unknown = sorted(selected - valid)
    if unknown:
        raise ValueError("Unsupported datasets: {}; valid: {}".format(unknown, sorted(valid)))
    datasets = []
    for name, group, subset, relative in DATASET_DEFS:
        if name not in selected:
            continue
        base = "examples/input/" + relative
        if group == "RRSHID":
            target_candidates = [base + "/GT", base + "/gt", base + "/clear"]
        else:
            target_candidates = [base + "/clear"]
        datasets.append({
            "name": name,
            "group": group,
            "subset": subset,
            "mode": "paired",
            # Deliberately NO validation-set fallback. This is a TEST benchmark.
            "input_dir_candidates": [base + "/hazy"],
            "target_dir_candidates": target_candidates,
            "pairing_mode": "auto",
            "recursive": True,
            "max_images": -1,
            "enabled": True,
        })
    return datasets


def make_config(args, code_root, iqa_root, output_root, weights):
    return {
        "paths": {
            "ssid_code_root": str(code_root),
            "iqa_pytorch_root": str(iqa_root),
            "output_root": str(output_root),
        },
        "runtime": {"device": args.device},
        "models": {
            "ssid_cab_csam": {
                "module_file": str(HERE / "model_cab_csam_l1_evalfix.py"),
                "class_name": "DehazeNet",
                "constructor": "config",
                "config_path": "configs/latest.yaml",
                "config_overrides": {
                    "use_csam": True,
                    "csam_hidden_channels": 24,
                    "csam_gamma_init": 0.005,
                    "csam_gamma_max": 0.08,
                    "csam_aux_w": 0.5,
                    "csam_color_w": 0.5,
                    "csam_luma_w": 0.25,
                    "inference_only": True,
                },
                "inference_method": "sample",
                "input_range": "minus1_1",
                "output_range": "minus1_1",
                "checkpoint_target": "generator",
                "generator_attribute": "gen",
                "strict_load": True,
            }
        },
        "checkpoints": weights,
        "inference": {
            "inference_size": 0,
            "preserve_input_size": True,
            "pad_multiple": 8,
            "use_amp": False,
            "progress_every": 25,
            "tile_size": 512,
            "tile_overlap": 64,
            "tile_trigger_pixels": 1048576,
            "tile_min_size": 128,
            "auto_tile_on_oom": True,
            "force_tiled": False,
            "tile_progress": False,
        },
        "metrics": {
            # Exactly the same PyIQA metric implementations as the old evaluator.
            "fr_metrics": ["psnr", "ssim", "fsim"],
            "nr_metrics": [],
            "nr_domains": [],
            "include_exact_paper_metrics_when_available": False,
            "enable_fid": False,
            "progress_every": 25,
        },
        "datasets": make_datasets(args.only_datasets),
    }


def preflight_datasets(config, max_images):
    """Reuse the legacy evaluator's pairing logic, but forbid silent drops."""
    import importlib.util
    path = HERE / "evaluate_csam_benchmarks.py"
    spec = importlib.util.spec_from_file_location("legacy_csam_evaluator_for_pairing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = Path(config["paths"]["ssid_code_root"])
    datasets = module.resolve_datasets(config, root, global_max=max_images)
    for dataset in datasets:
        records, missing = module.prepare_dataset_records(dataset)
        index = module.build_image_index(dataset["target_dir"], recursive=True)
        if missing:
            raise RuntimeError(
                "{} has {} hazy images without a matching GT (first: {}). "
                "Fix the pairing before evaluating.".format(dataset["name"], len(missing), missing[0])
            )
        # Collisions need not be an error if exact names uniquely match, but flag them.
        if index["collisions"]:
            print("[Pairing warning] {} has {} normalized GT stem collisions; verify exact pairing.".format(
                dataset["name"], len(index["collisions"])))
        print("[Paired TEST] {:17s} {:5d} pairs | {} -> {}".format(
            dataset["name"], len(records), dataset["input_dir"], dataset["target_dir"]))
    return datasets


def check_resume_identity(output_root, weights, resume, overwrite):
    if not resume or overwrite:
        return
    previous = output_root / "run_config_resolved.json"
    if not previous.is_file():
        return
    meta = json.loads(previous.read_text(encoding="utf-8"))
    old = {str(item["label"]): Path(item["path"]).resolve() for item in meta.get("checkpoints", [])}
    for item in weights:
        label = item["label"]
        path = Path(item["path"]).resolve()
        if label in old and old[label] != path:
            raise RuntimeError(
                "Cannot --resume label '{}' from a DIFFERENT checkpoint. "
                "previous={} new={}. Use a fresh label or --overwrite.".format(
                    label, old[label], path
                )
            )


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _mean(rows, metric):
    values = [float(row[metric]) for row in rows]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite or missing values for {}".format(metric))
    return sum(values) / len(values)


def create_compact_report(output_root, selected_weights, selected_datasets, check_complete=True):
    """Create a convenient paper-facing CSV without mixing best checkpoints."""
    per_file = output_root / "metrics" / "per_image_metrics.csv"
    manifest_file = output_root / "manifests" / "inference_manifest.csv"
    if not per_file.is_file():
        raise FileNotFoundError("Metrics CSV missing: {}".format(per_file))
    if not manifest_file.is_file():
        raise FileNotFoundError("Inference manifest missing: {}".format(manifest_file))
    rows = read_csv(per_file)
    manifest = read_csv(manifest_file)
    allowed_datasets = {ds["name"] for ds in selected_datasets}
    allowed_labels = {w["label"] for w in selected_weights}
    expected = defaultdict(set)
    for row in manifest:
        if row["checkpoint"] in allowed_labels and row["dataset"] in allowed_datasets:
            expected[(row["checkpoint"], row["dataset"])].add(row["input_path"])
    grouped = defaultdict(list)
    for row in rows:
        key = (row.get("checkpoint"), row.get("dataset"))
        if key[0] not in allowed_labels or key[1] not in allowed_datasets:
            continue
        if row.get("input_path") not in expected[key]:
            continue
        grouped[key].append(row)
    failures = []
    report = []
    for checkpoint in selected_weights:
        label = checkpoint["label"]
        data_for_total = []
        for ds in selected_datasets:
            name = ds["name"]
            key = (label, name)
            group_rows = grouped.get(key, [])
            expected_inputs = expected.get(key, set())
            unique = {r["input_path"] for r in group_rows}
            if len(group_rows) != len(unique):
                failures.append("{} {}: duplicate per-image metric rows".format(label, name))
            if len(unique) != len(expected_inputs):
                failures.append("{} {}: {}/{} images have metric rows".format(
                    label, name, len(unique), len(expected_inputs)))
            for metric_name, column in METRIC_COLS.items():
                values = [r.get(column) for r in group_rows]
                if not expected_inputs or len(values) != len(expected_inputs) or any(v in (None, "") for v in values):
                    failures.append("{} {}: missing {} values".format(label, name, metric_name))
                else:
                    try:
                        _mean(group_rows, column)
                    except Exception as exc:
                        failures.append("{} {} {}: {}".format(label, name, metric_name, exc))
            if not group_rows:
                continue
            if all(r.get(col) not in (None, "") for r in group_rows for col in METRIC_COLS.values()):
                try:
                    record = {"checkpoint": label, "scope": "dataset", "name": name, "images": len(group_rows)}
                    record.update({name_m: _mean(group_rows, col) for name_m, col in METRIC_COLS.items()})
                    report.append(record)
                    data_for_total.extend(group_rows)
                except ValueError:
                    pass
        # Micro-average over actual images (same as legacy evaluator's group summary)
        if data_for_total:
            for group_name in ("RRSHID", "LHID", "ALL_5_SUBSETS"):
                selected = [r for r in data_for_total if
                            group_name == "ALL_5_SUBSETS" or
                            (r["dataset"].startswith(group_name + "_"))]
                if not selected:
                    continue
                record = {"checkpoint": label, "scope": "image_weighted", "name": group_name,
                          "images": len(selected)}
                record.update({m: _mean(selected, col) for m, col in METRIC_COLS.items()})
                report.append(record)
            # Macro: three RRSHID fog levels contribute equally (paper table style).
            rr = [r for r in report if r["checkpoint"] == label and r["scope"] == "dataset"
                  and r["name"] in ("RRSHID_thin", "RRSHID_moderate", "RRSHID_thick")]
            if len(rr) == 3:
                record = {"checkpoint": label, "scope": "equal_subset_mean", "name": "RRSHID_3_LEVELS",
                          "images": sum(r["images"] for r in rr)}
                record.update({m: sum(r[m] for r in rr) / 3 for m in METRIC_COLS})
                report.append(record)
    out = output_root / "metrics" / "PSNR_SSIM_FSIM_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["checkpoint", "scope", "name", "images", "PSNR", "SSIM", "FSIM"])
        writer.writeheader()
        for record in report:
            writer.writerow({k: ("{:.8f}".format(v) if isinstance(v, float) else v)
                             for k, v in record.items()})
    print("\n[Compact results]", out)
    for record in report:
        print("  {:21s} {:18s} {:20s} n={:<5d} PSNR={:.4f} SSIM={:.6f} FSIM={:.6f}".format(
            record["checkpoint"], record["scope"], record["name"],
            record["images"], record["PSNR"], record["SSIM"], record["FSIM"]))
    if failures and check_complete:
        raise RuntimeError("Incomplete / failed evaluation:\n  " + "\n  ".join(dict.fromkeys(failures)))
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run one or multiple CSAM generator checkpoints on RRSHID TEST and LHID TEST. Exactly PyIQA PSNR/SSIM/FSIM.",
    )
    parser.add_argument("--weights", nargs="+", metavar="[LABEL=]PATH", default=None,
                        help="One or more checkpoint files; LABEL=PATH is recommended for multiple.")
    parser.add_argument("--code-root", default=str(HERE.parent),
                        help="SSID/Code project root.")
    parser.add_argument("--iqa-root", default=None,
                        help="IQA-PyTorch installation root; default: sibling of SSID project.")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT,
                        help="Output folder (relative to SSID/Code unless absolute).")
    parser.add_argument("--device", default="cuda:0", help="CUDA or CPU.")
    parser.add_argument("--stage", choices=["all", "inference", "metrics"], default="all")
    parser.add_argument("--only-datasets", nargs="+", choices=[entry[0] for entry in DATASET_DEFS],
                        help="Optional subset of the five predefined TEST datasets.")
    parser.add_argument("--max-images", type=int, default=-1,
                        help="Debug subset: maximum images per dataset. -1 means all.")
    parser.add_argument("--resume", action="store_true", help="Reuse previous PNGs/metric values after interruption.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute PNGs and metrics even if already saved.")
    parser.add_argument("--check-only", action="store_true", help="Strictly test all checkpoint model loads, then exit.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths and print plan; no inference or metrics.")
    parser.add_argument("--write-config-only", action="store_true",
                        help="Generate a ready-to-review JSON config without importing PyTorch.")
    return parser.parse_args()


def main():
    args = parse_args()
    code_root = resolve(args.code_root, Path.cwd())
    if not code_root.is_dir():
        raise FileNotFoundError("SSID/Code does not exist: {}".format(code_root))
    iqa_root = (resolve(args.iqa_root, code_root) if args.iqa_root
                else (code_root.parent.parent / "IQA-PyTorch-main").resolve())
    if not args.write_config_only and not iqa_root.is_dir():
        raise FileNotFoundError("IQA-PyTorch-main does not exist: {}".format(iqa_root))
    output_root = resolve(args.output_root, code_root)
    input_specs = args.weights or ["full_bs32=" + DEFAULT_WEIGHT]
    weights = parse_weights(input_specs, code_root)
    if not (HERE / "model_cab_csam_l1_evalfix.py").is_file():
        raise FileNotFoundError("Bundled inference-only model missing")
    if not (HERE / "evaluate_csam_benchmarks.py").is_file():
        raise FileNotFoundError("Bundled original evaluator missing")

    config = make_config(args, code_root, iqa_root, output_root, weights)
    check_resume_identity(output_root, weights, args.resume, args.overwrite)
    output_root.mkdir(parents=True, exist_ok=True)
    config_file = output_root / "benchmark_config_psnr_ssim_fsim.json"
    config_file.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Config]", config_file)
    print("[Weights]", ", ".join(w["label"] for w in weights))
    print("[Datasets]", ", ".join(d["name"] for d in config["datasets"]))
    print("[Metrics] PyIQA: PSNR / SSIM / FSIM only (no NR metrics, no FID)")

    if args.write_config_only:
        return 0
    if args.stage in ("all", "inference") and not args.dry_run:
        preflight_datasets(config, args.max_images)

    if args.check_only:
        command = [sys.executable, "-u", str(HERE / "check_csam_checkpoints.py"),
                   "--benchmark-config", str(config_file)]
    else:
        command = [sys.executable, "-u", str(HERE / "evaluate_csam_benchmarks.py"),
                   "--config", str(config_file), "--stage", args.stage,
                   "--max-images", str(args.max_images), "--device", args.device]
        if args.resume:
            command.append("--resume")
        if args.overwrite:
            command.append("--overwrite")
        if args.dry_run:
            command.append("--dry-run")
    print("[Running]", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=str(code_root))
    if not args.check_only and not args.dry_run and args.stage in ("all", "metrics"):
        create_compact_report(output_root, weights, config["datasets"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\n[ERROR] {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        raise
