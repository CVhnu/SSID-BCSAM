#!/usr/bin/env python3
"""Evaluate the main SSID-BCSAM model on RRSHID and LHID test sets.

Only three paired full-reference metrics are supported:
PSNR, SSIM, and FSIM (implemented by PyIQA).

The script pairs hazy/GT images, runs native-resolution inference with the main
model in inference-only mode, optionally writes dehazed PNGs, and writes
per-image and per-dataset CSV summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.model_cab_csam_l1 import DehazeNet

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
METRIC_NAMES = ("psnr", "ssim", "fsim")
PAIRING_SUFFIXES = (
    "_dehazed", "-dehazed", "_dehaze", "-dehaze",
    "_output", "-output", "_out", "-out",
    "_pred", "-pred", "_prediction", "-prediction",
    "_result", "-result", "_restored", "-restored",
    "_hazy", "-hazy", "_foggy", "-foggy",
    "_target", "-target", "_inputs", "-inputs",
    "_input", "-input", "_gt", "-gt", "_clear", "-clear", "_clean", "-clean",
)

DEFAULT_CONFIG = {
    "weight": "weights/ssid_bcsam_final.pt",
    "iqa_root": "external/IQA-PyTorch",
    "data_root": "examples/input",
    "output_root": "outputs/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM",
    "model_config": "configs/latest.yaml",
    "device": "cuda:0",
    "metrics": ["psnr", "ssim", "fsim"],
    "datasets": [
        {
            "name": "RRSHID_thin",
            "hazy_dir": "RRSHID/thin_fog/test/hazy",
            "target_dirs": ["RRSHID/thin_fog/test/GT", "RRSHID/thin_fog/test/gt", "RRSHID/thin_fog/test/clear"],
        },
        {
            "name": "RRSHID_moderate",
            "hazy_dir": "RRSHID/moderate_fog/test/hazy",
            "target_dirs": ["RRSHID/moderate_fog/test/GT", "RRSHID/moderate_fog/test/gt", "RRSHID/moderate_fog/test/clear"],
        },
        {
            "name": "RRSHID_thick",
            "hazy_dir": "RRSHID/thick_fog/test/hazy",
            "target_dirs": ["RRSHID/thick_fog/test/GT", "RRSHID/thick_fog/test/gt", "RRSHID/thick_fog/test/clear"],
        },
        {
            "name": "LHID_TestA",
            "hazy_dir": "LHID_paired_same_name/TestingSet/TestA/hazy",
            "target_dirs": ["LHID_paired_same_name/TestingSet/TestA/clear"],
        },
        {
            "name": "LHID_TestB",
            "hazy_dir": "LHID_paired_same_name/TestingSet/TestB/hazy",
            "target_dirs": ["LHID_paired_same_name/TestingSet/TestB/clear"],
        },
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="SSID-BCSAM PSNR/SSIM/FSIM evaluation.",
    )
    parser.add_argument("--weight", default=None, help="Checkpoint path; overrides the built-in default.")
    parser.add_argument("--iqa-root", default=None, help="IQA-PyTorch root; overrides the built-in default.")
    parser.add_argument("--data-root", default=None, help="Dataset root; overrides the built-in default.")
    parser.add_argument("--output-root", default=None, help="Output root; overrides the built-in default.")
    parser.add_argument("--device", default=None, help="cuda:0, cuda, or cpu.")
    parser.add_argument("--stage", choices=("all", "inference", "metrics"), default="all")
    parser.add_argument("--only-datasets", nargs="+", default=None, help="Subset of configured datasets.")
    parser.add_argument("--max-images", type=int, default=-1, help="Max images per dataset; -1 means all.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing dehazed PNGs.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing dehazed PNGs.")
    parser.add_argument("--check-only", action="store_true", help="Load the checkpoint strictly and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved plan without inference or metrics.")
    return parser.parse_args()


def resolve_path(value: str | Path, base: Path = REPO_ROOT) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def normalize_stem(stem: str) -> str:
    value = stem.lower()
    changed = True
    while changed:
        changed = False
        for suffix in PAIRING_SUFFIXES:
            if value.endswith(suffix):
                value = value[: -len(suffix)]
                changed = True
                break
    match = re.match(r"^(\d{5,})(?:_[0-9.]+){1,3}$", value)
    if match:
        value = match.group(1)
    return value


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def image_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in list_images(root):
        key = normalize_stem(path.stem)
        if key in index:
            raise RuntimeError(f"Duplicate target stem '{key}': {index[key]} and {path}")
        index[key] = path
    return index


def build_dataset_pairs(dataset: dict, data_root: Path, max_images: int) -> list[tuple[Path, Path]]:
    hazy_root = resolve_path(dataset["hazy_dir"], data_root)
    if not hazy_root.is_dir():
        raise FileNotFoundError(f"Hazy directory not found: {hazy_root}")
    target_root = None
    checked = []
    for candidate in dataset["target_dirs"]:
        path = resolve_path(candidate, data_root)
        checked.append(str(path))
        if path.is_dir():
            target_root = path
            break
    if target_root is None:
        raise FileNotFoundError("Target directory not found. Checked:\n  " + "\n  ".join(checked))

    targets = image_index(target_root)
    pairs = []
    missing = []
    for hazy in list_images(hazy_root):
        target = targets.get(normalize_stem(hazy.stem))
        if target is None:
            missing.append(hazy)
        else:
            pairs.append((hazy, target))
    if missing:
        preview = "\n  ".join(str(path) for path in missing[:10])
        raise RuntimeError(f"{dataset['name']}: {len(missing)} hazy images have no GT. First:\n  {preview}")

    if max_images > 0:
        pairs = pairs[:max_images]
    if not pairs:
        raise RuntimeError(f"{dataset['name']}: no paired images found")
    return pairs


def select_device(requested: str) -> torch.device:
    requested = (requested or "cuda:0").strip()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[Device] CUDA unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def build_model(model_config: Path, device: torch.device) -> DehazeNet:
    hyperparameters = yaml.safe_load(model_config.read_text(encoding="utf-8"))
    hyperparameters.update({
        "use_csam": True,
        "csam_hidden_channels": 24,
        "csam_gamma_init": 0.005,
        "csam_gamma_max": 0.08,
        "csam_aux_w": 0.5,
        "csam_color_w": 0.5,
        "csam_luma_w": 0.25,
        "inference_only": True,
    })
    return DehazeNet(hyperparameters).to(device).eval()


def load_checkpoint(model: DehazeNet, checkpoint_path: Path) -> None:
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")

    state = checkpoint
    source = "raw"
    if isinstance(checkpoint, dict):
        for key in ("gen", "generator", "state_dict", "model", "netG", "G"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value:
                state, source = value, key
                break

    if not isinstance(state, dict) or not any(torch.is_tensor(v) for v in state.values()):
        raise RuntimeError(f"Cannot locate a generator state_dict in {checkpoint_path}")

    target_keys = set(model.gen.state_dict().keys())
    candidates = []
    for prefix in ("", "module.", "gen.", "module.gen.", "generator.", "module.generator."):
        candidate = {
            (key[len(prefix):] if key.startswith(prefix) else key): value
            for key, value in state.items()
        }
        overlap = len(set(candidate) & target_keys)
        candidates.append((overlap, prefix, candidate))
    overlap, prefix, candidate = max(candidates, key=lambda item: item[0])
    result = model.gen.load_state_dict(candidate, strict=True)
    print(
        f"[Checkpoint] {checkpoint_path} | source={source} | prefix={prefix!r} | "
        f"overlap={overlap} | missing={len(result.missing_keys)} | "
        f"unexpected={len(result.unexpected_keys)}"
    )
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("Checkpoint did not match the generator exactly")
    model.eval()


def dehaze_image(model: DehazeNet, image_path: Path, device: torch.device) -> Image.Image:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    tensor = TF.to_tensor(image).unsqueeze(0)
    tensor = TF.normalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    pad_h = (-height) % 8
    pad_w = (-width) % 8
    mode = "reflect" if height > 1 and width > 1 else "replicate"
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode).to(device)
    with torch.inference_mode():
        output = model.sample(tensor)
    output = output[:, :, :height, :width]
    output = (output.clamp(-1.0, 1.0) + 1.0) * 0.5
    return TF.to_pil_image(output[0].detach().cpu())


def output_path_for(output_root: Path, dataset: str, hazy_root: Path, hazy: Path) -> Path:
    relative = hazy.relative_to(hazy_root).with_suffix(".png")
    return output_root / "dehazed" / dataset / relative


def write_csv(path: Path, rows: list[dict], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_tensor_01(path: Path, size: tuple[int, int] | None = None, device: torch.device | None = None):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.BICUBIC)
    tensor = TF.to_tensor(image).unsqueeze(0)
    return tensor.to(device) if device is not None else tensor


def load_pyiqa(iqa_root: Path | None):
    if iqa_root is not None and iqa_root.is_dir():
        sys.path.insert(0, str(iqa_root))
    try:
        import pyiqa
    except Exception as exc:
        raise RuntimeError(
            "PyIQA is required for PSNR/SSIM/FSIM. Install it or pass "
            f"--iqa-root /path/to/IQA-PyTorch. Original error: {exc}"
        ) from exc
    return pyiqa


def evaluate_metrics(rows: list[dict], device: torch.device, iqa_root: Path | None, metrics: list[str], output_root: Path):
    invalid = sorted(set(metrics) - set(METRIC_NAMES))
    if invalid:
        raise ValueError(f"Only PSNR/SSIM/FSIM are supported; invalid metrics: {invalid}")
    pyiqa = load_pyiqa(iqa_root)
    metric_objects = {}
    for name in metrics:
        metric = pyiqa.create_metric(name, device=device)
        metric.eval()
        metric_objects[name] = metric

    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            pred = load_tensor_01(Path(row["output"]), device=device)
            with Image.open(row["target"]) as source:
                target_size = source.size
            target = load_tensor_01(Path(row["target"]), size=target_size, device=device)
            if pred.shape[-2:] != target.shape[-2:]:
                target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
            for name, metric in metric_objects.items():
                row[name] = float(metric(pred, target).detach().cpu().item())
            if index % 25 == 0 or index == len(rows):
                print(f"[Metrics] processed {index}/{len(rows)}")

    fields = ["dataset", "input", "target", "output", *metrics]
    write_csv(output_root / "metrics" / "per_image_metrics.csv", rows, fields)

    summary = []
    datasets = sorted({row["dataset"] for row in rows})
    for dataset in datasets:
        subset = [row for row in rows if row["dataset"] == dataset]
        record = {"scope": "dataset", "name": dataset, "count": len(subset)}
        for name in metrics:
            record[name] = sum(float(row[name]) for row in subset) / len(subset)
        summary.append(record)
    overall = {"scope": "overall", "name": "all", "count": len(rows)}
    for name in metrics:
        overall[name] = sum(float(row[name]) for row in rows) / len(rows)
    summary.append(overall)
    write_csv(
        output_root / "metrics" / "summary_metrics.csv",
        summary,
        ["scope", "name", "count", *metrics],
    )
    return summary


def main() -> int:
    args = parse_args()
    config = DEFAULT_CONFIG
    data_root = resolve_path(args.data_root or config["data_root"])
    output_root = resolve_path(args.output_root or config["output_root"])
    weight = resolve_path(args.weight or config["weight"])
    iqa_root = resolve_path(args.iqa_root or config["iqa_root"])
    model_config = resolve_path(config["model_config"])
    device = select_device(args.device or config.get("device", "cuda:0"))
    metrics = list(config.get("metrics", METRIC_NAMES))
    invalid = sorted(set(metrics) - set(METRIC_NAMES))
    if invalid:
        raise ValueError(f"Only PSNR/SSIM/FSIM are supported; invalid metrics: {invalid}")

    datasets = list(config["datasets"])
    if args.only_datasets:
        selected = set(args.only_datasets)
        datasets = [item for item in datasets if item["name"] in selected]
        unknown = selected - {item["name"] for item in datasets}
        if unknown:
            raise ValueError(f"Unknown datasets: {sorted(unknown)}")

    print(f"[Weight] {weight}")
    print(f"[Data] {data_root}")
    print(f"[Output] {output_root}")
    print(f"[Metrics] {', '.join(metrics)}")
    print(f"[Device] {device}")

    if args.check_only:
        if not weight.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {weight}")
        if not model_config.is_file():
            raise FileNotFoundError(f"Model config not found: {model_config}")
        model = build_model(model_config, device)
        load_checkpoint(model, weight)
        print("[Check] PASS: checkpoint matches the main SSID-BCSAM generator.")
        return 0

    pairs_by_dataset = {}
    for dataset in datasets:
        pairs = build_dataset_pairs(dataset, data_root, args.max_images)
        pairs_by_dataset[dataset["name"]] = pairs
        print(f"[Dataset] {dataset['name']}: {len(pairs)} image pairs")

    if args.dry_run:
        return 0

    model = None
    if args.stage in ("all", "inference"):
        if not weight.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {weight}")
        if not model_config.is_file():
            raise FileNotFoundError(f"Model config not found: {model_config}")
        model = build_model(model_config, device)
        load_checkpoint(model, weight)

    output_root.mkdir(parents=True, exist_ok=True)
    run_config = {
        "weight": str(weight),
        "data_root": str(data_root),
        "output_root": str(output_root),
        "iqa_root": str(iqa_root),
        "model_config": str(model_config),
        "device": str(device),
        "datasets": [item["name"] for item in datasets],
        "metrics": metrics,
        "stage": args.stage,
    }
    (output_root / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    if args.stage in ("all", "inference"):
        for dataset in datasets:
            name = dataset["name"]
            hazy_root = resolve_path(dataset["hazy_dir"], data_root)
            for index, (hazy, target) in enumerate(pairs_by_dataset[name], 1):
                output = output_path_for(output_root, name, hazy_root, hazy)
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.is_file() and args.resume and not args.overwrite:
                    print(f"[Resume] {output}")
                else:
                    dehaze_image(model, hazy, device).save(output, format="PNG")
                rows.append({"dataset": name, "input": str(hazy), "target": str(target), "output": str(output)})
                if index % 25 == 0 or index == len(pairs_by_dataset[name]):
                    print(f"[Inference] {name}: {index}/{len(pairs_by_dataset[name])}")
        write_csv(output_root / "inference_manifest.csv", rows, ["dataset", "input", "target", "output"])
    else:
        for dataset in datasets:
            name = dataset["name"]
            hazy_root = resolve_path(dataset["hazy_dir"], data_root)
            for hazy, target in pairs_by_dataset[name]:
                output = output_path_for(output_root, name, hazy_root, hazy)
                if not output.is_file():
                    raise FileNotFoundError(f"Missing dehazed image for metrics: {output}")
                rows.append({"dataset": name, "input": str(hazy), "target": str(target), "output": str(output)})

    if args.stage in ("all", "metrics"):
        summary = evaluate_metrics(rows, device, iqa_root, metrics, output_root)
        print("\n[Summary]")
        for record in summary:
            values = " ".join(f"{name}={record[name]:.6f}" for name in metrics)
            print(f"  {record['scope']}:{record['name']} count={record['count']} {values}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
