#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified native-resolution dehazing inference and PyIQA evaluation (no FID).

Features
--------
1. Loads one or more checkpoints from editable paths.
2. Supports replaceable model modules/classes through JSON configuration.
3. Runs dehazing on paired and unpaired real-haze datasets.
4. Paired datasets: configured PyIQA full-reference and no-reference metrics.
5. Unpaired datasets: configured PyIQA no-reference metrics on hazy/dehazed images.
6. Saves lossless PNG outputs, per-image CSV, summaries and failure logs.

The supplied configuration is set up for:
  - RRSHID real test set: paired
  - RICE1 real dataset: paired
  - Real-outdoor-UAV-remote-sensing-hazy-dataset: unpaired
  - RSSD300: unpaired

Run from any directory:
  python evaluate_dehazing_benchmarks.py \
      --config dehaze_benchmark_config.json \
      --stage all
"""

from __future__ import absolute_import, print_function

import argparse
import csv
import gc
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

DEFAULT_FR_METRICS = [
    "psnr", "ssim", "ms_ssim", "lpips", "dists", "fsim", "vif", "gmsd"
]

DEFAULT_NR_METRICS = [
    "niqe", "brisque", "musiq", "clipiqa", "topiq_nr"
]

# Exact dehazing-paper metric names are only used when the local PyIQA build
# actually provides one of these aliases. Generic metrics are never renamed as
# exact substitutes.
PAPER_METRIC_CANDIDATES = OrderedDict([
    ("dehiqa", ["dehiqa", "deh_iqa"]),
    ("frfsim", ["frfsim", "fr_fsim"]),
    ("vi", ["vi"]),
    ("ri", ["ri"]),
    ("fade", ["fade"]),
    ("fid", ["fid"]),
])

NORMALIZED_SUFFIXES = [
    "_dehazed", "-dehazed", "_dehaze", "-dehaze",
    "_output", "-output", "_out", "-out",
    "_pred", "-pred", "_prediction", "-prediction",
    "_fake_b", "-fake_b", "_fake", "-fake",
    "_restored", "-restored", "_result", "-result",
    "-inputs", "_inputs", "-input", "_input",
    "-hazy", "_hazy", "-foggy", "_foggy",
    "-targets", "_targets", "-target", "_target",
    "-clear", "_clear", "-clean", "_clean",
    "-gt", "_gt",
]


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Unified SSID inference and PyIQA benchmark evaluation.",
    )
    parser.add_argument("--config", required=True, help="JSON configuration path.")
    parser.add_argument(
        "--stage",
        choices=["all", "inference", "metrics"],
        default="all",
        help="Run inference, metrics, or both.",
    )
    parser.add_argument(
        "--only-checkpoints",
        nargs="*",
        default=None,
        help="Optional checkpoint labels to run.",
    )
    parser.add_argument(
        "--only-datasets",
        nargs="*",
        default=None,
        help="Optional dataset names to run.",
    )
    parser.add_argument("--resume", action="store_true", help="Reuse existing PNG outputs and metric CSV values.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing dehazed PNG outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths and print the planned evaluation only.")
    parser.add_argument("--max-images", type=int, default=-1, help="Global image limit per dataset; -1 means all.")
    parser.add_argument("--device", type=str, default="", help="Override device in JSON, e.g. cuda:0 or cpu.")
    return parser.parse_args()


def load_json(path):
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def expand_path(value, base=None):
    if value is None or str(value).strip() == "":
        return None
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute() and base is not None:
        path = Path(base) / path
    return path.resolve()


def first_existing(values, base, label, file_required=False):
    checked = []
    for value in values:
        path = expand_path(value, base)
        if path is None:
            continue
        checked.append(str(path))
        exists = path.is_file() if file_required else path.is_dir()
        if exists:
            return path
    kind = "file" if file_required else "directory"
    raise FileNotFoundError(
        "{} {} was not found. Checked:\n  {}".format(
            label, kind, "\n  ".join(checked) if checked else "(no candidates)"
        )
    )


def select_device(requested):
    requested = str(requested or "cuda").strip()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if requested.startswith("cuda"):
        print("[Device] CUDA requested but unavailable; using CPU.")
    return torch.device("cpu")


def is_image(path):
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def list_images(root, recursive=True):
    root = Path(root)
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(path for path in iterator if is_image(path))


def normalize_stem(stem, extra_suffixes=None):
    value = str(stem)
    suffixes = []
    for suffix in list(extra_suffixes or []) + list(NORMALIZED_SUFFIXES):
        suffix = str(suffix).lower()
        if suffix and suffix not in suffixes:
            suffixes.append(suffix)

    changed = True
    while changed:
        changed = False
        lower = value.lower()
        for suffix in suffixes:
            if lower.endswith(suffix):
                value = value[:-len(suffix)]
                changed = True
                break
    match = re.match(r"^(\d{5,})(?:_[0-9.]+){1,3}$", value)
    if match:
        value = match.group(1)
    return value.lower()


def build_image_index(root, recursive=True, pairing_suffixes=None):
    root = Path(root)
    relative = {}
    filename = {}
    stem = {}
    normalized = {}
    collisions = defaultdict(list)

    for path in list_images(root, recursive=recursive):
        rel = str(path.relative_to(root)).replace("\\", "/").lower()
        relative.setdefault(rel, path)
        filename.setdefault(path.name.lower(), path)
        stem.setdefault(path.stem.lower(), path)
        key = normalize_stem(path.stem, pairing_suffixes)
        if key in normalized and normalized[key] != path:
            collisions[key].append(str(path))
        else:
            normalized[key] = path

    return {
        "relative": relative,
        "filename": filename,
        "stem": stem,
        "normalized": normalized,
        "collisions": dict(collisions),
    }


def find_pair(
    input_path,
    input_root,
    target_index,
    pairing_mode="auto",
    pairing_suffixes=None,
):
    pairing_mode = str(pairing_mode or "auto").lower()
    if pairing_mode not in ("auto", "exact", "normalized_stem"):
        raise ValueError("Unsupported pairing_mode: {}".format(pairing_mode))

    if pairing_mode in ("auto", "exact"):
        rel = str(input_path.relative_to(input_root)).replace("\\", "/").lower()
        if rel in target_index["relative"]:
            return target_index["relative"][rel]
        if input_path.name.lower() in target_index["filename"]:
            return target_index["filename"][input_path.name.lower()]
        if input_path.stem.lower() in target_index["stem"]:
            return target_index["stem"][input_path.stem.lower()]
        if pairing_mode == "exact":
            return None

    key = normalize_stem(input_path.stem, pairing_suffixes)
    return target_index["normalized"].get(key)


def safe_label(value):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_") or "item"


def scalarize(value):
    if isinstance(value, (tuple, list)):
        values = [scalarize(item) for item in value]
        values = [item for item in values if item is not None]
        return float(np.mean(values)) if values else None
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu().item())
    array = np.asarray(value)
    if array.size == 0:
        return None
    return float(array.astype(np.float64).mean())


def safe_mean(values):
    cleaned = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except Exception:
            continue
        if math.isfinite(number):
            cleaned.append(number)
    return float(np.mean(cleaned)) if cleaned else None


def write_wide_csv(path, rows, fixed_fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = OrderedDict()
    for field in fixed_fields or []:
        fields[field] = None
    for row in rows:
        for field in row:
            fields[field] = None
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            output = {}
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    output[field] = "{:.8f}".format(value) if math.isfinite(value) else ""
                else:
                    output[field] = value
            writer.writerow(output)


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_metric_directions(path):
    directions = OrderedDict()
    for row in read_csv(path):
        metric = row.get("metric", "")
        if metric:
            directions[metric] = row.get("direction", "unknown")
    return directions


# -----------------------------------------------------------------------------
# Configuration resolution
# -----------------------------------------------------------------------------


def resolve_models(config, ssid_root, config_dir=None):
    models = config.get("models", {})
    if not models:
        raise ValueError("Configuration must define a non-empty 'models' object.")
    resolved = {}
    for name, spec in models.items():
        item = dict(spec)
        if item.get("module_file"):
            # Bundled evaluation models live beside this JSON file. Fall back
            # to SSID Code root for backward compatibility with older configs.
            module_path = expand_path(item["module_file"], config_dir or ssid_root)
            if not module_path.is_file() and config_dir is not None:
                module_path = expand_path(item["module_file"], ssid_root)
            item["module_file"] = str(module_path)
        if item.get("config_path"):
            item["config_path"] = str(expand_path(item["config_path"], ssid_root))
        resolved[name] = item
    return resolved


def resolve_checkpoints(config, ssid_root, models, only_labels=None):
    output = []
    for item in config.get("checkpoints", []):
        if not item.get("enabled", True):
            continue
        label = str(item["label"])
        if only_labels and label not in only_labels:
            continue
        model_name = item.get("model")
        if model_name not in models:
            raise KeyError("Checkpoint {} refers to unknown model {}".format(label, model_name))
        path_values = item.get("path_candidates") or [item.get("path")]
        path = first_existing(path_values, ssid_root, "checkpoint {}".format(label), file_required=True)
        output.append({
            "label": label,
            "path": path,
            "model": model_name,
            "notes": item.get("notes", ""),
        })
    if not output:
        raise RuntimeError("No enabled checkpoints were selected.")
    return output


def resolve_datasets(config, ssid_root, only_names=None, global_max=-1):
    output = []
    for item in config.get("datasets", []):
        if not item.get("enabled", True):
            continue
        name = str(item["name"])
        if only_names and name not in only_names:
            continue
        mode = str(item.get("mode", "paired")).lower()
        if mode not in ("paired", "unpaired"):
            raise ValueError("Dataset {} has invalid mode {}".format(name, mode))

        input_values = item.get("input_dir_candidates") or [item.get("input_dir")]
        input_dir = first_existing(input_values, ssid_root, "dataset {} input".format(name))

        target_dir = None
        if mode == "paired":
            target_values = item.get("target_dir_candidates") or [item.get("target_dir")]
            target_dir = first_existing(target_values, ssid_root, "dataset {} target".format(name))

        max_images = int(item.get("max_images", -1))
        if global_max > 0:
            max_images = global_max if max_images <= 0 else min(global_max, max_images)

        output.append({
            "name": name,
            "group": str(item.get("group", name)),
            "subset": str(item.get("subset", name)),
            "mode": mode,
            "input_dir": input_dir,
            "target_dir": target_dir,
            "recursive": bool(item.get("recursive", True)),
            "max_images": max_images,
            "pairing_mode": str(item.get("pairing_mode", "auto")),
            "pairing_suffixes": list(item.get("pairing_suffixes", [])),
        })
    if not output:
        raise RuntimeError("No enabled datasets were selected.")
    return output


# -----------------------------------------------------------------------------
# Model loading and inference
# -----------------------------------------------------------------------------


def import_module_from_spec(model_name, spec, ssid_root):
    if str(ssid_root) not in sys.path:
        sys.path.insert(0, str(ssid_root))

    module_file = spec.get("module_file")
    if module_file:
        module_path = Path(module_file)
        if not module_path.is_file():
            raise FileNotFoundError("Model module file not found: {}".format(module_path))
        unique_name = "dehaze_eval_{}_{}".format(safe_label(model_name), abs(hash(str(module_path))))
        module_spec = importlib.util.spec_from_file_location(unique_name, str(module_path))
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError("Cannot import model module file: {}".format(module_path))
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    module_name = spec.get("module")
    if not module_name:
        raise ValueError("Model {} must define module_file or module.".format(model_name))
    return importlib.import_module(module_name)


def load_hyperparameters(spec, ssid_root):
    config_path = spec.get("config_path")
    if not config_path:
        return {}
    if str(ssid_root) not in sys.path:
        sys.path.insert(0, str(ssid_root))
    from gcl.utils.gan_utils import get_config
    parameters = get_config(str(config_path))
    parameters.update(spec.get("config_overrides", {}))

    # Keep inference robust across YAML loaders/environments. In particular,
    # beta1 may be parsed as int (for example 0) while beta2 is float, which
    # torch.optim.Adam rejects when a training-style model constructor runs.
    float_keys = (
        "lr_g", "lr_d", "beta1", "beta2", "weight_decay",
        "csam_gamma_init", "csam_gamma_max",
        "csam_aux_w", "csam_color_w", "csam_luma_w",
    )
    for key in float_keys:
        if key in parameters and parameters[key] is not None:
            parameters[key] = float(parameters[key])

    int_keys = ("input_dim", "csam_hidden_channels")
    for key in int_keys:
        if key in parameters and parameters[key] is not None:
            parameters[key] = int(parameters[key])

    return parameters


def instantiate_model(model_name, spec, ssid_root, device):
    module = import_module_from_spec(model_name, spec, ssid_root)
    class_name = spec.get("class_name", "DehazeNet")
    model_class = getattr(module, class_name)
    constructor = str(spec.get("constructor", "config")).lower()

    if constructor == "config":
        hyperparameters = load_hyperparameters(spec, ssid_root)
        model = model_class(hyperparameters)
    elif constructor == "no_args":
        model = model_class()
    else:
        raise ValueError("Unsupported constructor mode: {}".format(constructor))

    return model.to(device)


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint is not a dictionary/state_dict.")

    for key in ("gen", "generator", "state_dict", "model", "netG", "G"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value:
            return value, key

    if checkpoint and all(isinstance(key, str) for key in checkpoint.keys()):
        tensor_values = [value for value in checkpoint.values() if torch.is_tensor(value)]
        if tensor_values:
            return checkpoint, "raw"

    raise RuntimeError("Unable to locate a state_dict in checkpoint.")


def strip_prefix(state_dict, prefix):
    if not prefix:
        return dict(state_dict)
    output = {}
    for key, value in state_dict.items():
        if key.startswith(prefix):
            output[key[len(prefix):]] = value
        else:
            output[key] = value
    return output


def choose_state_variant(state_dict, target_keys):
    prefixes = ["", "module.", "gen.", "module.gen.", "generator.", "module.generator."]
    variants = []
    for prefix in prefixes:
        candidate = strip_prefix(state_dict, prefix)
        overlap = len(set(candidate.keys()) & set(target_keys))
        variants.append((overlap, prefix, candidate))
    variants.sort(key=lambda item: item[0], reverse=True)
    return variants[0]


def load_checkpoint_into_model(model, checkpoint_path, model_spec, device):
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict, source_key = extract_state_dict(checkpoint)

    target_mode = str(model_spec.get("checkpoint_target", "auto")).lower()
    generator_attribute = model_spec.get("generator_attribute", "gen")

    if target_mode == "generator":
        target = getattr(model, generator_attribute)
        target_name = generator_attribute
    elif target_mode == "model":
        target = model
        target_name = "model"
    elif target_mode == "auto":
        generator = getattr(model, generator_attribute, None)
        model_overlap = len(set(state_dict.keys()) & set(model.state_dict().keys()))
        generator_overlap = 0
        if generator is not None:
            _, _, generator_candidate = choose_state_variant(state_dict, generator.state_dict().keys())
            generator_overlap = len(set(generator_candidate.keys()) & set(generator.state_dict().keys()))
        if generator is not None and generator_overlap >= model_overlap:
            target = generator
            target_name = generator_attribute
        else:
            target = model
            target_name = "model"
    else:
        raise ValueError("Invalid checkpoint_target: {}".format(target_mode))

    overlap, removed_prefix, candidate = choose_state_variant(state_dict, target.state_dict().keys())
    strict = bool(model_spec.get("strict_load", False))
    load_result = target.load_state_dict(candidate, strict=strict)

    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    print(
        "[Checkpoint] {} -> {} | source={} | stripped_prefix='{}' | overlap={} | missing={} | unexpected={}".format(
            checkpoint_path, target_name, source_key, removed_prefix, overlap, len(missing), len(unexpected)
        )
    )
    if missing:
        print("  Missing first keys:", missing[:10])
    if unexpected:
        print("  Unexpected first keys:", unexpected[:10])
    if overlap == 0:
        raise RuntimeError("Checkpoint has zero matching keys for target {}.".format(target_name))

    model.eval()
    return model


def parse_inference_size(value):
    if value in (None, 0, "0", "", False):
        return None
    if isinstance(value, int):
        return (int(value), int(value))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError("inference_size must be 0, integer, or [height, width].")


def resize_pil(image, size_hw):
    if size_hw is None:
        return image
    height, width = size_hw
    if image.size != (width, height):
        image = image.resize((width, height), Image.BICUBIC)
    return image


def tensor_from_hazy(image):
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    return tensor.unsqueeze(0)


def pad_to_multiple(tensor, multiple):
    multiple = int(multiple or 1)
    if multiple <= 1:
        return tensor, (0, 0)
    height, width = tensor.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0)
    mode = "reflect" if height > 1 and width > 1 else "replicate"
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode), (pad_h, pad_w)


def unwrap_model_output(output, output_key=""):
    if isinstance(output, dict):
        candidates = [output_key, "dehazed", "output", "pred", "prediction", "fake_B"]
        for key in candidates:
            if key and key in output:
                return output[key]
        raise RuntimeError("Model returned a dict without a recognized output key: {}".format(list(output)))
    if isinstance(output, (tuple, list)):
        if not output:
            raise RuntimeError("Model returned an empty tuple/list.")
        return output[0]
    return output


def run_model(model, model_spec, hazy_tensor):
    method_name = str(model_spec.get("inference_method", "sample"))
    method = getattr(model, method_name, None)
    if method is None:
        raise AttributeError("Model has no inference method '{}'".format(method_name))
    output = method(hazy_tensor)
    output = unwrap_model_output(output, model_spec.get("output_key", ""))
    if not torch.is_tensor(output):
        raise TypeError("Inference output is not a tensor: {}".format(type(output)))
    return output


def output_to_01(output, model_spec):
    output_range = str(model_spec.get("output_range", "minus1_1")).lower()
    if output_range in ("minus1_1", "-1_1", "normalized"):
        output = (output + 1.0) * 0.5
    elif output_range in ("zero_one", "0_1"):
        pass
    else:
        raise ValueError("Unsupported output_range: {}".format(output_range))
    return output.clamp(0.0, 1.0)


def output_relative_path(input_path, input_root):
    relative = input_path.relative_to(input_root)
    return relative.with_suffix(".png")


def prepare_dataset_records(dataset):
    input_paths = list_images(dataset["input_dir"], recursive=dataset["recursive"])
    if dataset["max_images"] > 0:
        input_paths = input_paths[:dataset["max_images"]]
    if not input_paths:
        raise RuntimeError("No images found in {}".format(dataset["input_dir"]))

    target_index = None
    if dataset["mode"] == "paired":
        target_index = build_image_index(
            dataset["target_dir"],
            recursive=dataset["recursive"],
            pairing_suffixes=dataset.get("pairing_suffixes", []),
        )

    records = []
    missing = []
    for input_path in input_paths:
        target_path = None
        if target_index is not None:
            target_path = find_pair(
                input_path,
                dataset["input_dir"],
                target_index,
                pairing_mode=dataset.get("pairing_mode", "auto"),
                pairing_suffixes=dataset.get("pairing_suffixes", []),
            )
            if target_path is None:
                missing.append(str(input_path.relative_to(dataset["input_dir"])))
                continue
        records.append((input_path, target_path))

    if dataset["mode"] == "paired" and not records:
        raise RuntimeError("No paired images found for dataset {}".format(dataset["name"]))
    if missing:
        print("[Pairing:{}] missing targets={} first={}".format(dataset["name"], len(missing), missing[0]))
    return records, missing


def run_inference(config, ssid_root, output_root, models, checkpoints, datasets, device, args):
    inference_cfg = config.get("inference", {})
    preserve_input_size = bool(inference_cfg.get("preserve_input_size", True))
    if preserve_input_size:
        size_hw = None
        print("[Inference] preserve_input_size=true: input images are not resized.")
    else:
        size_hw = parse_inference_size(inference_cfg.get("inference_size", 256))
    pad_multiple = int(inference_cfg.get("pad_multiple", 8))
    use_amp = bool(inference_cfg.get("use_amp", False)) and device.type == "cuda"
    progress_every = max(1, int(inference_cfg.get("progress_every", 25)))

    manifest_path = output_root / "manifests" / "inference_manifest.csv"
    existing_rows = read_csv(manifest_path) if args.resume else []
    existing_lookup = {
        (row.get("checkpoint", ""), row.get("dataset", ""), row.get("input_path", "")): row
        for row in existing_rows
    }
    rows = list(existing_rows)

    dataset_records = {}
    for dataset in datasets:
        dataset_records[dataset["name"]] = prepare_dataset_records(dataset)[0]

    for checkpoint in checkpoints:
        model_spec = models[checkpoint["model"]]
        print("\n" + "=" * 88)
        print("[Inference] checkpoint={} model={} path={}".format(
            checkpoint["label"], checkpoint["model"], checkpoint["path"]
        ))
        print("=" * 88)

        model = instantiate_model(checkpoint["model"], model_spec, ssid_root, device)
        model = load_checkpoint_into_model(model, checkpoint["path"], model_spec, device)

        for dataset in datasets:
            records = dataset_records[dataset["name"]]
            image_root = output_root / "dehazed" / safe_label(checkpoint["label"]) / safe_label(dataset["name"])
            image_root.mkdir(parents=True, exist_ok=True)
            print("[Dataset:{}] mode={} images={} output={}".format(
                dataset["name"], dataset["mode"], len(records), image_root
            ))

            for index, (input_path, target_path) in enumerate(records, 1):
                relative_output = output_relative_path(input_path, dataset["input_dir"])
                output_path = image_root / relative_output
                output_path.parent.mkdir(parents=True, exist_ok=True)

                lookup_key = (checkpoint["label"], dataset["name"], str(input_path))
                should_skip = (
                    args.resume
                    and not args.overwrite
                    and output_path.is_file()
                    and lookup_key in existing_lookup
                )

                if not should_skip:
                    with Image.open(input_path) as source:
                        hazy_image = source.convert("RGB")
                    original_size = hazy_image.size
                    hazy_image = resize_pil(hazy_image, size_hw)
                    input_tensor = tensor_from_hazy(hazy_image).to(device)
                    padded, padding = pad_to_multiple(input_tensor, pad_multiple)

                    with torch.no_grad():
                        if use_amp:
                            with torch.cuda.amp.autocast():
                                output = run_model(model, model_spec, padded)
                        else:
                            output = run_model(model, model_spec, padded)

                    pad_h, pad_w = padding
                    if pad_h > 0:
                        output = output[..., :-pad_h, :]
                    if pad_w > 0:
                        output = output[..., :, :-pad_w]
                    output_01 = output_to_01(output, model_spec)

                    # Guarantee that every saved dehazed image has exactly the
                    # same spatial size as its original input image. Normally
                    # native-size inference plus pad/crop already provides this;
                    # interpolation is only a final safety fallback for models
                    # that return a slightly different feature-map size.
                    original_width, original_height = original_size
                    if output_01.shape[-2:] != (original_height, original_width):
                        output_01 = F.interpolate(
                            output_01,
                            size=(original_height, original_width),
                            mode="bilinear",
                            align_corners=False,
                        )

                    TF.to_pil_image(output_01.squeeze(0).detach().cpu()).save(
                        output_path,
                        format="PNG",
                    )

                    row = {
                        "checkpoint": checkpoint["label"],
                        "model": checkpoint["model"],
                        "checkpoint_path": str(checkpoint["path"]),
                        "dataset": dataset["name"],
                        "group": dataset["group"],
                        "subset": dataset["subset"],
                        "mode": dataset["mode"],
                        "input_path": str(input_path),
                        "target_path": str(target_path) if target_path else "",
                        "output_path": str(output_path),
                        "input_width": original_size[0],
                        "input_height": original_size[1],
                        "eval_width": output_01.shape[-1],
                        "eval_height": output_01.shape[-2],
                    }
                    if lookup_key in existing_lookup:
                        old = existing_lookup[lookup_key]
                        old.update(row)
                    else:
                        rows.append(row)
                        existing_lookup[lookup_key] = row

                if index % progress_every == 0 or index == len(records):
                    print("  processed {}/{}".format(index, len(records)))

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fixed = [
        "checkpoint", "model", "checkpoint_path", "dataset", "group", "subset", "mode",
        "input_path", "target_path", "output_path", "input_width", "input_height",
        "eval_width", "eval_height",
    ]
    write_wide_csv(manifest_path, rows, fixed)
    print("[Inference] manifest:", manifest_path)
    return rows


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------


def image_tensor_01(path, size_wh=None):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if size_wh is not None and image.size != size_wh:
        image = image.resize(size_wh, Image.BICUBIC)
    return TF.to_tensor(image).unsqueeze(0), image.size


def manual_psnr(pred, target, eps=1e-12):
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    value = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=eps))
    return float(value.mean().item())


def global_ssim_channel(first, second):
    first = first.astype(np.float64)
    second = second.astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mean_first = first.mean()
    mean_second = second.mean()
    var_first = ((first - mean_first) ** 2).mean()
    var_second = ((second - mean_second) ** 2).mean()
    covariance = ((first - mean_first) * (second - mean_second)).mean()
    numerator = (2.0 * mean_first * mean_second + c1) * (2.0 * covariance + c2)
    denominator = (mean_first ** 2 + mean_second ** 2 + c1) * (var_first + var_second + c2)
    return numerator / denominator


def manual_ssim(pred, target):
    pred_np = pred.detach().clamp(0.0, 1.0).cpu().squeeze(0).permute(1, 2, 0).numpy()
    target_np = target.detach().clamp(0.0, 1.0).cpu().squeeze(0).permute(1, 2, 0).numpy()
    try:
        from skimage.metrics import structural_similarity
        try:
            return float(structural_similarity(target_np, pred_np, channel_axis=2, data_range=1.0))
        except TypeError:
            return float(structural_similarity(target_np, pred_np, multichannel=True, data_range=1.0))
    except Exception:
        return float(np.mean([
            global_ssim_channel(pred_np[:, :, channel], target_np[:, :, channel])
            for channel in range(3)
        ]))


def metric_direction(metric, fallback="unknown"):
    lower_better = getattr(metric, "lower_better", None)
    if lower_better is None:
        return fallback
    return "lower_better" if bool(lower_better) else "higher_better"


def load_pyiqa(iqa_root):
    if str(iqa_root) not in sys.path:
        sys.path.insert(0, str(iqa_root))
    try:
        import pyiqa
    except Exception as exc:
        raise RuntimeError(
            "Failed to import pyiqa from {}. Install it with:\n"
            "  cd {} && python -m pip install -e .\n"
            "Original error: {}".format(iqa_root, iqa_root, exc)
        )
    return pyiqa


def resolve_metric_names(pyiqa, metrics_cfg):
    available = {str(name).lower(): str(name) for name in pyiqa.list_models()}
    fr_requested = list(metrics_cfg.get("fr_metrics", DEFAULT_FR_METRICS))
    nr_requested = list(metrics_cfg.get("nr_metrics", DEFAULT_NR_METRICS))

    paper_rows = []
    if metrics_cfg.get("include_exact_paper_metrics_when_available", True):
        for canonical, candidates in PAPER_METRIC_CANDIDATES.items():
            matched = next((available[c.lower()] for c in candidates if c.lower() in available), None)
            paper_rows.append({
                "canonical": canonical,
                "candidates": "|".join(candidates),
                "matched": matched or "",
                "available": "yes" if matched else "no",
            })
            if matched:
                if canonical in ("dehiqa", "frfsim", "vi", "ri"):
                    fr_requested.append(matched)
                elif canonical == "fade":
                    nr_requested.append(matched)

    def resolve(requested):
        resolved = []
        missing = []
        seen = set()
        for name in requested:
            key = str(name).lower()
            if key in available:
                actual = available[key]
                if actual.lower() not in seen:
                    resolved.append(actual)
                    seen.add(actual.lower())
            else:
                missing.append(str(name))
        return resolved, missing

    fr, missing_fr = resolve(fr_requested)
    nr, missing_nr = resolve(nr_requested)
    fid = available.get("fid") if metrics_cfg.get("enable_fid", True) else None
    return fr, nr, fid, missing_fr, missing_nr, paper_rows


def metric_rows_from_manifest(manifest_rows, existing_rows=None):
    existing_lookup = {}
    output = []
    for row in existing_rows or []:
        key = (row.get("checkpoint", ""), row.get("dataset", ""), row.get("input_path", ""))
        existing_lookup[key] = row
        output.append(row)

    for manifest in manifest_rows:
        key = (manifest.get("checkpoint", ""), manifest.get("dataset", ""), manifest.get("input_path", ""))
        if key in existing_lookup:
            existing_lookup[key].update({k: v for k, v in manifest.items() if k not in existing_lookup[key] or not existing_lookup[key][k]})
        else:
            row = dict(manifest)
            existing_lookup[key] = row
            output.append(row)
    return output, existing_lookup


def column_complete(rows, column, predicate=None):
    selected = [row for row in rows if predicate is None or predicate(row)]
    return bool(selected) and all(row.get(column, "") not in ("", None) for row in selected)


def run_manual_paired_metrics(rows, device, force=False, progress_every=25):
    paired_rows = [row for row in rows if row.get("mode") == "paired" and row.get("target_path")]
    columns = ("fr__manual_psnr", "fr__manual_ssim")
    if not force and all(column_complete(paired_rows, column) for column in columns):
        print("[Metrics] manual PSNR/SSIM already complete.")
        return

    print("[Metrics] manual PSNR/SSIM on {} paired images".format(len(paired_rows)))
    for index, row in enumerate(paired_rows, 1):
        if not force and all(row.get(column, "") not in ("", None) for column in columns):
            continue
        pred, size = image_tensor_01(row["output_path"])
        target, _ = image_tensor_01(row["target_path"], size_wh=size)
        pred = pred.to(device)
        target = target.to(device)
        row[columns[0]] = manual_psnr(pred, target)
        row[columns[1]] = manual_ssim(pred, target)
        if index % progress_every == 0 or index == len(paired_rows):
            print("  processed {}/{}".format(index, len(paired_rows)))


def run_fr_metrics(rows, pyiqa, metric_names, device, directions, failures, force=False, progress_every=25):
    paired_rows = [row for row in rows if row.get("mode") == "paired" and row.get("target_path")]
    for metric_name in metric_names:
        column = "fr__pyiqa_{}".format(str(metric_name).lower())
        if not force and column_complete(paired_rows, column):
            print("[SKIP FR] {} already complete.".format(metric_name))
            continue

        print("[FR] {} on {} images".format(metric_name, len(paired_rows)))
        metric = None
        try:
            metric = pyiqa.create_metric(metric_name, device=device)
            metric.eval()
            directions[column] = metric_direction(metric)
            with torch.no_grad():
                for index, row in enumerate(paired_rows, 1):
                    if not force and row.get(column, "") not in ("", None):
                        continue
                    pred, size = image_tensor_01(row["output_path"])
                    target, _ = image_tensor_01(row["target_path"], size_wh=size)
                    value = metric(pred.to(device), target.to(device))
                    row[column] = scalarize(value)
                    if index % progress_every == 0 or index == len(paired_rows):
                        print("  processed {}/{}".format(index, len(paired_rows)))
        except Exception as exc:
            failures.append("[FR] {} failed: {}\n{}".format(metric_name, exc, traceback.format_exc()))
            print("  [FAIL]", exc)
        finally:
            if metric is not None:
                del metric
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def nr_source_for_domain(row, domain):
    if domain == "dehazed":
        return row.get("output_path")
    if domain == "hazy":
        return row.get("input_path")
    if domain == "gt":
        return row.get("target_path") if row.get("mode") == "paired" else None
    return None


def run_nr_metrics(rows, pyiqa, metric_names, device, directions, failures, domains, force=False, progress_every=25):
    for metric_name in metric_names:
        print("[NR] {}".format(metric_name))
        metric = None
        try:
            metric = pyiqa.create_metric(metric_name, device=device)
            metric.eval()
            direction = metric_direction(metric)
            with torch.no_grad():
                for domain in domains:
                    selected = [row for row in rows if nr_source_for_domain(row, domain)]
                    column = "nr_{}__pyiqa_{}".format(domain, str(metric_name).lower())
                    directions[column] = direction
                    if not force and column_complete(selected, column):
                        print("  [SKIP] domain {} complete.".format(domain))
                        continue
                    print("  domain={} images={}".format(domain, len(selected)))
                    for index, row in enumerate(selected, 1):
                        if not force and row.get(column, "") not in ("", None):
                            continue
                        source_path = nr_source_for_domain(row, domain)
                        with Image.open(row["output_path"]) as output_image:
                            size = output_image.size
                        tensor, _ = image_tensor_01(source_path, size_wh=size)
                        value = metric(tensor.to(device))
                        row[column] = scalarize(value)
                        if index % progress_every == 0 or index == len(selected):
                            print("    processed {}/{}".format(index, len(selected)))
        except Exception as exc:
            failures.append("[NR] {} failed: {}\n{}".format(metric_name, exc, traceback.format_exc()))
            print("  [FAIL]", exc)
        finally:
            if metric is not None:
                del metric
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def create_flat_collection(root, rows, field):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    for index, row in enumerate(rows):
        source = row.get(field)
        if not source:
            continue
        source = Path(source).resolve()
        target = root / "{:08d}{}".format(index, source.suffix.lower())
        try:
            target.symlink_to(source)
        except OSError:
            shutil.copy2(str(source), str(target))
        count += 1
    return count


def run_fid_metrics(rows, pyiqa, fid_name, device, failures):
    results = []
    if not fid_name:
        return results
    metric = None
    try:
        print("[Distribution] {}".format(fid_name))
        metric = pyiqa.create_metric(fid_name, device=device)
        grouped = defaultdict(list)
        for row in rows:
            if row.get("mode") == "paired" and row.get("target_path"):
                grouped[(row.get("checkpoint"), row.get("dataset"))].append(row)

        for (checkpoint, dataset), group_rows in sorted(grouped.items()):
            with tempfile.TemporaryDirectory(prefix="dehaze_fid_") as temporary:
                temporary = Path(temporary)
                output_dir = temporary / "dehazed"
                target_dir = temporary / "gt"
                num_output = create_flat_collection(output_dir, group_rows, "output_path")
                num_target = create_flat_collection(target_dir, group_rows, "target_path")
                print("  checkpoint={} dataset={} images={}".format(checkpoint, dataset, num_output))
                value = scalarize(metric(str(output_dir), str(target_dir)))
                results.append({
                    "checkpoint": checkpoint,
                    "dataset": dataset,
                    "metric": "pyiqa_fid",
                    "direction": "lower_better",
                    "num_dehazed": num_output,
                    "num_gt": num_target,
                    "value": value,
                })
    except Exception as exc:
        failures.append("[FID] failed: {}\n{}".format(exc, traceback.format_exc()))
        print("  [FAIL]", exc)
    finally:
        if metric is not None:
            del metric
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def add_nr_gain_columns(rows, directions):
    metric_suffixes = set()
    for column in directions:
        if column.startswith("nr_dehazed__"):
            metric_suffixes.add(column.split("__", 1)[1])

    for suffix in metric_suffixes:
        dehazed_column = "nr_dehazed__{}".format(suffix)
        hazy_column = "nr_hazy__{}".format(suffix)
        gain_column = "gain__{}".format(suffix)
        direction = directions.get(dehazed_column, "unknown")
        directions[gain_column] = "higher_better"
        for row in rows:
            if row.get(dehazed_column, "") in ("", None) or row.get(hazy_column, "") in ("", None):
                continue
            dehazed = float(row[dehazed_column])
            hazy = float(row[hazy_column])
            if direction == "lower_better":
                row[gain_column] = hazy - dehazed
            elif direction == "higher_better":
                row[gain_column] = dehazed - hazy


def summarize_metrics(rows, directions, output_dir):
    fixed = {
        "checkpoint", "model", "checkpoint_path", "dataset", "group", "subset", "mode",
        "input_path", "target_path", "output_path", "input_width", "input_height",
        "eval_width", "eval_height",
    }
    metric_columns = [
        column for column in directions
        if column not in fixed and any(row.get(column, "") not in ("", None) for row in rows)
    ]

    scopes = [
        ("dataset", lambda row: (row.get("checkpoint"), row.get("dataset"))),
        ("group", lambda row: (row.get("checkpoint"), row.get("group"))),
        ("checkpoint", lambda row: (row.get("checkpoint"), "all")),
    ]

    summary_rows = []
    for scope, key_fn in scopes:
        grouped = defaultdict(list)
        for row in rows:
            grouped[key_fn(row)].append(row)
        for (checkpoint, name), group_rows in sorted(grouped.items()):
            for column in metric_columns:
                mean = safe_mean([row.get(column) for row in group_rows])
                if mean is None:
                    continue
                summary_rows.append({
                    "scope": scope,
                    "checkpoint": checkpoint,
                    "name": name,
                    "mode": group_rows[0].get("mode", "mixed") if scope == "dataset" else "mixed",
                    "metric": column,
                    "direction": directions.get(column, "unknown"),
                    "num_values": sum(row.get(column, "") not in ("", None) for row in group_rows),
                    "mean": mean,
                })

    summary_path = output_dir / "summary_metrics.csv"
    write_wide_csv(
        summary_path,
        summary_rows,
        ["scope", "checkpoint", "name", "mode", "metric", "direction", "num_values", "mean"],
    )

    # Ranking is meaningful within the same dataset/group and metric only.
    ranking_rows = []
    ranking_groups = defaultdict(list)
    for row in summary_rows:
        if row["scope"] in ("dataset", "group"):
            ranking_groups[(row["scope"], row["name"], row["metric"], row["direction"])].append(row)

    for (scope, name, metric, direction), values in sorted(ranking_groups.items()):
        if direction == "higher_better":
            values = sorted(values, key=lambda item: float(item["mean"]), reverse=True)
        elif direction == "lower_better":
            values = sorted(values, key=lambda item: float(item["mean"]))
        else:
            values = sorted(values, key=lambda item: item["checkpoint"])
        for rank, item in enumerate(values, 1):
            ranking_rows.append({
                "scope": scope,
                "name": name,
                "metric": metric,
                "direction": direction,
                "checkpoint": item["checkpoint"],
                "mean": item["mean"],
                "rank": rank if direction != "unknown" else "",
                "is_best": "yes" if rank == 1 and direction != "unknown" else "no",
            })

    write_wide_csv(
        output_dir / "checkpoint_ranking.csv",
        ranking_rows,
        ["scope", "name", "metric", "direction", "checkpoint", "mean", "rank", "is_best"],
    )
    return summary_rows



# -----------------------------------------------------------------------------
# Per-image rankings
# -----------------------------------------------------------------------------


DEFAULT_IMAGE_RANKING_METRICS = OrderedDict([
    ("psnr", {
        "column": "fr__pyiqa_psnr",
        "direction": "higher_better",
        "paired_only": True,
    }),
    ("ssim", {
        "column": "fr__pyiqa_ssim",
        "direction": "higher_better",
        "paired_only": True,
    }),
    ("lpips", {
        "column": "fr__pyiqa_lpips",
        "direction": "lower_better",
        "paired_only": True,
    }),
    ("fsim", {
        "column": "fr__pyiqa_fsim",
        "direction": "higher_better",
        "paired_only": True,
    }),
    ("niqe", {
        "column": "nr_dehazed__pyiqa_niqe",
        "direction": "lower_better",
        "paired_only": False,
    }),
    ("brisque", {
        "column": "nr_dehazed__pyiqa_brisque",
        "direction": "lower_better",
        "paired_only": False,
    }),
    ("musiq", {
        "column": "nr_dehazed__pyiqa_musiq",
        "direction": "higher_better",
        "paired_only": False,
    }),
])


def finite_float(value):
    if value in ("", None):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def resolve_image_ranking_metrics(metrics_cfg):
    ranking_cfg = metrics_cfg.get("image_rankings", {})
    configured = ranking_cfg.get("metrics")
    if not configured:
        return OrderedDict(
            (name, dict(spec))
            for name, spec in DEFAULT_IMAGE_RANKING_METRICS.items()
        )

    resolved = OrderedDict()
    for name, spec in configured.items():
        item = dict(spec)
        if not item.get("column"):
            raise ValueError(
                "image_rankings metric '{}' must define a CSV column".format(name)
            )
        direction = item.get("direction", "unknown")
        if direction not in ("higher_better", "lower_better"):
            raise ValueError(
                "image_rankings metric '{}' has invalid direction '{}'".format(
                    name, direction
                )
            )
        item["paired_only"] = bool(item.get("paired_only", False))
        resolved[str(name).lower()] = item
    return resolved


def generate_per_image_rankings(rows, metrics_cfg, metrics_output):
    """Write one best-to-worst ranking for every metric/dataset/checkpoint.

    Full-reference rankings use dehazed-vs-GT scores. No-reference rankings
    use the dehazed image score, not the original hazy or GT score.

    RRSHID and Haze1k are excluded by default via their group names.
    """
    ranking_cfg = metrics_cfg.get("image_rankings", {})
    if not bool(ranking_cfg.get("enabled", True)):
        print("[Image rankings] disabled.")
        return []

    exclude_groups = {
        str(value).strip().lower()
        for value in ranking_cfg.get("exclude_groups", ["RRSHID", "Haze1k"])
    }
    exclude_datasets = {
        str(value).strip().lower()
        for value in ranking_cfg.get("exclude_datasets", [])
    }
    metric_specs = resolve_image_ranking_metrics(metrics_cfg)

    grouped = defaultdict(list)
    for row in rows:
        group = str(row.get("group", "")).strip().lower()
        dataset = str(row.get("dataset", "")).strip()
        if group in exclude_groups or dataset.lower() in exclude_datasets:
            continue
        grouped[(str(row.get("checkpoint", "")), dataset)].append(row)

    ranking_root = metrics_output / "rankings"
    ranking_root.mkdir(parents=True, exist_ok=True)
    combined_path = metrics_output / "image_rankings.csv"

    # Preserve rankings from checkpoint/dataset pairs not included in the
    # current invocation, which is useful when supplementing one dataset later.
    selected_keys = set(grouped.keys())
    combined_rows = []
    for old in read_csv(combined_path):
        key = (old.get("checkpoint", ""), old.get("dataset", ""))
        if key not in selected_keys:
            combined_rows.append(old)

    fixed_fields = [
        "checkpoint", "dataset", "group", "subset", "mode",
        "metric", "metric_column", "direction", "rank", "total",
        "score", "rank_percentile",
        "input_path", "target_path", "output_path",
        "input_width", "input_height", "eval_width", "eval_height",
    ]

    written_files = []
    for (checkpoint, dataset), dataset_rows in sorted(grouped.items()):
        dataset_dir = (
            ranking_root / safe_label(checkpoint) / safe_label(dataset)
        )
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for metric_name, spec in metric_specs.items():
            if spec.get("paired_only") and not any(
                row.get("mode") == "paired" and row.get("target_path")
                for row in dataset_rows
            ):
                continue

            metric_column = str(spec["column"])
            direction = str(spec["direction"])
            candidates = []
            for row in dataset_rows:
                score = finite_float(row.get(metric_column))
                if score is None:
                    continue
                if spec.get("paired_only") and (
                    row.get("mode") != "paired" or not row.get("target_path")
                ):
                    continue
                candidates.append((score, row))

            if not candidates:
                print(
                    "[Image rankings] skip checkpoint={} dataset={} metric={} "
                    "(no valid values in {})".format(
                        checkpoint, dataset, metric_name, metric_column
                    )
                )
                continue

            reverse = direction == "higher_better"
            candidates.sort(
                key=lambda item: (
                    -item[0] if reverse else item[0],
                    str(item[1].get("input_path", "")),
                )
            )
            total = len(candidates)
            metric_rows = []
            for rank, (score, row) in enumerate(candidates, 1):
                percentile = (
                    float(rank - 1) / float(total - 1)
                    if total > 1 else 0.0
                )
                ranked = {
                    "checkpoint": checkpoint,
                    "dataset": dataset,
                    "group": row.get("group", ""),
                    "subset": row.get("subset", ""),
                    "mode": row.get("mode", ""),
                    "metric": metric_name,
                    "metric_column": metric_column,
                    "direction": direction,
                    "rank": rank,
                    "total": total,
                    "score": score,
                    # 0 is best and 1 is worst.
                    "rank_percentile": percentile,
                    "input_path": row.get("input_path", ""),
                    "target_path": row.get("target_path", ""),
                    "output_path": row.get("output_path", ""),
                    "input_width": row.get("input_width", ""),
                    "input_height": row.get("input_height", ""),
                    "eval_width": row.get("eval_width", ""),
                    "eval_height": row.get("eval_height", ""),
                }
                metric_rows.append(ranked)
                combined_rows.append(ranked)

            ranking_path = dataset_dir / "{}_ranking.csv".format(
                safe_label(metric_name)
            )
            write_wide_csv(ranking_path, metric_rows, fixed_fields)
            written_files.append(ranking_path)

    combined_rows.sort(
        key=lambda row: (
            str(row.get("checkpoint", "")),
            str(row.get("dataset", "")),
            str(row.get("metric", "")),
            int(float(row.get("rank", 0) or 0)),
        )
    )
    write_wide_csv(combined_path, combined_rows, fixed_fields)

    print("[Image rankings] combined:", combined_path)
    print("[Image rankings] per-metric files:", ranking_root)
    print("[Image rankings] files written:", len(written_files))
    return combined_rows


def run_metrics(config, output_root, iqa_root, manifest_rows, device, args):
    metrics_cfg = config.get("metrics", {})
    metrics_output = output_root / "metrics"
    metrics_output.mkdir(parents=True, exist_ok=True)
    per_image_path = metrics_output / "per_image_metrics.csv"

    existing = read_csv(per_image_path) if args.resume else []
    rows, _ = metric_rows_from_manifest(manifest_rows, existing)
    progress_every = max(1, int(metrics_cfg.get("progress_every", 25)))
    force = bool(args.overwrite)

    directions = read_metric_directions(metrics_output / "metric_directions.csv") if args.resume else OrderedDict()
    failures = []

    # All requested IQA metrics, including PSNR and SSIM, are evaluated
    # through the local IQA-PyTorch/PyIQA installation.
    pyiqa = load_pyiqa(iqa_root)
    fr_names, nr_names, fid_name, missing_fr, missing_nr, paper_rows = resolve_metric_names(pyiqa, metrics_cfg)

    write_wide_csv(
        metrics_output / "paper_metric_availability.csv",
        paper_rows,
        ["canonical", "candidates", "matched", "available"],
    )

    if missing_fr:
        failures.append("Unavailable FR metrics: {}".format(", ".join(missing_fr)))
    if missing_nr:
        failures.append("Unavailable NR metrics: {}".format(", ".join(missing_nr)))

    print("[Metrics] FR:", ", ".join(fr_names) if fr_names else "(none)")
    print("[Metrics] NR:", ", ".join(nr_names) if nr_names else "(none)")
    if fid_name:
        failures.append("FID was unexpectedly resolved but is disabled for this benchmark.")
    print("[Metrics] FID: disabled by configuration")

    run_fr_metrics(
        rows, pyiqa, fr_names, device, directions, failures,
        force=force, progress_every=progress_every,
    )

    nr_domains = metrics_cfg.get("nr_domains", ["dehazed", "hazy", "gt"])
    run_nr_metrics(
        rows, pyiqa, nr_names, device, directions, failures, nr_domains,
        force=force, progress_every=progress_every,
    )

    add_nr_gain_columns(rows, directions)

    fixed = [
        "checkpoint", "model", "checkpoint_path", "dataset", "group", "subset", "mode",
        "input_path", "target_path", "output_path", "input_width", "input_height",
        "eval_width", "eval_height",
    ]
    write_wide_csv(per_image_path, rows, fixed)

    direction_rows = [
        {"metric": metric, "direction": direction}
        for metric, direction in directions.items()
    ]
    write_wide_csv(metrics_output / "metric_directions.csv", direction_rows, ["metric", "direction"])

    summarize_metrics(rows, directions, metrics_output)
    generate_per_image_rankings(rows, metrics_cfg, metrics_output)

    # FID is intentionally not evaluated in this benchmark.
    distribution_path = metrics_output / "distribution_metrics.csv"
    if distribution_path.exists():
        distribution_path.unlink()

    with (metrics_output / "skipped_or_failed_metrics.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n\n".join(failures) if failures else "No skipped or failed metrics.\n")

    print("[Metrics] per-image:", per_image_path)
    print("[Metrics] summary:", metrics_output / "summary_metrics.csv")
    print("[Metrics] checkpoint ranking:", metrics_output / "checkpoint_ranking.csv")
    print("[Metrics] image rankings:", metrics_output / "image_rankings.csv")
    print("[Metrics] failures:", metrics_output / "skipped_or_failed_metrics.txt")
    return rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def print_plan(ssid_root, iqa_root, output_root, checkpoints, datasets, models, device):
    print("=" * 88)
    print("Dehazing benchmark plan")
    print("=" * 88)
    print("SSID Code root:", ssid_root)
    print("IQA-PyTorch root:", iqa_root)
    print("Output root:", output_root)
    print("Device:", device)
    print("\nModels:")
    for name, spec in models.items():
        print("  - {}: module_file={} class={} method={}".format(
            name, spec.get("module_file", spec.get("module")),
            spec.get("class_name", "DehazeNet"), spec.get("inference_method", "sample")
        ))
    print("\nCheckpoints:")
    for checkpoint in checkpoints:
        print("  - {}: model={} path={}".format(checkpoint["label"], checkpoint["model"], checkpoint["path"]))
    print("\nDatasets:")
    for dataset in datasets:
        pairing_text = dataset.get("pairing_mode", "auto") if dataset["mode"] == "paired" else "n/a"
        print("  - {} [{}] pairing={} input={} target={}".format(
            dataset["name"], dataset["mode"], pairing_text,
            dataset["input_dir"], dataset["target_dir"] or "(none)"
        ))
    print("=" * 88)


def main():
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_json(config_path)

    paths_cfg = config.get("paths", {})
    ssid_root = expand_path(paths_cfg.get("ssid_code_root"), config_path.parent)
    iqa_root = expand_path(paths_cfg.get("iqa_pytorch_root"), config_path.parent)
    output_root = expand_path(paths_cfg.get("output_root", "examples/output/dehazing_benchmarks"), ssid_root)

    if not ssid_root or not ssid_root.is_dir():
        raise FileNotFoundError("SSID Code root not found: {}".format(ssid_root))
    if not iqa_root or not iqa_root.is_dir():
        raise FileNotFoundError("IQA-PyTorch root not found: {}".format(iqa_root))
    output_root.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device or config.get("runtime", {}).get("device", "cuda:0"))
    models = resolve_models(config, ssid_root, config_path.parent)
    checkpoints = resolve_checkpoints(config, ssid_root, models, set(args.only_checkpoints or []))
    datasets = resolve_datasets(config, ssid_root, set(args.only_datasets or []), args.max_images)

    print_plan(ssid_root, iqa_root, output_root, checkpoints, datasets, models, device)

    run_metadata = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config_path": str(config_path),
        "stage": args.stage,
        "resume": args.resume,
        "overwrite": args.overwrite,
        "device": str(device),
        "ssid_code_root": str(ssid_root),
        "iqa_pytorch_root": str(iqa_root),
        "output_root": str(output_root),
        "checkpoints": [{**item, "path": str(item["path"])} for item in checkpoints],
        "datasets": [
            {**item, "input_dir": str(item["input_dir"]), "target_dir": str(item["target_dir"]) if item["target_dir"] else ""}
            for item in datasets
        ],
    }
    with (output_root / "run_config_resolved.json").open("w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    if args.dry_run:
        print("Dry run completed; no inference or metrics were executed.")
        return 0

    manifest_path = output_root / "manifests" / "inference_manifest.csv"
    manifest_rows = []

    if args.stage in ("all", "inference"):
        manifest_rows = run_inference(
            config, ssid_root, output_root, models, checkpoints, datasets, device, args
        )

    if args.stage in ("all", "metrics"):
        if not manifest_rows:
            manifest_rows = read_csv(manifest_path)
        if not manifest_rows:
            raise RuntimeError(
                "No inference manifest found. Run --stage inference or --stage all first: {}".format(manifest_path)
            )
        selected_checkpoints = {item["label"] for item in checkpoints}
        selected_datasets = {item["name"] for item in datasets}
        manifest_rows = [
            row for row in manifest_rows
            if row.get("checkpoint") in selected_checkpoints and row.get("dataset") in selected_datasets
        ]
        run_metrics(config, output_root, iqa_root, manifest_rows, device, args)

    print("\nCompleted. Output root:", output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
