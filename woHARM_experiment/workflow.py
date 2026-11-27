#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-file workflow for the 5441-pair 'w/o HARM' ablation.

Put this folder in SSID/Code/. Existing data/, models/,
training/, style-bank JSONs and raw clear images must already be present.

  python woHARM_experiment/generate.py
  python woHARM_experiment/verify.py
  python woHARM_experiment/train.py
  python woHARM_experiment/run_all.py

No original project source or JSON is modified. The original JSON driver's
style sampler is temporarily wrapped inside this process so the three
post-synthesis HARM flags become False, with all original sampling completed.
"""

import argparse
import csv
import hashlib
import importlib.util
import os
import py_compile
import shlex
import subprocess
import sys
from pathlib import Path

FLAGS = ("dense_veil", "graydark", "detail_attenuation")
MAP_NAMES = ("t_map.png", "density_prior.png", "haze_density.png", "airlight_map.png", "local_tint_mask.png")
DEFAULT_ORIGINAL = "examples/output/RealStyleMixed_RRSHID_LHID_JSON_v1_5441_maps"
DEFAULT_ABLATED = "examples/output/RealStyleMixed_5441_woHARM"
DEFAULT_TRAIN_NAME = "SSID_CAB_CSAM_h24_g005_bs32_woHARM"
DEFAULTS = {
    "rrshid_thin_clear": "examples/input/RRSHID/thin_fog/train/clear",
    "rrshid_moderate_clear": "examples/input/RRSHID/moderate_fog/train/clear",
    "rrshid_thick_clear": "examples/input/RRSHID/thick_fog/train/clear",
    "lhid_clear": "examples/input/LHID/TrainingSet/clear",
    "style_bank_rrshid_thin": "style_bank_rrshid_thin",
    "style_bank_rrshid_moderate": "style_bank_rrshid_moderate",
    "style_bank_rrshid_thick": "style_bank_rrshid_thick",
    "style_json_uav": "style_bank_uav/lhid_0002083_from_uav_sam1_uniform_v2.json",
    "style_json_rssd300": "style_bank_rssd300/rssd300_005_grayblue_uniform_v2.json",
}
PAIR_COUNTS = {
    "n_rrshid_thin": 610,
    "n_rrshid_moderate": 1220,
    "n_rrshid_thick": 611,
    "n_lhid_uav": 1000,
    "n_lhid_rssd300": 1000,
    "extra_thin": 300,
    "extra_moderate": 100,
    "extra_thick": 300,
    "extra_uav": 150,
    "extra_rssd300": 150,
}
VAL_SETS = (
    "thin|./examples/input/RRSHID/thin_fog/val/hazy|./examples/input/RRSHID/thin_fog/val/GT|0;"
    "moderate|./examples/input/RRSHID/moderate_fog/val/hazy|./examples/input/RRSHID/moderate_fog/val/GT|0;"
    "thick|./examples/input/RRSHID/thick_fog/val/hazy|./examples/input/RRSHID/thick_fog/val/GT|0"
)


def fail(msg):
    raise RuntimeError(msg)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def load_module(path, label):
    spec = importlib.util.spec_from_file_location(label, str(path))
    if spec is None or spec.loader is None:
        fail(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_path(code_root, path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else code_root / p


def is_within(a, b):
    return a == b or b in a.parents


def make_generation_argv(opts, ablated):
    args = ["woHARM_experiment/generator_sources/make_realstyle_mixed_dataset_from_json.py"]
    for key in DEFAULTS:
        args.extend(["--" + key, getattr(opts, key)])
    args.extend(["--base_script", "woHARM_experiment/generator_sources/make_lhid_v24_multidomain_dataset_final.py"])
    args.extend(["--generator_py", "woHARM_experiment/generator_sources/aligned_dataset_rs_airlight_v23_graydark.py"])
    args.extend(["--out_root", str(ablated)])
    counts = dict(PAIR_COUNTS)
    if opts.tiny_test:
        counts = {k: (1 if k.startswith("n_") else 0) for k in counts}
    for key, value in counts.items():
        args.extend(["--" + key, str(value)])
    args.extend(["--output_size", str(opts.output_size)])
    args.extend(["--seed", str(opts.seed)])
    args.extend(["--device", opts.device, "--shuffle_all", "--save_maps"])
    return args


def generate(opts, code_root):
    output = resolve_path(code_root, opts.output_dir).resolve()
    original = resolve_path(code_root, opts.full_dir).resolve()
    if output == original or is_within(output, original) or is_within(original, output):
        fail("Original and ablation dataset directories must be separate and non-nested")
    if opts.tiny_test and str(opts.output_dir) == DEFAULT_ABLATED:
        fail("--tiny-test requires a separate --output-dir, to protect the 5441-pair location")
    if output.exists() and any(output.iterdir()):
        fail(f"Output already exists and is nonempty; refusing to overwrite: {output}")

    for key in DEFAULTS:
        path = resolve_path(code_root, getattr(opts, key))
        if not path.exists():
            fail(f"Input missing ({key}): {path}")
    for path in (
        "woHARM_experiment/generator_sources/make_realstyle_mixed_dataset_from_json.py",
        "woHARM_experiment/generator_sources/make_lhid_v24_multidomain_dataset_final.py",
        "woHARM_experiment/generator_sources/aligned_dataset_rs_airlight_v23_graydark.py",
    ):
        if not (code_root / path).is_file():
            fail(f"Required original source is missing: {code_root / path}")

    original_driver = load_module(
        code_root / "woHARM_experiment/generator_sources/make_realstyle_mixed_dataset_from_json.py",
        "mixed_json_driver_single_file_ablation",
    )
    standard_sampler = original_driver.sample_style_from_range

    def without_harm(fitted_range, seed):
        # Crucially, sample the FULL style *before* switching HARM off. This
        # consumes the same RNG draws and keeps all physical parameters aligned.
        style = standard_sampler(fitted_range, seed)
        style = dict(style)
        for key in FLAGS:
            style["harm_original_" + key] = bool(style[key])
            style[key] = False
        style["ablation"] = "no_harm"
        return style

    original_driver.sample_style_from_range = without_harm
    argv = make_generation_argv(opts, output)
    print("[generate] output:", output, flush=True)
    print("[generate] 3 disabled functions:", ", ".join(FLAGS), flush=True)
    print("[generate] bundled original generator sources and JSONs remain unmodified", flush=True)
    if opts.dry_run:
        print("[generate] parameters:", shlex.join(argv))
        return

    old_argv = sys.argv
    try:
        sys.argv = argv
        original_driver.main()
    finally:
        sys.argv = old_argv

    # Physical maps plus the original driver's metadata contain the full audit.
    expected = 5 if opts.tiny_test else 5441
    a_count = len(list((output / "trainA").glob("*.png")))
    b_count = len(list((output / "trainB").glob("*.png")))
    if (a_count, b_count) != (expected, expected):
        fail(f"Generation incomplete: trainA={a_count}, trainB={b_count}, expected={expected}")
    print(f"[generate] PASS: created {expected} aligned pairs at {output}")


def png_dict(path):
    if not path.is_dir():
        fail(f"Missing directory: {path}")
    return {p.name: p for p in path.glob("*.png")}


def load_rows(path):
    if not path.is_file():
        fail(f"Missing generation_summary.csv: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    result = {row["out_name"]: row for row in rows}
    if len(result) != len(rows):
        fail(f"Duplicate out_name in {path}")
    return result


def check_matching(actual, expected, label):
    if actual != expected:
        missing = sorted(expected - actual)[:3]
        extra = sorted(actual - expected)[:3]
        fail(f"{label}: different file sets; missing={missing}, extra={extra}")


def verify(opts, code_root):
    original = resolve_path(code_root, opts.full_dir).resolve()
    trial = resolve_path(code_root, opts.output_dir).resolve()
    count = opts.expected
    original_a, original_b = png_dict(original / "trainA"), png_dict(original / "trainB")
    trial_a, trial_b = png_dict(trial / "trainA"), png_dict(trial / "trainB")
    for name, files in (
        ("full trainA", original_a), ("full trainB", original_b),
        ("no_harm trainA", trial_a), ("no_harm trainB", trial_b),
    ):
        print(f"[verify] {name}: {len(files)} images")
        if len(files) != count:
            fail(f"{name}: expected {count}, got {len(files)}")
        zero = [key for key, path in files.items() if path.stat().st_size == 0]
        if zero:
            fail(f"{name} has zero-byte images: {zero[:3]}")
    check_matching(set(original_a), set(trial_a), "trainA")
    check_matching(set(original_b), set(trial_b), "trainB")
    check_matching(set(original_a), set(original_b), "full trainA/trainB")
    check_matching(set(trial_a), set(trial_b), "no_harm trainA/trainB")

    for filename in sorted(original_b):
        if file_hash(original_b[filename]) != file_hash(trial_b[filename]):
            fail(f"Paired clear image differs: {filename}")
    print("[verify] PASS: all clear images byte-identical")

    full_rows = load_rows(original / "generation_summary.csv")
    trial_rows = load_rows(trial / "generation_summary.csv")
    check_matching(set(full_rows), set(trial_rows), "generation_summary.csv")
    stable_fields = (
        "index", "out_name", "group", "source_domain", "clear_path", "style_idx",
        "style_json", "seed", "haze_level", "beta", "direction_id", "color_family",
        "tint_mode", "global_tint_mode", "local_tint_mode", "global_tint_scale",
        "local_tint_scale", "base_airlight_min", "base_airlight_max",
    )
    for filename, full_row in full_rows.items():
        new_row = trial_rows[filename]
        for key in stable_fields:
            if full_row.get(key) != new_row.get(key):
                fail(f"Unequal sample/style assignment: {filename}, field={key}, full={full_row.get(key)!r}, no_harm={new_row.get(key)!r}")
        for key in FLAGS:
            if str(new_row.get(key)).strip().lower() not in ("false", "0"):
                fail(f"HARM unexpectedly enabled: {filename} ({key})")
    print("[verify] PASS: original sample assignments, seeds, style settings match")
    print("[verify] PASS: all 3 post-processing switches are False")

    changed = 0
    for filename in sorted(original_a):
        if file_hash(original_a[filename]) != file_hash(trial_a[filename]):
            changed += 1
    print(f"[verify] changed hazy images: {changed}/{count}")
    if changed == 0:
        fail("No hazy images changed; HARM ablation may not have taken effect")

    full_maps, trial_maps = original / "maps", trial / "maps"
    if not full_maps.is_dir() or not trial_maps.is_dir():
        fail("Map directories missing: --save_maps data is required for strict verification")
    map_names = sorted(original_a)
    if opts.map_pairs > 0:
        map_names = map_names[:opts.map_pairs]
    map_checked = 0
    for filename in map_names:
        for base in MAP_NAMES:
            p1, p2 = full_maps / filename[:-4] / base, trial_maps / filename[:-4] / base
            if p1.exists() != p2.exists():
                fail(f"Missing or extra map: {filename[:-4]}/{base}")
            if p1.is_file():
                map_checked += 1
                if file_hash(p1) != file_hash(p2):
                    fail(f"Physical map differs: {filename[:-4]}/{base}. Check code/JSON/RNG consistency")
    if map_checked == 0:
        fail("No physical map images were checked")
    print(f"[verify] PASS: {map_checked} physical maps equal in {len(map_names)} selected samples")
    print("[verify] RESULT: PASS")


def make_train_cmd(opts):
    return [
        sys.executable, "-u", "training/train_cab_csam_l1_monitor.py",
        "--config", "./configs/latest.yaml",
        "--dataroot", str(opts.output_dir),
        "--name", opts.train_name,
        "--output_path", "./examples/output/training_runs",
        "--batchSize", str(opts.batch_size),
        "--nThreads", "16",
        "--loadSize", "256",
        "--resize_or_crop", "resize",
        "--epochs", str(opts.epochs),
        "--seed", str(opts.seed),
        "--use_csam", "--csam_hidden_channels", "24",
        "--csam_gamma_init", "0.005", "--csam_gamma_max", "0.08",
        "--csam_aux_w", "0.5", "--csam_color_w", "0.5", "--csam_luma_w", "0.25",
        "--enable_csam_monitor", "--csam_monitor_freq", "1",
        "--use_val", "--val_freq", "1", "--val_batchSize", "32",
        "--val_nThreads", "4", "--val_loadSize", "256",
        "--val_max_images", "0", "--val_save_images", "--val_visual_num", "8",
        "--val_save_detail_csv", "--save_best_val",
        "--val_sets", VAL_SETS,
    ]


def train(opts, code_root):
    if opts.dry_run:
        print("[train] Command:", shlex.join(make_train_cmd(opts)))
        return
    trial = resolve_path(code_root, opts.output_dir).resolve()
    a, b = png_dict(trial / "trainA"), png_dict(trial / "trainB")
    if len(a) != opts.expected or len(b) != opts.expected:
        fail(f"Dataset is not {opts.expected} pairs: trainA={len(a)}, trainB={len(b)}")
    if opts.tiny_test or opts.expected != 5441:
        fail("Do not train on test-sized data; expected must be 5441")
    run_dir = code_root / "examples/output/training_runs/checkpoints" / opts.train_name
    if run_dir.is_dir() and any(run_dir.iterdir()):
        fail(f"Existing training run directory is nonempty; refusing to overwrite: {run_dir}")
    for f in ("models/model_cab_csam_l1.py", "training/train_cab_csam_l1_monitor.py"):
        if not (code_root / f).is_file():
            fail(f"Missing network or training source: {code_root / f}")
        py_compile.compile(str(code_root / f), doraise=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(code_root), str(code_root / "models"), str(code_root / "training"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["CUDA_VISIBLE_DEVICES"] = opts.gpu
    cmd = make_train_cmd(opts)
    print("[train] dataset:", trial, flush=True)
    print("[train] command:", shlex.join(cmd), flush=True)
    print("[train] If ModuleNotFoundError occurs, fix imports in moved training/model files", flush=True)
    subprocess.run(cmd, cwd=str(code_root), env=env, check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate, verify and train the 5441-pair w/o HARM ablation using ONE file."
    )
    parser.add_argument("command", choices=["generate", "verify", "train", "all"])
    parser.add_argument("--full-dir", default=DEFAULT_ORIGINAL)
    parser.add_argument("--output-dir", default=DEFAULT_ABLATED)
    parser.add_argument("--train-name", default=DEFAULT_TRAIN_NAME)
    parser.add_argument("--gpu", default="0", help="GPU used by training (CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--device", default="cuda", help="Device used by generation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=12001)
    parser.add_argument("--output-size", type=int, default=256)
    parser.add_argument("--expected", type=int, default=5441)
    parser.add_argument("--map-pairs", type=int, default=100, help="0 checks all physical maps")
    parser.add_argument("--dry-run", action="store_true", help="Show parameters without generating/training")
    parser.add_argument("--tiny-test", action="store_true", help="Create 5 pairs only; must supply a separate --output-dir")
    for key, default in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), dest=key, default=default)
    return parser.parse_args()


def main():
    opts = parse_args()
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        if opts.command in ("generate", "all"):
            generate(opts, root)
        if opts.command in ("verify", "all") and not opts.dry_run:
            verify(opts, root)
        if opts.command in ("train", "all"):
            if opts.command == "train" and not opts.dry_run:
                verify(opts, root)
            if opts.command == "all" and opts.dry_run:
                print("[train] command:", shlex.join(make_train_cmd(opts)))
            else:
                train(opts, root)
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
