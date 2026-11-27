#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict checkpoint and forward-pass check for SSID CAB ablation."""

from __future__ import absolute_import, print_function

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def torch_load(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("ssid_cab_ablation_check_adapter", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import adapter: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    bundle_dir = Path(__file__).resolve().parent
    code_root = bundle_dir.parent

    parser = argparse.ArgumentParser(
        description="Check SSID CAB-ablation config, checkpoint and strict generator loading."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            code_root
            / "examples/output/training_runs/checkpoints/SSID_original_CAB_ablation/checkpoints/gen_00002381.pt"
        ),
    )
    parser.add_argument("--config", default=str(code_root / "configs/latest.yaml"))
    parser.add_argument("--adapter", default=str(bundle_dir / "ssid_cab_ablation_adapter.py"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-size", type=int, default=256)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    adapter_path = Path(args.adapter).expanduser().resolve()

    for path in (checkpoint_path, config_path, adapter_path):
        if not path.is_file():
            raise FileNotFoundError("Required file not found: {}".format(path))

    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from gcl.utils.gan_utils import get_config

    parameters = get_config(str(config_path))
    parameters.update(
        {
            "use_csam": False,
            "csam_hidden_channels": 24,
            "csam_gamma_init": 0.005,
            "csam_gamma_max": 0.08,
        }
    )

    module = load_adapter(adapter_path)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    model = module.SSIDCABAblationDehazer(parameters).to(device)

    checkpoint = torch_load(checkpoint_path)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("gen"), dict):
        raise RuntimeError("Expected checkpoint dictionary with a 'gen' state_dict.")

    result = model.gen.load_state_dict(checkpoint["gen"], strict=True)
    model.eval()

    print("SSID Code root:", code_root)
    print("Config:", config_path)
    print("Checkpoint:", checkpoint_path)
    print("Bytes:", checkpoint_path.stat().st_size)
    print("SHA256:", sha256(checkpoint_path))
    print("Generator tensors:", sum(torch.is_tensor(v) for v in checkpoint["gen"].values()))
    print("Generator values:", sum(v.numel() for v in checkpoint["gen"].values() if torch.is_tensor(v)))
    print("Strict generator load passed.")
    print("Missing keys:", len(result.missing_keys))
    print("Unexpected keys:", len(result.unexpected_keys))
    print("CSAM forward enabled:", model.use_csam)
    print("Inference path: Encoder -> Decoder -> Concat -> CAB -> Refine")

    if args.smoke_test:
        size = max(32, int(args.smoke_size))
        size += (8 - size % 8) % 8
        sample = torch.rand(1, 3, size, size, device=device) * 2.0 - 1.0
        with torch.no_grad():
            output = model.sample(sample)
        print("Smoke input:", tuple(sample.shape), float(sample.min()), float(sample.max()))
        print("Smoke output:", tuple(output.shape), float(output.min()), float(output.max()))
        if tuple(output.shape) != tuple(sample.shape):
            raise RuntimeError("Smoke-test output shape does not match input shape.")
        if not torch.isfinite(output).all():
            raise RuntimeError("Smoke-test output contains non-finite values.")
        print("SSID CAB-ablation smoke test passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
