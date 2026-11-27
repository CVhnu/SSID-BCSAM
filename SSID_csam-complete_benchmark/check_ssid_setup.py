#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the official SSID source layout and SSID.pt checkpoint."""
from __future__ import absolute_import, print_function

import argparse
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--code-root',
        default=str(Path(__file__).resolve().parents[1]),
        help='SSID Code directory containing gcl/, pretrained/, and model_original_ssid.py.',
    )
    parser.add_argument(
        '--checkpoint',
        default='pretrained/SSID.pt',
        help='Absolute checkpoint path or path relative to --code-root.',
    )
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--smoke-size', type=int, default=128)
    return parser.parse_args()


def resolve_path(value, base):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base) / path
    return path.resolve()


def load_adapter(adapter_path, code_root):
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location('ssid_benchmark_adapter', str(adapter_path))
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import adapter: {}'.format(adapter_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    args = parse_args()
    code_root = Path(args.code_root).expanduser().resolve()
    package_dir = Path(__file__).resolve().parent
    checkpoint_path = resolve_path(args.checkpoint, code_root)

    required = [
        code_root / 'gcl' / 'models' / 'gan.py',
        code_root / 'model_original_ssid.py',
        checkpoint_path,
        package_dir / 'ssid_model_adapter.py',
    ]
    print('=' * 78)
    print('SSID source/checkpoint check')
    print('=' * 78)
    for path in required:
        print('[{}] {}'.format('OK' if path.is_file() else 'MISSING', path))
    missing_files = [path for path in required if not path.is_file()]
    if missing_files:
        raise SystemExit('Required files are missing.')

    try:
        checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(checkpoint_path), map_location='cpu')

    if not isinstance(checkpoint, dict):
        raise RuntimeError('SSID checkpoint must be a dictionary.')
    if 'gen' not in checkpoint or not isinstance(checkpoint['gen'], dict):
        raise RuntimeError('SSID checkpoint does not contain checkpoint["gen"].')

    state = checkpoint['gen']
    tensor_entries = sum(1 for value in state.values() if torch.is_tensor(value))
    parameter_values = sum(value.numel() for value in state.values() if torch.is_tensor(value))
    print('\nCheckpoint:', checkpoint_path)
    print('Bytes:', checkpoint_path.stat().st_size)
    print('SHA256:', sha256_file(checkpoint_path))
    print('Top-level keys:', list(checkpoint.keys()))
    print('Generator state entries:', len(state))
    print('Tensor entries:', tensor_entries)
    print('Stored tensor values:', parameter_values)
    print('First keys:')
    for key in list(state.keys())[:12]:
        value = state[key]
        print('  - {} {}'.format(key, tuple(value.shape) if torch.is_tensor(value) else type(value).__name__))

    adapter_module = load_adapter(package_dir / 'ssid_model_adapter.py', code_root)
    model = adapter_module.SSIDInferenceModel()
    result = model.gen.load_state_dict(state, strict=True)
    print('\nStrict generator load passed.')
    print('Missing keys:', len(getattr(result, 'missing_keys', [])))
    print('Unexpected keys:', len(getattr(result, 'unexpected_keys', [])))

    if args.smoke_test:
        if args.device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but torch.cuda.is_available() is False.')
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
        size = max(16, int(args.smoke_size))
        size = size + ((8 - size % 8) % 8)
        model = model.to(device).eval()
        sample = torch.zeros(1, 3, size, size, device=device)
        with torch.inference_mode():
            output = model.sample(sample)
        print('\nSmoke input:', tuple(sample.shape), sample.dtype, device)
        print('Smoke output:', tuple(output.shape), output.dtype)
        print('Finite:', bool(torch.isfinite(output).all().item()))
        print('Output min/max:', float(output.min().item()), float(output.max().item()))
        if tuple(output.shape) != tuple(sample.shape):
            raise RuntimeError('Smoke-test output shape differs from input shape.')
        if not torch.isfinite(output).all():
            raise RuntimeError('Smoke-test output contains NaN/Inf.')
        print('Smoke test passed.')

    print('\nSSID setup check passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
