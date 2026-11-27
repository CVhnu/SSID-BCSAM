#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strictly validate all SSID+CSAM checkpoints before a long benchmark run."""
from __future__ import absolute_import, print_function

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-config', required=True)
    parser.add_argument('--only', nargs='*', default=None, help='Optional checkpoint labels.')
    return parser.parse_args()


def expand_path(value, base):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base) / path
    return path.resolve()


def import_module(path):
    spec = importlib.util.spec_from_file_location('csam_eval_model', str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import model module: {}'.format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise RuntimeError('Checkpoint is not a dictionary/state_dict.')
    for key in ('gen', 'generator', 'state_dict', 'model', 'netG', 'G'):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value:
            return value, key
    if checkpoint and all(isinstance(key, str) for key in checkpoint):
        if any(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint, 'raw'
    raise RuntimeError('Unable to locate generator state_dict.')


def strip_prefix(state_dict, prefix):
    if not prefix:
        return dict(state_dict)
    output = {}
    for key, value in state_dict.items():
        output[key[len(prefix):] if key.startswith(prefix) else key] = value
    return output


def choose_variant(state_dict, target_keys):
    prefixes = ('', 'module.', 'gen.', 'module.gen.', 'generator.', 'module.generator.')
    variants = []
    target_keys = set(target_keys)
    for prefix in prefixes:
        candidate = strip_prefix(state_dict, prefix)
        overlap = len(set(candidate) & target_keys)
        variants.append((overlap, prefix, candidate))
    variants.sort(key=lambda item: item[0], reverse=True)
    return variants[0]


def main():
    args = parse_args()
    config_path = Path(args.benchmark_config).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    code_root = expand_path(config['paths']['ssid_code_root'], config_path.parent)
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

    model_spec = config['models']['ssid_cab_csam']
    model_path = expand_path(model_spec['module_file'], config_path.parent)
    if not model_path.is_file():
        model_path = expand_path(model_spec['module_file'], code_root)
    yaml_path = expand_path(model_spec['config_path'], code_root)

    from gcl.utils.gan_utils import get_config
    hyperparameters = get_config(str(yaml_path))
    hyperparameters.update(model_spec.get('config_overrides', {}))
    for key in ('lr_g','lr_d','beta1','beta2','weight_decay','csam_gamma_init','csam_gamma_max','csam_aux_w','csam_color_w','csam_luma_w'):
        if key in hyperparameters and hyperparameters[key] is not None:
            hyperparameters[key] = float(hyperparameters[key])
    for key in ('input_dim','csam_hidden_channels'):
        if key in hyperparameters and hyperparameters[key] is not None:
            hyperparameters[key] = int(hyperparameters[key])

    module = import_module(model_path)
    model = module.DehazeNet(hyperparameters).cpu().eval()
    target = model.gen
    target_keys = target.state_dict().keys()

    selected = set(args.only or [])
    checkpoints = [item for item in config['checkpoints'] if item.get('enabled', True)]
    if selected:
        checkpoints = [item for item in checkpoints if item['label'] in selected]
    if not checkpoints:
        raise RuntimeError('No checkpoints selected.')

    failures = []
    print('Model module:', model_path)
    print('YAML config:', yaml_path)
    print('CSAM enabled:', bool(hyperparameters.get('use_csam', False)))
    print('CSAM hidden channels:', hyperparameters.get('csam_hidden_channels'))
    print('Checkpoints:', len(checkpoints))
    print('=' * 88)

    for index, item in enumerate(checkpoints, 1):
        checkpoint_path = expand_path(item['path'], code_root)
        try:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(str(checkpoint_path))
            try:
                checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
            except TypeError:
                checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
            state, source = extract_state_dict(checkpoint)
            overlap, prefix, candidate = choose_variant(state, target_keys)
            result = target.load_state_dict(candidate, strict=True)
            missing = list(getattr(result, 'missing_keys', []))
            unexpected = list(getattr(result, 'unexpected_keys', []))
            print('[{}/{}] PASS {} | source={} prefix={!r} overlap={} missing={} unexpected={}'.format(
                index, len(checkpoints), item['label'], source, prefix, overlap,
                len(missing), len(unexpected)))
        except Exception as exc:
            failures.append((item['label'], str(exc)))
            print('[{}/{}] FAIL {} | {}: {}'.format(
                index, len(checkpoints), item['label'], type(exc).__name__, exc))

    print('=' * 88)
    if failures:
        print('FAILED checkpoints: {}'.format(len(failures)))
        for label, error in failures:
            print('  - {}: {}'.format(label, error))
        return 1
    print('All checkpoints passed strict SSID+CSAM generator loading.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
