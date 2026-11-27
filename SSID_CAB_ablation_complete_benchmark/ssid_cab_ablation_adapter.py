#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference-only adapter for the SSID + CAB ablation checkpoint.

The training checkpoint was produced with ``--no_csam``.  The checkpoint still
contains the frozen CSAM parameter tensors because the head is registered under
the generator, but inference must stop at the original CAB + Refine output.

Pipeline used here:
    hazy -> encoder -> decoder -> coarse RGB
         -> concat(hazy, coarse) -> CAB -> Refine -> dehazed RGB

Only the generator is constructed.  No discriminator, VGG loss, optimizer, or
scheduler is created, which keeps evaluation lightweight and deterministic.
"""

from __future__ import absolute_import, print_function

import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_adain_generator():
    """Load the exact AdaINGen implementation used by the SSID project."""
    try:
        from gcl.models.gan import AdaINGen
        return AdaINGen
    except Exception as first_error:
        # Fallback for projects that keep gan.py directly under SSID/Code.
        code_root = Path(__file__).resolve().parent.parent
        candidates = [
            code_root / "gan.py",
            code_root / "gcl" / "models" / "gan.py",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            spec = importlib.util.spec_from_file_location("ssid_eval_gan", str(path))
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.AdaINGen
        raise RuntimeError(
            "Cannot import AdaINGen from gcl.models.gan and no local gan.py was found. "
            "Original import error: {}".format(first_error)
        )


class CSAMColorCalibrationHead(nn.Module):
    """State-compatible CSAM head retained only for strict checkpoint loading.

    The ablation forward path never calls this module.  Its layout exactly
    matches the training model so that all ``csam_color_head.*`` checkpoint keys
    can be loaded with ``strict=True``.
    """

    def __init__(self, hidden_channels=24, gamma_max=0.08, gamma_init=0.005, eps=1e-6):
        super(CSAMColorCalibrationHead, self).__init__()
        hidden_channels = int(hidden_channels)
        gamma_max = float(gamma_max)
        gamma_init = float(gamma_init)
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if gamma_max <= 0.0:
            raise ValueError("gamma_max must be positive")
        if not 0.0 < gamma_init < gamma_max:
            raise ValueError("gamma_init must satisfy 0 < gamma_init < gamma_max")

        self.hidden_channels = hidden_channels
        self.gamma_max = gamma_max
        self.eps = float(eps)

        self.color_correction = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        self.feature_in = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1, bias=True)
        self.qk = nn.Conv2d(3, 2 * hidden_channels, kernel_size=1, bias=True)
        self.value = nn.Sequential(
            nn.GroupNorm(1, hidden_channels),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
        )
        self.local = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )
        self.proj = nn.Sequential(
            nn.GroupNorm(1, hidden_channels),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, kernel_size=1, bias=True),
        )

        init_ratio = gamma_init / gamma_max
        init_raw = math.log(init_ratio / (1.0 - init_ratio))
        self.gamma_raw = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))
        self.attn_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(self, base_image):
        # Implemented for completeness, but intentionally unused by the ablation.
        batch, _, height, width = base_image.shape
        pixels = height * width
        fake_image = self.color_correction(base_image)
        features = self.feature_in(base_image)
        query, key = torch.chunk(self.qk(fake_image), 2, dim=1)
        query = F.normalize(query.reshape(batch, self.hidden_channels, pixels), dim=-1)
        key = F.normalize(key.reshape(batch, self.hidden_channels, pixels), dim=-1)
        attention = torch.matmul(query, key.transpose(1, 2)) * self.attn_scale
        attention = torch.softmax(attention, dim=-1)
        value = self.value(features).reshape(batch, self.hidden_channels, pixels)
        global_context = torch.matmul(attention, value).reshape(
            batch, self.hidden_channels, height, width
        )
        local_context = self.local(features)
        residual_raw = self.proj(global_context + local_context)
        base_norm = base_image.flatten(1).norm(dim=1, keepdim=True)
        residual_norm = residual_raw.flatten(1).norm(dim=1, keepdim=True)
        norm_scale = torch.clamp(base_norm / (residual_norm + self.eps), max=1.0)
        residual = residual_raw * norm_scale.view(batch, 1, 1, 1)
        gamma = self.gamma_max * torch.sigmoid(self.gamma_raw)
        return base_image + gamma * residual, fake_image


class SSIDCABAblationDehazer(nn.Module):
    """Inference-only SSID generator with CSAM explicitly bypassed."""

    def __init__(self, hyperparameters):
        super(SSIDCABAblationDehazer, self).__init__()
        parameters = dict(hyperparameters)
        parameters["use_csam"] = False

        AdaINGen = _load_adain_generator()
        self.gen = AdaINGen(
            int(parameters["input_dim"]),
            parameters["gen"],
            fp16=False,
        )

        # Register the frozen head only to exactly match the saved generator keys.
        self.gen.csam_color_head = CSAMColorCalibrationHead(
            hidden_channels=int(parameters.get("csam_hidden_channels", 24)),
            gamma_max=float(parameters.get("csam_gamma_max", 0.08)),
            gamma_init=float(parameters.get("csam_gamma_init", 0.005)),
        )
        for parameter in self.gen.csam_color_head.parameters():
            parameter.requires_grad_(False)

        self.use_csam = False

    def sample(self, pseudo_hazy):
        """Run the exact ``--no_csam`` forward path used in the ablation."""
        encoded = self.gen.encode(pseudo_hazy)
        coarse = self.gen.decode(encoded)
        fusion_input = torch.cat((pseudo_hazy, coarse), dim=1)
        attention_feature = self.gen.coordattention(fusion_input)
        base_dehazed = self.gen.refine(attention_feature)
        return base_dehazed

    def forward(self, pseudo_hazy):
        return self.sample(pseudo_hazy)
