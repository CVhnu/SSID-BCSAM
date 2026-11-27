#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference-only adapter for the official SSID generator.

This module intentionally instantiates only ``AdaINGen``. It does not create
SSID's discriminator, VGG loss, optimizers, or schedulers, because those
components are unnecessary for dehazing inference and benchmark evaluation.
"""
from __future__ import absolute_import, print_function

import torch
import torch.nn as nn

from gcl.models.gan import AdaINGen


OFFICIAL_GENERATOR_CONFIG = {
    "activ": "lrelu",
    "dec": "basic",
    "dim": 16,
    "dropout": 0,
    "id_dim": 2048,
    "mlp_dim": 512,
    "mlp_norm": "none",
    "n_downsample": 3,
    "n_res": 4,
    "non_local": 0,
    "pad_type": "reflect",
    "tanh": False,
    "init": "kaiming",
}


class SSIDInferenceModel(nn.Module):
    """Official SSID inference path: encode -> decode -> CoordAtt -> refine."""

    def __init__(self):
        super(SSIDInferenceModel, self).__init__()
        self.gen = AdaINGen(
            input_dim=3,
            params=dict(OFFICIAL_GENERATOR_CONFIG),
            fp16=False,
        )

    def sample(self, pseudo_hazy):
        content = self.gen.encode(pseudo_hazy)
        coarse = self.gen.decode(content)
        attention_input = torch.cat((pseudo_hazy, coarse), dim=1)
        attended = self.gen.coordattention(attention_input)
        return self.gen.refine(attended)

    def forward(self, pseudo_hazy):
        return self.sample(pseudo_hazy)
