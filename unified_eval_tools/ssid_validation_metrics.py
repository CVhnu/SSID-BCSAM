#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PSNR/SSIM implementation copied from the SSID training validation logic.

All inputs must be torch tensors in [0, 1] with shape [N, 3, H, W].
The functions return one value per image, matching the training-time validator.
"""

from __future__ import print_function

import numpy as np
import torch


def tensor_batch_to_numpy_images(x):
    """Convert [N, C, H, W] tensor in [0, 1] to [N, H, W, C] NumPy."""
    x = x.detach().float().cpu().clamp(0.0, 1.0)
    return x.permute(0, 2, 3, 1).numpy()


def calc_batch_psnr(pred_01, target_01):
    """Per-image PSNR, identical to the SSID validation implementation."""
    pred = pred_01.detach().float().clamp(0.0, 1.0)
    target = target_01.detach().float().clamp(0.0, 1.0)

    if pred.shape != target.shape:
        raise ValueError("PSNR shape mismatch: pred={} target={}".format(tuple(pred.shape), tuple(target.shape)))

    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-12))
    return psnr.detach().cpu().numpy().tolist()


def calc_single_ssim_fallback(x, y):
    """Dependency-free global SSIM fallback used by the training validator."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    scores = []
    for channel in range(3):
        xc = x[:, :, channel]
        yc = y[:, :, channel]
        mux = xc.mean()
        muy = yc.mean()
        vx = ((xc - mux) ** 2).mean()
        vy = ((yc - muy) ** 2).mean()
        vxy = ((xc - mux) * (yc - muy)).mean()
        score = ((2 * mux * muy + c1) * (2 * vxy + c2)) / (
            (mux ** 2 + muy ** 2 + c1) * (vx + vy + c2)
        )
        scores.append(score)
    return float(np.mean(scores))


def calc_batch_ssim(pred_01, target_01):
    """Per-image SSIM, identical to the SSID validation implementation."""
    pred_np = tensor_batch_to_numpy_images(pred_01)
    target_np = tensor_batch_to_numpy_images(target_01)

    if pred_np.shape != target_np.shape:
        raise ValueError("SSIM shape mismatch: pred={} target={}".format(pred_np.shape, target_np.shape))

    try:
        from skimage.metrics import structural_similarity

        scores = []
        for index in range(pred_np.shape[0]):
            try:
                score = structural_similarity(
                    target_np[index],
                    pred_np[index],
                    channel_axis=2,
                    data_range=1.0,
                )
            except TypeError:
                score = structural_similarity(
                    target_np[index],
                    pred_np[index],
                    multichannel=True,
                    data_range=1.0,
                )
            scores.append(float(score))
        return scores
    except Exception as exc:
        if not hasattr(calc_batch_ssim, "_warned"):
            print(
                "[ValidationMetric] skimage SSIM unavailable, using the same simple fallback as training. Detail: {}".format(
                    exc
                )
            )
            calc_batch_ssim._warned = True
        return [
            calc_single_ssim_fallback(pred_np[index], target_np[index])
            for index in range(pred_np.shape[0])
        ]


def calc_psnr(pred_01, target_01):
    """Convenience wrapper returning the mean PSNR of a batch."""
    values = calc_batch_psnr(pred_01, target_01)
    return float(sum(values) / len(values)) if values else 0.0


def calc_ssim(pred_01, target_01):
    """Convenience wrapper returning the mean SSIM of a batch."""
    values = calc_batch_ssim(pred_01, target_01)
    return float(sum(values) / len(values)) if values else 0.0
