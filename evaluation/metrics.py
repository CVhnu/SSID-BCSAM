#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 很小的公共指标模块，只提供 PyTorch 版 PSNR、SSIM。
import torch
import torch.nn.functional as F


def calc_psnr(pred, target, eps=1e-12):
    """
    pred, target: torch.Tensor in [0, 1], shape [N, C, H, W]
    Return batch average PSNR in dB as float.
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=eps))
    return psnr.mean().item()


def _gaussian_window(window_size, sigma, channel, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    window = window_2d.view(1, 1, window_size, window_size)
    return window.expand(channel, 1, window_size, window_size).contiguous()


def calc_ssim(pred, target, window_size=11, sigma=1.5, size_average=True):
    """
    pred, target: torch.Tensor in [0, 1], shape [N, C, H, W]
    RGB SSIM, PyTorch implementation.
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    _, channel, _, _ = pred.size()
    window = _gaussian_window(window_size, sigma, channel, pred.device, pred.dtype)

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    if size_average:
        return ssim_map.mean().item()
    return ssim_map.mean(dim=(1, 2, 3))
