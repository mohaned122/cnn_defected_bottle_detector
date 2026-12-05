"""Pixel-wise reconstruction error maps and image-level scores."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def anomaly_map(
    image: Tensor,
    reconstruction: Tensor,
    metric: str = "absolute",
    gaussian_sigma: float = 0.0,
) -> Tensor:
    """Return one reconstruction-error value per pixel, with shape (B,H,W).

    The three color-channel errors are averaged into one heatmap value. Larger
    values mean the autoencoder reconstructed that location less accurately.
    """
    if image.shape != reconstruction.shape or image.ndim != 4:
        raise ValueError("image and reconstruction must have identical BCHW shapes.")
    if metric == "absolute":
        # |original - reconstruction|, averaged across RGB channels.
        error = (image - reconstruction).abs().mean(dim=1, keepdim=True)
    elif metric == "squared":
        # Squared error emphasizes pixels with larger differences.
        error = (image - reconstruction).square().mean(dim=1, keepdim=True)
    else:
        raise ValueError("metric must be 'absolute' or 'squared'.")
    if gaussian_sigma < 0:
        raise ValueError("gaussian_sigma cannot be negative.")
    if gaussian_sigma > 0:
        # Optional Gaussian blur softens isolated noisy pixels in the heatmap.
        # It changes visualization/localization, so use the same setting during
        # threshold calibration and test evaluation.
        radius = max(1, round(3 * gaussian_sigma))
        coordinates = torch.arange(
            -radius, radius + 1, device=error.device, dtype=error.dtype
        )
        kernel_1d = torch.exp(-0.5 * (coordinates / gaussian_sigma).square())
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel_2d.expand(1, 1, -1, -1)
        error = F.conv2d(error, kernel, padding=radius)
    return error[:, 0]


def image_anomaly_score(maps: Tensor, top_fraction: float = 0.01) -> Tensor:
    """Turn each pixel map into one score for classifying a whole image.

    Average the highest-error pixels rather than all pixels, so a small defect
    is less diluted by a large normal background.
    """
    if maps.ndim != 3:
        raise ValueError("maps must have shape B,H,W.")
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("top_fraction must be in (0, 1].")
    flattened = maps.flatten(start_dim=1)
    k = max(1, round(flattened.shape[1] * top_fraction))
    return flattened.topk(k, dim=1).values.mean(dim=1)


def normalize_map(maps: Tensor) -> Tensor:
    """Scale each map to [0, 1] for display (not for calibrated scoring)."""
    if maps.ndim != 3:
        raise ValueError("maps must have shape B,H,W.")
    minimum = maps.amin(dim=(-2, -1), keepdim=True)
    maximum = maps.amax(dim=(-2, -1), keepdim=True)
    return (maps - minimum) / (maximum - minimum).clamp_min(
        torch.finfo(maps.dtype).eps
    )