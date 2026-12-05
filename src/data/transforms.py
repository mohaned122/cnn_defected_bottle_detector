"""Pillow-based image and mask transforms for MVTec AD"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import torch
from PIL import Image
from torch import Tensor

ImageSize: TypeAlias = tuple[int, int]


def image_to_tensor(image: Image.Image, size: ImageSize) -> Tensor:
    """Resize RGB pixels and return float C,H,W data in [0, 1]."""
    # Pillow expects (width, height), while our config stores (height, width).
    resized = image.convert("RGB").resize(
        (size[1], size[0]), resample=Image.Resampling.BILINEAR
    )
    # Image pixels start as H,W,C. PyTorch convolution expects C,H,W.
    array = np.asarray(resized, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def mask_to_tensor(mask: Image.Image | None, size: ImageSize) -> Tensor:
    """Resize a binary mask using nearest-neighbor and return shape 1,H,W."""
    if mask is None:
        # A normal image has no marked defect, so its mask is all zero.
        return torch.zeros((1, *size), dtype=torch.float32)
    # Nearest-neighbor keeps mask pixels as labels; smoothing would make
    # uncertain gray edges that do not mean "defect" or "normal".
    resized = mask.convert("L").resize(
        (size[1], size[0]), resample=Image.Resampling.NEAREST
    )
    array = np.asarray(resized, dtype=np.uint8).copy()
    # Return one mask channel with values 0 (normal) or 1 (defect).
    return torch.from_numpy((array > 0).astype(np.float32)).unsqueeze(0)