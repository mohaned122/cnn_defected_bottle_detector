"""Explicit convolution building blocks."""

from __future__ import annotations

import torch.nn as nn


def conv_output_dim(
    input_size: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> int:
    """Calculate the output height or width of one convolution.

    Example: input_size=5, kernel_size=3, padding=1, stride=1 returns 5.
    """
    if input_size < 1 or kernel_size < 1 or stride < 1 or dilation < 1 or padding < 0:
        raise ValueError("Convolution dimensions and stride/dilation must be positive.")
    # This is PyTorch's standard convolution-size formula. // rounds down.
    return (input_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def conv_block(
    in_channels: int, out_channels: int, kernel_size: int, stride: int = 1
) -> nn.Sequential:
    """Create one easy-to-reuse feature-learning block.

    Input:  (batch, in_channels, height, width)
    Output: (batch, out_channels, height, width) for stride=1.

    Args:
        in_channels: Number of input color/features (RGB images have 3).
        out_channels: Number of filters, and therefore output feature maps.
        kernel_size: Width and height of each filter (this project uses odd sizes).
        stride: Distance each filter moves; 1 keeps detail, 2 also shrinks the map.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    return nn.Sequential(
        # Conv2d learns filters that find local visual patterns such as edges.
        # Padding keeps height and width unchanged when stride is 1.
        nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=kernel_size // 2, bias=False
        ),
        # BatchNorm makes feature values easier to optimize during training.
        nn.BatchNorm2d(out_channels),
        # ReLU keeps positive responses and adds non-linearity.
        nn.ReLU(inplace=True),
    )
