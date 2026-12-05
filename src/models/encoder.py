"""Configurable encoder built from standard PyTorch layers."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from src.models.blocks import conv_block


class Encoder(nn.Module):
    """Turn an RGB image into smaller, richer feature maps.

    The encoder is the "understanding" half of the autoencoder. It does not
    produce a defect label. It summarizes what it sees so the decoder can
    attempt to rebuild the image.

    Shape example for an input (1, 3, 64, 80), channels=(16, 32), kernel=3:
      first stage:  (1, 3, 64, 80) -> (1, 16, 64, 80)
      max-pool:     (1, 16, 64, 80) -> (1, 16, 32, 40)
      second stage: (1, 16, 32, 40) -> (1, 32, 32, 40)

    A 3x3 convolution checks a 3-by-3 neighborhood at a time. Padding=1
    protects the edges, and stride=1 moves the filter one pixel each step.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 3,
        downsample: str = "maxpool",
    ) -> None:
        super().__init__()

        # `channels` says how many feature maps each stage should produce.
        # Example: (16, 32) means first 3 -> 16 maps, then 16 -> 32 maps.
        if not channels or any(channel < 1 for channel in channels):
            raise ValueError("channels must contain positive channel counts.")
        if downsample not in {"maxpool", "strided"}:
            raise ValueError("downsample must be 'maxpool' or 'strided'.")

        self.downsample = downsample
        stages = []
        current_channels = in_channels

        for index, out_channels in enumerate(channels):
            # With strided convolution, the convolution itself shrinks the
            # image from stage 2 onward. Otherwise every convolution keeps its size.
            stride = 2 if downsample == "strided" and index > 0 else 1
            stages.append(conv_block(current_channels, out_channels, kernel_size, stride))
            current_channels = out_channels
        self.stages = nn.ModuleList(stages)
        # MaxPool takes the largest value in each 2x2 area. This halves height
        # and width but keeps the number of feature channels the same.
        self.pools = nn.ModuleList(
            [nn.MaxPool2d(2, stride=2) for _ in range(len(channels) - 1)]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        # x starts as (batch, 3, height, width). The feature list remembers
        # the size after each stage so the decoder can rebuild odd-sized images.
        features = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            # Pool between stages, not after the last stage. The last feature
            # map is the compact description passed into the decoder.
            if index < len(self.stages) - 1 and self.downsample == "maxpool":
                x = self.pools[index](x)
        # `x` is the smallest feature map; `features` also contains the larger maps.
        return x, features