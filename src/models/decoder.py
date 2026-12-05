"""Decoder using explicit upsampling followed by learned convolutions."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.blocks import conv_block


class Decoder(nn.Module):
    """Turn the encoder's compact features back into an RGB image.

    The encoder shrinks the picture to learn a compact description. The decoder
    is needed to turn that description back into pixels so we can compare its
    attempt with the original input.

    Each Conv2d uses a 3x3 filter (padding=1, stride=1), so it learns local
    details without changing the map size. Interpolation doubles the feature
    map approximately; the saved sizes ensure an exact match for odd dimensions.
    """

    def __init__(
        self,
        out_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        # For channels=(16, 32), the decoder learns 32 -> 16 feature maps.
        # These blocks gradually turn the compact representation back toward RGB.
        self.blocks = nn.ModuleList(
            [
                conv_block(channels[index], channels[index - 1], kernel_size)
                for index in range(len(channels) - 1, 0, -1)
            ]
        )
        # The final convolution converts the first feature set back to RGB.
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1)

    def forward(
        self, x: Tensor, feature_sizes: list[tuple[int, int]], output_size: tuple[int, int]
    ) -> Tensor:
        # x has shape (batch, deepest_channel_count, small_height, small_width).
        # feature_sizes contains one (height, width) pair for each encoder stage.
        for block_index, block in enumerate(self.blocks):
            # Enlarge to the exact matching encoder stage size. Using recorded
            # sizes handles odd image dimensions safely (e.g. 65 x 79).
            x = F.interpolate(
                x, size=feature_sizes[-2 - block_index], mode="nearest"
            )
            # The convolution learns how to refine the enlarged feature maps.
            x = block(x)
        # Finish at the exact original height and width.
        x = F.interpolate(x, size=output_size, mode="nearest")
        # Sigmoid turns output values into the same [0, 1] range as our input images.
        return self.output(x).sigmoid()
