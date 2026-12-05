"""From-scratch convolutional autoencoder and shape debugging helpers."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from src.models.decoder import Decoder
from src.models.encoder import Encoder


class ConvAutoencoder(nn.Module):
    """A complete image-copying network made from ordinary PyTorch layers.

    Information flow:
        RGB image -> encoder feature maps -> decoder -> reconstructed RGB image

    During training, the reconstruction is compared with the original. The
    model learns to make this difference smaller on normal training images.
    The active network uses convolution layers (not fully connected nn.Linear
    layers), so image height and width remain visible throughout the network.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 3,
        downsample: str = "maxpool",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("channels must not be empty.")
        # Remember the architecture settings with the model so a saved
        # checkpoint can be rebuilt with the same layer sizes later.
        self.config = {
            "channels": tuple(channels),
            "kernel_size": kernel_size,
            "downsample": downsample,
            "in_channels": in_channels,
        }
        # Encoder compresses the image into patterns; decoder rebuilds pixels.
        self.encoder = Encoder(in_channels, tuple(channels), kernel_size, downsample)
        self.decoder = Decoder(in_channels, tuple(channels), kernel_size)

    def forward(self, x: Tensor) -> Tensor:
        # Input x shape is (batch, 3, height, width).
        latent, features = self.encoder(x)
        # Save each feature map's height and width; pooling can round odd
        # dimensions down, so the decoder must use actual sizes, not guesses.
        sizes = [(feature.shape[-2], feature.shape[-1]) for feature in features]
        # Output has the same batch, channel, height, and width as the input.
        return self.decoder(latent, sizes, (x.shape[-2], x.shape[-1]))

    def encode(self, x: Tensor) -> list[Tensor]:
        """Return intermediate encoder activations for interpretation."""
        _, features = self.encoder(x)
        return features


def model_summary(
    model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 256, 256)
) -> str:
    """Report example tensor shapes and the count of learned values (parameters).

    Example input_shape=(1, 3, 256, 256): one RGB image, 256 pixels high/wide.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(torch.zeros(input_shape, device=device))
    finally:
        model.train(was_training)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return f"input={input_shape}, output={tuple(output.shape)}, trainable_parameters={count:,}"


def debug_tensor_shapes(
    model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 256, 256)
) -> list[tuple[str, tuple[int, ...]]]:
    """Print-friendly output shapes for the small layers inside the model.

    A forward hook is a temporary observer: it records a layer's output while
    one example passes through, then is removed so normal model use is unchanged.
    """
    shapes: list[tuple[str, tuple[int, ...]]] = []
    handles = []
    for name, module in model.named_modules():
        if not name or any(module.children()):
            continue

        def capture(
            _module: nn.Module, _inputs: tuple[Tensor, ...], output: object, layer: str = name
        ) -> None:
            if isinstance(output, Tensor):
                shapes.append((layer, tuple(output.shape)))

        handles.append(module.register_forward_hook(capture))
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(input_shape, device=device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return shapes
