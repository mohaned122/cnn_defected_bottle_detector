from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def reconstruction_loss(prediction: Tensor, target: Tensor, kind: str = "mse") -> Tensor:
    """Measure pixel differences between reconstruction and original image.

    Both tensors use (batch, channels, height, width). The returned value is
    one number for the batch; training tries to make that number smaller.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction and target shapes differ: {prediction.shape} != {target.shape}")
    if kind == "mse":
        # Squaring makes large pixel errors count more than small errors.
        return F.mse_loss(prediction, target)
    if kind == "l1":
        # Absolute error is the distance from each predicted pixel to its target.
        return F.l1_loss(prediction, target)
    if kind == "combined":
        # This optional experiment gives equal weight to MSE and L1.
        return 0.5 * F.mse_loss(prediction, target) + 0.5 * F.l1_loss(
            prediction, target
        )
    raise ValueError(f"Unsupported reconstruction loss: {kind}")