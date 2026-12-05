"""Diagnostic plots for reconstruction, anomaly localization, and training."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor


def save_detection_report(
    image: Tensor,
    reconstruction: Tensor,
    mask: Tensor,
    anomaly: Tensor,
    threshold: float,
    destination: str | Path,
) -> None:
    """Write original, reconstruction, truth, heatmap, and predicted-mask panels."""
    # A model image is C,H,W; Matplotlib color images are H,W,C.
    original_array = image.detach().cpu().permute(1, 2, 0).numpy()
    reconstruction_array = reconstruction.detach().cpu().permute(1, 2, 0).numpy()
    mask_array = mask.detach().cpu().squeeze().numpy()
    anomaly_array = anomaly.detach().cpu().numpy()
    fig, axes = plt.subplots(1, 6, figsize=(22, 4))
    panels = [
        (original_array, "Original", None),
        (reconstruction_array, "Reconstruction", None),
        (mask_array, "Ground truth", "gray"),
        (anomaly_array, "Anomaly heatmap", "magma"),
        (None, "Heatmap overlay", None),
        ((anomaly_array >= threshold).astype(np.uint8), "Prediction", "gray"),
    ]
    for axis, (array, title, cmap) in zip(axes, panels):
        if array is None:
            axis.imshow(original_array)
            axis.imshow(anomaly_array, cmap="magma", alpha=0.45)
        else:
            axis.imshow(array, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_loss_curve(history: list[dict[str, float]], destination: str | Path) -> None:
    """Plot epoch training and validation losses."""
    if not history:
        return
    epochs = [entry["epoch"] for entry in history]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, [entry["train_loss"] for entry in history], label="train")
    axis.plot(epochs, [entry["val_loss"] for entry in history], label="validation")
    axis.set(xlabel="Epoch", ylabel="Reconstruction loss", title="Training history")
    axis.legend()
    fig.tight_layout()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_feature_maps(features: list[Tensor], destination: str | Path, channels: int = 8) -> None:
    """Save encoder features: each channel is one learned pattern response.

    A feature tensor has shape (batch, channels, height, width). The first
    sample and up to `channels` feature maps are drawn for easy inspection.
    """
    if not features or channels < 1:
        raise ValueError("features must be non-empty and channels must be positive.")
    maps = [
        feature[0, : min(channels, feature.shape[1])].detach().cpu().numpy()
        for feature in features
    ]
    rows = len(maps)
    columns = max(feature.shape[0] for feature in maps)
    fig, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows), squeeze=False)
    for row, feature in enumerate(maps):
        for column in range(columns):
            if column < feature.shape[0]:
                axes[row, column].imshow(feature[column], cmap="viridis")
            axes[row, column].axis("off")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_learned_filters(model: torch.nn.Module, destination: str | Path, count: int = 16) -> None:
    """Show learned RGB filters from the first encoder convolution.

    A filter's weights have shape (input channels, kernel height, kernel width).
    These pictures show learned numbers, not complete explanations of a decision.
    """
    try:
        weights = model.encoder.stages[0][0].weight.detach().cpu()
    except (AttributeError, IndexError, TypeError) as error:
        raise ValueError("Model does not expose a first encoder Conv2d layer.") from error
    displayed = min(count, weights.shape[0])
    columns = min(4, displayed)
    rows = (displayed + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.5 * columns, 2.5 * rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        if index >= displayed:
            axis.axis("off")
            continue
        kernel = weights[index].permute(1, 2, 0).numpy()
        low, high = float(kernel.min()), float(kernel.max())
        normalized = (kernel - low) / max(high - low, 1e-8)
        if normalized.shape[-1] == 1:
            axis.imshow(normalized[..., 0], cmap="gray")
        else:
            axis.imshow(normalized)
        axis.set_title(f"Filter {index}")
        axis.axis("off")
    fig.tight_layout()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
