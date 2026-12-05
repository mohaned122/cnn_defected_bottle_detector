"""Checkpoint persistence helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    best_loss: float = float("inf"),
    config: dict[str, Any] | None = None,
) -> None:
    """Save enough information to load or continue training the model.

    Model weights are the learned numbers inside each layer. Optimizer state is
    included when supplied, so a resumed training run can continue its updates.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": getattr(model, "config", {}),
        "epoch": epoch,
        "best_loss": best_loss,
        "config": config or {},
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(state, destination)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    device: torch.device | str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Put saved weights into an already-created model and return saved details."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"Could not load checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint (missing model_state_dict): {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
