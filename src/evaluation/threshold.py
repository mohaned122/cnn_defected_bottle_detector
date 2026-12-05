"""Threshold calibration using held-out normal training images only."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.anomaly_map import anomaly_map, image_anomaly_score

@dataclass(frozen=True)
class Thresholds:
    """Pixel and image thresholds calibrated on normal validation images."""

    pixel: float
    image: float
    pixel_quantile: float
    image_quantile: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Thresholds":
        return cls(**{key: float(values[key]) for key in cls.__dataclass_fields__})


@torch.no_grad()
def calibrate_thresholds(
    model: nn.Module,
    normal_loader: DataLoader,
    device: torch.device,
    pixel_quantile: float = 0.995,
    image_quantile: float = 0.995,
    top_fraction: float = 0.01,
    gaussian_sigma: float = 0.0,
) -> Thresholds:
    """Choose score cutoffs using held-out normal validation images only.

    A pixel or image above its cutoff is called anomalous. The quantiles control
    how high a normal validation error must be before triggering a warning.
    Test labels are deliberately not used to select these cutoffs.
    """
    if not 0.0 < pixel_quantile < 1.0 or not 0.0 < image_quantile < 1.0:
        raise ValueError("Calibration quantiles must be strictly between 0 and 1.")
    model.eval()
    normal_maps = []
    image_scores = []
    for batch in normal_loader:
        # Validation contains only normal images, providing a baseline for
        # reconstruction errors expected from normal products.
        images = batch["image"].to(device)
        maps = anomaly_map(
            images, model(images), metric="absolute", gaussian_sigma=gaussian_sigma
        )
        normal_maps.append(maps.flatten().cpu())
        image_scores.append(image_anomaly_score(maps, top_fraction).cpu())
    if not normal_maps:
        raise ValueError("Cannot calibrate thresholds from an empty validation loader.")
    pixel_values = torch.cat(normal_maps)
    scores = torch.cat(image_scores)
    # Quantile gives a value below which the requested proportion of values lies.
    return Thresholds(
        pixel=float(torch.quantile(pixel_values, pixel_quantile)),
        image=float(torch.quantile(scores, image_quantile)),
        pixel_quantile=pixel_quantile,
        image_quantile=image_quantile,
    )