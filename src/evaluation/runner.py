"""MVTec test-set evaluation and artifact writing."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.anomaly_map import anomaly_map, image_anomaly_score
from src.evaluation.metrics import image_metrics, pixel_metrics
from src.evaluation.threshold import Thresholds
from src.evaluation.visualizations import save_detection_report


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: Thresholds,
    output_dir: str | Path,
    top_fraction: float = 0.01,
    gaussian_sigma: float = 0.0,
    max_reports: int = 12,
) -> dict[str, Any]:
    """Evaluate held-out images and save scores and visual comparisons.

    Image-level results evaluate one answer per product. Pixel-level results
    evaluate the heatmap against a ground-truth mask at every pixel.
    """
    model.eval()
    destination = Path(output_dir)
    report_dir = destination / "reports"
    labels: list[int] = []
    image_scores: list[float] = []
    maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    defects: list[str] = []
    report_items: list[tuple[int, tuple[torch.Tensor, ...]]] = []
    paths: list[str] = []
    dataset_samples = getattr(loader.dataset, "samples", ())
    first_by_defect: dict[str, int] = {}
    for sample_index, sample in enumerate(dataset_samples):
        first_by_defect.setdefault(str(sample[2]), sample_index)
    preferred_report_indices = set(first_by_defect.values())

    sample_offset = 0
    for batch in loader:
        # The model reconstructs the whole batch; each reconstruction error
        # map and image score is then paired with the original test label/mask.
        images = batch["image"].to(device)
        reconstructions = model(images)
        errors = anomaly_map(
            images, reconstructions, metric="absolute", gaussian_sigma=gaussian_sigma
        )
        scores = image_anomaly_score(errors, top_fraction)
        for index in range(images.shape[0]):
            labels.append(int(batch["label"][index]))
            image_scores.append(float(scores[index].cpu()))
            maps.append(errors[index].cpu().numpy())
            masks.append(batch["mask"][index, 0].cpu().numpy())
            defect_name = batch["defect"][index]
            defects.append(str(defect_name))
            paths.append(str(batch["path"][index]))
            eligible = sample_offset in preferred_report_indices or len(report_items) >= len(
                preferred_report_indices
            )
            if len(report_items) < max_reports and eligible:
                report_items.append(
                    (sample_offset, (
                        images[index].cpu(),
                        reconstructions[index].cpu(),
                        batch["mask"][index].cpu(),
                        errors[index].cpu(),
                    ))
                )
            sample_offset += 1

    if not labels:
        raise ValueError("The test loader yielded no samples.")
    label_array = np.asarray(labels, dtype=np.uint8)
    score_array = np.asarray(image_scores, dtype=np.float64)
    map_array = np.stack(maps)
    mask_array = np.stack(masks)
    image_prediction = score_array >= thresholds.image
    # Image score uses its own cutoff; each pixel map uses thresholds.pixel.
    result: dict[str, Any] = {
        "thresholds": thresholds.to_dict(),
        "image_level": image_metrics(label_array, score_array, image_prediction),
        "pixel_level": pixel_metrics(mask_array, map_array, thresholds.pixel),
        "sample_count": len(labels),
        "defect_categories": {},
    }

    for defect_name in sorted(set(defects)):
        # Also show scores separately for "good", broken, contaminated, etc.
        selected = np.asarray([name == defect_name for name in defects])
        result["defect_categories"][defect_name] = {
            "sample_count": int(selected.sum()),
            "image_level": image_metrics(
                label_array[selected],
                score_array[selected],
                image_prediction[selected],
            ),
            "pixel_level": pixel_metrics(
                mask_array[selected], map_array[selected], thresholds.pixel
            ),
        }

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(
        json.dumps(_json_safe(result), indent=2, allow_nan=False), encoding="utf-8"
    )
    csv_rows = []
    for grouping, values in [("all", result)] + list(result["defect_categories"].items()):
        row = {"group": grouping, "sample_count": values["sample_count"]}
        row.update(values["image_level"])
        row.update(values["pixel_level"])
        row["confusion_matrix"] = json.dumps(row["confusion_matrix"])
        csv_rows.append(row)
    columns = [
        "group", "sample_count", "roc_auc", "average_precision", "precision",
        "recall", "f1", "confusion_matrix", "pixel_roc_auc",
        "pixel_average_precision", "iou", "dice",
    ]
    with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_rows)

    for sample_index, item in report_items:
        image, reconstruction, mask, error = item
        image_path = Path(paths[sample_index])
        report_path = report_dir / f"{sample_index:04d}_{image_path.parent.name}_{image_path.stem}.png"
        save_detection_report(
            image, reconstruction, mask, error, thresholds.pixel, report_path
        )
    return result


def _json_safe(value: Any) -> Any:
    """Replace non-finite metric values with JSON null."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
