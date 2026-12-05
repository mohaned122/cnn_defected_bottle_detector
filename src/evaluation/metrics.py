"""Simple image and pixel scores used to check the model."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def image_metrics(
    labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray
) -> dict[str, float | list[list[int]]]:
    """Measure how well the model classifies whole images.

    Image-level detection asks: "Is this entire product defective?"
    labels are correct answers (0=normal, 1=defective); scores are continuous
    anomaly scores; predictions are thresholded answers (0 or 1).

    ROC-AUC and average precision measure score ranking. Precision, recall,
    F1, and confusion matrix measure the decisions at the chosen threshold.
    """
    labels = np.asarray(labels).astype(np.uint8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    predictions = np.asarray(predictions).astype(np.uint8).ravel()
    if not (labels.size == scores.size == predictions.size):
        raise ValueError("Image labels, scores, and predictions must have equal length.")

    # AUC needs both normal and defective examples. It is undefined otherwise.
    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
    else:
        roc_auc = float("nan")
        average_precision = float("nan")

    confusion = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    return {
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion,
    }


def pixel_metrics(
    masks: np.ndarray, maps: np.ndarray, threshold: float
) -> dict[str, float]:
    """Measure whether the highlighted pixels match the correct mask.

    Pixel-level localization asks: "Which exact pixels are defective?"
    The ground-truth mask marks each pixel; a map value at or above threshold
    is predicted defective. IoU and Dice measure overlap between the masks.
    """
    labels = np.asarray(masks).astype(np.uint8).ravel()
    scores = np.asarray(maps, dtype=np.float64).ravel()
    if labels.size != scores.size:
        raise ValueError("Pixel masks and maps must have equal number of pixels.")

    predictions = (scores >= threshold).astype(np.uint8)

    # Count the correct and incorrect highlighted pixels.
    true_positive = int(np.logical_and(labels == 1, predictions == 1).sum())
    false_positive = int(np.logical_and(labels == 0, predictions == 1).sum())
    false_negative = int(np.logical_and(labels == 1, predictions == 0).sum())

    # IoU and Dice both compare predicted defect pixels with the real defect.
    overlap = true_positive
    union = true_positive + false_positive + false_negative
    dice_total = 2 * true_positive + false_positive + false_negative
    iou = overlap / union if union else 1.0
    dice = 2 * overlap / dice_total if dice_total else 1.0

    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
    else:
        roc_auc = float("nan")
        average_precision = float("nan")

    return {
        "pixel_roc_auc": roc_auc,
        "pixel_average_precision": average_precision,
        "iou": float(iou),
        "dice": float(dice),
    }
