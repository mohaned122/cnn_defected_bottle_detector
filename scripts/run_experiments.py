"""Run the requested controlled comparison matrix and plot measured metrics."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))
from main import PROJECT_ROOT, evaluate_test, read_config, train


def experiment_matrix(base: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Create configurations that change one setting at a time.

    This optional script is not needed for the beginner training command.
    Each variant is trained and measured separately; it never invents results.
    """
    definitions = [
        ("A_kernel", [("3x3", {"model": {"kernel_size": 3}}), ("5x5", {"model": {"kernel_size": 5}})]),
        ("B_channels", [("narrow", {"model": {"channels": [16, 32, 64]}}), ("wide", {"model": {"channels": [32, 64, 128]}})]),
        ("C_downsample", [("maxpool", {"model": {"downsample": "maxpool"}}), ("strided", {"model": {"downsample": "strided"}})]),
        ("D_loss", [("mse", {"training": {"loss": "mse"}}), ("l1", {"training": {"loss": "l1"}})]),
        ("E_resolution", [("128", {"data": {"image_size": [128, 128]}}), ("256", {"data": {"image_size": [256, 256]}})]),
        ("F_smoothing", [("off", {"evaluation": {"gaussian_sigma": 0.0}}), ("sigma1", {"evaluation": {"gaussian_sigma": 1.0}})]),
    ]
    output = []
    for experiment, variants in definitions:
        for variant, overrides in variants:
            config = copy.deepcopy(base)
            for section, values in overrides.items():
                config[section].update(values)
            run_name = f"{experiment}_{variant}"
            config["paths"]["checkpoints"] = f"checkpoints/experiments/{run_name}"
            config["paths"]["results"] = f"results/experiments/{run_name}"
            output.append((experiment, variant, config))
    return output


def run(config_path: str, output_root: Path) -> list[dict[str, Any]]:
    base = read_config(config_path)
    rows = []
    for experiment, variant, config in experiment_matrix(base):
        # Save the exact settings beside each run so comparisons can be repeated.
        config["paths"]["checkpoints"] = str(output_root / "checkpoints" / experiment / variant)
        config["paths"]["results"] = str(output_root / "results" / experiment / variant)
        output_dir = Path(config["paths"]["results"])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        print(f"\n===== {experiment}: {variant} =====")
        # Each experiment uses the same training/evaluation steps as main.py.
        train(config)
        metrics = evaluate_test(config)
        row = {
            "experiment": experiment,
            "variant": variant,
            "roc_auc": metrics["image_level"]["roc_auc"],
            "average_precision": metrics["image_level"]["average_precision"],
            "pixel_roc_auc": metrics["pixel_level"]["pixel_roc_auc"],
            "iou": metrics["pixel_level"]["iou"],
            "dice": metrics["pixel_level"]["dice"],
        }
        training_path = Path(config["paths"]["checkpoints"]) / config["data"]["category"] / "training.json"
        if training_path.is_file():
            row["training"] = json.loads(training_path.read_text(encoding="utf-8"))
        rows.append(row)

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    metrics_names = ["roc_auc", "average_precision", "pixel_roc_auc", "iou", "dice"]
    fig, axes = plt.subplots(1, len(metrics_names), figsize=(20, 5))
    for axis, metric in zip(axes, metrics_names):
        for experiment in sorted({row["experiment"] for row in rows}):
            selected = [row for row in rows if row["experiment"] == experiment]
            axis.plot(
                [row["variant"] for row in selected],
                [row[metric] for row in selected],
                marker="o",
                label=experiment,
            )
        axis.set_title(metric)
        axis.tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_root / "comparison.png", dpi=150)
    plt.close(fig)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="results/experiments")
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    run(args.config, output)


if __name__ == "__main__":
    main()
