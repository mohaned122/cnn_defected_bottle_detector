"""Command-line entry point for training and MVTec evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.dataloader import make_loader
from src.evaluation.runner import evaluate
from src.evaluation.threshold import Thresholds, calibrate_thresholds
from src.evaluation.visualizations import (
    save_feature_maps,
    save_learned_filters,
    save_loss_curve,
)
from src.models.autoencoder import ConvAutoencoder, debug_tensor_shapes, model_summary
from src.training.trainer import Trainer
from src.utils.checkpoints import load_checkpoint
from src.utils.device import get_device
from src.utils.reproducibility import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parent


def read_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML run configuration."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return config


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def _build_model(config: dict[str, Any]) -> ConvAutoencoder:
    model_config = config["model"]
    return ConvAutoencoder(
        channels=tuple(int(value) for value in model_config["channels"]),
        kernel_size=int(model_config["kernel_size"]),
        downsample=str(model_config["downsample"]),
    )


def train(config: dict[str, Any], resume_from: str | None = None) -> Path:
    """Train on normal images, calibrate on held-out normals, and save artifacts."""
    # Repeatable runs start from the same random choices and use CPU or CUDA
    # depending on what is available.
    seed_everything(int(config["training"]["seed"]))
    device = get_device()
    data_config = config["data"]
    training = config["training"]
    paths = config["paths"]
    category = str(data_config["category"])
    checkpoint_dir = _project_path(paths["checkpoints"]) / category
    result_dir = _project_path(paths["results"]) / category
    image_size = tuple(int(value) for value in data_config["image_size"])
    common_loader_args = {
        "root": _project_path(data_config["root"]),
        "category": category,
        "image_size": image_size,
        "batch_size": int(training["batch_size"]),
        "validation_fraction": float(data_config["validation_fraction"]),
        "seed": int(training["seed"]),
        "workers": int(data_config.get("workers", 0)),
    }
    train_loader = make_loader(split="train", **common_loader_args)
    validation_loader = make_loader(split="val", **common_loader_args)
    # The model is created from YAML settings; no pretrained network is loaded.
    model = _build_model(config)
    print(f"device={device} {model_summary(model, (1, 3, *image_size))}")
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=float(training["learning_rate"]),
        loss=str(training["loss"]),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    resume_path = resume_from or training.get("resume_from")
    history = trainer.fit(
        train_loader,
        validation_loader,
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        checkpoint_dir=checkpoint_dir,
        run_config=config,
        resume_from=_project_path(resume_path) if resume_path else None,
    )
    # Continue with the best checkpoint, not necessarily the final training epoch.
    best_checkpoint = load_checkpoint(checkpoint_dir / "best.pt", trainer.model, device)
    thresholds_config = config["evaluation"]
    # Validation images are normal only. Their errors set thresholds before the
    # untouched test images and defect labels are evaluated.
    thresholds = calibrate_thresholds(
        trainer.model,
        validation_loader,
        device,
        pixel_quantile=float(thresholds_config["pixel_quantile"]),
        image_quantile=float(thresholds_config["image_quantile"]),
        top_fraction=float(thresholds_config["top_fraction"]),
        gaussian_sigma=float(thresholds_config["gaussian_sigma"]),
    )
    (checkpoint_dir / "thresholds.json").write_text(
        json.dumps(thresholds.to_dict(), indent=2), encoding="utf-8"
    )
    (checkpoint_dir / "run_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    save_loss_curve(history, result_dir / "loss_curve.png")
    print(
        f"best_epoch={best_checkpoint['epoch']} calibrated_thresholds="
        f"{thresholds.to_dict()} checkpoint={checkpoint_dir / 'best.pt'}"
    )
    return checkpoint_dir / "best.pt"


def evaluate_test(config: dict[str, Any], checkpoint_path: str | None = None) -> dict[str, Any]:
    """Evaluate the test split with thresholds saved from normal validation data."""
    data_config = config["data"]
    training = config["training"]
    paths = config["paths"]
    category = str(data_config["category"])
    checkpoint_dir = _project_path(paths["checkpoints"]) / category
    checkpoint_file = _project_path(checkpoint_path) if checkpoint_path else checkpoint_dir / "best.pt"
    threshold_file = checkpoint_dir / "thresholds.json"
    if not threshold_file.is_file():
        raise FileNotFoundError(
            f"Calibrated thresholds not found: {threshold_file}; train/calibrate first."
        )
    thresholds = Thresholds.from_dict(
        json.loads(threshold_file.read_text(encoding="utf-8"))
    )
    device = get_device()
    # Rebuild the same layer sizes saved at training time, then load learned weights.
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    stored_model_config = checkpoint.get("model_config") or config["model"]
    model = ConvAutoencoder(
        channels=tuple(int(value) for value in stored_model_config["channels"]),
        kernel_size=int(stored_model_config["kernel_size"]),
        downsample=str(stored_model_config["downsample"]),
        in_channels=int(stored_model_config.get("in_channels", 3)),
    ).to(device)
    load_checkpoint(checkpoint_file, model, device)
    test_loader = make_loader(
        root=_project_path(data_config["root"]),
        category=category,
        split="test",
        image_size=tuple(int(value) for value in data_config["image_size"]),
        batch_size=int(training["batch_size"]),
        validation_fraction=float(data_config["validation_fraction"]),
        seed=int(training["seed"]),
        workers=int(data_config.get("workers", 0)),
    )
    evaluation = config["evaluation"]
    # Evaluation compares image-level scores and pixel-level heatmaps with
    # the test labels/masks. Those labels do not change the calibrated threshold.
    results = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        thresholds=thresholds,
        output_dir=_project_path(paths["results"]) / category,
        top_fraction=float(evaluation["top_fraction"]),
        gaussian_sigma=float(evaluation["gaussian_sigma"]),
        max_reports=int(evaluation["max_reports"]),
    )
    sample = next(iter(test_loader))["image"][:1].to(device)
    with torch.no_grad():
        features = model.encode(sample)
    result_dir = _project_path(paths["results"]) / category
    save_feature_maps(features, result_dir / "feature_maps.png")
    save_learned_filters(model, result_dir / "learned_filters.png")
    print(json.dumps(results, indent=2, allow_nan=True))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train on normal images and calibrate")
    train_parser.add_argument("--resume", help="checkpoint path from which to resume")
    eval_parser = commands.add_parser("evaluate", help="evaluate the held-out test set")
    eval_parser.add_argument("--checkpoint", help="model checkpoint override")
    summary_parser = commands.add_parser("summary", help="print model tensor shapes")
    summary_parser.add_argument("--height", type=int, default=257)
    summary_parser.add_argument("--width", type=int, default=319)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.command == "train":
        train(config, args.resume)
    elif args.command == "evaluate":
        evaluate_test(config, args.checkpoint)
    else:
        model = _build_model(config)
        input_shape = (1, 3, args.height, args.width)
        print(model_summary(model, input_shape))
        for layer_name, shape in debug_tensor_shapes(model, input_shape):
            print(f"{layer_name}: {shape}")


if __name__ == "__main__":
    main()
