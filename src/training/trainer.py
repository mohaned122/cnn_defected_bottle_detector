"""Reproducible training loop with validation, early stopping, and resumable checkpoints."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.training.losses import reconstruction_loss
from src.training.optimizer import make_optimizer
from src.utils.checkpoints import load_checkpoint, save_checkpoint
from src.utils.logger import create_logger


class Trainer:
    """Teach the autoencoder using normal images and track its progress.

    The training loader should contain only normal images. A separate normal
    validation loader helps choose a checkpoint without looking at test data.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float,
        loss: str = "mse",
        weight_decay: float = 0.0,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.loss = loss
        self.optimizer = make_optimizer(
            self.model, learning_rate=learning_rate, weight_decay=weight_decay
        )

    def _epoch(self, loader: DataLoader, training: bool, epoch: int) -> float:
        # train(True) enables training behavior (e.g. BatchNorm updates).
        # train(False) is evaluation behavior and does not update those statistics.
        self.model.train(training)
        total_loss = 0.0
        sample_count = 0
        description = "train" if training else "validation"
        progress = tqdm(loader, desc=f"{description} {epoch}", leave=False)
        context = torch.enable_grad if training else torch.no_grad
        with context():
            for batch in progress:
                # DataLoader combines examples into BCHW batches:
                # batch size, color/features, height, width.
                images = batch["image"].to(self.device)
                if training:
                    # Clear old gradients before calculating this batch's gradients.
                    self.optimizer.zero_grad(set_to_none=True)
                # Forward pass: original image goes through encoder and decoder.
                predictions = self.model(images)
                # Compare the reconstruction to the input image.
                loss_value = reconstruction_loss(predictions, images, self.loss)
                if training:
                    # Backward pass calculates how each learned weight affected loss.
                    loss_value.backward()
                    # Adam uses those gradients to update the learned weights.
                    self.optimizer.step()
                batch_size = images.shape[0]
                # Multiply by batch size so a smaller final batch is weighted correctly.
                total_loss += float(loss_value.detach()) * batch_size
                sample_count += batch_size
                progress.set_postfix(loss=f"{float(loss_value.detach()):.5f}")
        if sample_count == 0:
            raise ValueError(f"{description} loader contains no samples.")
        return total_loss / sample_count

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
        patience: int,
        checkpoint_dir: str | Path,
        run_config: dict[str, Any],
        resume_from: str | Path | None = None,
    ) -> list[dict[str, float]]:
        """Repeat training and validation, saving checkpoints and loss history."""
        destination = Path(checkpoint_dir)
        destination.mkdir(parents=True, exist_ok=True)
        best_path = destination / "best.pt"
        last_path = destination / "last.pt"
        best_loss = float("inf")
        start_epoch = 1
        epochs_without_improvement = 0
        history: list[dict[str, float]] = []
        if resume_from is not None:
            # Resume the saved model weights, optimizer state, and epoch number.
            checkpoint = load_checkpoint(
                resume_from, self.model, self.device, self.optimizer
            )
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            best_loss = float(checkpoint.get("best_loss", best_loss))
            history_path = Path(resume_from).parent / "history.csv"
            if history_path.is_file():
                with history_path.open(newline="", encoding="utf-8") as file:
                    history = [
                        {
                            "epoch": float(row["epoch"]),
                            "train_loss": float(row["train_loss"]),
                            "val_loss": float(row["val_loss"]),
                        }
                        for row in csv.DictReader(file)
                    ]

        logger = create_logger(
            f"industrial_cnn.trainer.{destination.resolve()}",
            destination / "training.log",
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        for epoch in range(start_epoch, epochs + 1):
            # One full pass over training images, then one pass over normal validation.
            train_loss = self._epoch(train_loader, training=True, epoch=epoch)
            validation_loss = self._epoch(
                validation_loader, training=False, epoch=epoch
            )
            row = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": validation_loss,
            }
            history.append(row)
            improved = validation_loss < best_loss
            if improved:
                # "Best" means lowest normal validation reconstruction loss.
                best_loss = validation_loss
                epochs_without_improvement = 0
                save_checkpoint(
                    best_path,
                    self.model,
                    self.optimizer,
                    epoch,
                    best_loss,
                    run_config,
                )
            else:
                epochs_without_improvement += 1
            save_checkpoint(
                # "Last" makes it possible to continue from the most recent epoch.
                last_path,
                self.model,
                self.optimizer,
                epoch,
                best_loss,
                run_config,
            )
            logger.info(
                f"epoch={epoch}/{epochs} train_loss={train_loss:.6f} "
                f"val_loss={validation_loss:.6f} best_val={best_loss:.6f}"
            )
            if 0 < patience <= epochs_without_improvement:
                # Stop if validation loss has not improved for the patience count.
                logger.info("Early stopping after %s epochs without improvement.", epoch)
                break

        elapsed = time.perf_counter() - started
        if self.device.type == "cuda":
            peak_memory_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        else:
            peak_memory_mb = 0.0
        metadata_path = destination / "training.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "duration_seconds": elapsed,
                    "peak_gpu_memory_mb": peak_memory_mb,
                    "epochs_completed": len(history),
                    "best_validation_loss": best_loss,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        history_path = destination / "history.csv"
        with history_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "val_loss"])
            writer.writeheader()
            writer.writerows(history)
        if not best_path.exists():
            raise RuntimeError("Training completed without saving a best checkpoint.")
        return history