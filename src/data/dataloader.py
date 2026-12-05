"""Make small batches of images for training, validation, or testing."""

from pathlib import Path
from torch.utils.data import DataLoader
from src.data.dataset import MVTecDataset, Split
from src.data.transforms import ImageSize


def make_loader(
    root: str | Path,
    category: str,
    split: Split,# Literal["train", "test", "validation"]
    image_size: ImageSize,
    batch_size: int,
    validation_fraction: float = 0.1,# 10% of ds for validation
    seed: int = 42,
    workers: int = 0,#number of GPU worker [subprocesses]
) -> DataLoader:
    """Create a loader; a batch of images has shape (batch, 3, height, width)."""
    # Dataset handles where the files come from; DataLoader handles batching.
    dataset = MVTecDataset(
        root, category, split, image_size, validation_fraction, seed
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        # Shuffle training examples to avoid learning an accidental file order.
        # Keep validation/test order steady so results are easy to inspect.
        shuffle=split == "train",
        num_workers=workers,
        pin_memory=False,
    )