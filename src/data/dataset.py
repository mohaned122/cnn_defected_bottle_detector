import random
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import ImageSize, image_to_tensor, mask_to_tensor

Split = Literal["train", "val", "test"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class MVTecDataset(Dataset[dict[str, Any]]):
    """Find images for one category and return them as model-ready examples."""

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: Split,
        image_size: ImageSize = (256, 256),
        validation_fraction: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.category_root = self.root / category

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported MVTec split: {split}")
        if not self.category_root.is_dir():
            raise FileNotFoundError(f"MVTec category directory not found: {self.category_root}")
        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1).")

        if split in ("train", "val"):
            # Only good training photos are allowed into training and validation.
            normal_dir = self.category_root / "train" / "good"
            normal_images = self._images_in(normal_dir)
            if not normal_images:
                raise FileNotFoundError(f"No training images found in {normal_dir}")
            order = sorted(normal_images, key=lambda path: path.name)
            # Use a local seeded shuffle so the validation selection is repeatable.
            random.Random(seed).shuffle(order)
            validation_count = (
                max(1, round(len(order) * validation_fraction))
                if validation_fraction > 0 and len(order) > 1
                else 0
            )
            # Keep validation images out of the training image list.
            validation_paths = set(order[:validation_count])
            self.samples = [
                (path, None, "good", 0)
                for path in order
                if (split == "val") == (path in validation_paths)
            ]
            if not self.samples:
                raise ValueError(f"The {split} split is empty; check validation_fraction.")
        else:
            # Test images are never put into the training loader.
            test_dir = self.category_root / "test"
            self.samples: list[tuple[Path, Path | None, str, int]] = []
            if not test_dir.is_dir():
                raise FileNotFoundError(f"Test directory not found: {test_dir}")
            for defect_dir in sorted(path for path in test_dir.iterdir() if path.is_dir()):
                defect = defect_dir.name
                # The "good" test folder is label 0; each defect folder is label 1.
                label = int(defect != "good")
                for image_path in self._images_in(defect_dir):
                    mask_path = None
                    if label:
                        # MVTec stores a mask named, for example, 001_mask.png
                        # next to test image 001.png in its defect folder.
                        mask_path = (
                            self.category_root
                            / "ground_truth"
                            / defect
                            / f"{image_path.stem}_mask.png"
                        )
                        if not mask_path.is_file():
                            raise FileNotFoundError(
                                f"Ground-truth mask missing for {image_path}: {mask_path}"
                            )
                    self.samples.append((image_path, mask_path, defect, label))
            if not self.samples:
                raise FileNotFoundError(f"No test images found in {test_dir}")

    @staticmethod
    def _images_in(directory: Path) -> list[Path]:
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {directory}")
        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, mask_path, defect, label = self.samples[index]
        # Open each image only when requested; this avoids keeping all pictures
        # in memory at once.
        with Image.open(image_path) as source:
            image = image_to_tensor(source, self.image_size)
        mask = None
        if mask_path is not None:
            with Image.open(mask_path) as source_mask:
                mask = source_mask.copy()
        return {
            # These keys are grouped together by DataLoader into a batch.
            "image": image,
            "mask": mask_to_tensor(mask, self.image_size),
            "label": label,
            "category": self.category,
            "defect": defect,
            "path": str(image_path),
        }