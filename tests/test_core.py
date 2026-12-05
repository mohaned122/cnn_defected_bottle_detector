"""Synthetic unit tests; no dataset download or GPU is required."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import MVTecDataset
from src.data.transforms import image_to_tensor, mask_to_tensor
from src.evaluation.anomaly_map import anomaly_map, image_anomaly_score
from src.evaluation.metrics import image_metrics, pixel_metrics
from src.evaluation.runner import evaluate
from src.evaluation.threshold import Thresholds, calibrate_thresholds
from src.models.autoencoder import ConvAutoencoder, debug_tensor_shapes, model_summary
from src.models.blocks import conv_output_dim
from src.models.decoder import Decoder
from src.models.encoder import Encoder
from main import read_config
from src.training.losses import reconstruction_loss
from src.utils.checkpoints import load_checkpoint, save_checkpoint


class CoreTests(unittest.TestCase):
    def test_beginner_config_can_load(self) -> None:
        config = read_config("configs/beginner.yaml")
        model = ConvAutoencoder(
            channels=tuple(config["model"]["channels"]),
            kernel_size=config["model"]["kernel_size"],
            downsample=config["model"]["downsample"],
        )
        self.assertEqual(config["training"]["epochs"], 5)
        self.assertEqual(config["data"]["category"], "bottle")
        self.assertEqual(tuple(model.config["channels"]), (16, 32))
        self.assertEqual(config["paths"]["checkpoints"], "checkpoints/beginner")

    def test_pillow_image_and_mask_transforms(self) -> None:
        image = Image.new("RGB", (4, 2), (255, 0, 0))
        tensor = image_to_tensor(image, (3, 5))
        self.assertEqual(tuple(tensor.shape), (3, 3, 5))
        self.assertTrue(torch.allclose(tensor[0], torch.ones((3, 5))))
        self.assertTrue(torch.equal(tensor[1:], torch.zeros((2, 3, 5))))
        mask = Image.fromarray(np.array([[0, 255], [0, 0]], dtype=np.uint8))
        mask_tensor = mask_to_tensor(mask, (4, 4))
        self.assertEqual(tuple(mask_tensor.shape), (1, 4, 4))
        self.assertEqual(float(mask_tensor.sum()), 4.0)
        self.assertEqual(float(mask_to_tensor(None, (2, 2)).sum()), 0.0)

    def test_dataset_splits_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bottle"
            for directory in (
                root / "train" / "good",
                root / "test" / "good",
                root / "test" / "scratch",
                root / "ground_truth" / "scratch",
            ):
                directory.mkdir(parents=True)
            for index in range(10):
                Image.new("RGB", (8, 8), (index, 0, 0)).save(
                    root / "train" / "good" / f"{index:03}.png"
                )
            Image.new("RGB", (8, 8)).save(root / "test" / "good" / "000.png")
            Image.new("RGB", (8, 8)).save(root / "test" / "scratch" / "000.png")
            mask = np.zeros((8, 8), dtype=np.uint8)
            mask[2:4, 3:6] = 255
            Image.fromarray(mask).save(root / "ground_truth" / "scratch" / "000_mask.png")
            train = MVTecDataset(temporary, "bottle", "train", (8, 8), 0.2, 7)
            validation = MVTecDataset(temporary, "bottle", "val", (8, 8), 0.2, 7)
            test = MVTecDataset(temporary, "bottle", "test", (8, 8))
            self.assertEqual(len(train), 8)
            self.assertEqual(len(validation), 2)
            self.assertEqual(len(train) + len(validation), 10)
            self.assertTrue(all(sample[0].parts[-3] == "train" for sample in train.samples))
            self.assertEqual(len(test), 2)
            defective = next(test[index] for index in range(len(test)) if test[index]["label"])
            self.assertEqual(float(defective["mask"].sum()), 6.0)
            metrics = evaluate(
                ConvAutoencoder((4, 8)),
                DataLoader(test, batch_size=2),
                torch.device("cpu"),
                thresholds=Thresholds(0.1, 0.1, 0.995, 0.995),
                output_dir=Path(temporary) / "evaluation",
                max_reports=2,
            )
            evaluation_dir = Path(temporary) / "evaluation"
            self.assertEqual(metrics["sample_count"], 2)
            self.assertIn("scratch", metrics["defect_categories"])
            self.assertTrue((evaluation_dir / "metrics.json").is_file())
            self.assertTrue((evaluation_dir / "metrics.csv").is_file())
            self.assertTrue(list((evaluation_dir / "reports").glob("*.png")))

    def test_autoencoder_shapes_and_debug_hooks(self) -> None:
        for downsample in ("maxpool", "strided"):
            model = ConvAutoencoder((8, 16, 24), 3, downsample)
            image = torch.rand(2, 3, 65, 79)
            prediction = model(image)
            self.assertEqual(prediction.shape, image.shape)
            self.assertTrue(torch.all((prediction >= 0) & (prediction <= 1)))
            self.assertEqual(len(model.encode(image)), 3)
            shapes = debug_tensor_shapes(model, (1, 3, 17, 21))
            self.assertTrue(shapes)
            self.assertTrue(any("encoder.stages.1.0" == name for name, _ in shapes))

    def test_encoder_and_decoder_shapes_independently(self) -> None:
        image = torch.rand(2, 3, 35, 47)
        encoder = Encoder(3, (8, 16), downsample="maxpool")
        latent, features = encoder(image)
        self.assertEqual(tuple(latent.shape), (2, 16, 17, 23))
        sizes = [(feature.shape[-2], feature.shape[-1]) for feature in features]
        decoder = Decoder(3, (8, 16))
        self.assertEqual(decoder(latent, sizes, (35, 47)).shape, image.shape)

    def test_summary_does_not_change_batchnorm_state(self) -> None:
        model = ConvAutoencoder((4, 8))
        mean_before = model.encoder.stages[0][1].running_mean.clone()
        model_summary(model, (1, 3, 17, 21))
        self.assertTrue(torch.equal(mean_before, model.encoder.stages[0][1].running_mean))
        self.assertTrue(model.training)

    def test_convolution_output_dimensions(self) -> None:
        self.assertEqual(conv_output_dim(5, 3), 3)
        self.assertEqual(conv_output_dim(5, 3, padding=1), 5)
        self.assertEqual(conv_output_dim(5, 3, stride=2, padding=1), 3)
        self.assertEqual(conv_output_dim(9, 3, dilation=2), 5)
        with self.assertRaises(ValueError):
            conv_output_dim(5, 3, stride=0)

    def test_reconstruction_losses(self) -> None:
        target = torch.zeros(1, 1, 2, 2)
        prediction = torch.ones_like(target)
        self.assertEqual(float(reconstruction_loss(prediction, target, "mse")), 1.0)
        self.assertEqual(float(reconstruction_loss(prediction, target, "l1")), 1.0)
        self.assertEqual(float(reconstruction_loss(prediction, target, "combined")), 1.0)
        with self.assertRaises(ValueError):
            reconstruction_loss(prediction, target, "unknown")

    def test_anomaly_maps_and_scores(self) -> None:
        original = torch.zeros(2, 3, 8, 8)
        reconstruction = original.clone()
        reconstruction[0, :, 3, 4] = 1.0
        errors = anomaly_map(original, reconstruction, "absolute")
        self.assertEqual(tuple(errors.shape), (2, 8, 8))
        self.assertAlmostEqual(float(errors[0, 3, 4]), 1.0)
        self.assertEqual(float(errors[1].sum()), 0.0)
        smoothed = anomaly_map(original, reconstruction, gaussian_sigma=1.0)
        self.assertEqual(smoothed.shape, errors.shape)
        self.assertGreater(float(smoothed[0, 3, 4]), 0.0)
        self.assertGreater(float(image_anomaly_score(errors)[0]), 0.0)

    def test_threshold_calibration_uses_normal_validation_batches(self) -> None:
        class ZeroModel(torch.nn.Module):
            def forward(self, tensor: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(tensor)

        loader = [
            {"image": torch.full((2, 3, 4, 4), 0.2)},
            {"image": torch.full((1, 3, 4, 4), 0.4)},
        ]
        thresholds = calibrate_thresholds(
            ZeroModel(), loader, torch.device("cpu"), 0.9, 0.9
        )
        self.assertAlmostEqual(thresholds.pixel, 0.4, places=5)
        self.assertGreater(thresholds.image, 0.0)

    def test_image_and_pixel_metrics(self) -> None:
        result = image_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.2, 0.8, 0.9]),
            np.array([0, 0, 1, 1]),
        )
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])
        masks = np.array([[[0, 1], [0, 1]]], dtype=np.uint8)
        maps = masks.astype(np.float32)
        pixel_result = pixel_metrics(masks, maps, 0.5)
        self.assertEqual(pixel_result["pixel_roc_auc"], 1.0)
        self.assertEqual(pixel_result["iou"], 1.0)
        self.assertEqual(pixel_result["dice"], 1.0)

    def test_checkpoint_round_trip(self) -> None:
        model = ConvAutoencoder((4, 8), kernel_size=3)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            optimizer = torch.optim.Adam(model.parameters())
            save_checkpoint(path, model, optimizer, epoch=3, best_loss=0.25)
            restored = ConvAutoencoder((4, 8), kernel_size=3)
            checkpoint = load_checkpoint(path, restored, "cpu")
            self.assertEqual(checkpoint["epoch"], 3)
            for left, right in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(left, right))


if __name__ == "__main__":
    unittest.main()
