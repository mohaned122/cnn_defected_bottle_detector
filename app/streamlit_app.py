"""Optional Streamlit demo loading a trained checkpoint without training."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from matplotlib import colormaps
import torch
from PIL import Image, UnidentifiedImageError

# Streamlit may put only the app folder on sys.path when launched by file path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.transforms import image_to_tensor
from src.evaluation.anomaly_map import anomaly_map, image_anomaly_score
from src.models.autoencoder import ConvAutoencoder
from src.utils.checkpoints import load_checkpoint
from src.utils.device import get_device


def main() -> None:
    try:
        import streamlit as st
    except ImportError as error:
        raise RuntimeError(
            "The optional UI requires Streamlit. Install it with `uv sync --extra ui`."
        ) from error

    st.set_page_config(page_title="Industrial defect detector", layout="wide")
    st.title("Industrial visual defect detection")
    checkpoint_root = ROOT / "checkpoints"
    available = sorted(
        path.parent.relative_to(checkpoint_root).as_posix()
        for path in checkpoint_root.rglob("best.pt")
        if (path.parent / "thresholds.json").is_file()
    )
    if not available:
        st.info("No calibrated model found. Train a category first with `python main.py train`.")
        return
    # The user selects a trained category and uploads one picture for prediction.
    category = st.selectbox("Category / trained model", available)
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if uploaded is None:
        return
    try:
        with Image.open(uploaded) as source:
            original = source.convert("RGB")
            original_array = np.asarray(original)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"Could not read uploaded image: {error}")
        return

    model_directory = checkpoint_root.joinpath(*category.split("/"))
    checkpoint_path = model_directory / "best.pt"
    threshold_path = model_directory / "thresholds.json"
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load the selected model checkpoint: {error}")
        return
    run_config = checkpoint.get("config", {})
    data_config = run_config.get("data", {})
    evaluation_config = run_config.get("evaluation", {})
    size = tuple(int(value) for value in data_config.get("image_size", (256, 256)))
    model_config = checkpoint.get("model_config", {})
    # Build the same simple autoencoder architecture as training, then load its
    # saved weights. The app only performs inference; it never trains the model.
    model = ConvAutoencoder(
        channels=tuple(model_config.get("channels", (32, 64, 128))),
        kernel_size=int(model_config.get("kernel_size", 3)),
        downsample=str(model_config.get("downsample", "maxpool")),
        in_channels=int(model_config.get("in_channels", 3)),
    ).to(get_device())
    device = get_device()
    load_checkpoint(checkpoint_path, model, device)
    model.eval()
    # Add a batch dimension: one image becomes (1, 3, height, width).
    image_tensor = image_to_tensor(original, size).unsqueeze(0).to(device)
    with torch.no_grad():
        # Forward pass creates a reconstruction; pixel differences create the map.
        reconstruction = model(image_tensor)
        anomaly = anomaly_map(
            image_tensor,
            reconstruction,
            gaussian_sigma=float(evaluation_config.get("gaussian_sigma", 0.0)),
        )
        score = float(
            image_anomaly_score(
                anomaly, float(evaluation_config.get("top_fraction", 0.01))
            )[0]
        )
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    # Apply thresholds calibrated on normal validation images.
    binary = (anomaly[0] >= float(thresholds["pixel"])).cpu().numpy()
    heatmap = anomaly[0].cpu().numpy()
    heatmap = (heatmap - heatmap.min()) / max(float(heatmap.max() - heatmap.min()), 1e-8)
    resized_original = image_tensor[0].cpu().permute(1, 2, 0).numpy()
    overlay = (
        0.55 * resized_original
        + 0.45 * colormaps["magma"](heatmap)[..., :3]
    ).clip(0, 1)
    recon_array = reconstruction[0].cpu().permute(1, 2, 0).numpy()
    columns = st.columns(5)
    columns[0].image(original_array, caption="Original", use_container_width=True)
    columns[1].image(recon_array, caption="Reconstruction", clamp=True, use_container_width=True)
    columns[2].image(heatmap, caption="Anomaly heatmap", use_container_width=True)
    columns[3].image(overlay, caption="Heatmap overlay", use_container_width=True)
    columns[4].image(binary.astype(np.uint8) * 255, caption="Predicted mask", use_container_width=True)
    prediction = "defective" if score >= float(thresholds["image"]) else "normal"
    st.metric("Anomaly score", f"{score:.6f}")
    st.write(f"Prediction: **{prediction}**")


if __name__ == "__main__":
    main()
