"""Choose where PyTorch performs calculations."""

import torch


def get_device() -> torch.device:
    """Use an NVIDIA CUDA GPU when available; otherwise use the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
