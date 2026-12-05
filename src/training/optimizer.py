"""Create Adam, which adjusts the model's learned filter values."""

import torch


def make_optimizer(
    model: torch.nn.Module, learning_rate: float, weight_decay: float = 0.0
) -> torch.optim.Optimizer:
    """Build the baseline optimizer.

    learning_rate controls the size of weight updates. weight_decay optionally
    discourages very large weights; zero disables that extra penalty.
    """
    return torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
