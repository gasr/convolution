"""Pixel-domain restoration losses."""

from __future__ import annotations

import torch


def charbonnier_loss(prediction: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-3) -> torch.Tensor:
    """Robust smooth L1-like loss for linear image intensities."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return (torch.sqrt((prediction - target).square() + epsilon**2) - epsilon).mean()
