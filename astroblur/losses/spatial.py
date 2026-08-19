"""Spatial derivative losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gradient(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return value[..., :, 1:] - value[..., :, :-1], value[..., 1:, :] - value[..., :-1, :]


def gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 difference between horizontal and vertical finite differences."""
    prediction_x, prediction_y = _gradient(prediction)
    target_x, target_y = _gradient(target)
    return F.l1_loss(prediction_x, target_x) + F.l1_loss(prediction_y, target_y)
