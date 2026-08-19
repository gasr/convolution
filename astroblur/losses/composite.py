"""Weighted restoration loss used by the first training experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .flux import flux_loss
from .frequency import fft_high_frequency_loss
from .pixel import charbonnier_loss
from .spatial import gradient_loss


@dataclass(frozen=True)
class LossWeights:
    pixel: float = 1.0
    gradient: float = 0.10
    fft: float = 0.05
    flux: float = 0.20


class RestorationLoss(nn.Module):
    def __init__(self, weights: LossWeights = LossWeights()) -> None:
        super().__init__()
        if min(weights.pixel, weights.gradient, weights.fft, weights.flux) < 0:
            raise ValueError("loss weights must be non-negative")
        self.weights = weights

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        aperture_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        terms = {
            "pixel": charbonnier_loss(prediction, target),
            "gradient": gradient_loss(prediction, target),
            "fft": fft_high_frequency_loss(prediction, target),
        }
        terms["flux"] = (
            flux_loss(prediction, target, aperture_weights)
            if aperture_weights is not None
            else prediction.new_zeros(())
        )
        total = (
            self.weights.pixel * terms["pixel"]
            + self.weights.gradient * terms["gradient"]
            + self.weights.fft * terms["fft"]
            + self.weights.flux * terms["flux"]
        )
        return total, terms
