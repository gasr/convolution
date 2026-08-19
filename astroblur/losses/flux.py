"""Differentiable integrated-flux loss for supplied star apertures."""

from __future__ import annotations

import torch


def flux_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    aperture_weights: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Penalize relative flux changes in soft aperture maps.

    ``aperture_weights`` has shape ``[batch, stars, height, width]`` and is
    prepared by the data pipeline from fixed star positions/masks.
    """
    if aperture_weights.ndim != 4 or aperture_weights.shape[0] != prediction.shape[0]:
        raise ValueError("aperture_weights must have shape [batch, stars, height, width]")
    if aperture_weights.shape[-2:] != prediction.shape[-2:]:
        raise ValueError("aperture and image spatial shapes must match")
    prediction_flux = (prediction.unsqueeze(1) * aperture_weights.unsqueeze(2)).sum(dim=(-2, -1))
    target_flux = (target.unsqueeze(1) * aperture_weights.unsqueeze(2)).sum(dim=(-2, -1))
    relative_error = (prediction_flux - target_flux) / target_flux.abs().clamp_min(epsilon)
    return relative_error.abs().mean()
