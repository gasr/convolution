"""Frequency-domain loss with a conservative high-frequency mask."""

from __future__ import annotations

import torch


def fft_high_frequency_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    cutoff_fraction: float = 0.25,
) -> torch.Tensor:
    """Compare FFT magnitudes outside the central low-frequency band."""
    if not 0.0 < cutoff_fraction < 1.0:
        raise ValueError("cutoff_fraction must be between 0 and 1")
    height, width = prediction.shape[-2:]
    y = torch.fft.fftfreq(height, device=prediction.device)[:, None]
    x = torch.fft.fftfreq(width, device=prediction.device)[None, :]
    high_frequency = torch.sqrt(x.square() + y.square()) >= cutoff_fraction * 0.5
    prediction_fft = torch.fft.fft2(prediction, dim=(-2, -1), norm="ortho").abs()
    target_fft = torch.fft.fft2(target, dim=(-2, -1), norm="ortho").abs()
    difference = (prediction_fft - target_fft).abs()
    return difference[..., high_frequency].mean()
