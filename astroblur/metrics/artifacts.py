"""Simple, interpretable artifact metrics."""

from __future__ import annotations

import numpy as np


def ringing_score(
    image: np.ndarray,
    center: tuple[float, float],
    inner_radius: float,
    outer_radius: float,
    background: float = 0.0,
) -> float:
    """Return negative annular energy normalized by positive core flux.

    This is a screening metric for dark ringing around a positive star; it is
    not a replacement for visual inspection or a full artifact classifier.
    """
    value = np.asarray(image, dtype=np.float64)
    if value.ndim != 2 or not 0 < inner_radius < outer_radius:
        raise ValueError("invalid image or annulus radii")
    y, x = np.indices(value.shape, dtype=np.float64)
    distance = np.sqrt((y - center[0]) ** 2 + (x - center[1]) ** 2)
    annulus = (distance >= inner_radius) & (distance <= outer_radius)
    core = distance < inner_radius
    signal = value - background
    negative_energy = float(np.abs(signal[annulus][signal[annulus] < 0]).sum())
    positive_core = float(np.maximum(signal[core], 0).sum())
    return negative_energy / max(positive_core, np.finfo(np.float64).eps)
