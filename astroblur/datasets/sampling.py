"""Robust patch categorization for stratified sampling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PATCH_CATEGORIES = ("star", "structure", "background")


def classify_patch(patch: np.ndarray, noise_floor: float | None = None) -> str:
    """Classify a linear patch using robust contrast and high-frequency content.

    This is an intentionally conservative sampler heuristic, not a scientific
    source detector. Final metrics must still use explicit star masks/catalogs.
    """
    value = np.asarray(patch, dtype=np.float32)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("patch must be a finite 2-D array")
    median = float(np.median(value))
    deviation = np.abs(value - median)
    mad = float(np.median(deviation))
    scale = max(1.4826 * mad, np.finfo(np.float32).eps if noise_floor is None else noise_floor)
    peak_signal = float(np.max(value) - median) / scale
    high_frequency = float(np.mean(np.abs(value - _blur(value)))) / scale
    compact_signal = float(np.mean(value > median + 5.0 * scale))
    if peak_signal >= 8.0 and high_frequency >= 1.0 and compact_signal <= 0.02:
        return "star"
    if high_frequency >= 0.75 or peak_signal >= 3.0:
        return "structure"
    return "background"


def _blur(value: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(value, sigma=2.0, mode="reflect")


def choose_category(
    available: Sequence[str],
    weights: dict[str, float],
    rng: np.random.Generator,
) -> str:
    """Choose a requested category using normalized non-zero weights."""
    if not available:
        raise ValueError("available categories cannot be empty")
    candidates = [category for category in available if weights.get(category, 0.0) > 0]
    if not candidates:
        raise ValueError("at least one available category needs positive weight")
    probabilities = np.array([weights.get(category, 0.0) for category in candidates], dtype=np.float64)
    probabilities /= probabilities.sum()
    return str(rng.choice(candidates, p=probabilities))
