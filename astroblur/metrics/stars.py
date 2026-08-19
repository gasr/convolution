"""Measurements for isolated stars in linear mono images."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StarMeasurement:
    flux: float
    fwhm: float
    background: float
    centroid_y: float
    centroid_x: float


def _cutout(image: np.ndarray, center: tuple[float, float], radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.ndim != 2 or radius < 2:
        raise ValueError("image must be 2-D and radius must be >= 2")
    y_center, x_center = center
    y0 = int(round(y_center))
    x0 = int(round(x_center))
    if y0 - radius < 0 or x0 - radius < 0 or y0 + radius >= image.shape[0] or x0 + radius >= image.shape[1]:
        raise ValueError("star aperture must be fully inside the image")
    y, x = np.mgrid[y0 - radius : y0 + radius + 1, x0 - radius : x0 + radius + 1]
    return image[y0 - radius : y0 + radius + 1, x0 - radius : x0 + radius + 1], y, x


def measure_star(
    image: np.ndarray,
    center: tuple[float, float],
    radius: int = 12,
    background: float | None = None,
) -> StarMeasurement:
    """Measure aperture flux and radial half-maximum FWHM for an isolated star."""
    value = np.asarray(image, dtype=np.float64)
    cutout, y, x = _cutout(value, center, radius)
    if not np.isfinite(cutout).all():
        raise ValueError("star cutout contains non-finite values")
    edge = np.concatenate((cutout[0], cutout[-1], cutout[1:-1, 0], cutout[1:-1, -1]))
    local_background = float(np.median(edge) if background is None else background)
    signal = cutout - local_background
    signal = np.maximum(signal, 0.0)
    total = float(signal.sum())
    if total <= 0:
        raise ValueError("star has no positive signal")
    centroid_y = float((signal * y).sum() / total)
    centroid_x = float((signal * x).sum() / total)
    distance = np.sqrt((y - centroid_y) ** 2 + (x - centroid_x) ** 2)
    bins = np.arange(radius + 1, dtype=np.float64)
    radial = np.full(radius + 1, np.nan)
    for index, bin_radius in enumerate(bins):
        annulus = (distance >= bin_radius - 0.5) & (distance < bin_radius + 0.5)
        if annulus.any():
            radial[index] = np.median(signal[annulus])
    peak = float(radial[0])
    if peak <= 0:
        raise ValueError("star peak is not positive")
    half = peak / 2.0
    below = np.flatnonzero(np.nan_to_num(radial, nan=-np.inf) <= half)
    if len(below) == 0 or below[0] == 0:
        raise ValueError("star FWHM is outside the measurement radius")
    index = int(below[0])
    left, right = radial[index - 1], radial[index]
    fraction = 0.0 if left == right else float((half - left) / (right - left))
    fwhm = 2.0 * ((index - 1) + np.clip(fraction, 0.0, 1.0))
    return StarMeasurement(total, fwhm, local_background, centroid_y, centroid_x)
