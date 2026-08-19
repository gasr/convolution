"""Analytic, normalized PSFs used by the synthetic degradation pipeline."""

from __future__ import annotations

import numpy as np


def _validate_size(size: int) -> None:
    if size < 3 or size % 2 == 0:
        raise ValueError("PSF size must be an odd integer >= 3")


def _rotated_coordinates(size: int, ellipticity: float, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    _validate_size(size)
    if not 0.0 <= ellipticity < 1.0:
        raise ValueError("ellipticity must be in [0, 1)")
    coordinates = np.arange(size, dtype=np.float64) - size // 2
    x, y = np.meshgrid(coordinates, coordinates)
    angle = np.deg2rad(angle_deg)
    rotated_x = x * np.cos(angle) + y * np.sin(angle)
    rotated_y = -x * np.sin(angle) + y * np.cos(angle)
    return rotated_x, rotated_y


def _normalize(psf: np.ndarray) -> np.ndarray:
    result = psf / psf.sum()
    return result.astype(np.float32)


def gaussian_psf(
    size: int,
    fwhm: float,
    ellipticity: float = 0.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Return a unit-flux elliptical Gaussian PSF."""
    if fwhm <= 0:
        raise ValueError("fwhm must be positive")
    x, y = _rotated_coordinates(size, ellipticity, angle_deg)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    axis_ratio = 1.0 - ellipticity
    psf = np.exp(-0.5 * (x**2 / sigma**2 + y**2 / (sigma * axis_ratio) ** 2))
    return _normalize(psf)


def moffat_psf(
    size: int,
    fwhm: float,
    beta: float = 4.765,
    ellipticity: float = 0.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Return a unit-flux elliptical Moffat PSF."""
    if fwhm <= 0:
        raise ValueError("fwhm must be positive")
    if beta <= 1.0:
        raise ValueError("beta must be greater than 1")
    x, y = _rotated_coordinates(size, ellipticity, angle_deg)
    axis_ratio = 1.0 - ellipticity
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    radius_squared = x**2 / alpha**2 + y**2 / (alpha * axis_ratio) ** 2
    return _normalize((1.0 + radius_squared) ** (-beta))
