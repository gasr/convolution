"""Classical reference restorations used to benchmark the neural model."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def _validate(image: np.ndarray, psf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(psf, dtype=np.float32)
    if value.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and PSF must be 2-D")
    if not np.isfinite(value).all() or not np.isfinite(kernel).all():
        raise ValueError("image and PSF must be finite")
    if (kernel < 0).any() or kernel.sum() <= 0:
        raise ValueError("PSF must be non-negative with positive sum")
    return value, kernel / kernel.sum()


def identity(image: np.ndarray) -> np.ndarray:
    """Return the input baseline without changing dtype or values."""
    value = np.asarray(image, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError("image must be 2-D")
    return value.copy()


def wiener(image: np.ndarray, psf: np.ndarray, noise_power: float = 1e-3) -> np.ndarray:
    """Apply a stabilized Wiener filter with a known, spatially constant PSF."""
    value, kernel = _validate(image, psf)
    if noise_power < 0:
        raise ValueError("noise_power must be non-negative")
    shape = value.shape
    padded_kernel = np.zeros(shape, dtype=np.float32)
    kernel_slices = tuple(slice(0, size) for size in kernel.shape)
    padded_kernel[kernel_slices] = kernel
    padded_kernel = np.roll(padded_kernel, tuple(-(size // 2) for size in kernel.shape), axis=(0, 1))
    transfer = np.fft.fft2(padded_kernel)
    image_fft = np.fft.fft2(value)
    response = np.conj(transfer) / (np.abs(transfer) ** 2 + noise_power)
    result = np.real(np.fft.ifft2(image_fft * response))
    return result.astype(np.float32)


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    iterations: int = 20,
    clip: bool = True,
) -> np.ndarray:
    """Run Richardson-Lucy deconvolution with a fixed PSF and positivity."""
    value, kernel = _validate(image, psf)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    estimate = np.maximum(value, 0.0).astype(np.float32)
    estimate[estimate == 0] = np.finfo(np.float32).eps
    mirrored = kernel[::-1, ::-1]
    for _ in range(iterations):
        blurred = fftconvolve(estimate, kernel, mode="same")
        ratio = value / np.maximum(blurred, np.finfo(np.float32).eps)
        estimate *= fftconvolve(ratio, mirrored, mode="same")
        if clip:
            np.maximum(estimate, 0.0, out=estimate)
    return estimate.astype(np.float32)
