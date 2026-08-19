"""Physically motivated synthetic degradation for linear astronomical images."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from .psf import gaussian_psf, moffat_psf


@dataclass(frozen=True)
class DegradationConfig:
    psf_kind: str = "moffat"
    psf_size: int = 31
    fwhm: float = 3.0
    beta: float = 4.765
    ellipticity: float = 0.0
    angle_deg: float = 0.0
    gain_e_per_adu: float = 1.0
    read_noise_e: float = 3.0
    background_adu: float = 100.0
    background_gradient_adu: float = 0.0
    add_noise: bool = True

    def __post_init__(self) -> None:
        if self.psf_kind not in {"moffat", "gaussian"}:
            raise ValueError("psf_kind must be 'moffat' or 'gaussian'")
        if self.gain_e_per_adu <= 0 or self.read_noise_e < 0:
            raise ValueError("gain must be positive and read noise non-negative")
        if self.background_adu < 0 or self.background_gradient_adu < 0:
            raise ValueError("background values must be non-negative")

    def to_dict(self) -> dict[str, float | str | bool]:
        return asdict(self)


def _background(shape: tuple[int, int], config: DegradationConfig) -> np.ndarray:
    rows, cols = shape
    x = np.linspace(-0.5, 0.5, cols, dtype=np.float32)
    return config.background_adu + config.background_gradient_adu * x[None, :]


def _make_psf(config: DegradationConfig) -> np.ndarray:
    if config.psf_kind == "gaussian":
        return gaussian_psf(config.psf_size, config.fwhm, config.ellipticity, config.angle_deg)
    return moffat_psf(
        config.psf_size,
        config.fwhm,
        config.beta,
        config.ellipticity,
        config.angle_deg,
    )


def degrade_image(
    sharp: np.ndarray,
    config: DegradationConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str | bool]]:
    """Blur and add detector noise to a non-negative linear image.

    Returns ``(degraded, psf, metadata)``. The supplied image is interpreted in
    ADU; Poisson sampling is performed after conversion to electrons.
    """
    image = np.asarray(sharp, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("sharp image must be 2-D")
    if not np.isfinite(image).all() or (image < 0).any():
        raise ValueError("sharp image must be finite and non-negative")
    rng = np.random.default_rng() if rng is None else rng
    psf = _make_psf(config)
    blurred = fftconvolve(image, psf, mode="same")
    signal_adu = np.maximum(blurred + _background(image.shape, config), 0.0)
    if config.add_noise:
        signal_e = signal_adu * config.gain_e_per_adu
        noisy_e = rng.poisson(signal_e).astype(np.float32)
        noisy_e += rng.normal(0.0, config.read_noise_e, image.shape).astype(np.float32)
        degraded = noisy_e / config.gain_e_per_adu
    else:
        degraded = signal_adu
    metadata = config.to_dict()
    metadata["psf_sum"] = float(psf.sum())
    metadata["background_mean_adu"] = float(_background(image.shape, config).mean())
    return degraded.astype(np.float32), psf, metadata
