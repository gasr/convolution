"""Image-level quality metrics without optional scikit-image dependencies."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float | None = None) -> float:
    """Compute PSNR in the supplied linear image units."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    mse = float(np.mean((prediction - target) ** 2))
    if mse == 0:
        return float("inf")
    scale = float(np.max(target) - np.min(target) if data_range is None else data_range)
    if scale <= 0:
        raise ValueError("data_range must be positive")
    return float(10.0 * np.log10(scale**2 / mse))


def ssim(prediction: np.ndarray, target: np.ndarray, window_size: int = 7) -> float:
    """Compute a luminance/contrast SSIM approximation over the whole image."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("prediction and target must be matching 2-D images")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")
    dynamic_range = max(
        float(target.max() - target.min()),
        float(np.max(np.abs(target))),
        1.0,
    )
    c1 = (0.01 * dynamic_range) ** 2
    c2 = (0.03 * dynamic_range) ** 2
    mean_prediction = uniform_filter(prediction, window_size, mode="reflect")
    mean_target = uniform_filter(target, window_size, mode="reflect")
    mean_prediction_squared = uniform_filter(prediction**2, window_size, mode="reflect")
    mean_target_squared = uniform_filter(target**2, window_size, mode="reflect")
    covariance = uniform_filter(prediction * target, window_size, mode="reflect") - mean_prediction * mean_target
    variance_prediction = np.maximum(mean_prediction_squared - mean_prediction**2, 0.0)
    variance_target = np.maximum(mean_target_squared - mean_target**2, 0.0)
    numerator = (2 * mean_prediction * mean_target + c1) * (2 * covariance + c2)
    denominator = (mean_prediction**2 + mean_target**2 + c1) * (variance_prediction + variance_target + c2)
    return float(np.mean(numerator / np.maximum(denominator, np.finfo(np.float64).eps)))


def background_statistics(
    image: np.ndarray,
    background_mask: np.ndarray,
    target: np.ndarray | None = None,
) -> dict[str, float]:
    """Return robust background median/MAD and optional target differences."""
    value = np.asarray(image, dtype=np.float64)
    mask = np.asarray(background_mask, dtype=bool)
    if value.shape != mask.shape:
        raise ValueError("background mask must match image shape")
    samples = value[mask]
    if samples.size == 0:
        raise ValueError("background mask selects no pixels")
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples - median)))
    result = {"median": median, "mad": mad}
    if target is not None:
        target_value = np.asarray(target, dtype=np.float64)
        if target_value.shape != value.shape:
            raise ValueError("target must match image shape")
        result["median_error"] = median - float(np.median(target_value[mask]))
    return result
