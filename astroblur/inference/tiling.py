"""Overlap-tile inference for full-size mono images."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _starts(length: int, tile_size: int, step: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _blend_window(tile_size: int, dtype: np.dtype[np.float32]) -> np.ndarray:
    coordinates = np.arange(tile_size, dtype=np.float32)
    one_dimensional = 0.5 - 0.5 * np.cos(np.pi * (coordinates + 1.0) / (tile_size + 1.0))
    return np.outer(one_dimensional, one_dimensional).astype(dtype)


def tiled_predict(
    image: np.ndarray,
    model: Callable[[object], object],
    tile_size: int = 256,
    overlap: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """Run a PyTorch-like model over an image and blend overlapping tiles.

    The model must accept a tensor shaped ``[1, 1, H, W]`` and return the same
    shape. Reflection padding handles borders and the returned array matches
    the original image shape exactly.
    """
    import torch

    value = np.asarray(image, dtype=np.float32)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("image must be a finite 2-D array")
    if tile_size < 16 or tile_size % 8:
        raise ValueError("tile_size must be divisible by 8 and >= 16")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    step = tile_size - overlap
    height, width = value.shape
    pad_y = max(0, tile_size - height)
    pad_x = max(0, tile_size - width)
    padded = np.pad(value, ((0, pad_y), (0, pad_x)), mode="reflect")
    padded_height, padded_width = padded.shape
    output = np.zeros_like(padded, dtype=np.float32)
    weights = np.zeros_like(padded, dtype=np.float32)
    window = _blend_window(tile_size, np.dtype(np.float32))
    model_device = torch.device(device)
    with torch.no_grad():
        for top in _starts(padded_height, tile_size, step):
            for left in _starts(padded_width, tile_size, step):
                tile = padded[top : top + tile_size, left : left + tile_size]
                tensor = torch.from_numpy(tile[None, None]).to(model_device)
                prediction = model(tensor)
                if not isinstance(prediction, torch.Tensor) or prediction.shape != tensor.shape:
                    raise ValueError("model must return a tensor with the input shape")
                prediction_array = prediction.detach().cpu().numpy()[0, 0].astype(np.float32)
                output[top : top + tile_size, left : left + tile_size] += prediction_array * window
                weights[top : top + tile_size, left : left + tile_size] += window
    restored = output / np.maximum(weights, np.finfo(np.float32).eps)
    return restored[:height, :width].astype(np.float32)
