"""FITS I/O with explicit float32 handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits


def read_fits(path: str | Path) -> tuple[np.ndarray, fits.Header]:
    """Read the primary FITS image as a 2-D float32 array and copy its header."""
    with fits.open(path, memmap=False) as hdul:
        if hdul[0].data is None:
            raise ValueError("FITS primary HDU has no image data")
        data = np.asarray(hdul[0].data)
        if data.ndim != 2:
            raise ValueError(f"expected a 2-D mono image, got {data.ndim}-D data")
        return data.astype(np.float32, copy=True), hdul[0].header.copy()


def write_fits(
    path: str | Path,
    image: np.ndarray,
    header: fits.Header | None = None,
    overwrite: bool = False,
) -> None:
    """Write a finite 2-D image as float32 while preserving the supplied header."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("FITS output must be a 2-D image")
    if not np.isfinite(array).all():
        raise ValueError("FITS output contains non-finite values")
    fits.PrimaryHDU(data=array.astype(np.float32, copy=False), header=header).writeto(
        Path(path), overwrite=overwrite
    )
