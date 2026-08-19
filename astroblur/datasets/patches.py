"""On-the-fly synthetic training patches."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from astroblur.degradation import DegradationConfig, degrade_image
from astroblur.datasets.sampling import PATCH_CATEGORIES, choose_category, classify_patch


class SyntheticPatchDataset:
    """Sample reproducible degraded/target patches from sharp mono images.

    Images stay in their original linear units. No per-patch min/max scaling is
    performed, so integrated flux remains comparable between samples.
    """

    def __init__(
        self,
        sharp_images: Sequence[np.ndarray],
        degradation: DegradationConfig,
        patch_size: int = 256,
        samples_per_epoch: int = 10_000,
        seed: int = 0,
        category_weights: dict[str, float] | None = None,
    ) -> None:
        if not sharp_images:
            raise ValueError("at least one sharp image is required")
        if patch_size < 16 or patch_size % 8:
            raise ValueError("patch_size must be divisible by 8 and >= 16")
        if samples_per_epoch < 1:
            raise ValueError("samples_per_epoch must be positive")
        self.images = tuple(self._validate_image(image) for image in sharp_images)
        self.degradation = degradation
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.category_weights = category_weights
        if category_weights is not None:
            if set(category_weights) - set(PATCH_CATEGORIES):
                raise ValueError(f"category_weights keys must be in {PATCH_CATEGORIES}")
            if any(weight < 0 for weight in category_weights.values()) or not any(category_weights.values()):
                raise ValueError("category weights must include at least one positive value")

    @staticmethod
    def _validate_image(image: np.ndarray) -> np.ndarray:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim != 2 or not np.isfinite(array).all() or (array < 0).any():
            raise ValueError("sharp images must be finite, non-negative 2-D arrays")
        return array

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_patch(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape
        half = self.patch_size // 2
        row = int(rng.integers(0, height))
        column = int(rng.integers(0, width))
        padded = np.pad(image, ((half, half), (half, half)), mode="reflect")
        row += half
        column += half
        return padded[row - half : row + half, column - half : column + half]

    def __getitem__(self, index: int) -> dict[str, np.ndarray | dict[str, float | str | bool]]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng(self.seed + index)
        requested_category = None
        if self.category_weights is not None:
            requested_category = choose_category(PATCH_CATEGORIES, self.category_weights, rng)
        image_index = int(rng.integers(0, len(self.images)))
        target = self._sample_patch(self.images[image_index], rng)
        if requested_category is not None:
            for _ in range(32):
                if classify_patch(target) == requested_category:
                    break
                image_index = int(rng.integers(0, len(self.images)))
                target = self._sample_patch(self.images[image_index], rng)
        degraded, psf, metadata = degrade_image(target, self.degradation, rng)
        metadata = dict(metadata)
        metadata["image_index"] = image_index
        metadata["patch_size"] = self.patch_size
        metadata["psf_center"] = float(psf[self.degradation.psf_size // 2, self.degradation.psf_size // 2])
        metadata["category"] = classify_patch(target)
        if requested_category is not None:
            metadata["requested_category"] = requested_category
        return {"input": degraded[None, ...], "target": target[None, ...], "metadata": metadata}
