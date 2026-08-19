import numpy as np
import pytest

from astroblur.baselines import identity, richardson_lucy, wiener
from astroblur.degradation import gaussian_psf


def test_identity_returns_copy() -> None:
    image = np.ones((16, 16), dtype=np.float32)
    restored = identity(image)
    np.testing.assert_array_equal(restored, image)
    assert restored is not image


def test_classical_baselines_preserve_shape_and_finite_values() -> None:
    image = np.zeros((33, 33), dtype=np.float32)
    image[16, 16] = 1000.0
    psf = gaussian_psf(9, 2.5)

    restored_wiener = wiener(image, psf, noise_power=0.01)
    restored_rl = richardson_lucy(image, psf, iterations=3)

    for restored in (restored_wiener, restored_rl):
        assert restored.shape == image.shape
        assert restored.dtype == np.float32
        assert np.isfinite(restored).all()
    assert (restored_rl >= 0).all()


def test_baselines_reject_invalid_parameters() -> None:
    image = np.ones((8, 8), dtype=np.float32)
    psf = gaussian_psf(5, 2.0)
    with pytest.raises(ValueError):
        wiener(image, psf, noise_power=-1)
    with pytest.raises(ValueError):
        richardson_lucy(image, psf, iterations=0)
