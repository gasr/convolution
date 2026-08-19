import numpy as np
import pytest

from astroblur.degradation import DegradationConfig, degrade_image, gaussian_psf, moffat_psf
from astroblur.utils.reproducibility import seed_everything


def test_psfs_are_normalized_and_centered() -> None:
    for psf in (gaussian_psf(31, 3.0), moffat_psf(31, 3.0)):
        assert psf.dtype == np.float32
        assert np.isclose(psf.sum(), 1.0, atol=1e-6)
        center = np.unravel_index(np.argmax(psf), psf.shape)
        assert center == (15, 15)


def test_psf_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        gaussian_psf(30, 3.0)
    with pytest.raises(ValueError):
        moffat_psf(31, 3.0, beta=1.0)
    with pytest.raises(ValueError):
        gaussian_psf(31, 3.0, ellipticity=1.0)


def test_noise_free_degradation_preserves_expected_flux() -> None:
    sharp = np.zeros((65, 65), dtype=np.float32)
    sharp[32, 32] = 1000.0
    config = DegradationConfig(add_noise=False, background_adu=0.0)

    degraded, psf, metadata = degrade_image(sharp, config, np.random.default_rng(4))

    assert np.isclose(psf.sum(), 1.0, atol=1e-6)
    assert np.isclose(degraded.sum(), sharp.sum(), rtol=1e-5)
    assert metadata["psf_sum"] == pytest.approx(1.0, abs=1e-6)


def test_seeded_degradation_is_reproducible() -> None:
    sharp = np.full((32, 32), 50.0, dtype=np.float32)
    config = DegradationConfig(fwhm=2.5, background_adu=10.0)

    first, _, first_metadata = degrade_image(sharp, config, seed_everything(7))
    second, _, second_metadata = degrade_image(sharp, config, seed_everything(7))

    np.testing.assert_array_equal(first, second)
    assert first_metadata == second_metadata
