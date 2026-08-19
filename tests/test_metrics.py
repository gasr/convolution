import numpy as np
import pytest

from astroblur.degradation import gaussian_psf
from astroblur.metrics import measure_star, ringing_score


def test_star_measurement_recovers_flux_and_fwhm() -> None:
    image = np.zeros((65, 65), dtype=np.float32)
    psf = gaussian_psf(31, 3.0)
    image[17:48, 17:48] = psf * 10000.0

    measurement = measure_star(image, (32, 32), radius=12, background=0.0)

    assert measurement.flux == pytest.approx(10000.0, rel=1e-3)
    assert measurement.fwhm == pytest.approx(3.0, abs=0.5)
    assert measurement.centroid_y == pytest.approx(32.0, abs=0.05)
    assert measurement.centroid_x == pytest.approx(32.0, abs=0.05)


def test_ringing_score_distinguishes_dark_annulus() -> None:
    clean = np.zeros((65, 65), dtype=np.float32)
    ring = clean.copy()
    ring[32, 32] = 100.0
    ring[32, 36] = -10.0

    assert ringing_score(clean, (32, 32), 2, 8) == 0.0
    assert ringing_score(ring, (32, 32), 2, 8) > 0.0
