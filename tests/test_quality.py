import numpy as np
import pytest

from astroblur.metrics import background_statistics, psnr, ssim


def test_quality_metrics_identical_images() -> None:
    image = np.ones((16, 16), dtype=np.float32)
    assert psnr(image, image, data_range=1.0) == float("inf")
    assert ssim(image, image) == pytest.approx(1.0)
    stats = background_statistics(image, np.ones_like(image, dtype=bool))
    assert stats["median"] == pytest.approx(1.0)
    assert stats["mad"] == pytest.approx(0.0)


def test_quality_metrics_validate_shapes() -> None:
    with pytest.raises(ValueError):
        psnr(np.zeros((4, 4)), np.zeros((3, 3)), data_range=1.0)
    with pytest.raises(ValueError):
        ssim(np.zeros((4, 4)), np.zeros((4, 4)), window_size=4)
