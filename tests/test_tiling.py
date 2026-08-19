import numpy as np
import pytest


torch = pytest.importorskip("torch")

from astroblur.inference import tiled_predict


class AddConstant(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 2.0


def test_tiled_predict_preserves_shape_and_constant_transform() -> None:
    image = np.arange(45 * 53, dtype=np.float32).reshape(45, 53)
    restored = tiled_predict(image, AddConstant(), tile_size=16, overlap=4)

    assert restored.shape == image.shape
    np.testing.assert_allclose(restored, image + 2.0, rtol=1e-6, atol=1e-5)


def test_tiled_predict_rejects_invalid_tile_size() -> None:
    with pytest.raises(ValueError, match="divisible by 8"):
        tiled_predict(np.zeros((32, 32), dtype=np.float32), AddConstant(), tile_size=18)
