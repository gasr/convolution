import numpy as np
import pytest

from astroblur.datasets import SyntheticPatchDataset
from astroblur.degradation import DegradationConfig


def test_dataset_returns_reproducible_channel_first_patches() -> None:
    image = np.zeros((40, 50), dtype=np.float32)
    image[20, 25] = 1000.0
    dataset = SyntheticPatchDataset(
        [image],
        DegradationConfig(add_noise=False, background_adu=0.0),
        patch_size=16,
        samples_per_epoch=2,
        seed=9,
    )

    first = dataset[0]
    second = dataset[0]
    assert first["input"].shape == (1, 16, 16)
    assert first["target"].dtype == np.float32
    np.testing.assert_array_equal(first["input"], second["input"])
    np.testing.assert_array_equal(first["target"], second["target"])


def test_dataset_rejects_odd_patch_size() -> None:
    with pytest.raises(ValueError, match="divisible by 8"):
        SyntheticPatchDataset([np.ones((32, 32), dtype=np.float32)], DegradationConfig(), patch_size=15)

    with pytest.raises(ValueError, match="divisible by 8"):
        SyntheticPatchDataset([np.ones((32, 32), dtype=np.float32)], DegradationConfig(), patch_size=18)


def test_residual_unet_preserves_shape_and_zero_residual_identity() -> None:
    torch = pytest.importorskip("torch")
    from astroblur.models import ResidualUNet

    model = ResidualUNet(base_channels=4)
    for parameter in model.parameters():
        parameter.data.zero_()
    value = torch.randn(1, 1, 32, 32)

    output = model(value)
    assert output.shape == value.shape
    torch.testing.assert_close(output, value)
