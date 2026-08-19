import numpy as np
import pytest


def test_train_one_epoch_writes_checkpoint(tmp_path) -> None:
    pytest.importorskip("torch")
    from astropy.io import fits
    from train import train, _parse_args

    train_path = tmp_path / "train.fits"
    valid_path = tmp_path / "valid.fits"
    image = np.zeros((32, 32), dtype=np.float32)
    image[16, 16] = 1000.0
    fits.PrimaryHDU(image).writeto(train_path)
    fits.PrimaryHDU(image).writeto(valid_path)
    checkpoint = tmp_path / "model.pt"
    args = _parse_args.__globals__["argparse"].Namespace(
        train=[str(train_path)], valid=[str(valid_path)], checkpoint=str(checkpoint),
        epochs=1, batch_size=1, patch_size=16, samples_per_epoch=1,
        validation_samples=1, base_channels=4, learning_rate=1e-3,
        fwhm=2.0, beta=4.765, background=0.0, read_noise=0.0, gain=1.0,
        seed=2, device="cpu",
    )

    train(args)

    assert checkpoint.exists()
