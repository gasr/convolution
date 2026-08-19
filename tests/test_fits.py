import numpy as np
import pytest

fits = pytest.importorskip("astropy.io.fits")

from astroblur.io import read_fits, write_fits


def test_fits_round_trip_preserves_float32_and_header(tmp_path) -> None:
    path = tmp_path / "image.fits"
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    header = fits.Header()
    header["GAIN"] = 1.7

    write_fits(path, image, header, overwrite=True)
    loaded, loaded_header = read_fits(path)

    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, image)
    assert loaded_header["GAIN"] == pytest.approx(1.7)


def test_fits_reader_rejects_non_mono(tmp_path) -> None:
    path = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.zeros((2, 4, 4), dtype=np.float32)).writeto(path)

    with pytest.raises(ValueError, match="2-D"):
        read_fits(path)
