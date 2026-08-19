import json

import numpy as np
from astropy.io import fits

from evaluate import evaluate


def test_evaluate_writes_classical_comparison_report(tmp_path) -> None:
    target_path = tmp_path / "target.fits"
    output_path = tmp_path / "report.json"
    image = np.zeros((32, 32), dtype=np.float32)
    image[16, 16] = 1000.0
    fits.PrimaryHDU(image).writeto(target_path)
    from argparse import Namespace

    report = evaluate(
        Namespace(
            target=str(target_path), output=str(output_path), checkpoint=None, device="cpu",
            seed=4, psf_kind="gaussian", psf_size=9, fwhm=2.5, beta=4.765,
            ellipticity=0.0, angle=0.0, gain=1.0, read_noise=0.0, background=0.0,
            background_border=4, center_y=16.0, center_x=16.0, star_radius=8,
            wiener_noise=1e-3, rl_iterations=3,
        )
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert set(report["methods"]) == {"identity", "wiener", "richardson_lucy"}
    assert saved["degradation"]["psf_kind"] == "gaussian"
    assert report["methods"]["identity"]["target_fwhm"] > 0
