"""Evaluate classical and neural restoration methods on known synthetic degradation.

Example:
    .venv/bin/python evaluate.py --target star.fits --output evaluation.json \
        --center-y 128 --center-x 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from astroblur.baselines import identity, richardson_lucy, wiener
from astroblur.degradation import DegradationConfig, degrade_image
from astroblur.io import read_fits
from astroblur.metrics import background_statistics, measure_star, psnr, ringing_score, ssim


def _border_mask(shape: tuple[int, int], width: int = 8) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if width * 2 >= min(shape):
        raise ValueError("background border is too wide for image")
    mask[:width] = True
    mask[-width:] = True
    mask[:, :width] = True
    mask[:, -width:] = True
    return mask


def _load_model(checkpoint: str, device: str) -> tuple[Any, Any]:
    import torch

    from astroblur.models import ResidualUNet

    payload = torch.load(checkpoint, map_location=device)
    saved_args = payload.get("args", {})
    model = ResidualUNet(base_channels=int(saved_args.get("base_channels", 32)))
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, torch


def _predict_model(model: Any, torch: Any, image: np.ndarray, device: str) -> np.ndarray:
    height, width = image.shape
    if height % 8 or width % 8:
        raise ValueError("neural evaluation requires image dimensions divisible by 8")
    with torch.no_grad():
        value = torch.from_numpy(image[None, None]).to(device=device, dtype=torch.float32)
        return model(value).squeeze().cpu().numpy().astype(np.float32)


def _method_metrics(
    name: str,
    prediction: np.ndarray,
    target: np.ndarray,
    center: tuple[float, float],
    radius: int,
    background_mask: np.ndarray,
) -> dict[str, float | dict[str, float]]:
    result: dict[str, float | dict[str, float]] = {
        "psnr": psnr(prediction, target),
        "ssim": ssim(prediction, target),
        "ringing_score": ringing_score(prediction, center, radius / 3, radius),
        "background": background_statistics(prediction, background_mask, target),
    }
    try:
        measurement = measure_star(prediction, center, radius, background=0.0)
        target_measurement = measure_star(target, center, radius, background=0.0)
        result["fwhm"] = measurement.fwhm
        result["target_fwhm"] = target_measurement.fwhm
        result["fwhm_error"] = measurement.fwhm - target_measurement.fwhm
        result["flux"] = measurement.flux
        result["target_flux"] = target_measurement.flux
        result["flux_error_fraction"] = (measurement.flux - target_measurement.flux) / max(
            abs(target_measurement.flux), np.finfo(np.float64).eps
        )
    except ValueError:
        result["star_metrics_unavailable"] = 1.0
    return result


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    target, _ = read_fits(args.target)
    if target.shape[0] % 8 or target.shape[1] % 8:
        raise ValueError("target dimensions must be divisible by 8")
    center = (args.center_y, args.center_x)
    config = DegradationConfig(
        psf_kind=args.psf_kind,
        psf_size=args.psf_size,
        fwhm=args.fwhm,
        beta=args.beta,
        ellipticity=args.ellipticity,
        angle_deg=args.angle,
        gain_e_per_adu=args.gain,
        read_noise_e=args.read_noise,
        background_adu=args.background,
    )
    degraded, psf, metadata = degrade_image(target, config, np.random.default_rng(args.seed))
    predictions: dict[str, np.ndarray] = {
        "identity": identity(degraded),
        "wiener": wiener(degraded, psf, args.wiener_noise),
        "richardson_lucy": richardson_lucy(degraded, psf, args.rl_iterations),
    }
    if args.checkpoint:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, torch_module = _load_model(args.checkpoint, device)
        predictions["residual_unet"] = _predict_model(model, torch_module, degraded, device)
    background_mask = _border_mask(target.shape, args.background_border)
    report = {
        "target": str(args.target),
        "seed": args.seed,
        "degradation": metadata,
        "methods": {
            name: _method_metrics(name, prediction, target, center, args.star_radius, background_mask)
            for name, prediction in predictions.items()
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="sharp target FITS image")
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--psf-kind", choices=("moffat", "gaussian"), default="moffat")
    parser.add_argument("--psf-size", type=int, default=31)
    parser.add_argument("--fwhm", type=float, default=3.0)
    parser.add_argument("--beta", type=float, default=4.765)
    parser.add_argument("--ellipticity", type=float, default=0.0)
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--read-noise", type=float, default=3.0)
    parser.add_argument("--background", type=float, default=100.0)
    parser.add_argument("--background-border", type=int, default=8)
    parser.add_argument("--center-y", type=float, required=True)
    parser.add_argument("--center-x", type=float, required=True)
    parser.add_argument("--star-radius", type=int, default=12)
    parser.add_argument("--wiener-noise", type=float, default=1e-3)
    parser.add_argument("--rl-iterations", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(_parse_args())
