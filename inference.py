"""Apply a trained Residual U-Net to a complete FITS image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from astroblur.inference import tiled_predict
from astroblur.io import read_fits, write_fits
from astroblur.models import ResidualUNet


def default_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    capability = torch.cuda.get_device_capability()
    architecture = f"sm_{capability[0]}{capability[1]}"
    return "cuda" if architecture in torch.cuda.get_arch_list() else "cpu"


def load_checkpoint(path: str, device: str) -> ResidualUNet:
    payload = torch.load(path, map_location=device)
    saved_args = payload.get("args", {})
    model = ResidualUNet(base_channels=int(saved_args.get("base_channels", 32)))
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def run(args: argparse.Namespace) -> None:
    device = args.device or default_device()
    image, header = read_fits(args.input)
    model = load_checkpoint(args.checkpoint, device)
    restored = tiled_predict(image, model, args.tile_size, args.overlap, device)
    write_fits(args.output, restored, header, overwrite=args.overwrite)
    print(f"wrote {Path(args.output)} using device={device}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input linear mono FITS")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(_parse_args())
