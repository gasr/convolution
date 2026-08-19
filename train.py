"""Train the first residual AstroBlur model on FITS images.

Example:
    .venv/bin/python train.py --train data/train/*.fits --valid data/valid/*.fits \
        --epochs 10 --patch-size 256 --checkpoint checkpoints/model.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from astroblur.datasets import SyntheticPatchDataset
from astroblur.degradation import DegradationConfig
from astroblur.io import read_fits
from astroblur.losses import RestorationLoss
from astroblur.models import ResidualUNet
from astroblur.utils.reproducibility import seed_everything


def _load_images(paths: list[str]) -> list[np.ndarray]:
    if not paths:
        raise ValueError("at least one FITS path is required")
    return [read_fits(path)[0] for path in paths]


def _default_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    capability = torch.cuda.get_device_capability()
    architecture = f"sm_{capability[0]}{capability[1]}"
    if architecture not in torch.cuda.get_arch_list():
        print(f"CUDA architecture {architecture} is unsupported by this PyTorch build; using CPU")
        return torch.device("cpu")
    return torch.device("cuda")


def _run_epoch(
    model: ResidualUNet,
    loader: DataLoader,
    criterion: RestorationLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batches = 0
    for batch in loader:
        inputs = batch["input"].to(device=device, dtype=torch.float32)
        targets = batch["target"].to(device=device, dtype=torch.float32)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            predictions = model(inputs)
            loss, _ = criterion(predictions, targets)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach().cpu())
        batches += 1
    return total_loss / max(batches, 1)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(args.device) if args.device else _default_device()
    degradation = DegradationConfig(
        fwhm=args.fwhm,
        beta=args.beta,
        background_adu=args.background,
        read_noise_e=args.read_noise,
        gain_e_per_adu=args.gain,
    )
    train_dataset = SyntheticPatchDataset(
        _load_images(args.train), degradation, args.patch_size, args.samples_per_epoch, args.seed
    )
    valid_dataset = SyntheticPatchDataset(
        _load_images(args.valid), degradation, args.patch_size, args.validation_samples, args.seed + 1
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, num_workers=0)
    model = ResidualUNet(base_channels=args.base_channels).to(device)
    criterion = RestorationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = _run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        with torch.no_grad():
            validation_loss = _run_epoch(model, valid_loader, criterion, device, None, scaler)
        print(f"epoch={epoch} train_loss={train_loss:.6g} validation_loss={validation_loss:.6g}")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "args": vars(args),
                },
                checkpoint_path,
            )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="training FITS files")
    parser.add_argument("--valid", nargs="+", required=True, help="validation FITS files")
    parser.add_argument("--checkpoint", default="checkpoints/resunet.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--samples-per-epoch", type=int, default=1000)
    parser.add_argument("--validation-samples", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--fwhm", type=float, default=3.0)
    parser.add_argument("--beta", type=float, default=4.765)
    parser.add_argument("--background", type=float, default=100.0)
    parser.add_argument("--read-noise", type=float, default=3.0)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(_parse_args())
