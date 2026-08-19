"""Small residual U-Net for mono astronomical restoration."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(groups, out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(groups, out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class ResidualUNet(nn.Module):
    """Predict an additive residual while retaining the input identity path."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        if in_channels < 1 or base_channels < 4:
            raise ValueError("in_channels and base_channels must be positive")
        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)
        self.enc1 = ConvBlock(in_channels, channels[0])
        self.enc2 = ConvBlock(channels[0], channels[1])
        self.enc3 = ConvBlock(channels[1], channels[2])
        self.bottleneck = ConvBlock(channels[2], channels[3])
        self.down = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(channels[3], channels[2], 2, stride=2)
        self.dec3 = ConvBlock(channels[2] * 2, channels[2])
        self.up2 = nn.ConvTranspose2d(channels[2], channels[1], 2, stride=2)
        self.dec2 = ConvBlock(channels[1] * 2, channels[1])
        self.up1 = nn.ConvTranspose2d(channels[1], channels[0], 2, stride=2)
        self.dec1 = ConvBlock(channels[0] * 2, channels[0])
        self.residual_head = nn.Conv2d(channels[0], in_channels, 1)

    def forward_residual(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4:
            raise ValueError("input must have shape [batch, channels, height, width]")
        skip1 = self.enc1(value)
        skip2 = self.enc2(self.down(skip1))
        skip3 = self.enc3(self.down(skip2))
        bottleneck = self.bottleneck(self.down(skip3))
        decoded3 = self.dec3(torch.cat((self.up3(bottleneck), skip3), dim=1))
        decoded2 = self.dec2(torch.cat((self.up2(decoded3), skip2), dim=1))
        decoded1 = self.dec1(torch.cat((self.up1(decoded2), skip1), dim=1))
        return self.residual_head(decoded1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.forward_residual(value)
