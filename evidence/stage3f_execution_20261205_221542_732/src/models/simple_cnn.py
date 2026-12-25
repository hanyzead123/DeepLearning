"""Lightweight Simple CNN for smoke tests, debugging, and compressor validation."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batchnorm":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "groupnorm":
        groups = min(8, num_channels)
        while num_channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class SimpleCNN(nn.Module):
    """3-block CNN (32 -> 64 -> 128) with BatchNorm/GroupNorm, ReLU, MaxPool, GAP, Linear."""

    def __init__(self, num_classes: int = 10, norm_type: str = "batchnorm") -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            _make_norm(norm_type, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            _make_norm(norm_type, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            _make_norm(norm_type, 128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
