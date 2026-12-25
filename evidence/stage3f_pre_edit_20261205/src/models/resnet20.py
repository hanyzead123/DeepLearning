"""Standard CIFAR-style ResNet-20 architecture (He et al., 2016)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batchnorm":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "groupnorm":
        groups = min(8, num_channels)
        while num_channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class LambdaLayer(nn.Module):
    """Parameter-free shortcut option A for CIFAR ResNet."""

    def __init__(self, lambd) -> None:
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lambd(x)


class CIFARBasicBlock(nn.Module):
    """Residual block with two 3x3 convolutions for CIFAR ResNets."""

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        norm_type: str = "batchnorm",
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = _make_norm(norm_type, planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = _make_norm(norm_type, planes)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_planes != planes:
            pad_channels = planes - in_planes
            self.shortcut = LambdaLayer(
                lambda x, p=pad_channels: F.pad(
                    x[:, :, ::2, ::2], (0, 0, 0, 0, p // 2, p - p // 2), "constant", 0
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CIFARResNet(nn.Module):
    """CIFAR-style ResNet (depth = 6n + 2; ResNet-20 uses [3, 3, 3])."""

    def __init__(
        self,
        num_blocks: list[int],
        num_classes: int = 10,
        norm_type: str = "batchnorm",
    ) -> None:
        super().__init__()
        self.in_planes = 16
        self.norm_type = norm_type

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = _make_norm(norm_type, 16)
        self.layer1 = self._make_layer(16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(CIFARBasicBlock(self.in_planes, planes, s, norm_type=self.norm_type))
            self.in_planes = planes * CIFARBasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        return self.linear(out)


def resnet20(num_classes: int = 10, norm_type: str = "batchnorm") -> CIFARResNet:
    """Construct CIFAR ResNet-20 (6*3 + 2 = 20 layers)."""
    return CIFARResNet([3, 3, 3], num_classes=num_classes, norm_type=norm_type)
