"""Native PyTorch image transforms for CIFAR-10 and CIFAR-100 (no torchvision required)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_cifar_stats(dataset_name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return channel mean and std for cifar10 or cifar100."""
    name = dataset_name.lower().replace("-", "")
    if name == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD
    if name == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    raise ValueError(f"Unsupported dataset_name: {dataset_name}")


def _to_chw_float_tensor(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert HWC uint8 numpy array or tensor to CHW float32 tensor in [0, 1]."""
    if isinstance(img, np.ndarray):
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB image, got shape {img.shape}")
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).to(torch.float32) / 255.0
        return tensor
    if isinstance(img, torch.Tensor):
        t = img.clone()
        if t.ndim == 3 and t.shape[2] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        if t.dtype == torch.uint8:
            t = t.to(torch.float32) / 255.0
        else:
            t = t.to(torch.float32)
        return t
    raise TypeError(f"Unsupported image type: {type(img)}")


class CIFARTrainTransform:
    """Standard CIFAR training transform: RandomCrop(32, padding=4), RandomHorizontalFlip, Normalize."""

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
        padding: int = 4,
        flip_prob: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.padding = int(padding)
        self.flip_prob = float(flip_prob)
        self.generator = generator

    def __call__(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        x = _to_chw_float_tensor(img)
        _, h, w = x.shape

        if self.padding > 0:
            x = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode="constant", value=0.0)
            max_y = x.shape[1] - h
            max_x = x.shape[2] - w
            top = int(torch.randint(0, max_y + 1, (1,), generator=self.generator).item())
            left = int(torch.randint(0, max_x + 1, (1,), generator=self.generator).item())
            x = x[:, top : top + h, left : left + w]

        if self.flip_prob > 0.0:
            rand_val = float(torch.rand(1, generator=self.generator).item())
            if rand_val < self.flip_prob:
                x = torch.flip(x, dims=[2])

        x = (x - self.mean) / self.std
        return x


class CIFAREvalTransform:
    """Deterministic evaluation transform: ToTensor [0,1] + Normalize."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        x = _to_chw_float_tensor(img)
        return (x - self.mean) / self.std
