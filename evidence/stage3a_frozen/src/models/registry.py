"""Model registry and parameter counting utilities."""

from __future__ import annotations

import torch.nn as nn

from src.models.resnet18 import resnet18_cifar
from src.models.resnet20 import resnet20
from src.models.simple_cnn import SimpleCNN


def build_model(
    model_name: str,
    num_classes: int = 10,
    norm_type: str = "batchnorm",
) -> nn.Module:
    """Instantiate a supported model architecture from scratch."""
    key = model_name.strip().lower().replace("-", "_")
    if key in {"simple_cnn", "simplecnn"}:
        return SimpleCNN(num_classes=num_classes, norm_type=norm_type)
    if key in {"resnet20", "resnet_20"}:
        return resnet20(num_classes=num_classes, norm_type=norm_type)
    if key in {"resnet18", "resnet_18"}:
        return resnet18_cifar(num_classes=num_classes, norm_type=norm_type)
    raise ValueError(f"Unsupported model '{model_name}'. Expected simple_cnn, resnet20, or resnet18.")


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_parameter_metadata(model: nn.Module) -> list[dict]:
    """Return deterministic parameter metadata (name, shape, numel, offset) for global flattening."""
    meta = []
    offset = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        numel = p.numel()
        meta.append(
            {
                "name": name,
                "shape": list(p.shape),
                "numel": numel,
                "start": offset,
                "end": offset + numel,
            }
        )
        offset += numel
    return meta
