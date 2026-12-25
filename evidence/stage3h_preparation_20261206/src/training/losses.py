"""Loss functions for standard and class-reweighted training controls (B5, B6)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def compute_class_weights(
    class_counts: Sequence[int],
    scheme: str = "inverse_freq",
    power: float = 1.0,
    beta: float = 0.9999,
) -> torch.Tensor:
    """Compute normalized per-class weights whose mean equals 1.0."""
    counts = torch.as_tensor(list(class_counts), dtype=torch.float32).clamp(min=1.0)
    if scheme in {"inverse_freq", "weighted_ce"}:
        weights = 1.0 / (counts ** float(power))
    elif scheme == "inverse_sqrt":
        weights = 1.0 / torch.sqrt(counts)
    elif scheme == "class_balanced":
        eff_num = 1.0 - torch.pow(torch.tensor(float(beta)), counts)
        weights = (1.0 - float(beta)) / eff_num.clamp(min=1e-12)
    else:
        raise ValueError(f"Unsupported class weighting scheme: '{scheme}'")

    weights = weights / weights.mean().clamp(min=1e-12)
    return weights


def build_criterion(
    loss_type: str = "cross_entropy",
    class_counts: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    power: float = 1.0,
) -> nn.Module:
    """Construct CrossEntropyLoss (standard or class-weighted)."""
    lt = loss_type.strip().lower()
    if lt in {"cross_entropy", "ce", "standard"}:
        return nn.CrossEntropyLoss()
    if lt in {"weighted_ce", "inverse_freq", "inverse_sqrt", "class_balanced"}:
        if class_counts is None:
            raise ValueError("class_counts is required for weighted loss.")
        w = compute_class_weights(class_counts, scheme=lt, power=power).to(device)
        return nn.CrossEntropyLoss(weight=w)
    raise ValueError(f"Unsupported loss_type: '{loss_type}'")
