"""Utilities for gradient flattening, reconstruction, normalization, and tail-gradient extraction."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_k(dim: int, retention_ratio: float) -> int:
    """Compute exact retained coordinate count K = max(1, floor(retention_ratio * dim))."""
    if dim <= 0:
        raise ValueError(f"Gradient dimension must be positive, got {dim}")
    if retention_ratio <= 0.0:
        raise ValueError(f"retention_ratio must be > 0, got {retention_ratio}")
    if retention_ratio >= 1.0:
        return int(dim)
    k = int(math.floor(retention_ratio * dim))
    return max(1, min(int(dim), k))


def flatten_gradients(model: nn.Module) -> torch.Tensor:
    """Flatten trainable parameter gradients in canonical order into a contiguous 1D FP32 tensor."""
    grads: list[torch.Tensor] = []
    device = next(model.parameters()).device
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            grads.append(torch.zeros(p.numel(), dtype=torch.float32, device=device))
        else:
            grads.append(p.grad.detach().reshape(-1).to(torch.float32))
    if not grads:
        return torch.empty(0, dtype=torch.float32, device=device)
    flat = torch.cat(grads, dim=0)
    if not torch.isfinite(flat).all():
        raise FloatingPointError("Non-finite values detected in model gradients before compression.")
    return flat


def assign_flattened_gradients(model: nn.Module, flat_grad: torch.Tensor) -> None:
    """Write a 1D reconstructed gradient vector back into model parameter `.grad` tensors."""
    if not torch.isfinite(flat_grad).all():
        raise FloatingPointError("Non-finite values detected in reconstructed gradient.")
    offset = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        numel = p.numel()
        chunk = flat_grad[offset : offset + numel].view_as(p).to(dtype=p.dtype, device=p.device)
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.copy_(chunk)
        offset += numel
    if offset != flat_grad.numel():
        raise ValueError(
            f"Gradient size mismatch: consumed {offset} elements, got {flat_grad.numel()}"
        )


def safe_normalize(vec: torch.Tensor, mode: str = "l2", eps: float = 1e-12) -> torch.Tensor:
    """Numerically stable vector normalization returning zeros when norm <= eps."""
    v = vec.to(torch.float32)
    if v.numel() == 0:
        return v
    if mode == "l2":
        denom = torch.linalg.vector_norm(v, ord=2)
    elif mode == "l1":
        denom = torch.linalg.vector_norm(v, ord=1)
    elif mode == "max":
        denom = v.abs().max()
    elif mode == "mean":
        denom = v.abs().mean()
    else:
        raise ValueError(f"Unsupported normalization mode: {mode}")

    if not torch.isfinite(denom) or denom.item() <= eps:
        return torch.zeros_like(v)
    return v / denom


def compute_tail_gradient_from_logits(
    model: nn.Module,
    logits: torch.Tensor,
    targets: torch.Tensor,
    tail_class_ids: Sequence[int],
    retain_graph: bool = True,
) -> tuple[torch.Tensor | None, int]:
    """Compute flattened mean cross-entropy gradient over tail-class samples without touching `.grad`.

    Uses the existing forward-pass logits so BatchNorm running statistics and model weights
    are never updated an extra time.
    """
    if not tail_class_ids:
        return None, 0

    tail_tensor = torch.as_tensor(list(tail_class_ids), dtype=targets.dtype, device=targets.device)
    tail_mask = torch.isin(targets, tail_tensor)
    tail_count = int(tail_mask.sum().item())
    if tail_count == 0:
        return None, 0

    tail_logits = logits[tail_mask]
    tail_targets = targets[tail_mask]
    tail_loss = F.cross_entropy(tail_logits, tail_targets, reduction="mean")

    params: list[torch.Tensor] = [p for p in model.parameters() if p.requires_grad]
    raw_grads = torch.autograd.grad(
        tail_loss,
        params,
        retain_graph=retain_graph,
        allow_unused=True,
    )

    flat_parts: list[torch.Tensor] = []
    device = logits.device
    for p, g in zip(params, raw_grads):
        if g is None:
            flat_parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=device))
        else:
            flat_parts.append(g.detach().reshape(-1).to(torch.float32))
    flat_tail_grad = torch.cat(flat_parts, dim=0)
    if not torch.isfinite(flat_tail_grad).all():
        return None, tail_count
    return flat_tail_grad, tail_count
