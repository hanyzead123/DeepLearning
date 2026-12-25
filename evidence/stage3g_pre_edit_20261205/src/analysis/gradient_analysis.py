"""Gradient-level diagnostics: energy retention, direction preservation, and layer-wise retention."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.registry import get_parameter_metadata
from src.utils.reproducibility import capture_rng_states, restore_rng_states


def compute_energy_retention(
    group_grad: torch.Tensor,
    selected_indices: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute ||M * h||^2 / (||h||^2 + eps) where M selects `selected_indices`."""
    h = group_grad.to(torch.float32)
    total_energy = float(torch.dot(h, h).item())
    if total_energy <= eps:
        return 0.0
    selected_h = h[selected_indices]
    retained_energy = float(torch.dot(selected_h, selected_h).item())
    return retained_energy / (total_energy + eps)


def compute_direction_preservation(
    group_grad: torch.Tensor,
    compressed_grad: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute cosine similarity between a class-group gradient and the transmitted gradient."""
    h = group_grad.to(torch.float32)
    q = compressed_grad.to(torch.float32)
    h_norm = float(torch.linalg.vector_norm(h, ord=2).item())
    q_norm = float(torch.linalg.vector_norm(q, ord=2).item())
    if h_norm <= eps or q_norm <= eps:
        return 0.0
    return float((torch.dot(h, q) / (h_norm * q_norm + eps)).item())


def compute_layerwise_retention(
    model: nn.Module,
    selected_indices: torch.Tensor,
    dim: int,
) -> list[dict[str, Any]]:
    """Compute coordinate retention ratio per parameter tensor from the global index mask."""
    device = selected_indices.device
    mask = torch.zeros(dim, dtype=torch.bool, device=device)
    mask[selected_indices] = True

    rows: list[dict[str, Any]] = []
    for meta in get_parameter_metadata(model):
        s, e = meta["start"], meta["end"]
        sel = int(mask[s:e].sum().item())
        n = int(meta["numel"])
        rows.append(
            {
                "layer_name": meta["name"],
                "numel": n,
                "selected_count": sel,
                "retention_ratio": float(sel) / float(n) if n > 0 else 0.0,
            }
        )
    return rows


def evaluate_probe_gradient_diagnostics(
    model: nn.Module,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    group_classes: dict[str, list[int]],
    selected_indices: torch.Tensor,
    compressed_grad: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Measure Head/Medium/Tail gradient norms, energy retention, and directional alignment.

    Must be called at the exact model state that generated `selected_indices` and
    `compressed_grad` (before `optimizer.step()`). Preserves model weights, `.grad`,
    BatchNorm running statistics, and global RNG states.
    """
    # These fixed balanced probes in evaluation mode measure coordinate coverage
    # and directional alignment, not a decomposition of the training-batch gradient.
    was_training = model.training
    module_modes = [(m, m.training) for m in model.modules()]
    rng_snap = capture_rng_states()

    bn_states = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and m.track_running_stats:
            bn_states.append(
                (
                    m,
                    m.running_mean.clone() if m.running_mean is not None else None,
                    m.running_var.clone() if m.running_var is not None else None,
                    m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
                )
            )

    saved_grads = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters() if p.requires_grad]

    try:
        model.eval()
        params = [p for p in model.parameters() if p.requires_grad]
    
        with torch.enable_grad():
            logits = model(probe_x)
            results: dict[str, float] = {}
            group_names = ("head", "medium", "tail")
            for idx_g, grp in enumerate(group_names):
                cls_ids = group_classes.get(grp, [])
                cls_tensor = torch.as_tensor(cls_ids, dtype=probe_y.dtype, device=probe_y.device)
                mask = torch.isin(probe_y, cls_tensor) if cls_ids else torch.zeros_like(probe_y, dtype=torch.bool)
                count = int(mask.sum().item())
                if count == 0:
                    results[f"{grp}_grad_l2"] = 0.0
                    results[f"{grp}_energy_retention"] = 0.0
                    results[f"{grp}_direction_cosine"] = 0.0
                    continue
    
                loss_grp = F.cross_entropy(logits[mask], probe_y[mask], reduction="mean")
                retain = idx_g < (len(group_names) - 1)
                grads = torch.autograd.grad(loss_grp, params, retain_graph=retain, allow_unused=True)
                flat_g = torch.cat(
                    [
                        torch.zeros(p.numel(), dtype=torch.float32, device=probe_x.device)
                        if g is None
                        else g.detach().reshape(-1).to(torch.float32)
                        for p, g in zip(params, grads)
                    ]
                )
                results[f"{grp}_grad_l2"] = float(torch.linalg.vector_norm(flat_g, ord=2).item())
                results[f"{grp}_energy_retention"] = compute_energy_retention(
                    flat_g, selected_indices, eps=eps
                )
                results[f"{grp}_direction_cosine"] = compute_direction_preservation(
                    flat_g, compressed_grad, eps=eps
                )
    
        results["tail_minus_head_energy_retention"] = (
            results["tail_energy_retention"] - results["head_energy_retention"]
        )
    
    finally:
        # Restore `.grad`, BN running stats, model mode, and RNG states
        for p, g_saved in zip(params, saved_grads):
            if g_saved is None:
                p.grad = None
            else:
                if p.grad is None:
                    p.grad = g_saved
                else:
                    p.grad.copy_(g_saved)
    
        for m, rm, rv, nb in bn_states:
            if rm is not None and m.running_mean is not None:
                m.running_mean.copy_(rm)
            if rv is not None and m.running_var is not None:
                m.running_var.copy_(rv)
            if nb is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(nb)
    
        for m, training in module_modes:
            m.training = training
        restore_rng_states(rng_snap)
    
    return results
