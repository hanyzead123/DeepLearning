"""Base interfaces and shared diagnostic helpers for gradient compressors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class CompressionResult:
    """Output container returned by every gradient compressor."""

    compressed_grad: torch.Tensor
    selected_indices: torch.Tensor
    k: int
    dim: int
    is_dense: bool = False
    compression_time_ms: float = 0.0
    decompression_time_ms: float = 0.0
    extra_compute_time_ms: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def compute_compression_diagnostics(
    original_grad: torch.Tensor,
    compressed_grad: torch.Tensor,
    selected_indices: torch.Tensor,
    residual: torch.Tensor | None = None,
    eps: float = 1e-12,
    batched: bool = False,
) -> dict[str, float]:
    """Compute gradient norm, error norm, cosine similarity, and residual diagnostics."""
    if batched:
        return _batched_compression_diagnostics(original_grad, compressed_grad, selected_indices, residual, eps)
    g = original_grad.to(torch.float32)
    q = compressed_grad.to(torch.float32)
    diff = g - q

    g_l2 = float(torch.linalg.vector_norm(g, ord=2).item())
    g_l1 = float(torch.linalg.vector_norm(g, ord=1).item())
    q_l2 = float(torch.linalg.vector_norm(q, ord=2).item())
    err_l2 = float(torch.linalg.vector_norm(diff, ord=2).item())
    rel_err = err_l2 / (g_l2 + eps)

    if g_l2 > eps and q_l2 > eps:
        cos_sim = float((torch.dot(g, q) / (g_l2 * q_l2 + eps)).item())
    elif g_l2 <= eps and q_l2 <= eps:
        cos_sim = 1.0
    else:
        cos_sim = 0.0

    nz = int(torch.count_nonzero(q).item())
    res_l2 = float(torch.linalg.vector_norm(residual, ord=2).item()) if residual is not None else 0.0
    return {
        "grad_l2_norm": g_l2,
        "grad_l1_norm": g_l1,
        "compressed_l2_norm": q_l2,
        "compression_error_l2": err_l2,
        "relative_reconstruction_error": rel_err,
        "cosine_similarity": cos_sim,
        "actual_nonzero_count": nz,
        "selected_count": int(selected_indices.numel()),
        "residual_l2_norm": res_l2,
    }



def _batched_compression_diagnostics(original_grad, compressed_grad, selected_indices, residual, eps):
    """Same FP32 reductions and Python scalar arithmetic; group six host reads.

    FP64 packing preserves FP32 scalar values and integer counts exactly for these
    models. It changes transfer scheduling, not the reduction or scoring equations.
    Cosine uses the same host-rounded norms as the reference implementation.
    """
    g = original_grad.to(torch.float32)
    q = compressed_grad.to(torch.float32)
    diff = g - q
    scalars = [
        torch.linalg.vector_norm(g, ord=2),
        torch.linalg.vector_norm(g, ord=1),
        torch.linalg.vector_norm(q, ord=2),
        torch.linalg.vector_norm(diff, ord=2),
        torch.count_nonzero(q),
        torch.linalg.vector_norm(residual, ord=2) if residual is not None else g.new_zeros(()),
    ]
    g_l2, g_l1, q_l2, err_l2, nz, res_l2 = torch.stack(
        [value.to(torch.float64) for value in scalars]).cpu().tolist()
    if g_l2 > eps and q_l2 > eps:
        cos_sim = float((torch.dot(g, q) / (g_l2 * q_l2 + eps)).item())
    elif g_l2 <= eps and q_l2 <= eps:
        cos_sim = 1.0
    else:
        cos_sim = 0.0
    return {
        "grad_l2_norm": g_l2,
        "grad_l1_norm": g_l1,
        "compressed_l2_norm": q_l2,
        "compression_error_l2": err_l2,
        "relative_reconstruction_error": err_l2 / (g_l2 + eps),
        "cosine_similarity": cos_sim,
        "actual_nonzero_count": int(nz),
        "selected_count": int(selected_indices.numel()),
        "residual_l2_norm": res_l2,
    }

class BaseCompressor(ABC):
    """Abstract base class for gradient compressors."""

    name: str = "base"

    @abstractmethod
    def compress(self, grad: torch.Tensor, **kwargs: Any) -> CompressionResult:
        """Compress a 1D gradient vector and return the reconstructed vector and metadata."""

    def state_dict(self) -> dict[str, Any]:
        """Return internal compressor state for deterministic checkpointing."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore internal compressor state from checkpoint."""

    def reset_state(self) -> None:
        """Reset any stateful buffers."""
