"""Top-K magnitude-based gradient sparsification (B1)."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.compression.base import BaseCompressor, CompressionResult, compute_compression_diagnostics
from src.compression.gradient_utils import compute_k


class TopKCompressor(BaseCompressor):
    """Select the K gradient coordinates with the largest absolute magnitudes."""

    name = "topk"

    def __init__(self, retention_ratio: float = 0.01) -> None:
        if retention_ratio <= 0.0 or retention_ratio > 1.0:
            raise ValueError(f"retention_ratio must be in (0, 1], got {retention_ratio}")
        self.retention_ratio = float(retention_ratio)

    def compress(self, grad: torch.Tensor, **kwargs: Any) -> CompressionResult:
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite gradient passed to TopKCompressor.")
        g = grad.to(torch.float32)
        dim = int(g.numel())
        k = compute_k(dim, self.retention_ratio)

        t0 = time.perf_counter()
        if k >= dim:
            indices = torch.arange(dim, dtype=torch.int64, device=g.device)
            q = g.clone()
            comp_ms = (time.perf_counter() - t0) * 1000.0
            decomp_ms = 0.0
            is_dense = True
        else:
            indices = torch.topk(g.abs(), k=k, largest=True, sorted=False).indices
            values = g[indices]
            comp_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            q = torch.zeros_like(g)
            q[indices] = values
            decomp_ms = (time.perf_counter() - t1) * 1000.0
            is_dense = False

        diag = compute_compression_diagnostics(g, q, indices, residual=None, batched=kwargs.get("batched_diagnostics", False)) if kwargs.get("compute_diagnostics", True) else {}
        return CompressionResult(
            compressed_grad=q,
            selected_indices=indices,
            k=k,
            dim=dim,
            is_dense=is_dense,
            compression_time_ms=comp_ms,
            decompression_time_ms=decomp_ms,
            diagnostics=diag,
        )
