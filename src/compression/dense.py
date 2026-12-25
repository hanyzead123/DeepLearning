"""Dense (uncompressed) SGD baseline compressor (B0)."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.compression.base import BaseCompressor, CompressionResult, compute_compression_diagnostics


class DenseCompressor(BaseCompressor):
    """Identity pass-through compressor for Dense SGD (B0)."""

    name = "dense"

    def compress(self, grad: torch.Tensor, **kwargs: Any) -> CompressionResult:
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite gradient passed to DenseCompressor.")
        t0 = time.perf_counter()
        g = grad.to(torch.float32).clone()
        dim = int(g.numel())
        indices = torch.arange(dim, dtype=torch.int64, device=g.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        diag = compute_compression_diagnostics(g, g, indices, residual=None, batched=kwargs.get("batched_diagnostics", False)) if kwargs.get("compute_diagnostics", True) else {}
        return CompressionResult(
            compressed_grad=g,
            selected_indices=indices,
            k=dim,
            dim=dim,
            is_dense=True,
            compression_time_ms=elapsed_ms,
            decompression_time_ms=0.0,
            diagnostics=diag,
        )
