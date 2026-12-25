"""Error-feedback (residual memory) wrapper for gradient compressors (B3, B4)."""

from __future__ import annotations

from typing import Any

import torch

from src.compression.base import BaseCompressor, CompressionResult, compute_compression_diagnostics


class ErrorFeedbackWrapper(BaseCompressor):
    """Wrap a base compressor with FP32 error feedback: u_t = g_t + e_t, e_{t+1} = u_t - q_t."""

    def __init__(self, base_compressor: BaseCompressor, name: str | None = None) -> None:
        self.base_compressor = base_compressor
        self.name = name or f"{base_compressor.name}_ef"
        self.residual: torch.Tensor | None = None

    def compress(self, grad: torch.Tensor, **kwargs: Any) -> CompressionResult:
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite gradient passed to ErrorFeedbackWrapper.")
        g = grad.to(torch.float32)

        if self.residual is None or self.residual.numel() != g.numel():
            self.residual = torch.zeros_like(g, dtype=torch.float32)
        elif self.residual.device != g.device:
            self.residual = self.residual.to(device=g.device, dtype=torch.float32)

        u_t = g + self.residual
        # The wrapper replaces base diagnostics; avoid calculating them twice.
        base_kwargs = {**kwargs, "compute_diagnostics": False}
        result = self.base_compressor.compress(u_t, **base_kwargs)
        q_t = result.compressed_grad

        if result.is_dense:
            self.residual.zero_()
        else:
            self.residual.copy_(u_t - q_t)

        # Report diagnostics against both original g_t and accumulated u_t
        diag = compute_compression_diagnostics(g, q_t, result.selected_indices, residual=self.residual,
                                               batched=kwargs.get("batched_diagnostics", False))
        diag["accumulated_l2_norm"] = float(torch.linalg.vector_norm(u_t, ord=2).item())
        result.diagnostics = diag
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "residual": self.residual.detach().cpu() if self.residual is not None else None,
            "base": self.base_compressor.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        res = state.get("residual")
        self.residual = res.clone().to(torch.float32) if res is not None else None
        if "base" in state:
            self.base_compressor.load_state_dict(state["base"])

    def reset_state(self) -> None:
        self.residual = None
        self.base_compressor.reset_state()
