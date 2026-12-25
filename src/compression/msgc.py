"""Minority-Sensitive Gradient Compression (MSGC) — experimental provisional method."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.compression.base import BaseCompressor, CompressionResult, compute_compression_diagnostics
from src.compression.gradient_utils import compute_k, safe_normalize


class MSGCCompressor(BaseCompressor):
    """Minority-Sensitive Gradient Compression with optional error feedback.

    Scoring formula (variant='score'):
        m_t = beta * m_{t-1} + (1 - beta) * normalize(|h_t|)   (initialized on first valid tail batch)
        u_t = g_t + e_t                                        (when use_error_feedback=True)
        score_i = (1 - alpha) * normalize(|u_t|)_i + alpha * normalize(m_t)_i

    Selects exactly K coordinates with highest scores and transmits original values from u_t.
    """

    name = "msgc"

    def __init__(
        self,
        retention_ratio: float = 0.01,
        alpha: float = 0.25,
        beta: float = 0.95,
        use_error_feedback: bool = True,
        norm_mode: str = "l2",
        update_freq: int = 1,
        variant: str = "score",
        random_seed: int = 42,
        parameter_numels: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        if retention_ratio <= 0.0 or retention_ratio > 1.0:
            raise ValueError(f"retention_ratio must be in (0, 1], got {retention_ratio}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if update_freq < 1:
            raise ValueError(f"update_freq must be >= 1, got {update_freq}")
        if variant not in {"score", "budget_split", "random_importance", "shuffled_importance"}:
            raise ValueError(f"Unsupported MSGC variant: {variant}")

        self.retention_ratio = float(retention_ratio)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.use_error_feedback = bool(use_error_feedback)
        self.norm_mode = norm_mode
        self.update_freq = int(update_freq)
        self.variant = variant
        self.random_seed = int(random_seed)

        self.residual: torch.Tensor | None = None
        self.importance_ema: torch.Tensor | None = None
        self.has_valid_importance: bool = False
        self.step_count: int = 0
        self.tail_update_count: int = 0
        self._rand_gen: dict[str, torch.Generator] = {}
        self.parameter_numels: tuple[int, ...] | None = None
        self.importance_permutation: torch.Tensor | None = None
        self._permutation_devices: dict[str, torch.Tensor] = {}
        if parameter_numels is not None:
            self.set_parameter_numels(parameter_numels)

    def set_parameter_numels(self, numels: list[int] | tuple[int, ...]) -> None:
        """Bind canonical trainable-parameter boundaries; never shuffle across tensors."""
        layout = tuple(int(n) for n in numels)
        if not layout or any(n <= 0 for n in layout):
            raise ValueError("Parameter sizes must be positive")
        if self.parameter_numels is not None and self.parameter_numels != layout:
            raise ValueError("MSGC parameter layout changed")
        self.parameter_numels = layout

    def _shuffled_importance(self, importance: torch.Tensor) -> torch.Tensor:
        if self.parameter_numels is None or sum(self.parameter_numels) != importance.numel():
            raise ValueError("shuffled_importance requires matching canonical parameter sizes")
        if self.importance_permutation is None:
            # CPU RNG is isolated from training RNG and independent of execution device.
            generator = torch.Generator(device="cpu").manual_seed(self.random_seed + 15485863)
            chunks = []
            offset = 0
            for size in self.parameter_numels:
                chunks.append(torch.randperm(size, generator=generator) + offset)
                offset += size
            self.importance_permutation = torch.cat(chunks)
        key = str(importance.device)
        if key not in self._permutation_devices:
            self._permutation_devices[key] = self.importance_permutation.to(importance.device)
        return importance[self._permutation_devices[key]]

    def should_update_importance(self) -> bool:
        """Return True when the current step is scheduled to compute tail importance."""
        if self.alpha == 0.0 or self.variant == "random_importance":
            return False
        return (self.step_count % self.update_freq) == 0

    def update_minority_importance(self, tail_grad: torch.Tensor | None) -> bool:
        """Update EMA of normalized absolute tail-class gradient if valid tail gradients exist."""
        if tail_grad is None:
            return False
        if not torch.isfinite(tail_grad).all():
            return False

        abs_h = tail_grad.detach().to(torch.float32).abs()
        norm_h = safe_normalize(abs_h, mode=self.norm_mode)
        if float(torch.linalg.vector_norm(norm_h, ord=2).item()) <= 1e-12:
            return False

        if self.importance_ema is None or self.importance_ema.numel() != norm_h.numel():
            self.importance_ema = norm_h.clone()
        elif not self.has_valid_importance:
            self.importance_ema.copy_(norm_h)
        else:
            if self.importance_ema.device != norm_h.device:
                self.importance_ema = self.importance_ema.to(device=norm_h.device, dtype=torch.float32)
            self.importance_ema.mul_(self.beta).add_(norm_h, alpha=(1.0 - self.beta))

        self.has_valid_importance = True
        self.tail_update_count += 1
        return True

    def _get_random_importance(self, dim: int, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._rand_gen:
            g = torch.Generator(device=device)
            g.manual_seed(self.random_seed + 7919)
            self._rand_gen[key] = g
        r = torch.rand(dim, generator=self._rand_gen[key], device=device, dtype=torch.float32)
        return safe_normalize(r, mode=self.norm_mode)

    def compress(
        self,
        grad: torch.Tensor,
        tail_grad: torch.Tensor | None = None,
        extra_compute_time_ms: float = 0.0,
        **kwargs: Any,
    ) -> CompressionResult:
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite gradient passed to MSGCCompressor.")
        g = grad.to(torch.float32)
        dim = int(g.numel())
        k = compute_k(dim, self.retention_ratio)

        t_extra0 = time.perf_counter()
        if tail_grad is not None and self.should_update_importance():
            self.update_minority_importance(tail_grad)
        extra_ms = float(extra_compute_time_ms) + (time.perf_counter() - t_extra0) * 1000.0

        # Error feedback accumulation
        if self.use_error_feedback:
            if self.residual is None or self.residual.numel() != dim:
                self.residual = torch.zeros_like(g, dtype=torch.float32)
            elif self.residual.device != g.device:
                self.residual = self.residual.to(device=g.device, dtype=torch.float32)
            u_t = g + self.residual
        else:
            u_t = g

        t0 = time.perf_counter()
        if k >= dim:
            indices = torch.arange(dim, dtype=torch.int64, device=g.device)
            q_t = u_t.clone()
            comp_ms = (time.perf_counter() - t0) * 1000.0
            decomp_ms = 0.0
            is_dense = True
        else:
            abs_u = u_t.abs()
            if self.alpha == 0.0:
                # Exact equivalence with Top-K (+EF)
                indices = torch.topk(abs_u, k=k, largest=True, sorted=False).indices
            elif self.variant == "random_importance":
                m_vec = self._get_random_importance(dim, g.device)
                u_norm = safe_normalize(abs_u, mode=self.norm_mode)
                score = (1.0 - self.alpha) * u_norm + self.alpha * m_vec
                indices = torch.topk(score, k=k, largest=True, sorted=False).indices
            elif not self.has_valid_importance or self.importance_ema is None:
                # Fallback to standard Top-K when no tail gradient has been observed yet
                indices = torch.topk(abs_u, k=k, largest=True, sorted=False).indices
            elif self.variant in {"score", "shuffled_importance"}:
                if self.importance_ema.device != g.device:
                    self.importance_ema = self.importance_ema.to(device=g.device, dtype=torch.float32)
                u_norm = safe_normalize(abs_u, mode=self.norm_mode)
                importance = self.importance_ema
                if self.variant == "shuffled_importance":
                    importance = self._shuffled_importance(importance)
                m_norm = safe_normalize(importance, mode=self.norm_mode)
                score = (1.0 - self.alpha) * u_norm + self.alpha * m_norm
                indices = torch.topk(score, k=k, largest=True, sorted=False).indices
            elif self.variant == "budget_split":
                if self.importance_ema.device != g.device:
                    self.importance_ema = self.importance_ema.to(device=g.device, dtype=torch.float32)
                k_tail = max(0, min(k, int(round(self.alpha * k))))
                k_mag = k - k_tail
                idx_mag = (
                    torch.topk(abs_u, k=k_mag, largest=True, sorted=False).indices
                    if k_mag > 0
                    else torch.empty(0, dtype=torch.int64, device=g.device)
                )
                idx_tail = (
                    torch.topk(self.importance_ema, k=k_tail, largest=True, sorted=False).indices
                    if k_tail > 0
                    else torch.empty(0, dtype=torch.int64, device=g.device)
                )
                combined = torch.unique(torch.cat([idx_mag, idx_tail]), sorted=False)
                if combined.numel() < k:
                    needed = k - combined.numel()
                    mask = torch.ones(dim, dtype=torch.bool, device=g.device)
                    mask[combined] = False
                    rem_scores = abs_u.masked_fill(~mask, -1.0)
                    fill_idx = torch.topk(rem_scores, k=needed, largest=True, sorted=False).indices
                    indices = torch.cat([combined, fill_idx])
                else:
                    indices = combined[:k]
            else:
                raise ValueError(f"Unsupported variant: {self.variant}")

            values = u_t[indices]
            comp_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            q_t = torch.zeros_like(u_t)
            q_t[indices] = values
            decomp_ms = (time.perf_counter() - t1) * 1000.0
            is_dense = False

        if self.use_error_feedback and self.residual is not None:
            if is_dense:
                self.residual.zero_()
            else:
                self.residual.copy_(u_t - q_t)

        self.step_count += 1

        diag = compute_compression_diagnostics(
            g,
            q_t,
            indices,
            residual=self.residual if self.use_error_feedback else None,
            batched=kwargs.get("batched_diagnostics", False),
        )
        diag["accumulated_l2_norm"] = float(torch.linalg.vector_norm(u_t, ord=2).item())
        diag["has_valid_importance"] = bool(self.has_valid_importance)
        diag["tail_update_count"] = int(self.tail_update_count)

        return CompressionResult(
            compressed_grad=q_t,
            selected_indices=indices,
            k=k,
            dim=dim,
            is_dense=is_dense,
            compression_time_ms=comp_ms,
            decompression_time_ms=decomp_ms,
            extra_compute_time_ms=extra_ms,
            diagnostics=diag,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "residual": self.residual.detach().cpu() if self.residual is not None else None,
            "importance_ema": self.importance_ema.detach().cpu()
            if self.importance_ema is not None
            else None,
            "has_valid_importance": self.has_valid_importance,
            "step_count": self.step_count,
            "tail_update_count": self.tail_update_count,
            "rand_gen": {k: g.get_state().cpu() for k, g in self._rand_gen.items()},
            "parameter_numels": self.parameter_numels,
            "importance_permutation": self.importance_permutation.clone()
            if self.importance_permutation is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        layout = state.get("parameter_numels")
        if layout is not None:
            self.set_parameter_numels(layout)
        permutation = state.get("importance_permutation")
        self.importance_permutation = None
        self._permutation_devices.clear()
        if permutation is not None:
            permutation = permutation.detach().cpu().clone()
            if (self.parameter_numels is None or permutation.dtype != torch.int64
                    or permutation.ndim != 1 or permutation.numel() != sum(self.parameter_numels)):
                raise ValueError("Invalid saved importance permutation")
            offset = 0
            for size in self.parameter_numels:
                if not torch.equal(permutation[offset:offset + size].sort().values,
                                   torch.arange(offset, offset + size)):
                    raise ValueError("Saved importance permutation crosses parameter boundaries")
                offset += size
            self.importance_permutation = permutation
        if (self.variant == "shuffled_importance" and int(state.get("step_count", 0)) > 0
                and self.alpha > 0 and state.get("has_valid_importance")
                and self.retention_ratio < 1 and permutation is None):
            raise ValueError("Shuffled MSGC checkpoint is missing its fixed permutation")
        res = state.get("residual")
        self.residual = res.clone().to(torch.float32) if res is not None else None
        imp = state.get("importance_ema")
        self.importance_ema = imp.clone().to(torch.float32) if imp is not None else None
        self.has_valid_importance = bool(state.get("has_valid_importance", False))
        self.step_count = int(state.get("step_count", 0))
        self.tail_update_count = int(state.get("tail_update_count", 0))
        self._rand_gen.clear()
        for dev_str, gen_state in state.get("rand_gen", {}).items():
            dev = torch.device(dev_str)
            if dev.type == "cuda" and not torch.cuda.is_available():
                continue
            gen = torch.Generator(device=dev)
            gen.set_state(gen_state.cpu())
            self._rand_gen[dev_str] = gen

    def reset_state(self) -> None:
        self.importance_permutation = None
        self._permutation_devices.clear()
        self.residual = None
        self.importance_ema = None
        self.has_valid_importance = False
        self.step_count = 0
        self.tail_update_count = 0
        self._rand_gen.clear()
