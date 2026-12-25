"""Random-K gradient sparsification (B2) with isolated RNG stream."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.compression.base import BaseCompressor, CompressionResult, compute_compression_diagnostics
from src.compression.gradient_utils import compute_k


class RandomKCompressor(BaseCompressor):
    """Uniformly select K coordinates without replacement using an isolated RNG stream."""

    name = "randomk"

    def __init__(
        self,
        retention_ratio: float = 0.01,
        scale_mode: str = "unbiased",
        seed: int = 42,
    ) -> None:
        if retention_ratio <= 0.0 or retention_ratio > 1.0:
            raise ValueError(f"retention_ratio must be in (0, 1], got {retention_ratio}")
        if scale_mode not in {"unbiased", "unscaled"}:
            raise ValueError(f"scale_mode must be 'unbiased' or 'unscaled', got '{scale_mode}'")
        self.retention_ratio = float(retention_ratio)
        self.scale_mode = scale_mode
        self.seed = int(seed)
        self._generators: dict[str, torch.Generator] = {}

    def _get_generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[key] = gen
        return self._generators[key]

    def compress(self, grad: torch.Tensor, **kwargs: Any) -> CompressionResult:
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Non-finite gradient passed to RandomKCompressor.")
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
            gen = self._get_generator(g.device)
            # Sample K unique indices without replacement via random keys + topk
            # (identical uniform distribution over subsets of size K, O(d log K) and fast on CUDA).
            rand_keys = torch.rand(dim, generator=gen, device=g.device, dtype=torch.float32)
            indices = torch.topk(rand_keys, k=k, largest=True, sorted=False).indices
            scale = (float(dim) / float(k)) if self.scale_mode == "unbiased" else 1.0
            values = g[indices] * scale
            comp_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            q = torch.zeros_like(g)
            q[indices] = values
            decomp_ms = (time.perf_counter() - t1) * 1000.0
            is_dense = False

        diag = compute_compression_diagnostics(g, q, indices, residual=None) if kwargs.get("compute_diagnostics", True) else {}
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

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "scale_mode": self.scale_mode,
            "generator_states": {k: g.get_state().cpu() for k, g in self._generators.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state.get("seed", self.seed))
        self.scale_mode = state.get("scale_mode", self.scale_mode)
        self._generators.clear()
        for dev_str, gen_state in state.get("generator_states", {}).items():
            dev = torch.device(dev_str)
            if dev.type == "cuda" and not torch.cuda.is_available():
                continue
            gen = torch.Generator(device=dev)
            if dev.type == "cuda":
                gen.set_state(gen_state.cpu())
            else:
                gen.set_state(gen_state.cpu())
            self._generators[dev_str] = gen

    def reset_state(self) -> None:
        self._generators.clear()
