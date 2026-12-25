"""Gradient compression baselines and Minority-Sensitive Gradient Compression (MSGC)."""

from __future__ import annotations

from typing import Any

from src.compression.base import BaseCompressor, CompressionResult
from src.compression.dense import DenseCompressor
from src.compression.error_feedback import ErrorFeedbackWrapper
from src.compression.msgc import MSGCCompressor
from src.compression.randomk import RandomKCompressor
from src.compression.topk import TopKCompressor


def build_compressor(
    method: str,
    retention_ratio: float = 0.01,
    seed: int = 42,
    msgc_cfg: dict[str, Any] | None = None,
    randomk_scale_mode: str | None = None,
) -> BaseCompressor:
    """Factory function for creating any supported gradient compressor."""
    m = method.strip().lower()
    cfg = msgc_cfg or {}

    if m in {"dense", "b0", "weighted_ce", "b5"}:
        return DenseCompressor()
    if m in {"topk", "b1"}:
        return TopKCompressor(retention_ratio=retention_ratio)
    if m in {"randomk", "b2"}:
        return RandomKCompressor(
            retention_ratio=retention_ratio,
            scale_mode=randomk_scale_mode or "unbiased",
            seed=seed + 100003,
        )
    if m in {"randomk_unscaled", "b2_unscaled"}:
        return RandomKCompressor(
            retention_ratio=retention_ratio,
            scale_mode="unscaled",
            seed=seed + 100003,
        )
    if m in {"topk_ef", "b3", "weighted_topk_ef", "b6"}:
        return ErrorFeedbackWrapper(
            TopKCompressor(retention_ratio=retention_ratio),
            name=m,
        )
    if m in {"randomk_ef", "b4"}:
        # Contractive unscaled Random-K is the standard EF convention so residual does not explode.
        return ErrorFeedbackWrapper(
            RandomKCompressor(
                retention_ratio=retention_ratio,
                scale_mode=randomk_scale_mode or "unscaled",
                seed=seed + 100003,
            ),
            name="randomk_ef",
        )
    if m in {"msgc", "msgc_ef"}:
        return MSGCCompressor(
            retention_ratio=retention_ratio,
            alpha=float(cfg.get("alpha", 0.25)),
            beta=float(cfg.get("beta", 0.95)),
            use_error_feedback=bool(cfg.get("use_error_feedback", True)),
            norm_mode=str(cfg.get("norm_mode", "l2")),
            update_freq=int(cfg.get("update_freq", 1)),
            variant=str(cfg.get("variant", "score")),
            random_seed=seed + 100003,
        )
    if m == "msgc_no_ef":
        return MSGCCompressor(
            retention_ratio=retention_ratio,
            alpha=float(cfg.get("alpha", 0.25)),
            beta=float(cfg.get("beta", 0.95)),
            use_error_feedback=False,
            norm_mode=str(cfg.get("norm_mode", "l2")),
            update_freq=int(cfg.get("update_freq", 1)),
            variant=str(cfg.get("variant", "score")),
            random_seed=seed + 100003,
        )
    raise ValueError(f"Unsupported compression method: '{method}'")


__all__ = [
    "BaseCompressor",
    "CompressionResult",
    "DenseCompressor",
    "TopKCompressor",
    "RandomKCompressor",
    "ErrorFeedbackWrapper",
    "MSGCCompressor",
    "build_compressor",
]
