"""Atomic checkpoint saving and loading for deterministic completed-epoch resumption."""

from __future__ import annotations

import errno
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.compression.base import BaseCompressor
from src.utils.reproducibility import capture_rng_states, restore_rng_states


def _capture_generator_state(gen: torch.Generator | None) -> torch.Tensor | None:
    if gen is None:
        return None
    return gen.get_state().cpu().clone()


def _restore_generator_state(gen: torch.Generator | None, state: torch.Tensor | None) -> None:
    if gen is None or state is None:
        return
    if gen.device.type == "cuda":
        gen.set_state(state.cpu())
    else:
        gen.set_state(state.cpu())


def _replace_with_retry(source: Path, destination: Path, max_attempts: int = 6,
                        initial_delay: float = 0.05) -> None:
    """Retry Windows sharing/lock/access-denied errors; propagate every final failure.

    Access denied (5) may indicate either a transient scanner lock or permanent ACLs;
    bounded retries distinguish neither, and exhaustion always raises the original error.
    Never unlink the destination: failed replacement leaves the previous checkpoint valid.
    """
    if max_attempts < 1 or initial_delay < 0:
        raise ValueError("Invalid checkpoint retry bounds")
    for attempt in range(max_attempts):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            transient = (getattr(error, "winerror", None) in {5, 32, 33}
                         or error.errno in {errno.EBUSY, errno.ETXTBSY})
            if not transient or attempt + 1 == max_attempts:
                raise
            time.sleep(initial_delay * (2 ** attempt))


def save_checkpoint(
    path: str | Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    compressor: BaseCompressor | list[BaseCompressor],
    best_val_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    grad_diag_rows: list[dict[str, Any]] | None = None,
    comm_rows: list[dict[str, Any]] | None = None,
    resource_rows: list[dict[str, Any]] | None = None,
    last_layerwise: list[dict[str, Any]] | None = None,
    cumulative_estimated_bytes: int = 0,
    cumulative_wall_clock_sec: float = 0.0,
    loader_generator: torch.Generator | None = None,
    data_aug_generator: torch.Generator | None = None,
    worker_loader_generators: list[torch.Generator] | None = None,
    run_identity: dict[str, str] | None = None,
    timing_state: dict[str, Any] | None = None,
) -> Path:
    """Atomically save complete completed-epoch state including all RNG and diagnostic histories."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(compressor, list):
        comp_state: Any = [c.state_dict() for c in compressor]
    else:
        comp_state = compressor.state_dict()

    data_rng_states = {
        "loader_generator": _capture_generator_state(loader_generator),
        "data_aug_generator": _capture_generator_state(data_aug_generator),
        "worker_loader_generators": [
            _capture_generator_state(g) for g in (worker_loader_generators or [])
        ],
    }

    payload = {
        "timing_state": timing_state,
        "run_identity": run_identity,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "compressor_state_dict": comp_state,
        "rng_states": capture_rng_states(),
        "data_rng_states": data_rng_states,
        "best_val_metrics": best_val_metrics,
        "history": history,
        "grad_diag_rows": grad_diag_rows or [],
        "comm_rows": comm_rows or [],
        "resource_rows": resource_rows or [],
        "last_layerwise": last_layerwise or [],
        "cumulative_estimated_bytes": int(cumulative_estimated_bytes),
        "cumulative_wall_clock_sec": float(cumulative_wall_clock_sec),
    }
    # A unique same-directory candidate avoids collisions with stale .tmp files.
    fd, name = tempfile.mkstemp(prefix=ckpt_path.name + ".", suffix=".tmp", dir=ckpt_path.parent)
    tmp_path = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(tmp_path, ckpt_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            warnings.warn(f"Could not remove failed checkpoint candidate {tmp_path}: {cleanup_error}",
                          RuntimeWarning)
        raise
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    compressor: BaseCompressor | list[BaseCompressor] | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    loader_generator: torch.Generator | None = None,
    data_aug_generator: torch.Generator | None = None,
    worker_loader_generators: list[torch.Generator] | None = None,
    run_identity: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load checkpoint and restore model, optimizer, scheduler, compressor, and all RNG states."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if run_identity is not None and payload.get("run_identity") != run_identity:
        raise ValueError("Checkpoint configuration/source identity differs from requested run")

    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if compressor is not None and payload.get("compressor_state_dict") is not None:
        comp_state = payload["compressor_state_dict"]
        if isinstance(compressor, list) and isinstance(comp_state, list):
            for c, s in zip(compressor, comp_state):
                c.load_state_dict(s)
        elif not isinstance(compressor, list) and isinstance(comp_state, dict):
            compressor.load_state_dict(comp_state)

    if restore_rng:
        if payload.get("rng_states") is not None:
            restore_rng_states(payload["rng_states"])
        data_rng = payload.get("data_rng_states") or {}
        _restore_generator_state(loader_generator, data_rng.get("loader_generator"))
        _restore_generator_state(data_aug_generator, data_rng.get("data_aug_generator"))
        w_states = data_rng.get("worker_loader_generators") or []
        if worker_loader_generators and len(w_states) == len(worker_loader_generators):
            for g, st in zip(worker_loader_generators, w_states):
                _restore_generator_state(g, st)

    return payload
