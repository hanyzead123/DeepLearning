"""Reproducibility, seeding, deterministic mode, and RNG snapshot utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, PyTorch CPU, and CUDA."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only=True prevents crashes on CUDA ops without deterministic kernels
        # (such as scatter_add or certain topk paths) while logging warnings.
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Create an isolated torch.Generator seeded deterministically."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def capture_rng_states() -> dict[str, Any]:
    """Capture complete RNG states for exact epoch-level resumption."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_states(state: dict[str, Any]) -> None:
    """Restore previously captured RNG states."""
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if (
        "torch_cuda" in state
        and state["torch_cuda"] is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def compute_config_hash(config: dict[str, Any]) -> str:
    """Compute a stable SHA-256 short hash for a configuration dictionary."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def get_git_commit() -> str | None:
    """Return the current git HEAD commit hash if inside a git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def get_source_hash() -> str:
    """Hash relative names and bytes, including uncommitted executable source."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for p in sorted([*root.glob("src/**/*.py"), *root.glob("scripts/**/*.py")]):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def validate_existing_run(run_dir, cfg, source_hash=None):
    """Reject incompatible reuse before overwriting any existing evidence."""
    from pathlib import Path
    p = Path(run_dir) / "metadata.json"
    if not p.exists():
        if (Path(run_dir) / "status.json").exists():
            raise ValueError("Existing run has no metadata; choose a new run ID")
        return
    saved = json.loads(p.read_text(encoding="utf-8"))
    if saved.get("config_hash") != compute_config_hash(cfg):
        raise ValueError("Existing run configuration hash differs; choose a new run ID")
    if source_hash is not None and saved.get("source_sha256") != source_hash:
        raise ValueError("Existing run source hash differs; choose a new run ID")


