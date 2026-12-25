"""Dataset partitioning utilities for virtual multi-worker distributed simulation."""

from __future__ import annotations

import numpy as np


def partition_indices_iid(
    train_indices: list[int],
    num_workers: int,
    seed: int = 42,
) -> list[list[int]]:
    """Deterministically partition training indices across W virtual workers (IID)."""
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.asarray(train_indices, dtype=np.int64))
    splits = np.array_split(shuffled, num_workers)
    return [s.tolist() for s in splits]
