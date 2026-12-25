"""Windows-spawn-safe loader options with completed-epoch reproducibility."""
import random

import numpy as np
import torch
from torch.utils.data import get_worker_info


def seed_loader_worker(worker_id):
    info = get_worker_info()
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % (2**32))
    # A copied explicit transform generator otherwise gives every worker the same stream.
    transform = getattr(info.dataset, "transform", None)
    if hasattr(transform, "generator"):
        transform.generator = torch.Generator().manual_seed(seed)


def loader_options(training):
    workers = int(training.get("num_workers", 0))
    if workers < 0:
        raise ValueError("num_workers must be nonnegative")
    if training.get("persistent_workers", False):
        raise ValueError("Persistent worker RNG state is not checkpointed; keep persistent_workers=false")
    options = dict(num_workers=workers, pin_memory=bool(training.get("pin_memory", False)))
    if workers:
        options.update(worker_init_fn=seed_loader_worker, persistent_workers=False,
                       prefetch_factor=int(training.get("prefetch_factor", 2)))
    return options
