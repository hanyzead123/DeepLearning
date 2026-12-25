"""Tests for virtual multi-worker partitioning and synchronous gradient aggregation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.compression import build_compressor
from src.datasets.partitioning import partition_indices_iid
from src.models.registry import build_model
from src.training.virtual_workers import train_epoch_virtual_workers


def test_iid_partitioning_disjoint_and_complete():
    indices = list(range(103))
    parts = partition_indices_iid(indices, num_workers=4, seed=42)
    assert len(parts) == 4
    union = [i for p in parts for i in p]
    assert len(union) == len(indices)
    assert set(union) == set(indices)


def test_virtual_worker_aggregation_runs_and_preserves_independent_residuals():
    torch.manual_seed(42)
    model = build_model("simple_cnn", num_classes=10, norm_type="groupnorm")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = torch.nn.CrossEntropyLoss()

    loaders = []
    for w in range(2):
        x = torch.randn(16, 3, 32, 32)
        y = torch.randint(0, 10, (16,))
        loaders.append(DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False))

    compressors = [
        build_compressor("msgc", retention_ratio=0.1, seed=42 + w) for w in range(2)
    ]

    stats = train_epoch_virtual_workers(
        model=model,
        worker_loaders=loaders,
        criterion=criterion,
        optimizer=optimizer,
        compressors=compressors,
        tail_classes=[7, 8, 9],
        device=torch.device("cpu"),
        bn_mode="freeze",
    )

    assert np.isfinite(stats["train_loss"])
    assert stats["uplink_workers"] == 2
    # Each worker must maintain its own distinct residual buffer
    assert compressors[0].residual is not None
    assert compressors[1].residual is not None
    assert not torch.allclose(compressors[0].residual, compressors[1].residual)
