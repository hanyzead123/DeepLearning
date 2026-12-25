"""Tests for long-tailed dataset splits, train/val separation, determinism, and transforms."""

from __future__ import annotations

import numpy as np
import torch

from src.datasets.cifar import IndexedCIFARDataset
from src.datasets.long_tailed import (
    assign_class_groups_by_rank,
    build_long_tailed_manifest,
    compute_exponential_counts,
)
from src.datasets.transforms import CIFAREvalTransform, CIFARTrainTransform, get_cifar_stats


def test_exponential_counts_formula():
    counts = compute_exponential_counts(num_classes=10, n_max=4500, imbalance_ratio=100.0)
    assert len(counts) == 10
    assert counts[0] == 4500
    assert counts[-1] == 45
    assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))

    # Minimum of 1 enforced even for extreme IR
    extreme = compute_exponential_counts(num_classes=10, n_max=50, imbalance_ratio=1000.0)
    assert min(extreme) >= 1


def test_assign_class_groups_by_rank():
    g10 = assign_class_groups_by_rank(10)
    assert sum(1 for v in g10.values() if v == "head") == 3
    assert sum(1 for v in g10.values() if v == "medium") == 4
    assert sum(1 for v in g10.values() if v == "tail") == 3

    g100 = assign_class_groups_by_rank(100)
    assert sum(1 for v in g100.values() if v == "head") == 30
    assert sum(1 for v in g100.values() if v == "medium") == 40
    assert sum(1 for v in g100.values() if v == "tail") == 30


def test_long_tailed_manifest_disjoint_and_deterministic(tmp_path, monkeypatch):
    # Create synthetic CIFAR-like arrays without network download
    rng = np.random.default_rng(0)
    train_imgs = rng.integers(0, 256, size=(500, 32, 32, 3), dtype=np.uint8)
    train_lbls = np.repeat(np.arange(10), 50)
    test_imgs = rng.integers(0, 256, size=(100, 32, 32, 3), dtype=np.uint8)
    test_lbls = np.repeat(np.arange(10), 10)
    cls_names = [f"c{i}" for i in range(10)]

    def fake_load(dataset_name, split, data_root="data/raw", download=True):
        if split == "train":
            return train_imgs, train_lbls, cls_names
        return test_imgs, test_lbls, cls_names

    monkeypatch.setattr("src.datasets.long_tailed.load_cifar_arrays", fake_load)

    m1 = build_long_tailed_manifest(
        dataset_name="cifar10",
        imbalance_ratio=10.0,
        val_per_class=10,
        data_seed=42,
        manifest_root=tmp_path / "m1",
        download=False,
    )
    m2 = build_long_tailed_manifest(
        dataset_name="cifar10",
        imbalance_ratio=10.0,
        val_per_class=10,
        data_seed=42,
        manifest_root=tmp_path / "m2",
        download=False,
    )

    assert m1["val_size"] == 100
    assert m1["n_max"] == 40
    assert m1["n_min"] == 4

    import json
    from pathlib import Path

    tr1 = json.loads((Path(m1["manifest_dir"]) / "train_indices.json").read_text())
    va1 = json.loads((Path(m1["manifest_dir"]) / "validation_indices.json").read_text())
    tr2 = json.loads((Path(m2["manifest_dir"]) / "train_indices.json").read_text())
    va2 = json.loads((Path(m2["manifest_dir"]) / "validation_indices.json").read_text())

    assert set(tr1).isdisjoint(set(va1))
    assert tr1 == tr2
    assert va1 == va2


def test_transforms_and_indexed_dataset():
    mean, std = get_cifar_stats("cifar10")
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    tf1 = CIFARTrainTransform(mean, std, generator=g1)
    tf2 = CIFARTrainTransform(mean, std, generator=g2)
    eval_tf = CIFAREvalTransform(mean, std)

    img = np.random.randint(0, 256, size=(32, 32, 3), dtype=np.uint8)
    out1 = tf1(img)
    out2 = tf2(img)
    assert out1.shape == (3, 32, 32)
    assert torch.allclose(out1, out2)
    assert eval_tf(img).shape == (3, 32, 32)

    ds = IndexedCIFARDataset(
        np.stack([img, img]),
        np.array([2, 7]),
        indices=[1],
        transform=eval_tf,
        return_sample_id=True,
        sample_id_prefix="test",
    )
    x, y, sid = ds[0]
    assert x.shape == (3, 32, 32)
    assert y == 7
    assert sid == "test_1"
