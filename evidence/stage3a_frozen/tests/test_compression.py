"""Tests for gradient flattening, Top-K, Random-K, dense equivalence, zero/NaN handling, and accounting."""

from __future__ import annotations

import pytest
import torch

from src.compression import build_compressor
from src.compression.accounting import estimate_communication_payload
from src.compression.gradient_utils import (
    assign_flattened_gradients,
    compute_k,
    flatten_gradients,
)
from src.models.registry import build_model


def test_flatten_and_assign_roundtrip():
    model = build_model("simple_cnn", num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    y = torch.tensor([1, 3])
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()

    flat = flatten_gradients(model)
    originals = [p.grad.clone() for p in model.parameters() if p.requires_grad]

    scaled = flat * 0.5
    assign_flattened_gradients(model, scaled)
    for p, orig in zip((p for p in model.parameters() if p.requires_grad), originals):
        assert torch.allclose(p.grad, orig * 0.5)


def test_topk_exact_budget_and_values():
    g = torch.tensor([0.1, -5.0, 2.0, -0.3, 4.0, 0.0, -1.0, 0.2, 0.05, 3.0])
    comp = build_compressor("topk", retention_ratio=0.3)
    res = comp.compress(g)
    assert res.k == compute_k(10, 0.3) == 3
    assert res.selected_indices.numel() == 3
    assert torch.count_nonzero(res.compressed_grad).item() == 3
    expected_idx = {1, 4, 9}  # |-5.0|, |4.0|, |3.0|
    assert set(res.selected_indices.tolist()) == expected_idx
    assert res.compressed_grad[1].item() == pytest.approx(-5.0)
    assert res.compressed_grad[4].item() == pytest.approx(4.0)
    assert res.compressed_grad[9].item() == pytest.approx(3.0)


def test_randomk_reproducibility_and_isolated_rng():
    g = torch.randn(1000)
    c1 = build_compressor("randomk", retention_ratio=0.05, seed=77)
    c2 = build_compressor("randomk", retention_ratio=0.05, seed=77)

    torch.manual_seed(999)
    before = torch.rand(5)

    torch.manual_seed(999)
    r1 = c1.compress(g)
    after = torch.rand(5)
    assert torch.allclose(before, after)

    r2 = c2.compress(g)
    assert torch.equal(r1.selected_indices, r2.selected_indices)
    assert torch.allclose(r1.compressed_grad, r2.compressed_grad)
    assert r1.k == 50


def test_dense_equivalence_at_full_retention():
    g = torch.randn(256)
    for method in ("dense", "topk", "randomk", "topk_ef", "randomk_ef", "msgc"):
        comp = build_compressor(method, retention_ratio=1.0, seed=42)
        res = comp.compress(g)
        assert res.k == 256
        assert torch.allclose(res.compressed_grad, g)


def test_zero_gradient_and_nan_handling():
    zeros = torch.zeros(100)
    for method in ("dense", "topk", "randomk", "topk_ef", "msgc"):
        comp = build_compressor(method, retention_ratio=0.1, seed=42)
        res = comp.compress(zeros)
        assert torch.isfinite(res.compressed_grad).all()
        assert torch.all(res.compressed_grad == 0)

    bad = torch.tensor([1.0, float("nan"), 2.0, 3.0])
    for method in ("dense", "topk", "randomk", "topk_ef", "msgc"):
        comp = build_compressor(method, retention_ratio=0.5, seed=42)
        with pytest.raises(FloatingPointError):
            comp.compress(bad)


def test_communication_payload_accounting():
    dense_acc = estimate_communication_payload(dim=1000, selected_count=1000, is_dense=True)
    assert dense_acc["estimated_transmitted_bytes"] == 4000
    assert dense_acc["estimated_compression_factor"] == pytest.approx(1.0)

    sparse_acc = estimate_communication_payload(dim=1000, selected_count=10, is_dense=False)
    # 10 * (4 + 4) + 16 = 96 bytes -> 4000 / 96 = 41.6667x (NOT 100x!)
    assert sparse_acc["estimated_transmitted_bytes"] == 96
    assert sparse_acc["estimated_compression_factor"] == pytest.approx(4000.0 / 96.0)
