"""Tests for Minority-Sensitive Gradient Compression (MSGC) invariants and safeguards."""

from __future__ import annotations

import torch

from src.compression import build_compressor
from src.compression.gradient_utils import compute_tail_gradient_from_logits, flatten_gradients
from src.compression.msgc import MSGCCompressor
from src.models.registry import build_model


def test_msgc_alpha_zero_reproduces_topk_ef():
    torch.manual_seed(0)
    topk_ef = build_compressor("topk_ef", retention_ratio=0.1)
    msgc_a0 = MSGCCompressor(retention_ratio=0.1, alpha=0.0, beta=0.95, use_error_feedback=True)

    for _ in range(5):
        g = torch.randn(200)
        h = torch.randn(200)
        r1 = topk_ef.compress(g)
        r2 = msgc_a0.compress(g, tail_grad=h)
        assert set(r1.selected_indices.tolist()) == set(r2.selected_indices.tolist())
        assert torch.allclose(r1.compressed_grad, r2.compressed_grad)
        assert torch.allclose(topk_ef.residual, msgc_a0.residual)


def test_msgc_without_tail_examples_fallback_and_retention():
    topk_ef = build_compressor("topk_ef", retention_ratio=0.2)
    msgc = MSGCCompressor(retention_ratio=0.2, alpha=0.5, beta=0.95, use_error_feedback=True)

    # No tail gradient observed yet -> falls back to standard Top-K + EF
    g1 = torch.tensor([10.0, 1.0, 2.0, 3.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.6])
    r_topk = topk_ef.compress(g1)
    r_msgc = msgc.compress(g1, tail_grad=None)
    assert not msgc.has_valid_importance
    assert torch.allclose(r_topk.compressed_grad, r_msgc.compressed_grad)

    # Now observe a tail gradient highlighting coordinate 5
    tail_h = torch.zeros(10)
    tail_h[5] = 50.0
    g2 = torch.tensor([1.0, 0.5, 0.4, 0.3, 0.2, 0.05, 0.01, 0.01, 0.01, 0.01])
    r_msgc2 = msgc.compress(g2, tail_grad=tail_h)
    assert msgc.has_valid_importance
    assert 5 in r_msgc2.selected_indices.tolist()
    saved_ema = msgc.importance_ema.clone()

    # Next batch has no tail examples -> previous importance EMA is retained unchanged
    msgc.compress(g2, tail_grad=None)
    assert torch.allclose(msgc.importance_ema, saved_ema)


def test_msgc_transmits_only_u_values_not_importance():
    msgc = MSGCCompressor(retention_ratio=0.2, alpha=0.75, use_error_feedback=False)
    g = torch.tensor([1.0, 0.1, 0.1, 0.1, 0.1])
    tail_h = torch.tensor([0.0, 100.0, 0.0, 0.0, 0.0])
    res = msgc.compress(g, tail_grad=tail_h)
    assert res.k == 1
    assert res.selected_indices.tolist() == [1]
    # Transmitted value MUST be g[1] = 0.1, NEVER tail_h[1] or importance score
    assert torch.isclose(res.compressed_grad[1], torch.tensor(0.1))


def test_msgc_budget_split_exact_unique_k():
    msgc = MSGCCompressor(
        retention_ratio=0.3, alpha=0.5, use_error_feedback=True, variant="budget_split"
    )
    g = torch.randn(100)
    tail_h = torch.randn(100)
    res = msgc.compress(g, tail_grad=tail_h)
    assert res.k == 30
    assert res.selected_indices.numel() == 30
    assert torch.unique(res.selected_indices).numel() == 30


def test_tail_gradient_extraction_preserves_grad_and_bn_stats():
    torch.manual_seed(42)
    model = build_model("simple_cnn", num_classes=10)
    model.train()
    x = torch.randn(8, 3, 32, 32)
    y = torch.tensor([0, 0, 1, 2, 7, 8, 9, 9])  # tail classes = [7, 8, 9]

    logits = model(x)
    bn_before = [m.num_batches_tracked.clone() for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]

    tail_g, count = compute_tail_gradient_from_logits(
        model, logits, y, tail_class_ids=[7, 8, 9], retain_graph=True
    )
    assert count == 4
    assert tail_g is not None
    assert torch.isfinite(tail_g).all()
    # .grad must remain None before loss.backward()
    assert all(p.grad is None for p in model.parameters())

    # BatchNorm counters must not advance during tail-gradient extraction
    bn_after = [m.num_batches_tracked.clone() for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for b0, b1 in zip(bn_before, bn_after):
        assert torch.equal(b0, b1)

    # Full backward still succeeds cleanly
    full_loss = torch.nn.functional.cross_entropy(logits, y)
    full_loss.backward()
    flat_full = flatten_gradients(model)
    assert torch.isfinite(flat_full).all()
