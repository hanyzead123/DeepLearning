"""Tests for error-feedback residual updates and state restoration."""

from __future__ import annotations

import torch

from src.compression import build_compressor


def test_error_feedback_exact_residual_equation():
    g1 = torch.tensor([1.0, 0.4, 0.3, 0.2])
    g2 = torch.tensor([0.0, 0.5, 0.3, 0.2])

    comp = build_compressor("topk_ef", retention_ratio=0.25)  # K = 1
    r1 = comp.compress(g1)
    assert r1.selected_indices.tolist() == [0]
    assert torch.allclose(r1.compressed_grad, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(comp.residual, torch.tensor([0.0, 0.4, 0.3, 0.2]))

    # Step 2: u_2 = g2 + e_2 = [0.0, 0.9, 0.6, 0.4] -> selects index 1 (0.9)
    r2 = comp.compress(g2)
    assert r2.selected_indices.tolist() == [1]
    assert torch.allclose(r2.compressed_grad, torch.tensor([0.0, 0.9, 0.0, 0.0]))
    assert torch.allclose(comp.residual, torch.tensor([0.0, 0.0, 0.6, 0.4]))


def test_error_feedback_state_dict_roundtrip():
    comp1 = build_compressor("topk_ef", retention_ratio=0.25)
    comp1.compress(torch.tensor([1.0, 0.4, 0.3, 0.2]))
    state = comp1.state_dict()

    comp2 = build_compressor("topk_ef", retention_ratio=0.25)
    comp2.load_state_dict(state)

    g_next = torch.tensor([0.1, 0.2, 0.3, 0.4])
    res1 = comp1.compress(g_next)
    res2 = comp2.compress(g_next)
    assert torch.allclose(res1.compressed_grad, res2.compressed_grad)
    assert torch.allclose(comp1.residual, comp2.residual)


def test_randomk_ef_residual_remains_finite():
    comp = build_compressor("randomk_ef", retention_ratio=0.1, seed=42)
    for _ in range(20):
        g = torch.randn(500) * 0.1
        res = comp.compress(g)
        assert torch.isfinite(res.compressed_grad).all()
        assert torch.isfinite(comp.residual).all()
