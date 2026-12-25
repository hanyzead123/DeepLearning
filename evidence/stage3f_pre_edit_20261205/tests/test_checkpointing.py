"""Tests for atomic checkpoint saving, restoration, and exact training continuation."""

from __future__ import annotations

import torch

from src.compression import build_compressor
from src.models.registry import build_model
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.utils.reproducibility import set_global_seed


def test_checkpoint_save_and_exact_resumption(tmp_path):
    set_global_seed(42, deterministic=True)
    x_seq = [torch.randn(4, 3, 32, 32) for _ in range(4)]
    y_seq = [torch.tensor([0, 1, 7, 9]) for _ in range(4)]

    # Run A: 4 uninterrupted steps
    set_global_seed(42, deterministic=True)
    m_a = build_model("simple_cnn", num_classes=10)
    opt_a = torch.optim.SGD(m_a.parameters(), lr=0.05, momentum=0.9)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=4)
    comp_a = build_compressor("msgc", retention_ratio=0.1, seed=42)

    for step in range(4):
        opt_a.zero_grad()
        logits = m_a(x_seq[step])
        loss = torch.nn.functional.cross_entropy(logits, y_seq[step])
        loss.backward()
        from src.compression.gradient_utils import (
            assign_flattened_gradients,
            compute_tail_gradient_from_logits,
            flatten_gradients,
        )

        # Actually compute tail gradient cleanly
        opt_a.zero_grad()
        logits = m_a(x_seq[step])
        tail_g, _ = compute_tail_gradient_from_logits(m_a, logits, y_seq[step], [7, 8, 9], retain_graph=True)
        loss = torch.nn.functional.cross_entropy(logits, y_seq[step])
        loss.backward()
        res = comp_a.compress(flatten_gradients(m_a), tail_grad=tail_g)
        assign_flattened_gradients(m_a, res.compressed_grad)
        opt_a.step()
        sch_a.step()

        if step == 1:
            save_checkpoint(
                tmp_path / "ckpt.pt",
                epoch=2,
                model=m_a,
                optimizer=opt_a,
                scheduler=sch_a,
                compressor=comp_a,
                best_val_metrics={"balanced_accuracy": 0.5, "epoch": 2},
                history=[{"epoch": 1}, {"epoch": 2}],
            )

    # Run B: restore at step 1 (epoch 2) and run steps 2..3
    m_b = build_model("simple_cnn", num_classes=10)
    opt_b = torch.optim.SGD(m_b.parameters(), lr=0.05, momentum=0.9)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=4)
    comp_b = build_compressor("msgc", retention_ratio=0.1, seed=42)

    payload = load_checkpoint(
        tmp_path / "ckpt.pt",
        model=m_b,
        optimizer=opt_b,
        scheduler=sch_b,
        compressor=comp_b,
        map_location="cpu",
        restore_rng=True,
    )
    assert payload["epoch"] == 2

    for step in range(2, 4):
        opt_b.zero_grad()
        logits = m_b(x_seq[step])
        tail_g, _ = compute_tail_gradient_from_logits(m_b, logits, y_seq[step], [7, 8, 9], retain_graph=True)
        loss = torch.nn.functional.cross_entropy(logits, y_seq[step])
        loss.backward()
        res = comp_b.compress(flatten_gradients(m_b), tail_grad=tail_g)
        assign_flattened_gradients(m_b, res.compressed_grad)
        opt_b.step()
        sch_b.step()

    for pa, pb in zip(m_a.parameters(), m_b.parameters()):
        assert torch.allclose(pa, pb)
    assert torch.allclose(comp_a.residual, comp_b.residual)
    assert torch.allclose(comp_a.importance_ema, comp_b.importance_ema)
