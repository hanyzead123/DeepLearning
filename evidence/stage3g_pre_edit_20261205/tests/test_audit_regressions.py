"""Regression tests for Stage 2.5 Research Integrity Audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.aggregation import collect_all_runs, compute_matched_disparity_df
from src.analysis.gradient_analysis import evaluate_probe_gradient_diagnostics
from src.analysis.statistical_analysis import paired_comparison, summarize_group_stats
from src.compression import build_compressor
from src.datasets.long_tailed import build_long_tailed_manifest
from src.models.registry import build_model
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.training.trainer import run_single_experiment


def _make_fake_run(
    runs_dir: Path,
    run_id: str,
    stage: str,
    method: str,
    retention: float,
    epochs: int,
    seed: int,
    head_acc: float,
    tail_acc: float,
    manifest_id: str = "cifar10_ir100_seed42",
    loss_type: str = "cross_entropy",
    msgc_cfg: dict | None = None,
) -> None:
    rd = runs_dir / run_id
    (rd / "figures").mkdir(parents=True, exist_ok=True)
    (rd / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    meta = {
        "run_id": run_id,
        "code_version": "0.2.0",
        "stage": stage,
        "is_smoke_test": False,
        "dataset": "cifar10",
        "imbalance_ratio": 100.0,
        "is_balanced_control": False,
        "manifest_id": manifest_id,
        "model": "resnet20",
        "norm_type": "batchnorm",
        "total_trainable_parameters": 270000,
        "method": method,
        "retention_ratio": retention,
        "loss_type": loss_type,
        "msgc_config": msgc_cfg,
        "num_virtual_workers": 1,
        "seed": seed,
        "epochs": epochs,
        "lr": 0.1,
    }
    (rd / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    final = {
        "best_val": {"balanced_accuracy": tail_acc},
        "test": {
            "overall_accuracy": (head_acc + tail_acc) / 2.0,
            "balanced_accuracy": (head_acc + tail_acc) / 2.0,
            "macro_precision": 0.5,
            "macro_recall": 0.5,
            "macro_f1": 0.5,
            "weighted_f1": 0.5,
            "worst_class_accuracy": tail_acc,
            "head_accuracy": head_acc,
            "medium_accuracy": 0.5,
            "tail_accuracy": tail_acc,
            "head_tail_gap_pp": (head_acc - tail_acc) * 100.0,
            "loss": 1.0,
        },
        "communication": {
            "estimated_transmitted_bytes": 21592 if retention < 1.0 else 1078888,
            "cumulative_estimated_bytes": 100000,
            "dense_reference_bytes": 1078888,
            "estimated_compression_factor": 49.97 if retention < 1.0 else 1.0,
        },
        "system": {
            "total_wall_clock_sec": 100.0,
            "mean_epoch_duration_sec": 1.0,
            "mean_step_duration_ms": 10.0,
            "mean_compression_time_ms": 1.0,
            "mean_extra_compute_time_ms": 0.5,
            "max_gpu_memory_allocated_mb": 250.0,
            "max_gpu_memory_reserved_mb": 300.0,
        },
    }
    (rd / "final_metrics.json").write_text(json.dumps(final), encoding="utf-8")


def test_single_seed_std_is_nan_not_zero():
    s1 = summarize_group_stats([42.5])
    assert s1["n"] == 1
    assert s1["mean"] == pytest.approx(42.5)
    assert math.isnan(s1["std"])
    assert math.isnan(s1["ci95_halfwidth"])

    p1 = paired_comparison([50.0], [40.0])
    assert p1["n"] == 1
    assert p1["mean_diff"] == pytest.approx(10.0)
    assert math.isnan(p1["std_diff"])
    assert math.isnan(p1["p_value"])


def test_stage_and_ablation_isolation_prevents_cross_mixing(tmp_path):
    runs_dir = tmp_path / "runs"
    # Pilot (20 epochs) vs Core (100 epochs) with identical dataset/model/seed
    _make_fake_run(runs_dir, "pilot_dense", "pilot", "dense", 1.0, 20, 42, 0.80, 0.10)
    _make_fake_run(runs_dir, "pilot_topk", "pilot", "topk", 0.01, 20, 42, 0.70, 0.02)
    _make_fake_run(runs_dir, "core_dense", "core", "dense", 1.0, 100, 42, 0.90, 0.40)
    _make_fake_run(runs_dir, "core_topk", "core", "topk", 0.01, 100, 42, 0.85, 0.30)

    # Different manifest_id must NOT merge with standard dense
    _make_fake_run(
        runs_dir,
        "core_topk_perm",
        "core",
        "topk",
        0.01,
        100,
        42,
        0.84,
        0.28,
        manifest_id="cifar10_ir100_seed42_perm101",
    )

    # Ablations sharing alpha=0.25 but differing in beta, norm_mode, update_freq, variant
    _make_fake_run(
        runs_dir,
        "abl_l2",
        "ablation",
        "msgc",
        0.01,
        100,
        42,
        0.85,
        0.32,
        msgc_cfg={"alpha": 0.25, "beta": 0.95, "use_error_feedback": True, "norm_mode": "l2", "update_freq": 1, "variant": "score"},
    )
    _make_fake_run(
        runs_dir,
        "abl_l1",
        "ablation",
        "msgc",
        0.01,
        100,
        42,
        0.85,
        0.34,
        msgc_cfg={"alpha": 0.25, "beta": 0.95, "use_error_feedback": True, "norm_mode": "l1", "update_freq": 1, "variant": "score"},
    )
    _make_fake_run(
        runs_dir,
        "abl_freq5",
        "ablation",
        "msgc",
        0.01,
        100,
        42,
        0.85,
        0.31,
        msgc_cfg={"alpha": 0.25, "beta": 0.95, "use_error_feedback": True, "norm_mode": "l2", "update_freq": 5, "variant": "score"},
    )

    res = collect_all_runs(
        runs_dir=runs_dir,
        manifests_dir=tmp_path / "manifests",
        aggregated_dir=tmp_path / "agg",
        tables_dir=tmp_path / "tbl",
    )
    assert res["completed_runs"] == 8

    agg_df = pd.read_csv(tmp_path / "agg" / "aggregated_results.csv")
    # Every single one of the 8 runs has distinct config/stage/manifest and MUST NOT collapse
    assert len(agg_df) == 8

    disp_df = pd.read_csv(tmp_path / "tbl" / "table3_compression_disparity.csv")
    # Only pilot_topk (matched to pilot_dense) and core_topk (matched to core_dense) match;
    # core_topk_perm has no dense baseline for its manifest_id, so no cross-manifest match!
    assert len(disp_df) == 2
    assert set(disp_df["stage"].tolist()) == {"pilot", "core"}

    stat_md = (tmp_path / "agg" / "statistical_analysis.md").read_text(encoding="utf-8")
    assert "N/A" in stat_md
    assert "+/- 0.00" not in stat_md

    # Stage filter isolates pilot only
    res_pilot = collect_all_runs(
        runs_dir=runs_dir,
        manifests_dir=tmp_path / "manifests",
        aggregated_dir=tmp_path / "agg_pilot",
        tables_dir=tmp_path / "tbl_pilot",
        stage_filter="pilot",
    )
    assert res_pilot["completed_runs"] == 2


def test_duplicate_dense_baseline_raises_error():
    df = pd.DataFrame(
        [
            {"run_id": "d1", "stage": "core", "dataset": "cifar10", "imbalance_ratio": 10.0, "manifest_id": "m", "model": "resnet20", "norm_type": "bn", "epochs": 100, "loss_type": "ce", "seed": 42, "num_virtual_workers": 1, "method": "dense", "retention_ratio": 1.0, "randomk_scale_mode": "N/A", "alpha": None, "beta": None, "use_error_feedback": "N/A", "norm_mode": "N/A", "update_freq": None, "msgc_variant": "N/A", "lr": 0.1, "test_head_accuracy": 0.9, "test_tail_accuracy": 0.7},
            {"run_id": "d2", "stage": "core", "dataset": "cifar10", "imbalance_ratio": 10.0, "manifest_id": "m", "model": "resnet20", "norm_type": "bn", "epochs": 100, "loss_type": "ce", "seed": 42, "num_virtual_workers": 1, "method": "dense", "retention_ratio": 1.0, "randomk_scale_mode": "N/A", "alpha": None, "beta": None, "use_error_feedback": "N/A", "norm_mode": "N/A", "update_freq": None, "msgc_variant": "N/A", "lr": 0.1, "test_head_accuracy": 0.91, "test_tail_accuracy": 0.71},
            {"run_id": "t1", "stage": "core", "dataset": "cifar10", "imbalance_ratio": 10.0, "manifest_id": "m", "model": "resnet20", "norm_type": "bn", "epochs": 100, "loss_type": "ce", "seed": 42, "num_virtual_workers": 1, "method": "topk", "retention_ratio": 0.1, "randomk_scale_mode": "N/A", "alpha": None, "beta": None, "use_error_feedback": "N/A", "norm_mode": "N/A", "update_freq": None, "msgc_variant": "N/A", "lr": 0.1, "test_head_accuracy": 0.85, "test_tail_accuracy": 0.65},
        ]
    )
    with pytest.raises(ValueError, match="Duplicate dense reference baselines"):
        compute_matched_disparity_df(df)


def test_size_matched_balanced_and_permuted_controls(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    train_imgs = rng.integers(0, 256, size=(500, 32, 32, 3), dtype=np.uint8)
    train_lbls = np.repeat(np.arange(10), 50)
    test_imgs = rng.integers(0, 256, size=(100, 32, 32, 3), dtype=np.uint8)
    test_lbls = np.repeat(np.arange(10), 10)
    cls_names = [f"c{i}" for i in range(10)]

    def fake_load(dataset_name, split, data_root="data/raw", download=True):
        return (train_imgs, train_lbls, cls_names) if split == "train" else (test_imgs, test_lbls, cls_names)

    monkeypatch.setattr("src.datasets.long_tailed.load_cifar_arrays", fake_load)

    m_lt = build_long_tailed_manifest(
        "cifar10", imbalance_ratio=10.0, val_per_class=10, data_seed=42, manifest_root=tmp_path, download=False
    )
    m_bal = build_long_tailed_manifest(
        "cifar10", imbalance_ratio=1.0, val_per_class=10, data_seed=42, balanced_total_size=m_lt["train_size"], manifest_root=tmp_path, download=False
    )
    m_perm = build_long_tailed_manifest(
        "cifar10", imbalance_ratio=10.0, val_per_class=10, data_seed=42, permute_classes=True, permute_seed=101, manifest_root=tmp_path, download=False
    )

    assert m_bal["train_size"] == m_lt["train_size"]
    assert m_bal["n_max"] - m_bal["n_min"] <= 1
    assert m_bal["is_size_matched_balanced_control"] is True
    assert m_bal["group_semantics"] == "arbitrary_reference_groups"

    # Validation indices MUST remain identical across LT, size-matched balanced, and permuted splits
    val_lt = json.loads((Path(m_lt["manifest_dir"]) / "validation_indices.json").read_text())
    val_bal = json.loads((Path(m_bal["manifest_dir"]) / "validation_indices.json").read_text())
    val_perm = json.loads((Path(m_perm["manifest_dir"]) / "validation_indices.json").read_text())
    assert val_lt == val_bal == val_perm


def test_probe_diagnostics_non_intrusive():
    torch.manual_seed(11)
    model = build_model("simple_cnn", num_classes=10)
    model.train()
    x = torch.randn(10, 3, 32, 32)
    y = torch.arange(10)
    # Run one forward+backward to populate BN stats and .grad
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()

    weights_before = [p.detach().clone() for p in model.parameters()]
    grads_before = [p.grad.detach().clone() for p in model.parameters()]
    bn_before = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in model.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]
    dim = sum(p.numel() for p in model.parameters())
    sel_idx = torch.arange(0, dim, 10, dtype=torch.int64)
    comp_g = torch.randn(dim)
    torch_rng_before = torch.get_rng_state().clone()

    diag = evaluate_probe_gradient_diagnostics(
        model=model,
        probe_x=x,
        probe_y=y,
        group_classes={"head": [0, 1, 2], "medium": [3, 4, 5, 6], "tail": [7, 8, 9]},
        selected_indices=sel_idx,
        compressed_grad=comp_g,
    )

    assert "tail_minus_head_energy_retention" in diag
    assert model.training is True
    assert torch.equal(torch.get_rng_state(), torch_rng_before)
    for p0, p1 in zip(weights_before, model.parameters()):
        assert torch.equal(p0, p1)
    for g0, p1 in zip(grads_before, model.parameters()):
        assert torch.equal(g0, p1.grad)
    bn_after = [
        (m.running_mean, m.running_var, m.num_batches_tracked)
        for m in model.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]
    for (rm0, rv0, nb0), (rm1, rv1, nb1) in zip(bn_before, bn_after):
        assert torch.equal(rm0, rm1)
        assert torch.equal(rv0, rv1)
        assert torch.equal(nb0, nb1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("validation_only", [False, True])
def test_end_to_end_trainer_checkpoint_resumption_exact(tmp_path, monkeypatch, device, validation_only):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU checkpoint verification")
    # Synthetic CIFAR dataset (100 train, 30 val, 30 test) for fast end-to-end trainer test
    rng = np.random.default_rng(123)
    train_imgs = rng.integers(0, 256, size=(200, 32, 32, 3), dtype=np.uint8)
    train_lbls = np.repeat(np.arange(10), 20)
    test_imgs = rng.integers(0, 256, size=(30, 32, 32, 3), dtype=np.uint8)
    test_lbls = np.repeat(np.arange(10), 3)
    cls_names = [f"c{i}" for i in range(10)]

    def fake_load(dataset_name, split, data_root="data/raw", download=True):
        return (train_imgs, train_lbls, cls_names) if split == "train" else (test_imgs, test_lbls, cls_names)

    monkeypatch.setattr("src.datasets.long_tailed.load_cifar_arrays", fake_load)
    monkeypatch.setattr("src.training.trainer.load_cifar_arrays", fake_load)
    monkeypatch.setattr("src.training.trainer.append_jsonl", lambda *args, **kwargs: None)

    base_cfg = {
        "evaluation": {"validation_only": validation_only},
        "experiment": {"stage": "test_resume", "is_smoke_test": True},
        "dataset": {
            "name": "cifar10",
            "imbalance_ratio": 5.0,
            "val_per_class": 3,
            "data_seed": 42,
            "data_root": str(tmp_path / "raw"),
            "manifest_root": str(tmp_path / "manifests"),
            "download": False,
        },
        "model": {"name": "simple_cnn", "norm_type": "batchnorm"},
        "compression": {
            "method": "msgc",
            "retention_ratio": 0.2,
            "msgc": {"alpha": 0.25, "beta": 0.95, "use_error_feedback": True, "norm_mode": "l2", "update_freq": 1, "variant": "score"},
        },
        "training": {
            "epochs": 4,
            "batch_size": 32,
            "eval_batch_size": 32,
            "lr": 0.05,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "seed": 42,
            "num_workers": 0,
            "device": device,
            "deterministic": True,
            "checkpoint_freq": 2,
            "diag_freq": 2,
            "diag_sample_steps": 2,
        },
        "output": {
            "results_dir": str(tmp_path / "runs"),
            "checkpoints_dir": str(tmp_path / "ckpts"),
        },
    }

    if validation_only:
        build_long_tailed_manifest("cifar10", imbalance_ratio=5.0, val_per_class=3,
            data_seed=42, manifest_root=tmp_path / "manifests", download=False)
        def training_only_load(dataset_name, split, **kwargs):
            assert split == "train", "Validation-only mode must not load official test arrays"
            return train_imgs, train_lbls, cls_names
        monkeypatch.setattr("src.training.trainer.load_cifar_arrays", training_only_load)

    # Uninterrupted 4-epoch run
    import copy
    res_full = run_single_experiment(copy.deepcopy(base_cfg), run_id="uninterrupted", resume=False)

    # Run 2 epochs first, then resume to 4 epochs with identical CosineAnnealingLR T_max=4
    cfg_part = copy.deepcopy(base_cfg)
    cfg_part["training"]["epochs"] = 2
    run_single_experiment(cfg_part, run_id="resumed", resume=False)

    # Adjust scheduler T_max equivalence via running 2 epochs in a 4-epoch schedule:
    # We test exact resumption by writing a 2-epoch checkpoint from an actual 4-epoch scheduler
    # (simulated interruption after completed epoch 2).
    res_dir = tmp_path / "runs" / "resumed_4ep"
    ckpt_dir = tmp_path / "ckpts" / "resumed_4ep"
    # Copy epoch-2 checkpoint from a clean 4-epoch run truncated after epoch 2 via monkeypatched signal
    # Easier & cleaner: copy uninterrupted's epoch-2 best/latest? No, uninterrupted already overwrote latest at epoch 4.
    # Instead, interrupt `resumed_4ep` cleanly right after epoch 2 completes!
    orig_eval = __import__("src.training.trainer", fromlist=["evaluate_model"]).evaluate_model
    call_counter = {"n": 0}

    def interrupt_after_ep2(*args, **kwargs):
        out = orig_eval(*args, **kwargs)
        call_counter["n"] += 1
        return out

    # Trigger clean KeyboardInterrupt at start of epoch 3 via save_checkpoint hook
    orig_save = __import__("src.training.trainer", fromlist=["save_checkpoint"]).save_checkpoint

    def save_and_stop(path, epoch, *args, **kwargs):
        p = orig_save(path, epoch, *args, **kwargs)
        if Path(path).name == "latest.pt" and epoch == 2:
            raise KeyboardInterrupt("Simulated interrupt after epoch 2")
        return p

    monkeypatch.setattr("src.training.trainer.save_checkpoint", save_and_stop)
    interrupted_res = run_single_experiment(copy.deepcopy(base_cfg), run_id="resumed_4ep", resume=False)
    assert interrupted_res["status"] == "interrupted"

    # Restore original save_checkpoint and resume from epoch 2 -> 4
    monkeypatch.setattr("src.training.trainer.save_checkpoint", orig_save)
    res_resumed = run_single_experiment(copy.deepcopy(base_cfg), run_id="resumed_4ep", resume=True)

    split = "validation" if validation_only else "test"
    assert res_resumed[split]["overall_accuracy"] == pytest.approx(res_full[split]["overall_accuracy"], abs=1e-6)
    assert res_resumed[split]["tail_accuracy"] == pytest.approx(res_full[split]["tail_accuracy"], abs=1e-6)
    if validation_only:
        assert "test" not in res_resumed
        assert "best_val_checkpoint_test" not in res_resumed
        assert (tmp_path / "runs/resumed_4ep/validation_best_confusion_matrix.csv").exists()
        assert (tmp_path / "runs/resumed_4ep/validation_per_class_metrics.csv").exists()
        assert not (tmp_path / "runs/resumed_4ep/per_class_metrics.csv").exists()

    ep_full = pd.read_csv(tmp_path / "runs" / "uninterrupted" / "epoch_metrics.csv")
    ep_res = pd.read_csv(tmp_path / "runs" / "resumed_4ep" / "epoch_metrics.csv")
    assert len(ep_full) == len(ep_res) == 4
    assert np.allclose(ep_full["train_loss"].to_numpy(), ep_res["train_loss"].to_numpy(), atol=1e-6)
    assert np.allclose(ep_full["val_loss"].to_numpy(), ep_res["val_loss"].to_numpy(), atol=1e-6)

    gm_full = pd.read_csv(tmp_path / "runs" / "uninterrupted" / "gradient_metrics.csv")
    gm_res = pd.read_csv(tmp_path / "runs" / "resumed_4ep" / "gradient_metrics.csv")
    assert len(gm_full) == len(gm_res)  # Earlier epochs NOT lost on resume!
    assert np.allclose(gm_full["tail_energy_retention"].to_numpy(), gm_res["tail_energy_retention"].to_numpy(), atol=1e-6)

    cm_full = pd.read_csv(tmp_path / "runs" / "uninterrupted" / "communication_metrics.csv")
    cm_res = pd.read_csv(tmp_path / "runs" / "resumed_4ep" / "communication_metrics.csv")
    assert len(cm_full) == len(cm_res) == 4
    assert cm_full["cumulative_estimated_bytes"].iloc[-1] == cm_res["cumulative_estimated_bytes"].iloc[-1]

    # Accuracy alone can agree despite incorrect momentum, schedule, or compressor history.
    full = torch.load(tmp_path / "ckpts/uninterrupted/latest.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(tmp_path / "ckpts/resumed_4ep/latest.pt", map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "compressor_state_dict", "data_rng_states"):
        _assert_nested_equal(full[key], resumed[key])


def _assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_equal(x, y)
    else:
        assert a == b
