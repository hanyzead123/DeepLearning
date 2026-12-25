"""Stage 3F specifications. Edit-only delivery: run manually before training."""
import copy
import errno
import json
import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.compression import build_compressor
from src.compression.msgc import MSGCCompressor
from src.compression.gradient_utils import (assign_flattened_gradients,
    compute_tail_gradient_from_logits, flatten_gradients, safe_normalize)
from src.training.checkpoints import load_checkpoint, save_checkpoint
from tests.test_stage3b import assert_nested_equal


@pytest.mark.parametrize("retention", [.01, .3, 1.])
def test_shuffled_permutation_correctness_exact_k_and_original_values(retention):
    comp = MSGCCompressor(retention, alpha=.25, variant="shuffled_importance",
                          random_seed=42, parameter_numels=[7, 5, 1])
    standard = MSGCCompressor(retention, alpha=.25)
    generator = torch.Generator().manual_seed(28)
    rng = torch.get_rng_state().clone()
    fixed = None
    for _ in range(4):
        g, h = torch.randn(13, generator=generator), torch.randn(13, generator=generator)
        before = torch.zeros_like(g) if comp.residual is None else comp.residual.clone()
        result = comp.compress(g, tail_grad=h)
        standard.compress(g, tail_grad=h)
        assert torch.equal(comp.importance_ema, standard.importance_ema)
        assert result.selected_indices.unique().numel() == result.k == max(1, int(retention * 13))
        u = g + before
        assert torch.equal(result.compressed_grad[result.selected_indices], u[result.selected_indices])
        assert torch.equal(comp.residual, u - result.compressed_grad)
        if retention < 1:
            permutation = comp.importance_permutation
            offset = 0
            for size in [7, 5, 1]:
                assert torch.equal(permutation[offset:offset+size].sort().values,
                                   torch.arange(offset, offset+size))
                offset += size
            if fixed is None:
                fixed = permutation.clone()
            assert torch.equal(permutation, fixed)
            score = .75 * safe_normalize(u.abs()) + .25 * safe_normalize(comp.importance_ema[permutation])
            expected = torch.topk(score, result.k, sorted=False).indices
            assert torch.equal(result.selected_indices, expected)
    assert torch.equal(rng, torch.get_rng_state())
    if retention < 1:
        same = MSGCCompressor(retention, variant="shuffled_importance", random_seed=42,
                              parameter_numels=[7, 5, 1])
        same.compress(g, tail_grad=h)
        assert torch.equal(same.importance_permutation, fixed)
        other = MSGCCompressor(retention, variant="shuffled_importance", random_seed=123,
                               parameter_numels=[7, 5, 1])
        other.compress(g, tail_grad=h)
        assert not torch.equal(other.importance_permutation, fixed)


def test_shuffled_requires_layout_and_rejects_cross_tensor_checkpoint():
    comp = MSGCCompressor(.3, variant="shuffled_importance")
    with pytest.raises(ValueError, match="parameter sizes"):
        comp.compress(torch.ones(8), tail_grad=torch.ones(8))
    comp.set_parameter_numels([4, 4])
    comp.compress(torch.ones(8), tail_grad=torch.arange(8.))
    state = copy.deepcopy(comp.state_dict())
    state["importance_permutation"] = torch.arange(8).flip(0)
    with pytest.raises(ValueError, match="boundaries"):
        comp.load_state_dict(state)
    with pytest.raises(ValueError, match="layout changed"):
        comp.set_parameter_numels([8])


@pytest.mark.parametrize("retention", [.01, .3, 1.])
def test_shuffled_alpha_zero_exact_topk_ef(retention):
    a = MSGCCompressor(retention, alpha=0., variant="shuffled_importance", parameter_numels=[10, 3])
    b = build_compressor("topk_ef", retention)
    for i in range(8):
        g = torch.linspace(-1., 2., 13) + i * .07
        qa, qb = a.compress(g, tail_grad=g.flip(0)), b.compress(g)
        assert torch.equal(qa.compressed_grad, qb.compressed_grad)
        assert torch.equal(a.residual, b.residual)
    assert a.tail_update_count == 0
    assert a.importance_permutation is None


@pytest.mark.parametrize("variant,frequency", [("shuffled_importance", 1),
    ("shuffled_importance", 5), ("score", 5)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_gradient_checkpoint_resume_exact(tmp_path, variant, frequency, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU resumption verification")
    torch.manual_seed(52)
    model = torch.nn.Linear(5, 3).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    comp = MSGCCompressor(.3, variant=variant, update_freq=frequency, parameter_numels=[15, 3])
    xs = [torch.randn(6, 5, device=device) for _ in range(12)]
    y = torch.tensor([0, 1, 2, 0, 1, 2], device=device)

    def step(m, o, s, c, x):
        o.zero_grad(set_to_none=True)
        logits = m(x)
        h = compute_tail_gradient_from_logits(m, logits, y, [2])[0] if c.should_update_importance() else None
        torch.nn.functional.cross_entropy(logits, y).backward()
        result = c.compress(flatten_gradients(m), tail_grad=h)
        assign_flattened_gradients(m, result.compressed_grad)
        o.step()
        s.step()

    for i, x in enumerate(xs):
        step(model, opt, sch, comp, x)
        if i == 3:  # resume immediately before a future periodic update
            save_checkpoint(tmp_path / "resume.pt", 4, model, opt, sch, comp, {}, [])
    other = torch.nn.Linear(5, 3).to(device)
    other_opt = torch.optim.SGD(other.parameters(), lr=.1, momentum=.9)
    other_sch = torch.optim.lr_scheduler.CosineAnnealingLR(other_opt, T_max=12)
    other_comp = MSGCCompressor(.3, variant=variant, update_freq=frequency, parameter_numels=[15, 3])
    load_checkpoint(tmp_path / "resume.pt", other, other_opt, other_sch, other_comp, map_location=device)
    for x in xs[4:]:
        step(other, other_opt, other_sch, other_comp, x)
    for a, b in [(model.state_dict(), other.state_dict()), (opt.state_dict(), other_opt.state_dict()),
                 (sch.state_dict(), other_sch.state_dict()), (comp.state_dict(), other_comp.state_dict())]:
        assert_nested_equal(a, b)
    assert comp.tail_update_count == math.ceil(12 / frequency)


def test_periodic_ema_updates_only_scheduled_steps_and_empty_tail_does_not_advance_ema():
    c = MSGCCompressor(.3, update_freq=5, beta=.95)
    expected = None
    for step in range(12):
        h = torch.arange(1., 11.) + step
        if step in [0, 10]:
            normalized = safe_normalize(h.abs())
            expected = normalized if expected is None else expected * .95 + normalized * .05
        # Step 5 is scheduled but has no minority examples; other supplied gradients must be ignored.
        c.compress(torch.ones(10), tail_grad=None if step == 5 else h)
        assert c.has_valid_importance
        torch.testing.assert_close(c.importance_ema, expected)
    assert c.tail_update_count == 2


@pytest.mark.parametrize("frequency,expected", [(1, 12), (5, 3)])
def test_virtual_training_avoids_unscheduled_minority_autograd(monkeypatch, frequency, expected):
    import src.training.virtual_workers as virtual
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    c = MSGCCompressor(.3, update_freq=frequency)
    loader = DataLoader(TensorDataset(torch.ones(24, 2), torch.ones(24, dtype=torch.long)), batch_size=2)
    calls = []
    original = virtual.compute_tail_gradient_from_logits
    def spy(*args, **kwargs):
        calls.append(c.step_count)
        return original(*args, **kwargs)
    monkeypatch.setattr(virtual, "compute_tail_gradient_from_logits", spy)
    virtual.train_epoch_virtual_workers(model, [loader], torch.nn.CrossEntropyLoss(), opt,
        [c], [1], torch.device("cpu"), sync_subtimers=False)
    assert calls == list(range(0, 12, frequency))
    assert len(calls) == c.tail_update_count == expected


@pytest.mark.parametrize("frequency", [1, 5])
@pytest.mark.parametrize("variant", ["score", "shuffled_importance"])
def test_single_trainer_avoids_unscheduled_minority_autograd(tmp_path, monkeypatch, frequency, variant):
    import src.training.trainer as training
    from src.datasets.long_tailed import build_long_tailed_manifest
    from src.utils.config import load_config_with_defaults
    rng = np.random.default_rng(123)
    images = rng.integers(0, 256, (200, 32, 32, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10), 20)
    names = [str(i) for i in range(10)]
    def fake_load(dataset_name, split, **kwargs):
        assert split in ("train", "test")
        if split == "test":
            return images.copy(), labels.copy(), names.copy()

        return images, labels, names
    monkeypatch.setattr("src.datasets.long_tailed.load_cifar_arrays", fake_load)
    monkeypatch.setattr(training, "load_cifar_arrays", fake_load)
    monkeypatch.setattr(training, "append_jsonl", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "get_git_commit", lambda: None)
    monkeypatch.setattr(training, "build_model", lambda *args, **kwargs:
                        torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)))
    build_long_tailed_manifest("cifar10", imbalance_ratio=5., val_per_class=3,
        data_seed=42, manifest_root=tmp_path / "manifests", download=False)
    cfg = load_config_with_defaults("configs/stage3f_smoke.yaml")
    cfg.pop("runs")
    cfg["dataset"].update(imbalance_ratio=5., val_per_class=3,
        manifest_root=str(tmp_path / "manifests"), subset_train_size=None, subset_eval_size=None)
    cfg["compression"].update(method="msgc")
    cfg["compression"]["msgc"].update(update_freq=frequency, variant=variant)
    cfg["training"].update(device="cpu", batch_size=8, diag_sample_steps=0, pin_memory=False)
    cfg["output"].update(results_dir=str(tmp_path / "runs"), checkpoints_dir=str(tmp_path / "ckpts"))
    compressors = []
    original_build = training.build_compressor
    def build(*args, **kwargs):
        c = original_build(*args, **kwargs)
        compressors.append(c)
        return c
    calls = []
    original_tail = training.compute_tail_gradient_from_logits
    def tail(*args, **kwargs):
        calls.append(compressors[0].step_count)
        return original_tail(*args, **kwargs)
    monkeypatch.setattr(training, "build_compressor", build)
    monkeypatch.setattr(training, "compute_tail_gradient_from_logits", tail)
    result = training.run_single_experiment(cfg, "synthetic_periodic")
    assert "validation" in result and "test" not in result
    assert calls == list(range(0, compressors[0].step_count, frequency))
    assert len(calls) == math.ceil(compressors[0].step_count / frequency)


def lock_error(code=32):
    error = PermissionError(errno.EACCES, "simulated Windows lock")
    error.winerror = code
    return error


@pytest.mark.parametrize("mode", ["transient", "exhausted", "permanent"])
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_checkpoint_replacement_retry_and_preservation(tmp_path, monkeypatch, mode, winerror):
    import src.training.checkpoints as checkpoints
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    c = build_compressor("topk_ef", .3)
    target = tmp_path / "latest.pt"
    save_checkpoint(target, 1, model, opt, None, c, {}, [])
    previous = target.read_bytes()
    real_replace = checkpoints.os.replace
    attempts, sleeps = [], []
    error = OSError(errno.ENOSPC, "disk full") if mode == "permanent" else lock_error(winerror)
    def replace(source, destination):
        attempts.append((source, destination))
        assert target.read_bytes() == previous
        if mode != "transient" or len(attempts) <= 2:
            raise error
        real_replace(source, destination)
    monkeypatch.setattr(checkpoints.os, "replace", replace)
    monkeypatch.setattr(checkpoints.time, "sleep", sleeps.append)
    if mode == "transient":
        save_checkpoint(target, 2, model, opt, None, c, {}, [])
        assert torch.load(target, weights_only=False)["epoch"] == 2
        assert len(attempts) == 3
        assert sleeps == [.05, .1]
    else:
        with pytest.raises(OSError) as raised:
            save_checkpoint(target, 2, model, opt, None, c, {}, [])
        assert raised.value is error
        assert target.read_bytes() == previous
        assert torch.load(target, weights_only=False)["epoch"] == 1
        assert len(attempts) == (1 if mode == "permanent" else 6)
        assert sleeps == ([] if mode == "permanent" else [.05, .1, .2, .4, .8])
    assert not list(tmp_path.glob("*.tmp"))


def test_stage3f_exact_twelve_isolated_matched_runs():
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    specs = expand_experiment_suite(load_config_with_defaults("configs/stage3b_final_msgc.yaml"))
    assert len(specs) == len({s["run_id"] for s in specs}) == 12
    groups = {}
    for spec in specs:
        cfg = spec["config"]
        assert spec["run_id"].startswith("stage3f_final_msgc_")
        assert cfg["evaluation"]["validation_only"]
        assert cfg["dataset"]["data_seed"] == 42 and cfg["dataset"]["imbalance_ratio"] == 100.
        assert cfg["dataset"]["name"] == "cifar10" and cfg["model"]["name"] == "resnet20"
        assert cfg["compression"]["retention_ratio"] == .01
        assert cfg["training"]["epochs"] == 100 and cfg["training"]["lr"] == .1
        assert cfg["training"]["batch_size"] == 128
        assert cfg["output"]["results_dir"] == "results/stage3f/runs"
        assert cfg["output"]["checkpoints_dir"] == "checkpoints/stage3f"
        m = cfg["compression"]
        assert m["msgc"]["alpha"] == .25 and m["msgc"]["beta"] == .95
        key = (m["method"], m["msgc"]["variant"], m["msgc"]["update_freq"])
        groups.setdefault(key, []).append(cfg["training"]["seed"])
    assert set(groups) == {("topk_ef", "score", 1), ("msgc", "score", 1),
                           ("msgc", "shuffled_importance", 1), ("msgc", "score", 5)}
    assert all(sorted(seeds) == [42, 123, 2026] for seeds in groups.values())


def test_failed_serialization_preserves_checkpoint(tmp_path, monkeypatch):
    import src.training.checkpoints as checkpoints
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    c = build_compressor("topk_ef", .3)
    target = tmp_path / "latest.pt"
    save_checkpoint(target, 1, model, opt, None, c, {}, [])
    previous = target.read_bytes()
    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full while serializing")
    monkeypatch.setattr(checkpoints.torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(target, 2, model, opt, None, c, {}, [])
    assert target.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_analysis_export_keeps_variants_raw_metrics_and_identities(tmp_path, monkeypatch):
    from pathlib import Path
    import zipfile
    from scripts.analyze_stage3f import analyze, compact_export
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    from src.utils.reproducibility import compute_config_hash
    original = Path.cwd()
    (tmp_path / "configs").mkdir()
    for name in ["default.yaml", "stage3b_final_msgc.yaml"]:
        (tmp_path / "configs" / name).write_bytes((original / "configs" / name).read_bytes())
    monkeypatch.chdir(tmp_path)
    metrics = dict(overall_accuracy=.5, balanced_accuracy=.5, macro_f1=.5,
        worst_class_accuracy=.4, head_accuracy=.6, medium_accuracy=.5, tail_accuracy=.4, loss=1.)
    specs = expand_experiment_suite(load_config_with_defaults("configs/stage3b_final_msgc.yaml"))
    for spec in specs:
        cfg = spec["config"]
        run = Path(cfg["output"]["results_dir"]) / spec["run_id"]
        run.mkdir(parents=True)
        comp = cfg["compression"]
        meta = dict(run_id=spec["run_id"], stage="stage3f_final_msgc", validation_only=True,
            source_sha256="a" * 64, config_hash=compute_config_hash(cfg),
            method=comp["method"], retention_ratio=.01, seed=cfg["training"]["seed"],
            msgc_config=comp["msgc"] if comp["method"] == "msgc" else None)
        (run / "metadata.json").write_text(json.dumps(meta))
        (run / "status.json").write_text(json.dumps(dict(status="completed")))
        (run / "final_metrics.json").write_text(json.dumps(dict(metadata=meta,
            validation=metrics, best_val=dict(metrics, epoch=100), system={}, communication={})))
        (run / "epoch_metrics.csv").write_text("epoch,train_loss,val_loss,val_balanced_accuracy\n" +
            "".join(f"{epoch},1.,1.,0.5\n" for epoch in range(1, 101)))
        (run / "resource_metrics.csv").write_text("epoch,raw_value\n1,0.123456789123456789\n")
    rows = analyze("results/stage3f/analysis")
    assert len(rows) == 12 and all(r["full_budget"] for r in rows)
    assert {r["update_freq"] for r in rows} == {1, 5}
    assert "shuffled_importance" in {r["msgc_variant"] for r in rows}
    assert all(r["source_sha256"] == "a" * 64 and r["config_hash"] for r in rows)
    for spec in specs:
        source = Path("results/stage3f/runs") / spec["run_id"] / "resource_metrics.csv"
        copied = Path("results/stage3f/analysis/raw_runs") / spec["run_id"] / source.name
        assert source.read_bytes() == copied.read_bytes()
    for name in ["README.md", "PROJECT_LOG.md", "STAGE3F_IMPLEMENTATION_REPORT.md",
                 "MANUAL_RUN_STAGE3F.md", "pyproject.toml", "requirements-lock.txt"]:
        Path(name).write_text("fixture")
    compact_export("review.zip")
    with zipfile.ZipFile("review.zip") as archive:
        manifest = json.loads(archive.read("SHA256_MANIFEST.json"))
        assert "results/stage3f/analysis/inventory.json" in manifest["files"]
        assert len([n for n in archive.namelist() if n.endswith("resource_metrics.csv")]) == 24
    with pytest.raises(FileExistsError):
        compact_export("review.zip")
