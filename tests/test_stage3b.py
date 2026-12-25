"""Stage 3B regression specifications. UNTESTED until manually executed."""
import copy

import numpy as np
import pytest
import torch

from src.analysis.matched_state import matched_state_metrics
from src.compression import build_compressor
from src.training.checkpoints import save_checkpoint, load_checkpoint
from src.training.timing import RunTiming
from src.training.loader_options import loader_options


def test_timing_resume_excludes_calendar_gap_and_preserves_training():
    clock = [0., 1000.]
    first = RunTiming(lambda: clock[0], lambda: clock[1])
    clock[:] = [10., 1010.]
    saved = first.snapshot(7.)
    clock[:] = [900., 1900.]
    resumed = RunTiming(lambda: clock[0], lambda: clock[1])
    resumed.restore({"timing_state": saved})
    clock[:] = [905., 1905.]
    state = resumed.snapshot(10.)
    assert state["cumulative_training_sec"] == 10.
    assert state["active_execution_sec"] == 15.
    assert state["calendar_elapsed_sec"] == 905.
    assert resumed.snapshot(10.) == state  # snapshots must not add elapsed time twice
    again = RunTiming(lambda: clock[0], lambda: clock[1])
    again.restore({"timing_state": state})
    clock[:] = [908., 1908.]
    assert again.snapshot(12.)["active_execution_sec"] == 18.


def test_legacy_timing_is_explicitly_incomplete():
    timing = RunTiming(lambda: 1., lambda: 2.)
    timing.restore({"cumulative_wall_clock_sec": 100.})
    result = timing.snapshot(100.)
    assert result["cumulative_training_sec"] == 100.
    assert result["calendar_elapsed_sec"] is None
    assert not result["active_history_complete"]


def test_timing_clean_stop_ledger_includes_discarded_work():
    timer = RunTiming(lambda: 50., lambda: 1000.)
    timer.restore({"timing_state": {"active_execution_sec": 20.,
        "active_history_complete": True, "calendar_origin_unix_sec": 100.}})
    # timing.json is more recent than latest.pt, and includes a discarded partial epoch.
    timer.restore({"timing_state": {"active_execution_sec": 30.,
        "active_history_complete": True, "calendar_origin_unix_sec": 100.}})
    assert timer.snapshot(12.)["active_execution_sec"] == 30.


@pytest.mark.parametrize("retention", [.01, .1, 1.])
def test_alpha_zero_exact_multistep_equivalence(retention):
    a = build_compressor("msgc", retention, msgc_cfg={"alpha": 0.})
    b = build_compressor("topk_ef", retention)
    gen = torch.Generator().manual_seed(100)
    for _ in range(8):
        g = torch.randn(101, generator=gen)
        qa, qb = a.compress(g), b.compress(g)
        assert torch.equal(qa.compressed_grad, qb.compressed_grad)
        assert torch.equal(a.residual, b.residual)


def test_randomk_ef_is_existing_unscaled_baseline_and_conserves_error():
    comp = build_compressor("randomk_ef", .1, seed=42)
    assert comp.base_compressor.scale_mode == "unscaled"
    g = torch.arange(1., 102.)
    for _ in range(5):
        before = torch.zeros_like(g) if comp.residual is None else comp.residual.clone()
        u = g + before
        result = comp.compress(g)
        assert torch.equal(result.compressed_grad[result.selected_indices], u[result.selected_indices])
        torch.testing.assert_close(comp.residual, u - result.compressed_grad, rtol=0, atol=0)


@pytest.mark.parametrize("alpha", [0., .05, .5, 1.])
@pytest.mark.parametrize("retention", [.01, .1, 1.])
def test_budget_split_overlap_and_exact_budget(alpha, retention):
    comp = build_compressor("msgc", retention,
        msgc_cfg={"alpha": alpha, "variant": "budget_split"})
    # Identical rankings force overlap between magnitude and tail allocations.
    g = torch.arange(1., 102.)
    result = comp.compress(g, tail_grad=g)
    assert result.k == max(1, int(retention * g.numel()))
    assert result.selected_indices.unique().numel() == result.k
    assert torch.equal(result.compressed_grad[result.selected_indices], g[result.selected_indices])


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("method,variant", [("randomk_ef", "score"),
    ("msgc", "score"), ("msgc", "random_importance"), ("msgc", "budget_split")])
def test_checkpoint_resume_compressor_optimizer_scheduler_and_timing(tmp_path, method, variant):
    torch.manual_seed(42)
    model = torch.nn.Linear(5, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    comp = build_compressor(method, .3, seed=42, msgc_cfg={"variant": variant})
    gradients = [torch.randn(18) for _ in range(5)]
    from src.compression.gradient_utils import assign_flattened_gradients

    def step(m, opt, sch, compressor, g):
        result = compressor.compress(g, tail_grad=g.flip(0))
        assign_flattened_gradients(m, result.compressed_grad)
        opt.step()
        sch.step()

    for i, g in enumerate(gradients):
        step(model, optimizer, scheduler, comp, g)
        if i == 1:
            save_checkpoint(tmp_path / "resume.pt", 2, model, optimizer, scheduler, comp,
                {}, [], timing_state={"active_execution_sec": 10., "active_history_complete": True,
                "calendar_origin_unix_sec": 100., "cumulative_training_sec": 8.})
    resumed_model = torch.nn.Linear(5, 3)
    resumed_opt = torch.optim.SGD(resumed_model.parameters(), lr=.1, momentum=.9)
    resumed_sch = torch.optim.lr_scheduler.CosineAnnealingLR(resumed_opt, T_max=5)
    resumed_comp = build_compressor(method, .3, seed=42, msgc_cfg={"variant": variant})
    payload = load_checkpoint(tmp_path / "resume.pt", resumed_model, resumed_opt,
        resumed_sch, resumed_comp)
    assert payload["timing_state"]["active_execution_sec"] == 10.
    for g in gradients[2:]:
        step(resumed_model, resumed_opt, resumed_sch, resumed_comp, g)
    assert_nested_equal(model.state_dict(), resumed_model.state_dict())
    assert_nested_equal(optimizer.state_dict(), resumed_opt.state_dict())
    assert_nested_equal(scheduler.state_dict(), resumed_sch.state_dict())
    assert_nested_equal(comp.state_dict(), resumed_comp.state_dict())


def test_random_importance_ignores_tail_and_global_rng():
    a = build_compressor("msgc", .3, msgc_cfg={"variant": "random_importance"})
    b = copy.deepcopy(a)
    g = torch.linspace(-1, 1, 100)
    rng = torch.get_rng_state().clone()
    qa = a.compress(g, tail_grad=torch.ones_like(g))
    qb = b.compress(g, tail_grad=None)
    assert torch.equal(qa.compressed_grad, qb.compressed_grad)
    assert torch.equal(rng, torch.get_rng_state())
    assert not a.should_update_importance()


def test_duplicate_inner_diagnostics_removed_without_changing_results(monkeypatch):
    import src.compression.topk as topk
    def fail(*args, **kwargs):
        raise AssertionError("EF must not calculate discarded base diagnostics")
    monkeypatch.setattr(topk, "compute_compression_diagnostics", fail)
    result = build_compressor("topk_ef", .2).compress(torch.arange(10.))
    assert "residual_l2_norm" in result.diagnostics


def test_matched_metrics_known_energy_sign_and_conservation():
    g, h = torch.tensor([3., -1., 0., 0.]), torch.tensor([0., -2., 0., 0.])
    comp = build_compressor("topk_ef", .25)
    q = comp.compress(g)
    metrics = matched_state_metrics(g, h, q, None, comp.residual)
    assert metrics["minority_energy_retention"] == 0.
    assert metrics["gradient_sign_agreement_all"] == .5
    assert metrics["ef_conservation_error_l2"] == 0.
    assert matched_state_metrics(g, None, q, None, comp.residual)["minority_present"] is False


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_completed_epoch_augmentation_resume(workers):
    from torch.utils.data import DataLoader
    from src.datasets.cifar import IndexedCIFARDataset
    from src.datasets.transforms import CIFARTrainTransform
    images = np.arange(8 * 32 * 32 * 3, dtype=np.int64).reshape(8, 32, 32, 3).astype(np.uint8)
    def loader(generator, augmentation):
        dataset = IndexedCIFARDataset(images, np.arange(8), transform=CIFARTrainTransform(
            (0., 0., 0.), (1., 1., 1.), generator=augmentation))
        return DataLoader(dataset, batch_size=4, shuffle=True, generator=generator,
            **loader_options({"num_workers": workers}))
    generator = torch.Generator().manual_seed(73)
    aug = torch.Generator().manual_seed(99)
    first = loader(generator, aug)
    list(first)
    saved_gen, saved_aug = generator.get_state().clone(), aug.get_state().clone()
    expected = list(first)
    generator2, aug2 = torch.Generator(), torch.Generator()
    generator2.set_state(saved_gen)
    aug2.set_state(saved_aug)
    actual = list(loader(generator2, aug2))
    for a, b in zip(expected, actual):
        assert_nested_equal(a, b)
    with pytest.raises(ValueError, match="Persistent"):
        loader_options({"num_workers": workers, "persistent_workers": True})


def test_stage3b_suite_counts_isolation_and_no_duplicate_ids():
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    ids = set()
    for name, count in [("lr", 20), ("alpha", 12), ("random_importance", 4), ("references", 14)]:
        specs = expand_experiment_suite(load_config_with_defaults(f"configs/stage3b_{name}.yaml"))
        assert len(specs) == count
        for spec in specs:
            cfg = spec["config"]
            assert spec["run_id"] not in ids
            ids.add(spec["run_id"])
            assert cfg["evaluation"]["validation_only"]
            assert cfg["output"]["results_dir"] == "results/stage3b/runs"
            assert cfg["training"]["batch_size"] == 128
            assert not cfg["dataset"]["download"]
            assert cfg["compression"]["method"] not in {"randomk_ef", "randomk_unscaled"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pinned_async_transfer_preserves_fp32_update():
    torch.manual_seed(42)
    a = torch.nn.Linear(5, 3).cuda()
    b = copy.deepcopy(a)
    x = torch.randn(128, 5).pin_memory()
    y = torch.randn(128, 3).pin_memory()
    for model, asynchronous in ((a, False), (b, True)):
        opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        inputs = x.to("cuda", non_blocking=asynchronous)
        targets = y.to("cuda", non_blocking=asynchronous)
        (model(inputs) - targets).square().mean().backward()
        opt.step()
    torch.cuda.synchronize()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
