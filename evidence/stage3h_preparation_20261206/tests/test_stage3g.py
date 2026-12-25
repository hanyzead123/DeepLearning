"""Stage 3G edit-only specifications: run manually before trusting optimized execution."""
import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.benchmark_stage3g import CASES
from src.compression import build_compressor
from src.compression.base import compute_compression_diagnostics
from src.compression.gradient_utils import (flatten_gradients, assign_flattened_gradients,
                                          compute_tail_gradient_from_logits)
from src.compression.msgc import MSGCCompressor
from src.training.checkpoints import save_checkpoint, load_checkpoint
from src.training.evaluator import evaluate_model
from src.training.performance import GradientWorkspace, execution_path
from src.training.verification import assert_exact


def compressor(case, model):
    method, variant, frequency = CASES[case]
    c = build_compressor(method, 1. if method == "dense" else .3, seed=42,
                         msgc_cfg=dict(variant=variant, update_freq=frequency))
    if isinstance(c, MSGCCompressor) and variant == "shuffled_importance":
        c.set_parameter_numels([p.numel() for p in model.parameters() if p.requires_grad])
    return c


def step(model, optimizer, scheduler, comp, workspace, x, y):
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    h = None
    if isinstance(comp, MSGCCompressor) and comp.should_update_importance():
        h, _ = compute_tail_gradient_from_logits(model, logits, y, [2])
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    original = flatten_gradients(model)
    g = workspace.flatten() if workspace else original
    assert torch.equal(g, original)
    result = comp.compress(g, tail_grad=h, batched_diagnostics=workspace is not None)
    if workspace:
        workspace.assign(result.compressed_grad)
    else:
        assign_flattened_gradients(model, result.compressed_grad)
    optimizer.step()
    scheduler.step()
    return result, float(loss.item())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("case", list(CASES))
def test_paths_selection_residual_ema_optimizer_resume_and_metrics_exact(tmp_path, device, case):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU verification")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    reference = torch.nn.Linear(5, 3).to(device)
    optimized = copy.deepcopy(reference)
    ref_opt = torch.optim.SGD(reference.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    opt_opt = torch.optim.SGD(optimized.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    ref_sch = torch.optim.lr_scheduler.CosineAnnealingLR(ref_opt, T_max=12)
    opt_sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt_opt, T_max=12)
    ref_comp, opt_comp = compressor(case, reference), compressor(case, optimized)
    workspace = GradientWorkspace(optimized)
    generator = torch.Generator().manual_seed(200)
    xs = [torch.randn(6, 5, generator=generator).to(device) for _ in range(12)]
    y = torch.tensor([0, 1, 2, 2, 1, 0], device=device)
    for index, x in enumerate(xs):
        a, loss_a = step(reference, ref_opt, ref_sch, ref_comp, None, x, y)
        b, loss_b = step(optimized, opt_opt, opt_sch, opt_comp, workspace, x, y)
        assert torch.equal(a.selected_indices, b.selected_indices)
        assert a.k == b.k and a.selected_indices.unique().numel() == a.k
        assert torch.equal(a.compressed_grad, b.compressed_grad)
        assert_exact(a.diagnostics, b.diagnostics)
        assert loss_a == loss_b
        assert_exact(ref_comp.state_dict(), opt_comp.state_dict())
        assert_exact(reference.state_dict(), optimized.state_dict())
        assert_exact(ref_opt.state_dict(), opt_opt.state_dict())
        if index == 3:
            save_checkpoint(tmp_path / "resume.pt", 4, optimized, opt_opt, opt_sch, opt_comp, {}, [])
            # Rebuild scratch workspace around a newly loaded model, not saved scratch buffers.
            optimized = torch.nn.Linear(5, 3).to(device)
            opt_opt = torch.optim.SGD(optimized.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
            opt_sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt_opt, T_max=12)
            opt_comp = compressor(case, optimized)
            load_checkpoint(tmp_path / "resume.pt", optimized, opt_opt, opt_sch, opt_comp, map_location=device)
            workspace = GradientWorkspace(optimized)
    assert_exact(ref_sch.state_dict(), opt_sch.state_dict())
    def evaluate(model):
        loader = DataLoader(TensorDataset(xs[-1].cpu(), y.cpu()), batch_size=3,
                            generator=torch.Generator().manual_seed(9))
        return evaluate_model(model, loader, torch.nn.CrossEntropyLoss(), torch.device(device),
                              3, dict(head=[0], medium=[1], tail=[2]), collect_predictions=True)
    assert_exact(evaluate(reference), evaluate(optimized))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["random", "both_zero", "only_g_zero", "only_q_zero"])
def test_batched_diagnostics_preserve_all_reference_scalars(device, kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(88)
    g = torch.randn(101, generator=generator).to(device)
    q = torch.randn(101, generator=generator).to(device)
    if kind in ["both_zero", "only_g_zero"]:
        g.zero_()
    if kind in ["both_zero", "only_q_zero"]:
        q.zero_()
    indices = torch.arange(13, device=device)
    for residual in [None, g - q]:
        a = compute_compression_diagnostics(g, q, indices, residual)
        b = compute_compression_diagnostics(g, q, indices, residual, batched=True)
        assert_exact(a, b)


def test_workspace_missing_noncontiguous_gradients_and_no_alias():
    model = torch.nn.Linear(3, 2)
    workspace = GradientWorkspace(model)
    model.weight.grad = torch.arange(6.).reshape(3, 2).t()
    model.bias.grad = None
    a = workspace.flatten()
    pointer = a.data_ptr()
    assert torch.equal(a, flatten_gradients(model))
    workspace.assign(torch.arange(8.))
    assert model.bias.grad is not None
    assert model.bias.grad.untyped_storage().data_ptr() != workspace.flat.untyped_storage().data_ptr()
    assert torch.equal(flatten_gradients(model), torch.arange(8.))
    assert workspace.flatten().data_ptr() == pointer
    with pytest.raises(ValueError, match="size mismatch"):
        workspace.assign(torch.ones(9))
    model.weight.grad.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        workspace.flatten()
    with pytest.raises(FloatingPointError):
        workspace.assign(torch.full((8,), float("inf")))


def test_explicit_path_and_trajectory_changing_options():
    assert execution_path({}) == "reference"
    assert execution_path(dict(execution_path="optimized")) == "optimized"
    with pytest.raises(ValueError, match="Unknown"):
        execution_path(dict(execution_path="typo"))
    for option in ["amp", "torch_compile", "gpu_resident_data", "gpu_augmentation"]:
        with pytest.raises(ValueError, match="outside"):
            execution_path({option: True})


def test_six_short_matched_verification_configs():
    from scripts.verify_stage3g import specs_for, comparable_config
    suites = {mode: specs_for(mode) for mode in ["reference", "optimized"]}
    ids = []
    for mode, specs in suites.items():
        assert len(specs) == 3
        for spec in specs:
            ids.append(spec["run_id"])
            cfg = spec["config"]
            assert cfg["training"]["execution_path"] == mode
            assert cfg["training"]["epochs"] == 3 and cfg["training"]["batch_size"] == 128
            assert cfg["training"]["seed"] == cfg["dataset"]["data_seed"] == 42
            assert cfg["evaluation"]["validation_only"]
            assert cfg["training"]["deterministic"] and cfg["training"]["num_workers"] == 0
            assert cfg["dataset"]["imbalance_ratio"] == 100.
            assert "subset_train_size" not in cfg["dataset"]
            assert cfg["experiment"]["is_smoke_test"]  # Never pool these as research runs.
            assert not any(cfg["training"][k] for k in ["amp", "torch_compile", "gpu_resident_data", "gpu_augmentation"])
    assert len(ids) == len(set(ids)) == 6
    for method in ["dense", "topk_ef", "msgc"]:
        a, b = [next(s["config"] for s in suites[mode] if s["config"]["compression"]["method"] == method)
                for mode in ["reference", "optimized"]]
        assert_exact(comparable_config(a), comparable_config(b))


def test_checkpoint_retry_implementation_preserved():
    # The live retry regression tests are in test_stage3f.py. This checks preservation bytes.
    from pathlib import Path
    assert Path("src/training/checkpoints.py").read_bytes() == Path(
        "evidence/stage3g_pre_edit_20261205/src/training/checkpoints.py").read_bytes()


def test_compact_export_raw_hashes_and_overwrite_refusal(tmp_path, monkeypatch):
    import hashlib
    import json
    import zipfile
    from pathlib import Path
    from scripts.verify_stage3g import export_review
    monkeypatch.chdir(tmp_path)
    for name in ["README.md", "PROJECT_LOG.md", "STAGE3G_IMPLEMENTATION_REPORT.md",
                 "MANUAL_RUN_STAGE3G.md", "pyproject.toml", "requirements-lock.txt",
                 "evidence/stage3g_edit_manifest.json"]:
        target = Path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture", encoding="utf-8")
    raw = Path("results/stage3g/benchmark/measurements.csv")
    raw.parent.mkdir(parents=True)
    content = b"wall_sec,samples_per_sec\n0.123456789123,987.654321987\n"
    raw.write_bytes(content)
    trace = raw.parent / "msgc_reference_r0_trace.json"
    trace.write_text("large profiling fixture")
    checkpoint = Path("checkpoints/stage3g/verification/latest.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint identity fixture")
    export_review("review.zip")
    with zipfile.ZipFile("review.zip") as archive:
        assert archive.read(raw.as_posix()) == content
        assert trace.as_posix() not in archive.namelist()
        manifest = json.loads(archive.read("SHA256_MANIFEST.json"))
        assert manifest["files"][raw.as_posix()]["sha256"] == hashlib.sha256(content).hexdigest()
        assert checkpoint.as_posix() in manifest["checkpoint_files_not_embedded"]
        assert checkpoint.as_posix() not in archive.namelist()
    with pytest.raises(FileExistsError):
        export_review("review.zip")
