"""Controlled Stage 3G step benchmark; no full training runs or test evaluation."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import platform
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from src.compression import build_compressor
from src.compression.msgc import MSGCCompressor
from src.compression.gradient_utils import (flatten_gradients, assign_flattened_gradients,
                                          compute_tail_gradient_from_logits)
from src.models.registry import build_model
from src.training.performance import GradientWorkspace, execution_path
from src.training.trainer import prepare_datasets_and_loaders
from src.training.verification import assert_exact
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import (set_global_seed, capture_rng_states,
                                      get_source_hash, compute_config_hash)

CASES = {
    "dense": ("dense", "score", 1),
    "topk": ("topk", "score", 1),
    "topk_ef": ("topk_ef", "score", 1),
    "msgc": ("msgc", "score", 1),
    "msgc_shuffled": ("msgc", "shuffled_importance", 1),
    "msgc_periodic": ("msgc", "score", 5),
}


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def measure(cfg, case, mode, warmup, steps, trace_file=None):
    if (cfg["training"]["batch_size"] != 128 or not cfg["evaluation"]["validation_only"]
            or not cfg["training"]["deterministic"] or cfg["training"]["num_workers"] != 0):
        raise ValueError("Primary benchmark protocol changed")
    if execution_path(cfg["training"]) != mode:
        raise ValueError("Benchmark path/config identity mismatch")
    device = torch.device(cfg["training"]["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Primary Stage 3G benchmark requires CUDA; no CPU fallback")
    gc.collect()
    torch.cuda.empty_cache()  # Outside timing: equalize allocator carryover between cases.
    set_global_seed(cfg["training"]["seed"], deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = prepare_datasets_and_loaders(cfg, cfg["training"]["seed"])
    model = build_model(cfg["model"]["name"], bundle["manifest"]["num_classes"],
                        norm_type=cfg["model"]["norm_type"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["training"]["lr"],
                               momentum=cfg["training"]["momentum"],
                               weight_decay=cfg["training"]["weight_decay"])
    method, variant, frequency = CASES[case]
    msgc = dict(cfg["compression"]["msgc"], variant=variant, update_freq=frequency)
    compressor = build_compressor(method, 1. if method == "dense" else .01,
                                  seed=cfg["training"]["seed"], msgc_cfg=msgc)
    if isinstance(compressor, MSGCCompressor) and variant == "shuffled_importance":
        compressor.set_parameter_numels([p.numel() for p in model.parameters() if p.requires_grad])
    workspace = GradientWorkspace(model) if mode == "optimized" else None
    tail = bundle["manifest"]["group_classes"]["tail"]
    cpu_tail = torch.tensor(tail, dtype=torch.long)
    gpu_tail = cpu_tail.to(device)
    loader = bundle["train_loader"]
    iterator = iter(loader)
    model.train()
    losses, diagnostics = [], []
    tail_hits = 0
    criterion = torch.nn.CrossEntropyLoss()

    def step(record):
        nonlocal iterator, tail_hits
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, targets = next(iterator)
        cpu_targets = targets
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        labels, classes = (cpu_targets, cpu_tail) if workspace is not None else (targets, gpu_tail)
        if classes.numel() and bool(torch.isin(labels, classes).any().item()):
            tail_hits += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        h = None
        if isinstance(compressor, MSGCCompressor) and compressor.should_update_importance():
            h, _ = compute_tail_gradient_from_logits(model, logits, targets, tail, retain_graph=True)
        loss.backward()
        g = workspace.flatten() if workspace is not None else flatten_gradients(model)
        result = compressor.compress(g, tail_grad=h, batched_diagnostics=workspace is not None)
        if workspace is not None:
            workspace.assign(result.compressed_grad)
        else:
            assign_flattened_gradients(model, result.compressed_grad)
        optimizer.step()
        # Match production's Python FP64 loss bookkeeping, including its scalar read.
        scalar_loss = float(loss.item())
        if record:
            losses.append(scalar_loss)
            diagnostics.append(dict(result.diagnostics))
        return result, int(targets.size(0))

    for _ in range(warmup):
        step(False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = torch.cuda.memory_allocated(device) / 1024**2
    baseline_reserved = torch.cuda.memory_reserved(device) / 1024**2
    context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA], record_shapes=True, profile_memory=True
    ) if trace_file else nullcontext()
    count = 0
    with context as profiler:
        start_event, stop_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        stop_event.record()
        torch.cuda.synchronize(device)  # Prime lazy event initialization outside timing.
        start = time.perf_counter()
        start_event.record()
        for _ in range(steps):
            result, batch_samples = step(True)
            count += batch_samples
        stop_event.record()
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
    # Query memory before CPU snapshots; profiler runs are explicitly marked perturbed.
    row = dict(wall_sec=seconds, samples=count, steps=steps, samples_per_sec=count / seconds,
        cuda_stream_elapsed_ms=start_event.elapsed_time(stop_event),
        baseline_allocated_mb=baseline_allocated, baseline_reserved_mb=baseline_reserved,
        peak_allocated_mb=torch.cuda.max_memory_allocated(device) / 1024**2,
        peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 1024**2,
        trace=bool(trace_file))
    if trace_file:
        profiler.export_chrome_trace(str(trace_file))
    state = cpu_copy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
        compressor=compressor.state_dict(), rng=capture_rng_states(),
        loader_rng=bundle["loader_gen"].get_state(),
        augmentation_rng=bundle["data_aug_gen"].get_state(), losses=losses,
        diagnostics=diagnostics, tail_hits=tail_hits,
        last_selected=result.selected_indices, last_gradient=result.compressed_grad))
    identity = dict(manifest_sha256=bundle["manifest"].get("manifest_sha256"),
                    manifest_id=bundle["manifest"].get("manifest_id"))
    del optimizer, model, compressor, workspace, bundle, iterator, loader, result
    return row, state, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--methods", nargs="+", choices=list(CASES), default=["dense", "topk_ef", "msgc"])
    parser.add_argument("--trace", action="store_true", help="Separate perturbed profiling run; not speed evidence")
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1 or args.repeats < 2:
        parser.error("Require warmup>=1, steps>=1 and repeats>=2")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    base = load_config_with_defaults("configs/stage3g_verification_reference.yaml")
    base.pop("matrix")
    base["experiment"].update(stage="stage3g_benchmark", is_smoke_test=True)
    base["training"]["device"] = "cuda"
    context = dict(arguments=vars(args), base_config=base, source_sha256=get_source_hash(),
        torch_version=torch.__version__, python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        precision="FP32; TF32 disabled; batch128; deterministic; CPU augmentation; workers0",
        scope="Step-limited real-data pipeline; includes loader/augmentation/H2D/forward/backward/compression/diagnostics/SGD/loss reads. Excludes setup, validation, diagnostic probes, scheduler and checkpoint I/O.",
        timing="CUDA synchronized measurement boundaries; no per-step profiling barriers. CUDA-event interval includes stream idle time and is not summed kernel time.")
    (out / "context.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    rows, checks = [], []
    try:
        for repeat in range(args.repeats):
            cases = args.methods[repeat % len(args.methods):] + args.methods[:repeat % len(args.methods)]
            for case in cases:
                states = {}
                identities = {}
                modes = ["reference", "optimized"] if repeat % 2 == 0 else ["optimized", "reference"]
                for mode in modes:
                    cfg = copy.deepcopy(base)
                    cfg["training"]["execution_path"] = mode
                    method, variant, frequency = CASES[case]
                    cfg["compression"].update(method=method, retention_ratio=1. if method == "dense" else .01)
                    cfg["compression"]["msgc"].update(variant=variant, update_freq=frequency)
                    trace_file = out / f"{case}_{mode}_r{repeat}_trace.json" if args.trace else None
                    row, states[mode], identity = measure(cfg, case, mode, args.warmup, args.steps, trace_file)
                    identities[mode] = identity
                    row.update(case=case, execution_path=mode, repeat=repeat, seed=42,
                               config_hash=compute_config_hash(cfg), source_sha256=get_source_hash(), **identity)
                    (out / f"{case}_{mode}_r{repeat}_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                    rows.append(row)
                    with (out / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                assert_exact(identities["reference"], identities["optimized"], "dataset_identity")
                assert_exact(states["reference"], states["optimized"], f"{case}.repeat{repeat}")
                checks.append(dict(case=case, repeat=repeat, exact=True))
                (out / "correctness.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
        summary = []
        for case in args.methods:
            values = {mode: [r["wall_sec"] for r in rows if r["case"] == case and r["execution_path"] == mode]
                      for mode in ["reference", "optimized"]}
            summary.append(dict(case=case, reference_wall_sec=values["reference"],
                optimized_wall_sec=values["optimized"],
                median_speedup=statistics.median(values["reference"]) / statistics.median(values["optimized"]),
                paired_speedups=[a / b for a, b in zip(values["reference"], values["optimized"])],
                profiling_perturbed=args.trace))
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "status.json").write_text(json.dumps(dict(status="completed", exact_checks=len(checks))), encoding="utf-8")
    except BaseException as error:
        (out / "status.json").write_text(json.dumps(dict(status="failed", error=repr(error))), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
