"""Serial real-data FP32 profiling for Dense, Top-K+EF and MSGC; no test evaluation."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from src.training.trainer import run_single_experiment
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import get_source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory; refuses existing output")
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--non-blocking", action="store_true")
    parser.add_argument("--sync-subtimers", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Adds profiler overhead; use separately")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ir", type=int, choices=[10, 100], default=10)
    parser.add_argument("--retention", type=float, choices=[.01, .1], default=.01)
    args = parser.parse_args()
    if args.epochs < 2 or args.repeats < 1:
        parser.error("Use >=2 epochs (first discarded) and >=1 repeats")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    base = load_config_with_defaults("configs/stage3b_references.yaml")
    base.pop("matrix", None)
    base["dataset"]["imbalance_ratio"] = args.ir
    base["experiment"].update(stage="stage3b_profile", is_smoke_test=True)
    base["training"].update(epochs=args.epochs, batch_size=128, diag_sample_steps=0,
        pin_memory=args.pin_memory, non_blocking=args.non_blocking,
        sync_subtimers=args.sync_subtimers)
    base["output"] = dict(results_dir=str(out / "runs"), checkpoints_dir=str(out / "checkpoints"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    methods = ["dense", "topk_ef", "msgc"]
    for repeat in range(args.repeats):
        # Rotate order to reduce systematic clock/thermal/order bias.
        order = methods[repeat % 3:] + methods[:repeat % 3]
        for workers in args.workers:
            for method in order:
                cfg = copy.deepcopy(base)
                cfg["training"]["num_workers"] = workers
                cfg["compression"].update(method=method,
                    retention_ratio=1. if method == "dense" else args.retention)
                rid = f"stage3b_profile_{method}_w{workers}_repeat{repeat}"
                context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True,
                    profile_memory=True) if args.trace else nullcontext()
                with context as profiler:
                    result = run_single_experiment(cfg, rid)
                if args.trace:
                    profiler.export_chrome_trace(str(out / f"{rid}_trace.json"))
                with (out / "runs" / rid / "resource_metrics.csv").open(newline="") as f:
                    epochs = list(csv.DictReader(f))[1:]  # Discard initialization/warmup epoch.
                for epoch in epochs:
                    rows.append(dict(method=method, workers=workers, repeat=repeat,
                        pin_memory=args.pin_memory, non_blocking=args.non_blocking,
                        sync_subtimers=args.sync_subtimers, trace=args.trace, **epoch))
                with (out / "profile.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    (out / "context.json").write_text(json.dumps(dict(arguments=vars(args), config=base,
        source_sha256=get_source_hash(), torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(0), precision="FP32; TF32 disabled; batch 128",
        timing="epoch wall time includes diagnostics, excludes validation/checkpoint I/O; first epoch excluded",
        note="Host sub-timers without synchronization measure enqueue latency only"), indent=2))


if __name__ == "__main__":
    main()
