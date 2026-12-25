"""Validation-only Stage 3B inventory and provisional selections; no historical outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

from scripts.run_experiments import expand_experiment_suite
from src.analysis.validation import collect_validation_runs
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import compute_config_hash, get_source_hash


def finite(value):
    return value is not None and math.isfinite(float(value))


def analyze(out):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    groups = {}
    for suite in ("lr", "alpha", "random_importance", "references"):
        for spec in expand_experiment_suite(load_config_with_defaults(f"configs/stage3b_{suite}.yaml")):
            cfg = spec["config"]
            path = Path(cfg["output"]["results_dir"]) / spec["run_id"]
            comp = cfg["compression"]
            row = dict(suite=suite, run_id=spec["run_id"], method=comp["method"],
                ir=cfg["dataset"]["imbalance_ratio"], retention=comp["retention_ratio"],
                lr=cfg["training"]["lr"], alpha=comp["msgc"]["alpha"],
                status="pending", eligible=False, best_validation_balanced_accuracy=None,
                selected=False, reason="Not a selection candidate or group incomplete")
            if (path / "status.json").exists():
                row["status"] = json.loads((path / "status.json").read_text())["status"]
            if row["status"] == "completed":
                final = json.loads((path / "final_metrics.json").read_text())
                meta = final["metadata"]
                if not meta.get("validation_only") or any("test" in k for k in final):
                    raise ValueError(f"Test leakage: {path}")
                if meta["config_hash"] != compute_config_hash(cfg) or meta["source_sha256"] != get_source_hash():
                    raise ValueError(f"Source/config mismatch: {path}")
                with (path / "epoch_metrics.csv").open(newline="") as f:
                    history = list(csv.DictReader(f))
                score = final["best_val"]["balanced_accuracy"]
                row["best_validation_balanced_accuracy"] = score
                row["eligible"] = (
                    [int(r["epoch"]) for r in history] == list(range(1, cfg["training"]["epochs"] + 1))
                    and all(finite(r[k]) for r in history for k in ("train_loss", "val_loss", "val_balanced_accuracy"))
                    and finite(score) and all(finite(final["validation"][k]) for k in ("loss", "balanced_accuracy"))
                )
            records.append(row)
            if suite in {"lr", "alpha"}:
                key = (suite, row["method"], row["ir"], row["retention"])
                groups.setdefault(key, []).append(row)
    for key, candidates in groups.items():
        if not all(r["status"] in {"completed", "failed"} for r in candidates):
            continue
        eligible = [r for r in candidates if r["eligible"]]
        if not eligible:
            for row in candidates:
                row["reason"] = "No finite full-budget completion"
            continue
        tie_field = "lr" if key[0] == "lr" else "alpha"
        winner = min(eligible, key=lambda r: (-r["best_validation_balanced_accuracy"], r[tie_field]))
        winner["selected"] = True
        for row in candidates:
            row["reason"] = f"Provisional best validation balanced accuracy; exact ties to lower {tie_field}; winner={winner['run_id']}"
    with (out / "candidate_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Existing strict reference matching is retained; LR groups never pool across LR.
    for stage in ("stage3b_lr", "stage3b_validation"):
        collect_validation_runs("results/stage3b/runs", out / "aggregated", out / "tables", stage)
    (out / "selection.json").write_text(json.dumps(dict(
        selected=[r for r in records if r["selected"]],
        limitations="Single seed. LR: 20 epochs IR10 only. Alpha: fixed LR=.1, 100 epochs. No final protocol frozen.",
        source_sha256=get_source_hash()), indent=2))


def compact_export(destination):
    # Only allowlisted working sources/docs and Stage 3B small evidence, no old packages/checkpoints.
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = set()
    for folder in ("src", "scripts", "tests", "configs"):
        files.update(p for p in Path(folder).rglob("*") if p.suffix in {".py", ".yaml"})
    files.update(Path(p) for p in ("README.md", "PROJECT_LOG.md", "CHANGELOG.md", "DECISIONS.md",
        "STAGE3B_IMPLEMENTATION_REPORT.md", "MANUAL_RUN_STAGE3B.md", "pyproject.toml", "requirements-lock.txt"))
    files.update(p for p in Path("results/stage3b").rglob("*")
        if p.is_file() and p.suffix in {".json", ".csv", ".md", ".yaml", ".txt", ".log"}
        and p.name not in {"predictions.csv", "validation_predictions.csv"}
        and not p.name.endswith("_trace.json") and "attempts" not in p.parts
        and p.stat().st_size <= 2_000_000)
    manifest = {}
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            content = path.read_bytes()
            manifest[path.as_posix()] = hashlib.sha256(content).hexdigest()
            archive.writestr(path.as_posix(), content)
        archive.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/stage3b/analysis")
    parser.add_argument("--export", help="Export only to a new compact zip")
    args = parser.parse_args()
    if args.export:
        compact_export(args.export)
    else:
        analyze(Path(args.output))


if __name__ == "__main__":
    main()
