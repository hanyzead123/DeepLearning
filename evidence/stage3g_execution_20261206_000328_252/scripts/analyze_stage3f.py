"""Stage 3F validation inventory and lossless metric export; never rerun old analyses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from scripts.run_experiments import expand_experiment_suite
from src.analysis.validation import collect_validation_runs
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import compute_config_hash, get_source_hash

SUITE = "configs/stage3b_final_msgc.yaml"
STAGE = "stage3f_final_msgc"


def analyze(destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for spec in expand_experiment_suite(load_config_with_defaults(SUITE)):
        cfg = spec["config"]
        run = Path(cfg["output"]["results_dir"]) / spec["run_id"]
        compression = cfg["compression"]
        msgc = compression["msgc"]
        row = dict(run_id=spec["run_id"], method=compression["method"],
                   msgc_variant=msgc["variant"], update_freq=msgc["update_freq"],
                   seed=cfg["training"]["seed"], config_hash=compute_config_hash(cfg),
                   source_sha256=None, status="pending", full_budget=False,
                   expected_config=cfg)
        if (run / "status.json").exists():
            row["status"] = json.loads((run / "status.json").read_text(encoding="utf-8"))["status"]
        meta = None
        if (run / "metadata.json").exists():
            meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
            if meta["config_hash"] != row["config_hash"] or not meta.get("validation_only"):
                raise ValueError(f"Configuration or validation identity mismatch: {run}")
            if meta.get("stage") != STAGE or meta.get("msgc_config") != (
                    msgc if compression["method"] == "msgc" else None):
                raise ValueError(f"Variant/stage identity mismatch: {run}")
            row["source_sha256"] = meta["source_sha256"]
            if len(row["source_sha256"]) != 64:
                raise ValueError(f"Missing complete source hash: {run}")
        if row["status"] == "completed":
            final = json.loads((run / "final_metrics.json").read_text(encoding="utf-8"))
            if meta is None or final["metadata"] != meta or any("test" in key for key in final):
                raise ValueError(f"Final identity mismatch or test leakage: {run}")
            with (run / "epoch_metrics.csv").open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            row["full_budget"] = [int(r["epoch"]) for r in history] == list(range(1, cfg["training"]["epochs"] + 1))
            if not row["full_budget"]:
                raise ValueError(f"Completed run lacks full epoch history: {run}")
        rows.append(row)
    # Separate source cohorts remain visible; strict comparator matching already includes source hash.
    (out / "inventory.json").write_text(json.dumps(dict(
        analysis_source_sha256=get_source_hash(), suite=SUITE, runs=rows,
        limitations="Exploratory validation-only evidence; no dense comparator, test metrics, or protocol freeze."
    ), indent=2), encoding="utf-8")
    with (out / "inventory.csv").open("w", encoding="utf-8", newline="") as stream:
        keys = [k for k in rows[0] if k != "expected_config"]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    collect_validation_runs("results/stage3f/runs", out / "aggregated", out / "tables", STAGE)
    # Preserve every raw metric/config/identity artifact, with no size cutoffs or rounding.
    index = {}
    for spec in expand_experiment_suite(load_config_with_defaults(SUITE)):
        run = Path(spec["config"]["output"]["results_dir"]) / spec["run_id"]
        for source in sorted(run.glob("*")):
            if source.is_file() and source.suffix in {".csv", ".json", ".yaml", ".log"}:
                target = out / "raw_runs" / run.name / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                content = source.read_bytes()
                target.write_bytes(content)
                index[target.relative_to(out).as_posix()] = hashlib.sha256(content).hexdigest()
    (out / "RAW_SHA256_MANIFEST.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return rows


def compact_export(destination):
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = set()
    for folder in ("src", "scripts", "tests", "configs"):
        files.update(p for p in Path(folder).rglob("*") if p.suffix in {".py", ".yaml"})
    for folder in ("results/stage3f", "evidence/stage3f_pre_edit_20261205"):
        files.update(p for p in Path(folder).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".yaml", ".json", ".csv", ".md", ".log", ".txt"})
    files.update(Path(name) for name in ("README.md", "PROJECT_LOG.md",
        "STAGE3F_IMPLEMENTATION_REPORT.md", "MANUAL_RUN_STAGE3F.md",
        "pyproject.toml", "requirements-lock.txt"))
    manifest = {}
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(files):
            content = source.read_bytes()
            manifest[source.as_posix()] = hashlib.sha256(content).hexdigest()
            archive.writestr(source.as_posix(), content)
        archive.writestr("SHA256_MANIFEST.json", json.dumps(dict(
            export_source_sha256=get_source_hash(), files=manifest,
            checkpoints="Excluded from compact export; retain checkpoints/stage3f locally or use scripts.export_research."
        ), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/stage3f/analysis")
    parser.add_argument("--export", help="New compact zip path; refuses overwrite")
    args = parser.parse_args()
    if args.export:
        compact_export(args.export)
    else:
        analyze(args.output)


if __name__ == "__main__":
    main()
