"""Strict six-run Stage 3G verification and compact review export."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import torch

from scripts.run_experiments import expand_experiment_suite
from src.training.verification import assert_exact
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import compute_config_hash, get_source_hash


def specs_for(mode):
    return expand_experiment_suite(load_config_with_defaults(f"configs/stage3g_verification_{mode}.yaml"))


def read_csv(path, ignored=()):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: v for k, v in row.items() if k not in ignored} for row in csv.DictReader(stream)]


def comparable_config(config):
    result = copy.deepcopy(config)
    result["training"].pop("execution_path")
    result["experiment"].pop("stage")
    result["experiment"].pop("manifest_out")
    return result


def verify(destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        suites = {mode: specs_for(mode) for mode in ["reference", "optimized"]}
        if any(len(specs) != 3 for specs in suites.values()):
            raise ValueError("Expected exactly three runs per path")
        for method in ["dense", "topk_ef", "msgc"]:
            pair = {}
            for mode in suites:
                spec = next(s for s in suites[mode] if s["config"]["compression"]["method"] == method)
                cfg = spec["config"]
                run = Path(cfg["output"]["results_dir"]) / spec["run_id"]
                status = json.loads((run / "status.json").read_text(encoding="utf-8"))
                meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
                saved_config = load_config_with_defaults(run / "config.yaml")
                assert_exact(cfg, saved_config, "saved_config")
                if status["status"] != "completed":
                    raise ValueError(f"Run not completed: {run}")
                if (meta["config_hash"] != compute_config_hash(cfg) or meta["source_sha256"] != get_source_hash()
                        or meta.get("execution_path") != mode or not meta["validation_only"]
                        or meta["matmul_allow_tf32"] or meta["cudnn_allow_tf32"]
                        or meta["batch_size"] != 128):
                    raise ValueError(f"Verification identity/precision mismatch: {run}")
                final = json.loads((run / "final_metrics.json").read_text(encoding="utf-8"))
                if final["metadata"] != meta or any("test" in key for key in final):
                    raise ValueError(f"Final identity or validation-only violation: {run}")
                checkpoints = {}
                for name in ["latest.pt", "best.pt"]:
                    checkpoints[name] = torch.load(Path(cfg["output"]["checkpoints_dir"]) / spec["run_id"] / name,
                                                   map_location="cpu", weights_only=False)
                if checkpoints["latest.pt"]["epoch"] != cfg["training"]["epochs"]:
                    raise ValueError("Incomplete epoch budget")
                epoch_rows = read_csv(run / "epoch_metrics.csv", ["epoch_duration_sec"])
                if [int(row["epoch"]) for row in epoch_rows] != list(range(1, cfg["training"]["epochs"] + 1)):
                    raise ValueError("Incomplete metric history")
                pair[mode] = dict(config=cfg, run=run, final=final, checkpoints=checkpoints, epochs=epoch_rows)
            a, b = pair["reference"], pair["optimized"]
            assert_exact(comparable_config(a["config"]), comparable_config(b["config"]), "matched_config")
            assert_exact(a["epochs"], b["epochs"], "epoch_metrics")
            # Full checkpoint state comparisons, excluding timing and per-path run identity.
            checkpoint_fields = ["epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
                "compressor_state_dict", "rng_states", "data_rng_states", "best_val_metrics",
                "grad_diag_rows", "comm_rows", "last_layerwise", "cumulative_estimated_bytes"]
            for name in ["latest.pt", "best.pt"]:
                for field in checkpoint_fields:
                    assert_exact(a["checkpoints"][name][field], b["checkpoints"][name][field], f"{method}.{name}.{field}")
            for key in ["validation", "best_val", "best_val_checkpoint_validation", "communication"]:
                assert_exact(a["final"][key], b["final"][key], f"{method}.{key}")
            for file in ["gradient_metrics.csv", "communication_metrics.csv", "layerwise_retention.csv",
                         "validation_per_class_metrics.csv", "validation_best_per_class_metrics.csv",
                         "validation_confusion_matrix.csv", "validation_best_confusion_matrix.csv",
                         "validation_predictions.csv", "group_metrics.csv"]:
                assert_exact(read_csv(a["run"] / file), read_csv(b["run"] / file), file)
            results.append(dict(method=method, exact=True, reference_run_id=a["run"].name,
                optimized_run_id=b["run"].name, source_sha256=get_source_hash(),
                reference_config_hash=compute_config_hash(a["config"]),
                optimized_config_hash=compute_config_hash(b["config"])))
        report = dict(status="passed", pairs=results, source_sha256=get_source_hash(),
            criteria="Exact model/optimizer/compressor/RNG/selection-related state, diagnostic and validation metrics. Timing and path/run identities excluded.")
        (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except BaseException as error:
        (out / "verification.json").write_text(json.dumps(dict(status="failed",
            completed_pairs=results, error=repr(error), source_sha256=get_source_hash()), indent=2), encoding="utf-8")
        raise


def export_review(destination):
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    files = set()
    for folder in ["src", "scripts", "configs", "tests", "results/stage3g", "logs/stage3g",
                   "evidence/stage3g_pre_edit_20261205"]:
        files.update(p for p in Path(folder).rglob("*") if p.is_file()
                     and p.suffix in {".py", ".yaml", ".yml", ".csv", ".json", ".md", ".log", ".txt"}
                     and "__pycache__" not in p.parts and not p.name.endswith("_trace.json"))
    files.update(Path(p) for p in ["README.md", "PROJECT_LOG.md", "STAGE3G_IMPLEMENTATION_REPORT.md",
        "MANUAL_RUN_STAGE3G.md", "pyproject.toml", "requirements-lock.txt",
        "evidence/stage3g_edit_manifest.json"])
    manifest = {}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(files):
            content = source.read_bytes()
            manifest[source.as_posix()] = dict(sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content))
            archive.writestr(source.as_posix(), content)
        # Include checkpoint identities without putting large binary tensors in the compact ZIP.
        checkpoints = {p.as_posix(): dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), size_bytes=p.stat().st_size)
                       for p in sorted(Path("checkpoints/stage3g").rglob("*.pt"))}
        archive.writestr("SHA256_MANIFEST.json", json.dumps(dict(source_sha256=get_source_hash(),
            files=manifest, checkpoint_files_not_embedded=checkpoints,
            exclusions="Checkpoint binaries and profiler traces remain local; no raw metric size cutoff."), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", help="New verification analysis directory")
    action.add_argument("--export", help="New compact review ZIP")
    args = parser.parse_args()
    if args.export:
        export_review(args.export)
    else:
        verify(args.output)


if __name__ == "__main__":
    main()
