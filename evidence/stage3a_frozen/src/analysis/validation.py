"""Validation-only tables, matching and exports; official test results are never read."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis.identity import CONTEXT_FIELDS, METHOD_FIELDS, assert_unique_units, compatible
from src.analysis.metrics import compute_compression_disparity

VALIDATION_METRICS = [
    "overall_accuracy", "balanced_accuracy", "macro_f1", "worst_class_accuracy",
    "head_accuracy", "medium_accuracy", "tail_accuracy", "loss",
]


def read_validation_runs(runs_dir, stage):
    rows, per_class, diagnostics, curves = [], [], [], []
    for p in sorted(Path(runs_dir).glob("*")):
        if not (p / "metadata.json").exists():
            continue
        meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("stage") != stage:
            continue
        if not meta.get("validation_only"):
            raise ValueError(f"Non-validation-only run in validation stage: {p}")
        status = json.loads((p / "status.json").read_text(encoding="utf-8"))
        msgc = meta.get("msgc_config") or {}
        row = {k: meta.get(k) for k in CONTEXT_FIELDS + METHOD_FIELDS + ["seed", "run_id", "config_hash", "reference_baseline_id"]}
        row.update({k: msgc.get(k) for k in ("alpha", "beta", "use_error_feedback", "norm_mode", "update_freq")})
        row["msgc_variant"] = msgc.get("variant")
        row["reference_baseline_id"] = meta.get("reference_baseline_id")
        row.update(status=status["status"], error=status.get("error", ""))
        if status["status"] == "completed":
            final = json.loads((p / "final_metrics.json").read_text(encoding="utf-8"))
            if "test" in final or "best_val_checkpoint_test" in final:
                raise ValueError(f"Test metric leakage in validation-only run: {p}")
            for prefix, metrics in (("val_final", final["validation"]), ("val_best", final["best_val"])):
                row.update({f"{prefix}_{k}": metrics.get(k) for k in VALIDATION_METRICS})
            row.update({f"system_{k}": v for k, v in final["system"].items()})
            row.update({f"comm_{k}": v for k, v in final["communication"].items()})
            row["best_epoch"] = final["best_val"]["epoch"]
        rows.append(row)
        for name, dest in (("validation_per_class_metrics.csv", per_class), ("gradient_metrics.csv", diagnostics), ("epoch_metrics.csv", curves)):
            if (p / name).exists():
                table = pd.read_csv(p / name)
                table["run_id"] = p.name
                dest.extend(table.to_dict("records"))
    df = pd.DataFrame(rows)
    if not df.empty:
        assert_unique_units(df[df.status == "completed"])
    return df, pd.DataFrame(per_class), pd.DataFrame(diagnostics), pd.DataFrame(curves)


def validation_comparisons(df):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    done = df[df.status == "completed"]
    assert_unique_units(done)
    context = [k for k in CONTEXT_FIELDS + ["seed"] if k in done]
    disparities, paired = [], []
    for _, row in done.iterrows():
        for baseline in ("dense", "topk_ef"):
            candidates = done[done.method == baseline]
            explicit = row.get("reference_baseline_id") if baseline == "dense" else None
            if isinstance(explicit, str) and explicit and explicit != "none":
                candidates = candidates[candidates.run_id == explicit]
                if len(candidates) != 1 or not compatible(row, candidates.iloc[0], context):
                    raise ValueError(f"Explicit validation reference missing or incompatible: {explicit}")
            if baseline == "topk_ef":
                if row.method != "msgc":
                    continue
                candidates = candidates[candidates.retention_ratio == row.retention_ratio]
            elif row.method == "dense":
                continue
            matches = [r for _, r in candidates.iterrows() if compatible(row, r, context)]
            ref_id = row.get("reference_baseline_id")
            if baseline == "dense" and isinstance(ref_id, str) and ref_id not in {"", "none"}:
                matches = [r for r in matches if r.run_id == ref_id]
                if not matches:
                    raise ValueError(f"Explicit validation reference missing or incompatible: {ref_id}")
            if len(matches) > 1:
                raise ValueError("Duplicate validation comparator units")
            if not matches:
                continue
            ref = matches[0]
            if baseline == "dense":
                disp = compute_compression_disparity(
                    dense_head_acc=ref.val_final_head_accuracy,
                    dense_tail_acc=ref.val_final_tail_accuracy,
                    compressed_head_acc=row.val_final_head_accuracy,
                    compressed_tail_acc=row.val_final_tail_accuracy,
                )
                disparities.append({"run_id": row.run_id, "reference_baseline_id": ref.run_id, **disp})
            else:
                paired.append({"run_id": row.run_id, "reference_baseline_id": ref.run_id,
                    **{f"delta_{k}_pp": 100 * (row[f"val_final_{k}"] - ref[f"val_final_{k}"])
                       for k in VALIDATION_METRICS if k != "loss"}})
    return pd.DataFrame(disparities), pd.DataFrame(paired)


def collect_validation_runs(runs_dir, aggregated_dir, tables_dir, stage):
    # Always use a dedicated namespace, even when called with legacy default destinations.
    agg = Path(aggregated_dir) / "validation_only" / stage
    tables = Path(tables_dir) / "validation_only" / stage
    agg.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    df, pc, diag, curves = read_validation_runs(runs_dir, stage)
    disparity, paired = validation_comparisons(df)
    for name, frame in (("all_runs", df), ("per_class", pc), ("gradient_diagnostics", diag),
                        ("learning_curves", curves), ("compression_disparity", disparity), ("msgc_vs_topk_ef", paired)):
        frame.to_csv(agg / f"{name}.csv", index=False)
        frame.to_csv(tables / f"{name}.csv", index=False)
    n = int((df.status == "completed").sum()) if not df.empty else 0
    return {"completed_runs": n, "failed_or_incomplete_runs": len(df) - n,
            "aggregated_dir": str(agg), "tables_dir": str(tables), "stage_filter": stage}
