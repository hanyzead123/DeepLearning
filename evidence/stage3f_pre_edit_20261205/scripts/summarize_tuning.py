"""Preliminary, validation-only LR selection including every planned/attempted run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_experiments import expand_experiment_suite
from src.utils.config import load_config_with_defaults

SELECTION_RULE = (
    "Within each method/dataset/IR/retention group, require all planned configurations "
    "to have a terminal status. Among completed 20-epoch runs with finite training and "
    "validation losses, maximize best-checkpoint validation balanced accuracy; break "
    "exact ties by smaller learning rate. Failed runs remain reported and are ineligible. "
    "No official test metric is read."
)


def summarize():
    cfg = load_config_with_defaults("configs/randomk_lr_tuning.yaml")
    assert cfg["evaluation"]["validation_only"]
    records = []
    planned_specs = expand_experiment_suite(cfg)
    specs = []
    for spec in planned_specs:
        specs.append(spec)
        root = Path(spec["config"]["output"]["results_dir"])
        specs.extend({"run_id": p.name, "config": spec["config"]}
                     for p in sorted(root.glob(spec["run_id"] + "_attempt*")) if p.is_dir())
    for spec in specs:
        c, rid = spec["config"], spec["run_id"]
        p = Path(c["output"]["results_dir"]) / rid
        row = dict(run_id=rid, method=c["compression"]["method"], dataset=c["dataset"]["name"],
            imbalance_ratio=c["dataset"]["imbalance_ratio"], retention_ratio=c["compression"]["retention_ratio"],
            learning_rate=c["training"]["lr"], training_status="not_started", training_stability="not_measured",
            final_validation_accuracy=None, best_validation_balanced_accuracy=None,
            validation_tail_accuracy=None, validation_head_accuracy=None, validation_macro_f1=None,
            selected_learning_rate=None, justification="Selection pending all planned attempts")
        if (p / "status.json").exists():
            row["training_status"] = json.loads((p / "status.json").read_text())["status"]
        if row["training_status"] == "completed":
            final = json.loads((p / "final_metrics.json").read_text())
            if not final["metadata"].get("validation_only") or "test" in final:
                raise ValueError(f"Tuning result exposes test metrics: {rid}")
            val = final["validation"]
            row.update(final_validation_accuracy=val["overall_accuracy"],
                best_validation_balanced_accuracy=final["best_val"]["balanced_accuracy"],
                validation_tail_accuracy=val["tail_accuracy"], validation_head_accuracy=val["head_accuracy"],
                validation_macro_f1=val["macro_f1"])
            ep = pd.read_csv(p / "epoch_metrics.csv")
            row["training_stability"] = "finite_full_budget" if len(ep) == 20 and np.isfinite(ep[["train_loss", "val_loss"]].to_numpy()).all() else "unstable_or_incomplete"
        elif row["training_status"] == "failed":
            row["training_stability"] = "failed; inspect status traceback and training log"
        records.append(row)
    df = pd.DataFrame(records)
    for _, group in df.groupby(["method", "dataset", "imbalance_ratio", "retention_ratio"]):
        if not group.training_status.isin(["completed", "failed"]).all():
            continue
        eligible = group[group.training_stability == "finite_full_budget"]
        if eligible.learning_rate.duplicated().any():
            raise ValueError("Duplicate completed tuning units; choose a documented canonical attempt before selection")
        if eligible.empty:
            df.loc[group.index, "justification"] = "No eligible stable completed run"
            continue
        winner = eligible.sort_values(["best_validation_balanced_accuracy", "learning_rate"], ascending=[False, True]).iloc[0]
        df.loc[group.index, "selected_learning_rate"] = winner.learning_rate
        df.loc[group.index, "justification"] = f"{SELECTION_RULE} Selected run: {winner.run_id}"
    df.to_csv("tuning_results.csv", index=False)
    lines = ["# Preliminary learning-rate tuning", "", SELECTION_RULE, "",
        f"Planned: {len(df)}; completed: {sum(df.training_status == 'completed')}; failed: {sum(df.training_status == 'failed')}.", "",
        "All accuracies in tuning_results.csv are fractions; tail/head/F1 refer to the final epoch. "
        "Best balanced accuracy is selected over validation epochs. Finite losses do not establish convergence.", "",
        "These single-seed, 20-epoch IR=10 results are preliminary. Repeat comparable LR searches for MSGC, "
        "Top-K, and Dense with equal validation access and budget; validate finalists at IR=100 and 100 epochs. "
        "Do not assume LR transfer across imbalance or budget. No final core configuration is approved by this report.", ""]
    Path("TUNING_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(df[["method", "retention_ratio", "learning_rate", "training_status", "selected_learning_rate"]].to_string(index=False))


if __name__ == "__main__":
    summarize()
