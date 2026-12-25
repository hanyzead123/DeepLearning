"""Aggregate completed runs with strict stage/config isolation and paired baseline matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.metrics import compute_compression_disparity
from src.analysis.statistical_analysis import generate_statistical_markdown
from src.analysis.identity import CONTEXT_FIELDS, METHOD_FIELDS, assert_unique_units, compatible


def _save_table_formats(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    if df.empty:
        (out_dir / f"{stem}.md").write_text(f"# {stem}\n\nNo completed data available.\n", encoding="utf-8")
        (out_dir / f"{stem}.tex").write_text(f"% {stem}: no completed data available.\n", encoding="utf-8")
        return

    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = [f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = df.to_latex(index=False, float_format="%.4f", escape=True)
    (out_dir / f"{stem}.tex").write_text(tex, encoding="utf-8")


def _infer_manifest_id(meta: dict[str, Any], cfg: dict[str, Any]) -> str:
    if meta.get("manifest_id"):
        return str(meta["manifest_id"])
    ds = str(meta.get("dataset", "cifar10"))
    ir = float(meta.get("imbalance_ratio", 1.0))
    ir_str = str(int(ir)) if ir.is_integer() else str(ir)
    data_seed = int(cfg.get("dataset", {}).get("data_seed", 42))
    perm = bool(cfg.get("dataset", {}).get("permute_classes", False))
    perm_seed = cfg.get("dataset", {}).get("permute_seed", data_seed)
    bal_size = cfg.get("dataset", {}).get("balanced_total_size")
    size_tag = f"_n{int(bal_size)}" if bal_size is not None else ""
    perm_tag = f"_perm{int(perm_seed)}" if perm else ""
    return f"{ds}_ir{ir_str}_seed{data_seed}{size_tag}{perm_tag}"


def compute_matched_disparity_df(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Match compressed runs to dense reference baselines strictly without many-to-many merges.

    Matching rules:
    1. If a compressed run specifies `reference_baseline_id`, match directly to that `run_id`.
    2. Otherwise match strictly on `(stage, dataset, imbalance_ratio, manifest_id, model,
       norm_type, epochs, loss_type, seed, num_virtual_workers)`.
    Raises ValueError if duplicate dense baselines exist on the same match key.
    """
    if runs_df.empty:
        return pd.DataFrame()

    dense_mask = runs_df["method"].isin(["dense", "b0", "weighted_ce", "b5"])
    dense_df = runs_df[dense_mask].copy()
    comp_df = runs_df[~dense_mask].copy()
    if dense_df.empty or comp_df.empty:
        assert_unique_units(runs_df)
        if "reference_baseline_id" in comp_df:
            explicit = comp_df.reference_baseline_id.fillna("none").astype(str)
            if (~explicit.isin(["", "none"])).any():
                raise ValueError("Explicit reference baseline is missing or not dense")
        return pd.DataFrame()

    match_keys = [
        "stage",
        "dataset",
        "imbalance_ratio",
        "manifest_id",
        "model",
        "norm_type",
        "epochs",
        "loss_type",
        "seed",
        "num_virtual_workers",
    ]
    match_keys = list(dict.fromkeys(match_keys + [k for k in CONTEXT_FIELDS if k in runs_df]))
    if dense_df.duplicated(subset=match_keys).any():
        dups = dense_df[dense_df.duplicated(subset=match_keys, keep=False)]["run_id"].tolist()
        raise ValueError(
            f"Duplicate dense reference baselines detected for identical match keys: {dups}"
        )
    assert_unique_units(runs_df)

    dense_by_id = dense_df.set_index("run_id")
    dense_by_key = dense_df.set_index(match_keys)

    disp_rows: list[dict[str, Any]] = []
    for _, r in comp_df.iterrows():
        ref_id = r.get("reference_baseline_id")
        ref_row = None
        if isinstance(ref_id, str) and ref_id and ref_id != "none":
            if ref_id not in dense_by_id.index:
                raise ValueError(f"Explicit reference baseline is missing or not dense: {ref_id}")
            ref_row = dense_by_id.loc[ref_id]
            if not compatible(r, ref_row, match_keys):
                raise ValueError(f"Explicit reference baseline is incompatible: {ref_id}")
        else:
            key_tuple = tuple(r[k] for k in match_keys)
            if key_tuple not in dense_by_key.index:
                continue
            ref_row = dense_by_key.loc[key_tuple]

        disp = compute_compression_disparity(
            dense_head_acc=float(ref_row["test_head_accuracy"]),
            dense_tail_acc=float(ref_row["test_tail_accuracy"]),
            compressed_head_acc=float(r["test_head_accuracy"]),
            compressed_tail_acc=float(r["test_tail_accuracy"]),
        )
        disp_rows.append(
            {
                "run_id": r["run_id"],
                "reference_baseline_id": ref_row["run_id"],
                "stage": r["stage"],
                "dataset": r["dataset"],
                "imbalance_ratio": r["imbalance_ratio"],
                "manifest_id": r["manifest_id"],
                "model": r["model"],
                "norm_type": r["norm_type"],
                "epochs": r["epochs"],
                "loss_type": r["loss_type"],
                "method": r["method"],
                "retention_ratio": r["retention_ratio"],
                "randomk_scale_mode": r["randomk_scale_mode"],
                "alpha": r["alpha"],
                "beta": r["beta"],
                "use_error_feedback": r["use_error_feedback"],
                "norm_mode": r["norm_mode"],
                "update_freq": r["update_freq"],
                "msgc_variant": r["msgc_variant"],
                "lr": r["lr"],
                "num_virtual_workers": r["num_virtual_workers"],
                "seed": r["seed"],
                "dense_tail_acc_pp": float(ref_row["test_tail_accuracy"]) * 100.0,
                "compressed_tail_acc_pp": float(r["test_tail_accuracy"]) * 100.0,
                **disp,
                **{k: r[k] for k in CONTEXT_FIELDS if k in r},
            }
        )
    return pd.DataFrame(disp_rows)


def collect_all_runs(
    runs_dir: str | Path = "results/runs",
    manifests_dir: str | Path = "data/manifests",
    aggregated_dir: str | Path = "results/aggregated",
    tables_dir: str | Path = "results/tables",
    include_smoke: bool = False,
    stage_filter: str | None = None,
) -> dict[str, Any]:
    """Scan run directories, isolate stages/configs, prevent many-to-many merges, and export CSV/MD/TeX."""
    if stage_filter in {"core_validation", "lr_tuning"}:
        from src.analysis.validation import collect_validation_runs
        return collect_validation_runs(runs_dir, aggregated_dir, tables_dir, stage_filter)
    runs_root = Path(runs_dir)
    agg_root = Path(aggregated_dir)
    tbl_root = Path(tables_dir)
    agg_root.mkdir(parents=True, exist_ok=True)
    tbl_root.mkdir(parents=True, exist_ok=True)

    completed_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    comm_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []

    if runs_root.exists():
        for run_path in sorted(runs_root.iterdir()):
            if not run_path.is_dir():
                continue
            status_file = run_path / "status.json"
            if not status_file.exists():
                continue
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            status = status_data.get("status", "unknown")

            meta_file = run_path / "metadata.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            cfg_file = run_path / "config.yaml"
            cfg_data: dict[str, Any] = {}
            if cfg_file.exists():
                import yaml
                cfg_data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

            stage_val = str(meta.get("stage", "unspecified"))
            if meta.get("validation_only", False):
                # Validation evidence is exported separately and never enters confirmatory tables.
                continue
            is_smoke = bool(meta.get("is_smoke_test", False))
            if is_smoke and not include_smoke:
                continue
            if stage_filter is not None and stage_val != stage_filter:
                continue

            if status != "completed":
                failed_rows.append(
                    {
                        "run_id": run_path.name,
                        "status": status,
                        "stage": stage_val,
                        "dataset": meta.get("dataset", "unknown"),
                        "imbalance_ratio": meta.get("imbalance_ratio", "unknown"),
                        "model": meta.get("model", "unknown"),
                        "method": meta.get("method", "unknown"),
                        "retention_ratio": meta.get("retention_ratio", "unknown"),
                        "seed": meta.get("seed", "unknown"),
                        "error": status_data.get("error", ""),
                    }
                )
                continue

            final_file = run_path / "final_metrics.json"
            if not final_file.exists():
                continue
            final_data = json.loads(final_file.read_text(encoding="utf-8"))

            test = final_data["test"]
            comm = final_data["communication"]
            sys_m = final_data["system"]
            msgc_cfg = meta.get("msgc_config") or {}
            manifest_id = _infer_manifest_id(meta, cfg_data)
            rand_scale = meta.get("randomk_scale_mode")
            if not rand_scale:
                m_low = str(meta.get("method", "")).lower()
                if m_low in {"randomk", "b2"}:
                    rand_scale = "unbiased"
                elif m_low in {"randomk_ef", "b4", "randomk_unscaled", "b2_unscaled"}:
                    rand_scale = "unscaled"
                else:
                    rand_scale = "N/A"

            row = {
                "run_id": run_path.name,
                "stage": stage_val,
                "dataset": meta.get("dataset"),
                "imbalance_ratio": float(meta.get("imbalance_ratio", 1.0)),
                "is_balanced_control": bool(meta.get("is_balanced_control", False)),
                "manifest_id": manifest_id,
                "manifest_sha256": meta.get("manifest_sha256", "legacy_unknown"),
                "source_sha256": meta.get("source_sha256", "legacy_unknown"),
                "execution_path": meta.get("execution_path", "reference"),
                "validation_only": False,
                "batch_size": meta.get("batch_size", cfg_data.get("training", {}).get("batch_size", 128)),
                "momentum": meta.get("momentum", 0.9),
                "weight_decay": meta.get("weight_decay", 0.0005),
                "loss_weight_power": meta.get("loss_weight_power", 1.0),
                "bn_mode": meta.get("bn_mode", "freeze"),
                "model": meta.get("model"),
                "norm_type": meta.get("norm_type", "batchnorm"),
                "total_params": int(meta.get("total_trainable_parameters", 0)),
                "method": meta.get("method"),
                "retention_ratio": float(meta.get("retention_ratio", 1.0)),
                "randomk_scale_mode": str(rand_scale),
                "loss_type": meta.get("loss_type", "cross_entropy"),
                "lr": float(meta.get("lr", cfg_data.get("training", {}).get("lr", 0.1))),
                "alpha": msgc_cfg.get("alpha"),
                "beta": msgc_cfg.get("beta"),
                "use_error_feedback": msgc_cfg.get("use_error_feedback")
                if msgc_cfg
                else "N/A",
                "norm_mode": msgc_cfg.get("norm_mode", "N/A") if msgc_cfg else "N/A",
                "update_freq": msgc_cfg.get("update_freq"),
                "msgc_variant": msgc_cfg.get("variant", "N/A") if msgc_cfg else "N/A",
                "num_virtual_workers": int(meta.get("num_virtual_workers", 1)),
                "seed": int(meta.get("seed", 42)),
                "epochs": int(meta.get("epochs", 0)),
                "reference_baseline_id": meta.get("reference_baseline_id") or "none",
                "config_hash": meta.get("config_hash", ""),
                "code_version": meta.get("code_version", "0.1.0"),
                "test_overall_accuracy": test["overall_accuracy"],
                "test_balanced_accuracy": test["balanced_accuracy"],
                "test_macro_precision": test["macro_precision"],
                "test_macro_recall": test["macro_recall"],
                "test_macro_f1": test["macro_f1"],
                "test_weighted_f1": test["weighted_f1"],
                "test_worst_class_accuracy": test["worst_class_accuracy"],
                "test_head_accuracy": test["head_accuracy"],
                "test_medium_accuracy": test["medium_accuracy"],
                "test_tail_accuracy": test["tail_accuracy"],
                "test_head_tail_gap_pp": test["head_tail_gap_pp"],
                "test_loss": test["loss"],
                "val_best_balanced_accuracy": final_data.get("best_val", {}).get("balanced_accuracy"),
                "estimated_transmitted_bytes": comm["estimated_transmitted_bytes"],
                "cumulative_estimated_bytes": comm.get("cumulative_estimated_bytes"),
                "dense_reference_bytes": comm["dense_reference_bytes"],
                "estimated_compression_factor": comm["estimated_compression_factor"],
                "total_wall_clock_sec": sys_m["total_wall_clock_sec"],
                "mean_epoch_duration_sec": sys_m["mean_epoch_duration_sec"],
                "mean_step_duration_ms": sys_m["mean_step_duration_ms"],
                "mean_compression_time_ms": sys_m["mean_compression_time_ms"],
                "mean_extra_compute_time_ms": sys_m["mean_extra_compute_time_ms"],
                "max_gpu_memory_allocated_mb": sys_m["max_gpu_memory_allocated_mb"],
                "max_gpu_memory_reserved_mb": sys_m["max_gpu_memory_reserved_mb"],
            }
            completed_rows.append(row)

            pc_file = run_path / "per_class_metrics.csv"
            if pc_file.exists():
                pc_df = pd.read_csv(pc_file)
                pc_df["run_id"] = run_path.name
                pc_df["stage"] = stage_val
                pc_df["dataset"] = meta.get("dataset")
                pc_df["imbalance_ratio"] = meta.get("imbalance_ratio")
                pc_df["manifest_id"] = manifest_id
                pc_df["model"] = meta.get("model")
                pc_df["method"] = meta.get("method")
                pc_df["retention_ratio"] = meta.get("retention_ratio")
                pc_df["seed"] = meta.get("seed")
                per_class_rows.extend(pc_df.to_dict("records"))

            gm_file = run_path / "gradient_metrics.csv"
            if gm_file.exists():
                gm_df = pd.read_csv(gm_file)
                gm_df["run_id"] = run_path.name
                gm_df["stage"] = stage_val
                gm_df["dataset"] = meta.get("dataset")
                gm_df["imbalance_ratio"] = meta.get("imbalance_ratio")
                gm_df["manifest_id"] = manifest_id
                gm_df["model"] = meta.get("model")
                gm_df["method"] = meta.get("method")
                gm_df["retention_ratio"] = meta.get("retention_ratio")
                gm_df["seed"] = meta.get("seed")
                grad_rows.extend(gm_df.to_dict("records"))

            comm_rows.append(
                {
                    "run_id": run_path.name,
                    "stage": stage_val,
                    "method": meta.get("method"),
                    "model": meta.get("model"),
                    "retention_ratio": meta.get("retention_ratio"),
                    "num_virtual_workers": meta.get("num_virtual_workers", 1),
                    **comm,
                }
            )
            resource_rows.append(
                {
                    "run_id": run_path.name,
                    "stage": stage_val,
                    "method": meta.get("method"),
                    "model": meta.get("model"),
                    "retention_ratio": meta.get("retention_ratio"),
                    "num_virtual_workers": meta.get("num_virtual_workers", 1),
                    **sys_m,
                }
            )

    all_runs_df = pd.DataFrame(completed_rows)
    if not all_runs_df.empty and all_runs_df["run_id"].duplicated().any():
        raise ValueError("Duplicate run_id detected in completed runs.")
    assert_unique_units(all_runs_df)

    failed_df = pd.DataFrame(failed_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    grad_df = pd.DataFrame(grad_rows)
    comm_df = pd.DataFrame(comm_rows)
    res_df = pd.DataFrame(resource_rows)

    all_runs_df.to_csv(agg_root / "all_runs.csv", index=False)
    failed_df.to_csv(agg_root / "failed_runs.csv", index=False)
    per_class_df.to_csv(agg_root / "per_class_results.csv", index=False)
    grad_df.to_csv(agg_root / "gradient_analysis.csv", index=False)
    comm_df.to_csv(agg_root / "communication_results.csv", index=False)
    res_df.to_csv(agg_root / "resource_usage.csv", index=False)

    # Dataset statistics from manifests
    ds_stats: list[dict[str, Any]] = []
    m_root = Path(manifests_dir)
    if m_root.exists():
        for m_dir in sorted(m_root.iterdir()):
            mf = m_dir / "dataset_manifest.json"
            if mf.exists():
                m = json.loads(mf.read_text(encoding="utf-8"))
                ds_stats.append(
                    {
                        "manifest_id": m.get("manifest_id", m_dir.name),
                        "dataset": m["dataset"],
                        "num_classes": m["num_classes"],
                        "imbalance_ratio": m["imbalance_ratio"],
                        "is_balanced_control": m.get("is_balanced_control", False),
                        "is_size_matched_balanced_control": m.get("is_size_matched_balanced_control", False),
                        "group_semantics": m.get("group_semantics", "frequency_ranked_groups"),
                        "train_size": m["train_size"],
                        "val_size": m["val_size"],
                        "test_size": m["test_size"],
                        "n_max": m["n_max"],
                        "n_min": m["n_min"],
                        "data_seed": m["data_seed"],
                        "permute_classes": m.get("permute_classes", False),
                    }
                )
    ds_df = pd.DataFrame(ds_stats)
    ds_df.to_csv(agg_root / "dataset_statistics.csv", index=False)
    _save_table_formats(ds_df, tbl_root, "table1_dataset_statistics")

    if not all_runs_df.empty:
        group_keys = [
            "stage",
            "dataset",
            "imbalance_ratio",
            "manifest_id",
            "model",
            "norm_type",
            "epochs",
            "lr",
            "method",
            "retention_ratio",
            "randomk_scale_mode",
            "loss_type",
            "alpha",
            "beta",
            "use_error_feedback",
            "norm_mode",
            "update_freq",
            "msgc_variant",
            "num_virtual_workers",
        ]
        metric_cols = [
            "test_overall_accuracy",
            "test_balanced_accuracy",
            "test_macro_f1",
            "test_head_accuracy",
            "test_medium_accuracy",
            "test_tail_accuracy",
            "test_worst_class_accuracy",
            "test_head_tail_gap_pp",
            "estimated_transmitted_bytes",
            "estimated_compression_factor",
            "total_wall_clock_sec",
            "max_gpu_memory_allocated_mb",
        ]
        group_keys = [k for k in CONTEXT_FIELDS + METHOD_FIELDS if k in all_runs_df]
        agg_spec = {c: ["mean", "std"] for c in metric_cols if c in all_runs_df.columns}
        agg_spec["seed"] = "count"
        agg_df = all_runs_df.groupby(group_keys, dropna=False).agg(agg_spec)
        agg_df.columns = [
            "n_runs" if col == ("seed", "count") else f"{col[0]}_{col[1]}"
            for col in agg_df.columns
        ]
        agg_df = agg_df.reset_index()
        agg_df.to_csv(agg_root / "aggregated_results.csv", index=False)

        ablation_df = all_runs_df[all_runs_df["stage"] == "ablation"].copy()
        ablation_df.to_csv(agg_root / "ablation_results.csv", index=False)

        _save_table_formats(agg_df, tbl_root, "table2_main_results")

        disp_df = compute_matched_disparity_df(all_runs_df)
        if not disp_df.empty:
            disp_group_keys = [
                "stage",
                "dataset",
                "imbalance_ratio",
                "manifest_id",
                "model",
                "norm_type",
                "epochs",
                "loss_type",
                "method",
                "retention_ratio",
                "randomk_scale_mode",
                "alpha",
                "beta",
                "use_error_feedback",
                "norm_mode",
                "update_freq",
                "msgc_variant",
                "lr",
                "num_virtual_workers",
            ]
            disp_summary = (
                disp_df.groupby(list(dict.fromkeys(disp_group_keys + [k for k in CONTEXT_FIELDS if k in disp_df])), dropna=False)
                .agg(
                    n_runs=("seed", "count"),
                    dense_tail_acc_pp=("dense_tail_acc_pp", "mean"),
                    compressed_tail_acc_pp=("compressed_tail_acc_pp", "mean"),
                    tail_drop_pp_mean=("tail_drop_pp", "mean"),
                    tail_drop_pp_std=("tail_drop_pp", "std"),
                    head_drop_pp_mean=("head_drop_pp", "mean"),
                    head_drop_pp_std=("head_drop_pp", "std"),
                    compression_disparity_pp_mean=("compression_disparity_pp", "mean"),
                    compression_disparity_pp_std=("compression_disparity_pp", "std"),
                )
                .reset_index()
            )
        else:
            disp_summary = pd.DataFrame()
        _save_table_formats(disp_summary, tbl_root, "table3_compression_disparity")

        eff_cols = [
            "stage",
            "dataset",
            "imbalance_ratio",
            "epochs",
            "method",
            "model",
            "retention_ratio",
            "n_runs",
            "estimated_transmitted_bytes_mean",
            "estimated_compression_factor_mean",
            "total_wall_clock_sec_mean",
            "max_gpu_memory_allocated_mb_mean",
        ]
        eff_df = agg_df[[c for c in eff_cols if c in agg_df.columns]].drop_duplicates()
        _save_table_formats(eff_df, tbl_root, "table4_efficiency_analysis")

        _save_table_formats(
            agg_df[agg_df["stage"] == "ablation"] if "stage" in agg_df.columns else pd.DataFrame(),
            tbl_root,
            "table5_ablations",
        )

        _save_table_formats(
            agg_df[agg_df["stage"].isin(["generalization", "distributed"])]
            if "stage" in agg_df.columns
            else pd.DataFrame(),
            tbl_root,
            "table6_generalization",
        )

        stat_md = generate_statistical_markdown(all_runs_df, disp_df)
    else:
        pd.DataFrame().to_csv(agg_root / "aggregated_results.csv", index=False)
        pd.DataFrame().to_csv(agg_root / "ablation_results.csv", index=False)
        for tname in (
            "table2_main_results",
            "table3_compression_disparity",
            "table4_efficiency_analysis",
            "table5_ablations",
            "table6_generalization",
        ):
            _save_table_formats(pd.DataFrame(), tbl_root, tname)
        stat_md = generate_statistical_markdown(all_runs_df, pd.DataFrame())

    (agg_root / "statistical_analysis.md").write_text(stat_md, encoding="utf-8")
    return {
        "completed_runs": len(all_runs_df),
        "failed_or_incomplete_runs": len(failed_df),
        "stage_filter": stage_filter,
        "aggregated_dir": str(agg_root),
        "tables_dir": str(tbl_root),
    }
