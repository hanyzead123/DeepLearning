"""Statistical summaries, paired comparisons, confidence intervals, and effect sizes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from src.analysis.identity import CONTEXT_FIELDS, METHOD_FIELDS, assert_unique_units


def summarize_group_stats(values: np.ndarray | list[float]) -> dict[str, Any]:
    """Compute n, mean, sample std (ddof=1), and 95% Student-t CI.

    Returns NaN (never 0.0) for sample std and CI when n < 2.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "ci95_halfwidth": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": float("nan"),
            "ci95_halfwidth": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    hw = t_crit * se
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_halfwidth": hw,
        "ci95_low": mean - hw,
        "ci95_high": mean + hw,
    }


def paired_comparison(
    a_values: np.ndarray | list[float],
    b_values: np.ndarray | list[float],
) -> dict[str, Any]:
    """Compute paired differences (A - B), 95% CI, paired t-test p-value, and Cohen's d_z.

    Returns NaN for std_diff, CI, p_value, and cohens_dz when n < 2.
    """
    a = np.asarray(a_values, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "std_diff": float("nan"),
            "ci95_halfwidth": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }
    diff = a - b
    n = int(diff.size)
    mean_diff = float(np.mean(diff))
    if n < 2:
        return {
            "n": n,
            "mean_diff": mean_diff,
            "std_diff": float("nan"),
            "ci95_halfwidth": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }
    std_diff = float(np.std(diff, ddof=1))
    se = std_diff / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    hw = t_crit * se
    if std_diff <= 1e-12:
        p_val = 1.0 if abs(mean_diff) <= 1e-12 else 0.0
        dz = 0.0 if abs(mean_diff) <= 1e-12 else float("inf")
    else:
        _, p_val_raw = stats.ttest_rel(a, b)
        p_val = float(p_val_raw)
        dz = mean_diff / std_diff
    return {
        "n": n,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_halfwidth": hw,
        "p_value": p_val,
        "cohens_dz": float(dz),
    }


def _fmt_stat(mean: float, std: float, hw: float, signed: bool = False) -> str:
    m_str = f"{mean:+.2f}" if signed else f"{mean:.2f}"
    if not math.isfinite(std):
        return f"{m_str} (n=1, std N/A)"
    ci_str = f", 95% CI [{mean - hw:.2f}, {mean + hw:.2f}]" if math.isfinite(hw) else ""
    return f"{m_str} +/- {std:.2f}{ci_str}"


def generate_statistical_markdown(
    runs_df: pd.DataFrame,
    disparity_df: pd.DataFrame,
) -> str:
    """Create a stage-isolated statistical analysis report from completed runs."""
    assert_unique_units(runs_df)
    lines = [
        "# Statistical Analysis",
        "",
        "> **Methodological Note:** Each training run (unique random seed) is treated as the experimental unit. "
        "Comparisons are strictly stratified by `stage`, `epochs`, `manifest_id`, `model`, `norm_type`, `loss_type`, "
        "and `num_virtual_workers` (or explicit `reference_baseline_id`). Single-seed runs (`n=1`) report sample "
        "standard deviation and confidence intervals as unavailable (`N/A`), never as zero variance.",
        "",
    ]
    if runs_df.empty:
        lines.append("No completed non-smoke research runs available yet.")
        return "\n".join(lines)

    lines.append(f"Total completed research runs included: **{len(runs_df)}**")
    lines.append("")

    # Individual seed summary table
    lines.append("## Individual Run Results (Experimental Units)")
    lines.append("")
    lines.append("| Stage | Run ID | Dataset | IR | Model | Method | Ret | Epochs | LR | Seed | Overall (%) | Head (%) | Tail (%) | Bal (%) |")
    lines.append("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in runs_df.sort_values(["stage", "dataset", "imbalance_ratio", "model", "method", "retention_ratio", "seed"]).iterrows():
        lines.append(
            f"| {r['stage']} | `{r['run_id']}` | {r['dataset']} | {r['imbalance_ratio']:g} | "
            f"{r['model']} | {r['method']} | {r['retention_ratio']:g} | {int(r['epochs'])} | "
            f"{r['lr']:g} | {int(r['seed'])} | {r['test_overall_accuracy']*100:.2f} | "
            f"{r['test_head_accuracy']*100:.2f} | {r['test_tail_accuracy']*100:.2f} | "
            f"{r['test_balanced_accuracy']*100:.2f} |"
        )
    lines.append("")

    if not disparity_df.empty:
        lines.append("## Paired Comparisons vs. Matched Dense Baseline (Percentage Points)")
        lines.append("")
        lines.append("| Stage | Dataset | IR | Model | Epochs | Method | Ret | n | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Seeds |")
        lines.append("|---|---|---:|---|---:|---|---:|---:|---|---|---|---:|")
        grp_cols = [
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
        present_cols = list(dict.fromkeys([c for c in grp_cols + CONTEXT_FIELDS if c in disparity_df.columns]))
        for keys, grp in disparity_df.groupby(present_cols, dropna=False):
            row_map = dict(zip(present_cols, keys))
            td = summarize_group_stats(grp["tail_drop_pp"].to_numpy())
            hd = summarize_group_stats(grp["head_drop_pp"].to_numpy())
            cd = summarize_group_stats(grp["compression_disparity_pp"].to_numpy())
            seeds_str = ",".join(str(int(s)) for s in sorted(grp["seed"].tolist()))
            lines.append(
                f"| {row_map['stage']} | {row_map['dataset']} | {row_map['imbalance_ratio']:g} | "
                f"{row_map['model']} | {int(row_map['epochs'])} | {row_map['method']} | "
                f"{row_map['retention_ratio']:g} | {cd['n']} | "
                f"{_fmt_stat(td['mean'], td['std'], td['ci95_halfwidth'])} | "
                f"{_fmt_stat(hd['mean'], hd['std'], hd['ci95_halfwidth'])} | "
                f"{_fmt_stat(cd['mean'], cd['std'], cd['ci95_halfwidth'])} | {seeds_str} |"
            )
        lines.append("")

    # Direct paired comparison: MSGC vs TopK+EF within identical experimental context
    msgc_rows = runs_df[runs_df["method"].isin(["msgc", "msgc_ef"])]
    topk_ef_rows = runs_df[runs_df["method"].isin(["topk_ef", "b3"])]
    if not msgc_rows.empty and not topk_ef_rows.empty:
        join_cols = [
            "stage",
            "dataset",
            "imbalance_ratio",
            "manifest_id",
            "model",
            "norm_type",
            "epochs",
            "loss_type",
            "retention_ratio",
            "seed",
            "num_virtual_workers",
        ]
        # Ensure TopK+EF side has unique keys before merging (prevents many-to-many joins)
        join_cols = list(dict.fromkeys(join_cols + [k for k in CONTEXT_FIELDS if k in runs_df]))
        if topk_ef_rows.duplicated(subset=join_cols).any():
            raise ValueError("Duplicate Top-K+EF baseline rows detected on paired join keys.")
        merged = pd.merge(
            msgc_rows,
            topk_ef_rows,
            on=join_cols,
            suffixes=("_msgc", "_topk_ef"),
        )
        if not merged.empty:
            lines.append("## Paired Comparison: MSGC vs. Top-K + Error Feedback (Matched Stage & Config)")
            lines.append("")
            lines.append("| Stage | Dataset | IR | Model | Epochs | Alpha | Ret | n | Delta Tail Acc (pp) | Delta Overall Acc (pp) | Paired t p-val (Tail) | Cohen's dz (Tail) |")
            lines.append("|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|")
            grp_keys = [
                "stage",
                "dataset",
                "imbalance_ratio",
                "manifest_id",
                "model",
                "epochs",
                "retention_ratio",
                "alpha_msgc",
                "beta_msgc",
                "norm_mode_msgc",
                "update_freq_msgc",
                "use_error_feedback_msgc",
                "msgc_variant_msgc",
            ]
            # Handle suffix if columns only exist on one side or both
            grp_keys = list(dict.fromkeys(grp_keys + [k for k in CONTEXT_FIELDS if k in merged]))
            actual_grp = []
            for k in grp_keys:
                if k in merged.columns:
                    actual_grp.append(k)
                else:
                    base_k = k.replace("_msgc", "")
                    if base_k in merged.columns:
                        actual_grp.append(base_k)
            for keys, grp in merged.groupby(actual_grp, dropna=False):
                rm = dict(zip(actual_grp, keys))
                res_tail = paired_comparison(
                    grp["test_tail_accuracy_msgc"].to_numpy() * 100.0,
                    grp["test_tail_accuracy_topk_ef"].to_numpy() * 100.0,
                )
                res_all = paired_comparison(
                    grp["test_overall_accuracy_msgc"].to_numpy() * 100.0,
                    grp["test_overall_accuracy_topk_ef"].to_numpy() * 100.0,
                )
                alpha_val = rm.get("alpha_msgc", rm.get("alpha"))
                p_str = f"{res_tail['p_value']:.4f}" if math.isfinite(res_tail["p_value"]) else "N/A (n=1)"
                dz_str = f"{res_tail['cohens_dz']:.2f}" if math.isfinite(res_tail["cohens_dz"]) else "N/A (n=1)"
                lines.append(
                    f"| {rm['stage']} | {rm['dataset']} | {rm['imbalance_ratio']:g} | {rm['model']} | "
                    f"{int(rm['epochs'])} | {alpha_val} | {rm['retention_ratio']:g} | {res_tail['n']} | "
                    f"{_fmt_stat(res_tail['mean_diff'], res_tail['std_diff'], res_tail['ci95_halfwidth'], signed=True)} | "
                    f"{_fmt_stat(res_all['mean_diff'], res_all['std_diff'], res_all['ci95_halfwidth'], signed=True)} | "
                    f"{p_str} | {dz_str} |"
                )
            lines.append("")

    return "\n".join(lines)
