from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr

ROOT = Path("analysis/stage5")
RUNS = Path("results/stage4/local4060_confirm_v1/runs")
OUT = ROOT / "tables"

EXPECTED_SEEDS = {
    141421, 161803, 173205, 271828, 314159
}

EXPECTED_EPOCHS = [1, *range(10, 101, 10)]

PREFIX = "cifar10_ir100_resnet20_s4_"

METHODS = {
    PREFIX + "a_dense_r1": "dense",
    PREFIX + "a_topk_r0.01": "topk",
    PREFIX + "a_topk_ef_r0.01": "topk_ef",
    PREFIX + "b_msgc_score_r0.01": "msgc_score",
    PREFIX + "b_msgc_shuffle_r0.01": "msgc_shuffle",
    PREFIX + "b_msgc_periodic5_r0.01": "msgc_periodic5",
    PREFIX + "b_randomk_unscaled_r0.01": "randomk_unscaled",
}

CONTRASTS = [
    ("topk", "dense"),
    ("topk_ef", "topk"),
    ("msgc_score", "topk_ef"),
    ("msgc_score", "msgc_shuffle"),
    ("msgc_periodic5", "msgc_score"),
]

GRADIENT_COLUMNS = [
    "head_grad_l2",
    "medium_grad_l2",
    "tail_grad_l2",
    "head_energy_retention",
    "medium_energy_retention",
    "tail_energy_retention",
    "tail_minus_head_energy_retention",
    "head_direction_cosine",
    "medium_direction_cosine",
    "tail_direction_cosine",
    "cosine_similarity_mean",
    "relative_error_mean",
    "residual_l2_mean",
]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def paired_summary(values):
    x = np.asarray(values, dtype=float)

    require(
        len(x) == 5 and np.isfinite(x).all(),
        "Invalid paired sample."
    )

    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(t.ppf(0.975, 4) * sd / np.sqrt(5))

    return {
        "n": 5,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "dz": mean / sd if sd > 0 else None,
    }

metrics = pd.read_csv(OUT / "verified_metrics.csv")

best = metrics[
    metrics["endpoint"] == "best_val"
].copy()

require(len(best) == 145, "Expected 145 best records.")
require(best["run_id"].is_unique, "Duplicate run IDs.")
require(
    best["configuration"].nunique() == 29,
    "Expected 29 configurations."
)

for name, group in best.groupby("configuration"):
    require(
        set(group["seed"]) == EXPECTED_SEEDS,
        f"Seed coverage mismatch: {name}"
    )

gradient_rows = []
layer_rows = []
budget_rows = []

print("========== DIAGNOSTIC VALIDATION ==========")

for i, row in enumerate(best.itertuples(index=False), 1):

    folder = RUNS / row.run_id

    g = pd.read_csv(folder / "gradient_metrics.csv")
    l = pd.read_csv(folder / "layerwise_retention.csv")

    require(
        g["epoch"].tolist() == EXPECTED_EPOCHS,
        f"Diagnostic epoch mismatch: {row.run_id}"
    )

    require(
        set(GRADIENT_COLUMNS).issubset(g.columns),
        f"Missing gradient columns: {row.run_id}"
    )

    require(
        np.isfinite(g[GRADIENT_COLUMNS].to_numpy()).all(),
        f"Non-finite gradient diagnostics: {row.run_id}"
    )

    for group in ["head", "medium", "tail"]:

        energy = g[f"{group}_energy_retention"]
        cosine = g[f"{group}_direction_cosine"]

        require(
            energy.between(-1e-6, 1 + 1e-6).all(),
            f"Invalid energy retention: {row.run_id}"
        )

        require(
            cosine.between(-1-1e-6, 1+1e-6).all(),
            f"Invalid cosine similarity: {row.run_id}"
        )

    require(
        np.allclose(
            g["tail_energy_retention"]
            - g["head_energy_retention"],
            g["tail_minus_head_energy_retention"],
            atol=1e-8,
            rtol=0
        ),
        f"Energy disparity mismatch: {row.run_id}"
    )

    require(
        l["layer_name"].is_unique,
        f"Duplicate parameter tensor: {row.run_id}"
    )

    require(
        np.isfinite(
            l[["numel", "selected_count",
               "retention_ratio"]].to_numpy()
        ).all(),
        f"Non-finite layer data: {row.run_id}"
    )

    require(
        (l["numel"] > 0).all(),
        f"Invalid tensor size: {row.run_id}"
    )

    require(
        (
            (l["selected_count"] >= 0)
            & (l["selected_count"] <= l["numel"])
        ).all(),
        f"Invalid selected counts: {row.run_id}"
    )

    require(
        np.allclose(
            l["selected_count"] / l["numel"],
            l["retention_ratio"],
            atol=1e-8,
            rtol=0
        ),
        f"Layer retention mismatch: {row.run_id}"
    )

    total = int(l["numel"].sum())
    selected = int(l["selected_count"].sum())

    budget_rows.append({
        "run_id": row.run_id,
        "configuration": row.configuration,
        "seed": int(row.seed),
        "total_coordinates": total,
        "selected_coordinates": selected,
        "observed_retention": selected / total,
        "parameter_tensors": len(l),
        "zero_selected_tensors": int(
            (l["selected_count"] == 0).sum()
        ),
    })

    l = l.assign(
        run_id=row.run_id,
        configuration=row.configuration,
        seed=int(row.seed),
        method=METHODS.get(row.configuration, "other"),
    )

    layer_rows.extend(l.to_dict("records"))

    if row.configuration in METHODS:

        values = g[GRADIENT_COLUMNS].mean().to_dict()

        values["tail_minus_head_direction_cosine"] = (
            values["tail_direction_cosine"]
            - values["head_direction_cosine"]
        )

        gradient_rows.append({
            "run_id": row.run_id,
            "method": METHODS[row.configuration],
            "seed": int(row.seed),
            "best_tail_accuracy": float(row.tail_accuracy),
            "best_balanced_accuracy": float(
                row.balanced_accuracy
            ),
            **values,
        })

    if i % 25 == 0 or i == 145:
        print(f"Validated: {i}/145", flush=True)

grad = pd.DataFrame(gradient_rows)
layers = pd.DataFrame(layer_rows)
budgets = pd.DataFrame(budget_rows)

require(len(grad) == 35, "Expected 35 core runs.")
require(len(budgets) == 145, "Incomplete budget data.")

for method, group in grad.groupby("method"):
    require(
        set(group["seed"]) == EXPECTED_SEEDS,
        f"Incomplete method: {method}"
    )

print("\n========== DIRECTIONAL ALIGNMENT ==========")

alignment_cols = [
    "head_direction_cosine",
    "medium_direction_cosine",
    "tail_direction_cosine",
    "tail_minus_head_direction_cosine",
    "cosine_similarity_mean",
]

alignment = (
    grad.groupby("method")[alignment_cols]
    .agg(["mean", "std"])
)

alignment.columns = [
    "_".join(col) for col in alignment.columns
]

print(alignment.round(6).to_string())

paired = []

for method, baseline in CONTRASTS:

    a = grad[grad["method"] == method].set_index("seed")
    b = grad[grad["method"] == baseline].set_index("seed")

    require(
        set(a.index) == set(b.index) == EXPECTED_SEEDS,
        "Paired seed mismatch."
    )

    for col in alignment_cols:

        delta = (
            a[col].sort_index()
            - b[col].sort_index()
        )

        paired.append({
            "method": method,
            "baseline": baseline,
            "metric": col,
            **paired_summary(delta),
        })

paired = pd.DataFrame(paired)

print("\n========== PAIRED ALIGNMENT CONTRASTS ==========")

print(
    paired[
        paired["metric"].isin([
            "tail_direction_cosine",
            "tail_minus_head_direction_cosine"
        ])
    ].round(6).to_string(index=False)
)

print("\n========== LAYERWISE RETENTION ==========")

layer_summary = (
    layers.groupby(
        ["configuration", "layer_name", "numel"],
        as_index=False
    )
    .agg(
        seed_count=("seed", "nunique"),
        mean_retention=("retention_ratio", "mean"),
        sd_retention=("retention_ratio", "std"),
        mean_selected=("selected_count", "mean"),
        zero_selected_seeds=(
            "selected_count",
            lambda x: int((x == 0).sum())
        ),
    )
)

require(
    layer_summary["seed_count"].eq(5).all(),
    "Layerwise seed coverage mismatch."
)

core_layers = layer_summary[
    layer_summary["configuration"].isin(METHODS)
].copy()

core_layers["method"] = (
    core_layers["configuration"].map(METHODS)
)

for method, group in core_layers.groupby("method"):

    print(f"\nMethod: {method}")

    print("Five highest-retention parameter tensors:")

    print(
        group.nlargest(5, "mean_retention")[
            ["layer_name", "numel", "mean_retention"]
        ].round(6).to_string(index=False)
    )

    print("Five lowest-retention parameter tensors:")

    print(
        group.nsmallest(5, "mean_retention")[
            ["layer_name", "numel", "mean_retention"]
        ].round(6).to_string(index=False)
    )

print("\n========== COORDINATE BUDGET SUMMARY ==========")

budget_summary = (
    budgets.groupby("configuration", as_index=False)
    .agg(
        runs=("seed", "nunique"),
        mean_retention=("observed_retention", "mean"),
        min_retention=("observed_retention", "min"),
        max_retention=("observed_retention", "max"),
        mean_zero_selected_tensors=(
            "zero_selected_tensors", "mean"
        ),
    )
)

print(budget_summary.round(6).to_string(index=False))

print("\n========== EXPLORATORY ASSOCIATIONS ==========")

associations = []

predictors = [
    "tail_energy_retention",
    "tail_minus_head_energy_retention",
    "tail_direction_cosine",
    "tail_minus_head_direction_cosine",
]

outcomes = [
    "best_tail_accuracy",
    "best_balanced_accuracy",
]

# Within-method analysis only.
# Do not treat all 35 runs as independent observations
# or interpret between-method differences as causation.

for method, group in grad.groupby("method"):

    for predictor in predictors:
        for outcome in outcomes:

            x = group[predictor].to_numpy()
            y = group[outcome].to_numpy()

            if np.ptp(x) <= 1e-10 or np.ptp(y) <= 1e-10:
                rho = None
                status = "constant_or_near_constant"
            else:
                rho = float(spearmanr(x, y).statistic)
                status = "exploratory"

            associations.append({
                "method": method,
                "predictor": predictor,
                "outcome": outcome,
                "n": len(group),
                "spearman_rho": rho,
                "status": status,
            })

associations = pd.DataFrame(associations)

print(
    associations[
        associations["outcome"] == "best_tail_accuracy"
    ].round(6).to_string(index=False)
)

outputs = {
    "supplementary_gradient_seed_means.csv": grad,
    "supplementary_alignment_means.csv":
        alignment.reset_index(),
    "supplementary_alignment_contrasts.csv": paired,
    "supplementary_layer_seed_metrics.csv": layers,
    "supplementary_layer_summary.csv": layer_summary,
    "supplementary_coordinate_budgets.csv": budgets,
    "supplementary_coordinate_budget_summary.csv":
        budget_summary,
    "supplementary_gradient_accuracy_associations.csv":
        associations,
}

for filename, frame in outputs.items():
    frame.to_csv(OUT / filename, index=False)

report = {
    "status": "PASSED",
    "validated_runs": 145,
    "gradient_epoch_records": 145 * 11,
    "core_runs": len(grad),
    "core_methods": grad["method"].nunique(),
    "seeds_per_method": 5,
    "layer_records": len(layers),
    "paired_alignment_contrasts": len(paired),
    "exploratory_associations": len(associations),
    "class_specific_coordinate_counts_available": False,
    "layerwise_retention_temporal_scope":
        "saved snapshot; not established as epoch average",
    "test_evaluation_performed": False,
    "limitations": [
        "Fixed balanced evaluation-mode gradient probes.",
        "Equal weighting of 11 diagnostic epochs per run.",
        "Parameter-tensor retention, not class-specific counts.",
        "Within-method associations based on five seeds.",
        "Associations are exploratory and non-causal.",
        "Confidence intervals are marginal, not multiplicity adjusted."
    ],
    "output_tables": list(outputs),
}

report_path = (
    ROOT / "verification/"
    "supplementary_mechanism_verification.json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL SUMMARY ==========")
print(json.dumps(report, indent=2))
print("\nStage 5J.3: PASSED")
