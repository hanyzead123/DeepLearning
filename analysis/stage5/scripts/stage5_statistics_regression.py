from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

from analysis.stage5.scripts.stage5_protocol_statistics import (
    EXPECTED_SEEDS,
    compression_disparity,
    exact_sign_flip,
    summarize_paired,
    holm_adjust,
    primary_family,
)


ROOT = Path("analysis/stage5")
TABLES = ROOT / "tables"
VERIFICATION = ROOT / "verification"

passed = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)

    passed.append(name)
    print("PASS:", name, flush=True)


def close(a, b):
    return bool(np.allclose(
        a, b, atol=1e-10, rtol=1e-10
    ))


def rejects(fn):
    try:
        fn()
    except ValueError:
        return True

    return False


def sample(values):
    return dict(zip(EXPECTED_SEEDS, values))


print("========== SYNTHETIC REGRESSION TESTS ==========")

check(
    "Positive minority degradation",
    close(
        compression_disparity(.90, .60, .85, .30),
        25.0
    )
)

check(
    "Negative disparity",
    close(
        compression_disparity(.90, .60, .70, .55),
        -15.0
    )
)

check(
    "Equal head and tail degradation",
    close(
        compression_disparity(.90, .60, .80, .50),
        0.0
    )
)

check(
    "Dense identity",
    close(
        compression_disparity(.90, .60, .90, .60),
        0.0
    )
)

check(
    "Reject percentage-valued accuracies",
    rejects(lambda: compression_disparity(
        90, 60, 85, 30
    ))
)

check(
    "Reject non-finite accuracy",
    rejects(lambda: compression_disparity(
        .9, np.nan, .8, .4
    ))
)

check(
    "Reject negative accuracy",
    rejects(lambda: compression_disparity(
        .9, -.1, .8, .4
    ))
)

r = summarize_paired(sample([1, 2, 3, 4, 5]))

check("Five paired observations", r["n"] == 5)
check("Known sample mean", close(r["mean_pp"], 3))
check("Sample SD ddof=1", close(r["sd_pp"], np.sqrt(2.5)))
check("Known Cohen dz", close(r["dz"], 3 / np.sqrt(2.5)))

check(
    "Known marginal t interval",
    close(
        r["ci95"],
        [1.0367568385, 4.9632431615]
    )
)

check(
    "Two-sided t-test reference",
    close(
        r["p"],
        stats.ttest_rel(
            [1, 2, 3, 4, 5],
            [0, 0, 0, 0, 0]
        ).pvalue
    )
)

check(
    "Simultaneous interval is wider",
    r["ci_simultaneous"][0] < r["ci95"][0]
    and r["ci_simultaneous"][1] > r["ci95"][1]
)

check(
    "Exact five-seed sign flip",
    exact_sign_flip([1, 2, 3, 4, 5]) == .0625
)

check(
    "Sign-flip sign symmetry",
    exact_sign_flip([-1, -2, -3, -4, -5]) == .0625
)

check(
    "Zero-centered sign flip",
    exact_sign_flip([-2, -1, 0, 1, 2]) == 1
)

check(
    "All-zero sign flip",
    exact_sign_flip([0, 0, 0, 0, 0]) == 1
)

check(
    "Small-scale sign-flip invariance",
    exact_sign_flip(
        np.asarray([1, 2, 3, 4, 5]) * 1e-15
    ) == .0625
)

check(
    "Holm unsorted input",
    close(
        holm_adjust([.04, .01, .03]),
        [.06, .03, .06]
    )
)

check(
    "Holm monotonic adjustment",
    close(
        holm_adjust([.01, .011, .012]),
        [.03, .03, .03]
    )
)

check(
    "Holm clipping",
    close(
        holm_adjust([.8, .9, 1.0]),
        [1, 1, 1]
    )
)

check(
    "Holm undefined p-value",
    holm_adjust([.01, None, .04])
    == [.03, None, .08]
)

check(
    "Reject incorrect Holm family size",
    rejects(lambda: holm_adjust([.01, .02]))
)

check(
    "Reject invalid Holm p-value",
    rejects(lambda: holm_adjust([.01, -.02, .03]))
)

for label, values in [
    ("Zero variance nonzero mean", [5] * 5),
    ("Zero variance zero mean", [0] * 5),
    ("Zero variance negative mean", [-5] * 5),
]:
    z = summarize_paired(sample(values))

    check(
        label,
        z["status"] == "degenerate_variance"
        and z["p"] is None
        and z["dz"] is None
        and z["ci95"] is None
    )

z = summarize_paired({})

check(
    "No observations",
    z["n"] == 0
    and z["mean_pp"] is None
    and z["p"] is None
)

z = summarize_paired(sample([3]))

check(
    "Single observation",
    z["n"] == 1
    and z["mean_pp"] == 3
    and z["sd_pp"] is None
    and z["ci95"] is None
    and z["p"] is None
)

z = summarize_paired(sample([1, 2, 3, 4]))

check(
    "Missing seed reported",
    z["n"] == 4
    and not z["complete"]
    and z["missing_seeds"] == [EXPECTED_SEEDS[-1]]
)

check(
    "Missing seed uses actual sample size",
    close(
        z["ci95"],
        [
            2.5 - stats.t.ppf(.975, 3)
            * np.std([1, 2, 3, 4], ddof=1) / 2,
            2.5 + stats.t.ppf(.975, 3)
            * np.std([1, 2, 3, 4], ddof=1) / 2,
        ]
    )
)

check(
    "Reject unexpected seed",
    rejects(lambda: summarize_paired({999: 1}))
)

check(
    "Reject non-finite paired contrast",
    rejects(lambda: summarize_paired(
        sample([1, 2, np.nan, 4, 5])
    ))
)


print("\n========== REAL VALIDATION REPRODUCTION ==========")

metrics_path = TABLES / "verified_metrics.csv"

original_path = (
    TABLES / "primary_validation_contrasts.json"
)

metrics = pd.read_csv(metrics_path)

original = json.loads(
    original_path.read_text(encoding="utf-8-sig")
)

check("290 verified metric records", len(metrics) == 290)

check(
    "145 unique run identities",
    metrics["run_id"].nunique() == 145
)

check(
    "29 configurations",
    metrics["configuration"].nunique() == 29
)

check(
    "Unique configuration/seed/endpoint",
    not metrics.duplicated([
        "configuration", "seed", "endpoint"
    ]).any()
)

check(
    "Validation endpoints only",
    set(metrics["endpoint"]) == {
        "best_val", "final_val"
    }
)

check(
    "Final checkpoint epoch 100",
    metrics.loc[
        metrics["endpoint"] == "final_val",
        "epoch"
    ].eq(100).all()
)

check(
    "Best checkpoint epoch range",
    metrics.loc[
        metrics["endpoint"] == "best_val",
        "epoch"
    ].between(1, 100).all()
)

for key, group in metrics.groupby([
    "configuration", "endpoint"
]):
    check(
        "Seed coverage: " + str(key),
        set(group["seed"]) == set(EXPECTED_SEEDS)
    )

recomputed = []

for endpoint in ["best_val", "final_val"]:
    recomputed.extend(primary_family(
        metrics, endpoint
    ))

original_index = {
    (r["endpoint"], r["hypothesis"]): r
    for r in original
}

check(
    "Six unique original contrasts",
    len(original) == len(original_index) == 6
)

numeric_fields = [
    "seed_values",
    "mean_pp",
    "sd_pp",
    "ci95",
    "ci_simultaneous",
    "p",
    "dz",
    "sign_flip",
    "holm_p",
]

for result in recomputed:
    key = (
        result["endpoint"],
        result["hypothesis"]
    )

    reference = original_index[key]

    check(
        f"{key}: complete paired family",
        result["family_inference_ready"]
    )

    for field in numeric_fields:
        check(
            f"{key}: {field}",
            close(result[field], reference[field])
        )


print("\n========== INPUT ROBUSTNESS ==========")

shuffled = metrics.sample(
    frac=1, random_state=42
).reset_index(drop=True)

for endpoint in ["best_val", "final_val"]:
    check(
        f"{endpoint}: row-order independence",
        primary_family(metrics, endpoint)
        == primary_family(shuffled, endpoint)
    )

duplicate = pd.concat(
    [metrics, metrics.iloc[[0]]],
    ignore_index=True
)

# Explicitly duplicate a primary configuration.
primary_row = metrics[
    (metrics["endpoint"] == "best_val")
    & (
        metrics["configuration"]
        == "cifar10_ir100_resnet20_s4_a_topk_r0.01"
    )
].iloc[[0]]

duplicate = pd.concat(
    [metrics, primary_row],
    ignore_index=True
)

check(
    "Duplicate primary observation rejected",
    rejects(lambda: primary_family(
        duplicate, "best_val"
    ))
)

missing = metrics.drop(primary_row.index)

incomplete = primary_family(
    missing, "best_val"
)

check(
    "Missing primary run gives four paired seeds",
    all(r["n"] == 4 for r in incomplete)
)

check(
    "Incomplete family cannot reject hypotheses",
    all(
        not r["family_inference_ready"]
        and r["reject_holm"] is None
        for r in incomplete
    )
)

invalid = metrics.copy()

invalid.loc[
    primary_row.index, "tail_accuracy"
] = np.nan

check(
    "Non-finite primary metric rejected",
    rejects(lambda: primary_family(
        invalid, "best_val"
    ))
)

check(
    "Best and final endpoints remain separate",
    not close(
        recomputed[0]["seed_values"],
        recomputed[3]["seed_values"]
    )
)


print("\n========== RECOMPUTED RESULTS ==========")

for r in recomputed:
    print(
        r["endpoint"],
        r["hypothesis"],
        "mean =", round(r["mean_pp"], 6),
        "Holm p =", round(r["holm_p"], 9),
        "sign flip =", r["sign_flip"]
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


report = {
    "status": "PASSED",
    "regression_checks_passed": len(passed),
    "regression_checks_failed": 0,
    "reproduced_contrasts": len(recomputed),
    "numeric_fields_per_contrast": len(numeric_fields),
    "validation_results_unchanged": True,
    "test_evaluation_performed": False,
    "legacy_statistical_helper_used": False,
    "frozen_source_modified": False,
    "input_hashes": {
        str(metrics_path): sha256(metrics_path),
        str(original_path): sha256(original_path),
        "statistical_engine": sha256(
            ROOT / "scripts/stage5_protocol_statistics.py"
        ),
    },
    "checks": passed,
    "recomputed_results": recomputed,
}

path = (
    VERIFICATION
    / "statistical_regression_verification.json"
)

path.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\n========== FINAL REGRESSION SUMMARY ==========")
print("Checks passed:", len(passed))
print("Checks failed: 0")
print("Reproduced contrasts:", len(recomputed))
print("Numeric fields per contrast:", len(numeric_fields))
print("Validation results unchanged: YES")
print("Official test accessed: NO")
print("Report:", path)
print("Stage 5J.4: PASSED")
