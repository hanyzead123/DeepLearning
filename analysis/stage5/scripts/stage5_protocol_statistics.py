"""Protocol-compliant paired statistical inference."""

from itertools import product

import numpy as np
from scipy import stats


EXPECTED_SEEDS = (
    141421, 161803, 173205, 271828, 314159
)

ALPHA = 0.05
FAMILY_SIZE = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compression_disparity(
    dense_head,
    dense_tail,
    compressed_head,
    compressed_tail,
):
    values = np.asarray([
        dense_head,
        dense_tail,
        compressed_head,
        compressed_tail,
    ], dtype=float)

    require(
        np.isfinite(values).all(),
        "Non-finite accuracy."
    )

    require(
        ((values >= 0) & (values <= 1)).all(),
        "Accuracies must be fractions in [0, 1]."
    )

    return float(
        100.0 * (
            (dense_tail - compressed_tail)
            - (dense_head - compressed_head)
        )
    )


def exact_sign_flip(values):
    x = np.asarray(values, dtype=float)

    require(x.ndim == 1, "Expected a vector.")
    require(np.isfinite(x).all(), "Non-finite values.")
    require(len(x) <= 5, "Unexpected seed count.")

    if len(x) < 2:
        return None

    scale = float(np.max(np.abs(x)))

    if scale == 0:
        return 1.0

    x = x / scale

    observed = abs(float(x.mean()))

    extreme = 0

    for signs in product((-1, 1), repeat=len(x)):
        statistic = abs(
            float(np.mean(x * np.asarray(signs)))
        )

        if statistic >= observed - 1e-12:
            extreme += 1

    return extreme / (2 ** len(x))


def summarize_paired(values_by_seed):
    require(
        set(values_by_seed).issubset(EXPECTED_SEEDS),
        "Unexpected training seed."
    )

    used = sorted(values_by_seed)
    missing = sorted(set(EXPECTED_SEEDS) - set(used))

    x = np.asarray(
        [values_by_seed[s] for s in used],
        dtype=float
    )

    require(np.isfinite(x).all(), "Non-finite contrast.")

    n = len(x)

    result = {
        "n": n,
        "seeds": used,
        "missing_seeds": missing,
        "seed_values": x.tolist(),
        "complete": n == len(EXPECTED_SEEDS),
        "mean_pp": float(x.mean()) if n else None,
        "sd_pp": None,
        "ci95": None,
        "ci_simultaneous": None,
        "p": None,
        "dz": None,
        "sign_flip": None,
        "holm_p": None,
        "status": "insufficient_observations",
    }

    if n < 2:
        return result

    mean = float(x.mean())
    sd = float(x.std(ddof=1))

    result["sd_pp"] = sd
    result["sign_flip"] = exact_sign_flip(x)

    if np.all(x == x[0]) or sd <= 1e-12:
        result["status"] = "degenerate_variance"
        return result

    se = sd / np.sqrt(n)

    h95 = float(stats.t.ppf(
        1 - ALPHA / 2, n - 1
    ) * se)

    hsim = float(stats.t.ppf(
        1 - ALPHA / (2 * FAMILY_SIZE), n - 1
    ) * se)

    result.update({
        "ci95": [mean - h95, mean + h95],
        "ci_simultaneous": [
            mean - hsim, mean + hsim
        ],
        "p": float(
            stats.ttest_1samp(x, 0).pvalue
        ),
        "dz": mean / sd,
        "status": (
            "complete"
            if result["complete"]
            else "incomplete_descriptive"
        ),
    })

    return result


def holm_adjust(pvalues):
    require(
        len(pvalues) == FAMILY_SIZE,
        "Primary family must contain three hypotheses."
    )

    for p in pvalues:
        require(
            p is None or (
                np.isfinite(p) and 0 <= p <= 1
            ),
            "Invalid p-value."
        )

    order = sorted(
        range(FAMILY_SIZE),
        key=lambda i: (
            pvalues[i] is None,
            pvalues[i] if pvalues[i] is not None else 1.0
        )
    )

    adjusted = [None] * FAMILY_SIZE
    previous = 0.0

    for rank, i in enumerate(order):
        p = pvalues[i]

        if p is None:
            continue

        previous = max(
            previous,
            min(1.0, (FAMILY_SIZE - rank) * p)
        )

        adjusted[i] = previous

    return adjusted


def primary_family(frame, endpoint):
    required = {
        "configuration",
        "seed",
        "endpoint",
        "head_accuracy",
        "tail_accuracy",
    }

    require(
        required.issubset(frame.columns),
        "Missing statistical input columns."
    )

    require(
        endpoint in {
            "best_val", "final_val",
            "best_test", "final_test",
        },
        "Unknown endpoint."
    )

    p = "cifar10_ir100_resnet20_s4_a_"
    q = "cifar10_ir1_n11165_resnet20_s4_a_bal_"

    names = {
        "dense": p + "dense_r1",
        "topk": p + "topk_r0.01",
        "ef": p + "topk_ef_r0.01",
        "balanced_dense": q + "dense_r1",
        "balanced_topk": q + "topk_r0.01",
    }

    data = frame[
        (frame["endpoint"] == endpoint)
        & frame["configuration"].isin(names.values())
    ].copy()

    require(
        not data.duplicated(
            ["configuration", "seed"]
        ).any(),
        "Duplicate configuration/seed observation."
    )

    require(
        set(data["seed"]).issubset(EXPECTED_SEEDS),
        "Unexpected seed in primary family."
    )

    acc = data[
        ["head_accuracy", "tail_accuracy"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(acc).all(),
        "Non-finite primary accuracy."
    )

    require(
        ((acc >= 0) & (acc <= 1)).all(),
        "Invalid accuracy units."
    )

    indexed = {
        (row.configuration, int(row.seed)): row
        for row in data.itertuples(index=False)
    }

    def cd(dense_name, sparse_name, seed):
        a = indexed.get((names[dense_name], seed))
        b = indexed.get((names[sparse_name], seed))

        if a is None or b is None:
            return None

        return compression_disparity(
            a.head_accuracy,
            a.tail_accuracy,
            b.head_accuracy,
            b.tail_accuracy,
        )

    contrasts = {
        "H1": {},
        "H2": {},
        "H3": {},
    }

    for seed in EXPECTED_SEEDS:
        x = cd("dense", "topk", seed)
        y = cd(
            "balanced_dense",
            "balanced_topk",
            seed
        )
        ef = cd("dense", "ef", seed)

        if x is not None:
            contrasts["H1"][seed] = x

        if x is not None and y is not None:
            contrasts["H2"][seed] = x - y

        if x is not None and ef is not None:
            contrasts["H3"][seed] = x - ef

    results = []

    for hypothesis, values in contrasts.items():
        results.append({
            "endpoint": endpoint,
            "hypothesis": hypothesis,
            **summarize_paired(values),
        })

    adjusted = holm_adjust(
        [r["p"] for r in results]
    )

    family_ready = all(
        r["complete"] and r["p"] is not None
        for r in results
    )

    for r, p_adjusted in zip(results, adjusted):
        r["holm_p"] = p_adjusted
        r["family_inference_ready"] = family_ready
        r["reject_holm"] = (
            p_adjusted <= ALPHA
            if family_ready
            else None
        )

    return results
