from __future__ import annotations

import sys
import json
import hashlib
import time
import itertools
import math
import subprocess
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import os
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from torch.utils.data import DataLoader

from src.datasets.cifar import (
    IndexedCIFARDataset,
    load_cifar_arrays,
    normalize_dataset_name,
)
from src.datasets.long_tailed import load_manifest
from src.datasets.transforms import (
    CIFAREvalTransform,
    get_cifar_stats,
)
from src.models.registry import build_model
from src.training.checkpoints import load_checkpoint
from src.training.evaluator import evaluate_model
from src.utils.config import load_yaml

S5 = ROOT / "analysis/stage5"
S6 = ROOT / "analysis/stage6"
COHORT = ROOT / "results/stage4/local4060_confirm_v1"

SEEDS = [141421, 161803, 173205, 271828, 314159]

SOURCE_SHA = (
    "717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e"
)

METRICS = [
    "overall_accuracy",
    "balanced_accuracy",
    "head_accuracy",
    "medium_accuracy",
    "tail_accuracy",
    "macro_f1",
    "worst_class_accuracy",
]

for name in [
    "registry", "results", "predictions",
    "tables", "verification"
]:
    (S6 / name).mkdir(parents=True, exist_ok=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            default=json_default,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)

    return h.hexdigest()


def key(row):
    return row["run_id"], row["endpoint"]


def resolve_manifest(cfg):
    ds = cfg["dataset"]

    name = normalize_dataset_name(ds["name"])
    ir = float(ds["imbalance_ratio"])
    seed = int(ds.get("data_seed", 42))

    ir_label = str(int(ir)) if ir.is_integer() else str(ir)

    manifest_id = f"{name}_ir{ir_label}_seed{seed}"

    size = ds.get("balanced_total_size")

    if size is not None:
        manifest_id += f"_n{int(size)}"

    if ds.get("permute_classes", False):
        perm_seed = ds.get("permute_seed")
        perm_seed = seed if perm_seed is None else int(perm_seed)
        manifest_id += f"_perm{perm_seed}"

    return Path(
        ds.get("manifest_root", "data/manifests")
    ) / manifest_id


def build_registry():
    df = pd.read_csv(S5 / "tables/verified_metrics.csv")

    require(len(df) == 290, "Expected 290 metric records.")
    require(df["run_id"].nunique() == 145, "Expected 145 runs.")
    require(df["configuration"].nunique() == 29, "Expected 29 configurations.")
    require(not df.duplicated(["run_id", "endpoint"]).any(),
            "Duplicate checkpoint endpoints.")

    for _, group in df.groupby(["configuration", "endpoint"]):
        require(sorted(group["seed"].tolist()) == SEEDS,
                "Incomplete seed coverage.")

    binary = read_json(
        S5 / "verification/checkpoint_binary_verification.json"
    )

    compat = read_json(
        S5 / "verification/checkpoint_compatibility_verification.json"
    )

    require(binary["status"] == "PASSED", "Binary verification failed.")
    require(compat["status"] == "PASSED", "Compatibility verification failed.")

    bmap = {key(r): r for r in binary["records"]}
    cmap = {key(r): r for r in compat["records"]}

    require(len(bmap) == len(cmap) == 290,
            "Incomplete checkpoint reports.")

    records = []

    for row in df.to_dict("records"):
        k = key(row)
        b = bmap[k]
        c = cmap[k]

        run_dir = COHORT / "runs" / row["run_id"]
        cfg_path = run_dir / "config.yaml"
        meta_path = run_dir / "metadata.json"

        cfg = load_yaml(cfg_path)
        meta = read_json(meta_path)

        manifest_dir = resolve_manifest(cfg)
        loaded = load_manifest(manifest_dir)
        manifest = loaded["manifest"]

        require(meta["run_id"] == row["run_id"], "Run identity mismatch.")
        require(int(meta["seed"]) == int(row["seed"]), "Seed mismatch.")
        require(int(cfg["training"]["seed"]) == int(row["seed"]),
                "Configuration seed mismatch.")
        require(meta["source_sha256"] == SOURCE_SHA, "Source mismatch.")
        require(meta["config_hash"] == c["config_hash"], "Config identity mismatch.")
        require(meta["validation_only"] is True, "Unexpected training scope.")
        require(cfg["evaluation"]["validation_only"] is True,
                "Unexpected configuration scope.")

        require(meta["manifest_id"] == manifest["manifest_id"],
                "Manifest identity mismatch.")
        require(meta["manifest_sha256"] == manifest["manifest_sha256"],
                "Manifest hash mismatch.")

        require(b["status"] == c["status"] == "PASSED",
                "Checkpoint verification failure.")
        require(int(b["expected_epoch"]) == int(row["epoch"]) == int(c["epoch"]),
                "Checkpoint epoch mismatch.")

        checkpoint = Path(b["checkpoint"])

        require(checkpoint.is_file(), f"Missing checkpoint: {checkpoint}")
        require(checkpoint.stat().st_size == b["size_bytes"],
                f"Checkpoint size mismatch: {checkpoint}")

        records.append({
            **row,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": b["sha256"],
            "config_path": str(cfg_path.relative_to(ROOT)),
            "config_file_sha256": sha256(cfg_path),
            "metadata_file_sha256": sha256(meta_path),
            "config_hash": meta["config_hash"],
            "source_sha256": SOURCE_SHA,
            "dataset": meta["dataset"],
            "model": meta["model"],
            "norm_type": meta["norm_type"],
            "manifest_dir": str(manifest_dir),
            "manifest_id": manifest["manifest_id"],
            "manifest_sha256": manifest["manifest_sha256"],
            "manifest_files": {
                p.name: sha256(p)
                for p in sorted(manifest_dir.iterdir())
                if p.is_file()
            },
            "num_classes": manifest["num_classes"],
            "group_classes": manifest["group_classes"],
            "data_root": cfg["dataset"].get("data_root", "data/raw"),
            "eval_batch_size": int(
                cfg["training"].get("eval_batch_size", 256)
            ),
        })

    records.sort(key=lambda r: (
        r["dataset"], r["model"], r["run_id"], r["endpoint"]
    ))

    registry_path = S6 / "registry/evaluation_registry.json"

    registry = {
        "scope": "authorized_stage6_test_evaluation",
        "source_sha256": SOURCE_SHA,
        "evaluator_sha256": sha256(Path(__file__)),
        "records": records,
    }

    if registry_path.exists():
        require(
            read_json(registry_path) == registry,
            "Existing evaluation registry differs. Do not mix releases."
        )
    else:
        save_json(registry_path, registry)

    return records


@lru_cache(maxsize=2)
def arrays(dataset, split, data_root):
    return load_cifar_arrays(
        dataset,
        split,
        data_root=data_root,
        download=False,
    )


def evaluate(record, split, device):
    checkpoint = Path(record["checkpoint"])

    require(
        sha256(checkpoint) == record["checkpoint_sha256"],
        f"Checkpoint hash mismatch: {checkpoint}"
    )

    require(
        sha256(record["config_path"]) == record["config_file_sha256"],
        "Configuration changed after registry creation."
    )

    manifest_dir = Path(record["manifest_dir"])

    for name, expected_hash in record["manifest_files"].items():
        require(
            sha256(manifest_dir / name) == expected_hash,
            f"Manifest file changed: {name}"
        )

    loaded = load_manifest(manifest_dir)
    manifest = loaded["manifest"]

    raw_split = "train" if split == "val" else "test"

    images, labels, _ = arrays(
        record["dataset"],
        raw_split,
        record["data_root"],
    )

    mean, std = get_cifar_stats(record["dataset"])

    dataset = IndexedCIFARDataset(
        images,
        labels,
        indices=loaded["val_indices"] if split == "val" else None,
        transform=CIFAREvalTransform(mean=mean, std=std),
        return_sample_id=True,
        sample_id_prefix=split,
    )

    expected_samples = 5000 if split == "val" else 10000

    require(len(dataset) == expected_samples, "Unexpected evaluation size.")

    loader = DataLoader(
        dataset,
        batch_size=record["eval_batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = build_model(
        record["model"],
        num_classes=record["num_classes"],
        norm_type=record["norm_type"],
    ).to(device)

    payload = load_checkpoint(
        checkpoint,
        model=model,
        map_location="cpu",
        restore_rng=False,
        run_identity={
            "config_hash": record["config_hash"],
            "source_sha256": SOURCE_SHA,
        },
    )

    require(int(payload["epoch"]) == int(record["epoch"]),
            "Loaded checkpoint epoch mismatch.")

    del payload

    result = evaluate_model(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        num_classes=manifest["num_classes"],
        group_classes=manifest["group_classes"],
        collect_predictions=(split == "test"),
    )

    require(result["num_samples"] == expected_samples,
            "Evaluation sample count mismatch.")

    for name in METRICS:
        value = float(result[name])
        require(math.isfinite(value) and 0 <= value <= 1,
                f"Invalid metric: {name}")

    del model

    return result


def validation_check(records, device):
    selected = {}

    for r in records:
        if r["endpoint"] != "best_val":
            continue

        group = (r["manifest_id"], r["model"])

        if group not in selected:
            selected[group] = r

    require(len(selected) == 6, "Expected six validation settings.")

    checks = []

    print("\n========== VALIDATION REPRODUCTION ==========")

    for i, r in enumerate(selected.values(), 1):
        actual = evaluate(r, "val", device)

        differences = {
            name: abs(float(actual[name]) - float(r[name]))
            for name in METRICS
        }

        maximum = max(differences.values())

        print(
            f"[{i}/{len(selected)}] {r['run_id']} "
            f"maximum difference={maximum:.10f}",
            flush=True,
        )

        require(
            maximum <= 1e-6,
            "Validation reproduction failed. Official test evaluation stopped."
        )

        checks.append({
            "run_id": r["run_id"],
            "manifest_id": r["manifest_id"],
            "model": r["model"],
            "differences": differences,
            "status": "PASSED",
        })

    save_json(
        S6 / "verification/validation_reproduction.json",
        {"status": "PASSED", "checks": checks},
    )


def test_all(records, device):
    rows = []
    start = time.perf_counter()

    print("\n========== OFFICIAL TEST EVALUATION ==========")

    for i, r in enumerate(records, 1):
        name = r["run_id"] + "__" + r["endpoint"]

        result_path = S6 / "results" / f"{name}.json"
        prediction_path = S6 / "predictions" / f"{name}.csv"

        if result_path.exists():
            saved = read_json(result_path)

            require(
                saved["checkpoint_sha256"] == r["checkpoint_sha256"],
                "Cached checkpoint identity mismatch."
            )

            require(
                saved["registry_sha256"] == sha256(
                    S6 / "registry/evaluation_registry.json"
                ),
                "Cached registry identity mismatch."
            )

            require(
                prediction_path.is_file()
                and sha256(prediction_path) == saved["prediction_sha256"],
                "Cached prediction integrity failure."
            )

            print(f"[{i}/290] RESUMED {name}", flush=True)

        else:
            t0 = time.perf_counter()

            metrics = evaluate(r, "test", device)
            predictions = metrics.pop("predictions")

            require(len(predictions) == 10000,
                    "Incomplete test predictions.")

            prediction_df = pd.DataFrame(predictions)

            require(prediction_df["sample_id"].is_unique,
                    "Duplicate test sample IDs.")

            tmp = prediction_path.with_suffix(".csv.tmp")
            prediction_df.to_csv(tmp, index=False)
            tmp.replace(prediction_path)

            saved = {
                "run_id": r["run_id"],
                "configuration": r["configuration"],
                "seed": int(r["seed"]),
                "tier": r["tier"],
                "endpoint": r["endpoint"].replace("_val", "_test"),
                "epoch": int(r["epoch"]),
                "split": "test",
                "manifest_id": r["manifest_id"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "registry_sha256": sha256(
                    S6 / "registry/evaluation_registry.json"
                ),
                "prediction_sha256": sha256(prediction_path),
                "evaluation_seconds": time.perf_counter() - t0,
                "metrics": metrics,
            }

            save_json(result_path, saved)

            print(
                f"[{i}/290] {name} | "
                f"BA={100 * metrics['balanced_accuracy']:.2f}% | "
                f"Tail={100 * metrics['tail_accuracy']:.2f}% | "
                f"{saved['evaluation_seconds']:.1f}s",
                flush=True,
            )

        rows.append({
            k: saved[k]
            for k in [
                "run_id", "configuration", "seed",
                "tier", "endpoint", "epoch", "manifest_id"
            ]
        } | {
            k: saved["metrics"][k] for k in METRICS
        })

    df = pd.DataFrame(rows)

    require(len(df) == 290, "Incomplete test results.")
    require(not df.duplicated(["run_id", "endpoint"]).any(),
            "Duplicate test results.")

    df.to_csv(S6 / "tables/test_metrics.csv", index=False)

    print(
        f"\nEvaluation loop completed in "
        f"{(time.perf_counter() - start) / 60:.2f} minutes."
    )

    return df


def summarize_contrast(values):
    x = np.asarray(values, dtype=float)

    require(len(x) == 5 and np.isfinite(x).all(),
            "Invalid primary contrast.")

    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))

    p = None
    ci95 = None
    simultaneous_ci = None
    dz = None

    if sd > 0:
        se = sd / math.sqrt(n)

        t = mean / se
        p = float(2 * stats.t.sf(abs(t), n - 1))

        q95 = stats.t.ppf(0.975, n - 1)
        qb = stats.t.ppf(1 - 0.05 / 6, n - 1)

        ci95 = [float(mean - q95 * se), float(mean + q95 * se)]

        simultaneous_ci = [
            float(mean - qb * se),
            float(mean + qb * se),
        ]

        dz = mean / sd

    permutations = [
        abs(float(np.mean(x * np.asarray(signs))))
        for signs in itertools.product([-1, 1], repeat=n)
    ]

    sign_p = float(np.mean(
        np.asarray(permutations) >= abs(mean) - 1e-12
    ))

    return {
        "n": n,
        "seeds": SEEDS,
        "seed_effects_pp": x.tolist(),
        "mean_pp": mean,
        "sample_sd_pp": sd,
        "ci95_pp": ci95,
        "simultaneous_ci_pp": simultaneous_ci,
        "cohen_dz": dz,
        "p_two_sided": p,
        "p_exact_sign_flip": sign_p,
        "p_holm": None,
    }


def holm(results):
    if any(r["p_two_sided"] is None for r in results):
        return

    order = sorted(
        range(len(results)),
        key=lambda i: results[i]["p_two_sided"],
    )

    previous = 0.0
    m = len(results)

    for rank, i in enumerate(order):
        adjusted = min(
            1.0,
            max(previous, (m - rank) * results[i]["p_two_sided"])
        )

        results[i]["p_holm"] = adjusted
        previous = adjusted


def analyze(df):
    output = {}

    for endpoint in ["best_test", "final_test"]:
        sub = df[df["endpoint"] == endpoint]

        def get(configuration):
            d = sub[sub["configuration"] == configuration].sort_values("seed")

            require(d["seed"].tolist() == SEEDS,
                    f"Incomplete pairing: {configuration}")

            return d

        def cd(dense, method):
            d = get(dense)
            m = get(method)

            return 100 * (
                (d["tail_accuracy"].to_numpy() -
                 m["tail_accuracy"].to_numpy())
                -
                (d["head_accuracy"].to_numpy() -
                 m["head_accuracy"].to_numpy())
            )

        core = "cifar10_ir100_resnet20_s4_a_"
        bal = "cifar10_ir1_n11165_resnet20_s4_a_bal_"

        topk = cd(core + "dense_r1", core + "topk_r0.01")
        ef = cd(core + "dense_r1", core + "topk_ef_r0.01")
        balanced = cd(bal + "dense_r1", bal + "topk_r0.01")

        results = [
            {"hypothesis": "H1", **summarize_contrast(topk)},
            {"hypothesis": "H2", **summarize_contrast(topk - balanced)},
            {"hypothesis": "H3", **summarize_contrast(topk - ef)},
        ]

        holm(results)
        output[endpoint] = results

        print(f"\n========== {endpoint.upper()} ==========")

        for r in results:
            print(
                r["hypothesis"],
                f"effect={r['mean_pp']:.4f} pp",
                f"Holm p={r['p_holm']}",
                f"sign-flip p={r['p_exact_sign_flip']}",
            )

    save_json(
        S6 / "tables/primary_test_contrasts.json",
        output,
    )

    summary = (
        df.groupby(["configuration", "endpoint"])[METRICS]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary.reset_index().to_csv(
        S6 / "tables/test_configuration_summary.csv",
        index=False,
    )


def main():
    require(
        "--authorized-test" in sys.argv,
        "Explicit test authorization flag required."
    )

    require(torch.cuda.is_available(), "CUDA unavailable.")

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Training performed: NO")

    subprocess.run(
        [
            sys.executable,
            "deployment/stage4/windows.py",
            "check",
        ],
        check=True,
    )

    records = build_registry()

    print("Frozen registry:", len(records), "checkpoints")

    validation_check(records, device)

    arrays.cache_clear()

    df = test_all(records, device)

    analyze(df)

    save_json(
        S6 / "verification/final_evaluation.json",
        {
            "status": "PASSED",
            "training_performed": False,
            "official_test_evaluated": True,
            "test_authorized": True,
            "unique_runs": int(df["run_id"].nunique()),
            "checkpoints_evaluated": len(df),
            "configurations": int(df["configuration"].nunique()),
            "total_test_predictions": len(df) * 10000,
            "registry_sha256": sha256(
                S6 / "registry/evaluation_registry.json"
            ),
            "torch_version": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0),
        },
    )

    print("\n========== STAGE 6 EVALUATION COMPLETE ==========")
    print("Runs:", df["run_id"].nunique())
    print("Checkpoints:", len(df))
    print("Training performed: NO")
    print("Results:", S6)


if __name__ == "__main__":
    main()
