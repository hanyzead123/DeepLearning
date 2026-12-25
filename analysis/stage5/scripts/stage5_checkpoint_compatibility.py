from pathlib import Path
from collections import Counter
import hashlib
import json
import io
import gc

import pandas as pd
import torch

from src.models.registry import build_model
from src.utils.config import load_yaml
from src.utils.reproducibility import (
    compute_config_hash,
    get_source_hash,
)

torch.set_num_threads(2)

root = Path("analysis/stage5")
cohort = Path("results/stage4/local4060_confirm_v1")

source_sha = (
    "717070920cc0e6f7fce3e9e4f70cc79dc"
    "13b3ea7cc079062ef51949c9490a10e"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

print("========== FROZEN SOURCE VERIFICATION ==========")

require(
    get_source_hash() == source_sha,
    "Frozen source hash mismatch."
)

print("Source identity: PASSED")

binary_report = json.loads(
    (root / "verification/checkpoint_binary_verification.json")
    .read_text(encoding="utf-8")
)

require(
    binary_report["status"] == "PASSED",
    "Binary verification has not passed."
)

df = pd.read_csv(root / "tables/verified_metrics.csv")

records = {
    (r["run_id"], r["endpoint"]): r
    for r in binary_report["records"]
}

require(len(df) == 290, "Expected 290 metric records.")
require(df["run_id"].nunique() == 145, "Expected 145 runs.")
require(len(records) == 290, "Incomplete binary report.")

require(
    not df.duplicated(["run_id", "endpoint"]).any(),
    "Duplicate metric records."
)

expected_seeds = {
    141421, 161803, 173205, 271828, 314159
}

require(
    df["configuration"].nunique() == 29,
    "Expected 29 configurations."
)

for name, group in df.groupby("configuration"):
    require(
        set(group["seed"]) == expected_seeds and len(group) == 10,
        f"Incomplete configuration: {name}"
    )

print("\n========== CONFIGURATION INVENTORY ==========")

config_index = {}

runs_root = cohort / "runs"

require(
    runs_root.is_dir(),
    f"Production runs directory missing: {runs_root}"
)

expected_run_ids = sorted(set(df["run_id"]))

for run_id in expected_run_ids:

    folder = runs_root / run_id

    path = folder / "config.yaml"
    meta_path = folder / "metadata.json"

    require(
        path.is_file(),
        f"Missing production configuration: {path}"
    )

    require(
        meta_path.is_file(),
        f"Missing production metadata: {meta_path}"
    )

    meta = json.loads(
        meta_path.read_text(encoding="utf-8")
    )

    require(
        meta.get("run_id") == run_id,
        f"Production metadata identity mismatch: {run_id}"
    )

    config_index[run_id] = (path, meta)

require(
    set(config_index) == set(df["run_id"]),
    "Run configuration coverage is incomplete."
)

require(
    len({
        path.resolve()
        for path, meta in config_index.values()
    }) == 145,
    "Production configurations resolve to duplicate files."
)

print("Production directory:", runs_root)
print("Located configurations:", len(config_index))

results = []
errors = []
architecture_counts = Counter()

print("\n========== FULL MODEL COMPATIBILITY ==========")
print("Device: CPU")
print("Checkpoints: 290")
print("Dataset access: DISABLED\n")

for i, row in enumerate(
    df.sort_values(["run_id", "endpoint"])
    .itertuples(index=False),
    1
):

    result = {
        "run_id": row.run_id,
        "configuration": row.configuration,
        "seed": int(row.seed),
        "endpoint": row.endpoint,
        "status": "FAILED"
    }

    try:

        config_path, meta = config_index[row.run_id]

        cfg = load_yaml(config_path)

        expected_hash = compute_config_hash(cfg)

        expected_identity = {
            "config_hash": expected_hash,
            "source_sha256": source_sha
        }

        require(
            meta["config_hash"] == expected_hash,
            "Metadata configuration hash mismatch."
        )

        require(
            meta["source_sha256"] == source_sha,
            "Metadata source identity mismatch."
        )

        require(
            meta["run_id"] == row.run_id,
            "Metadata run ID mismatch."
        )

        require(
            bool(meta.get("validation_only")),
            "Run was not marked validation-only."
        )

        require(
            int(meta["seed"]) == int(row.seed),
            "Metadata seed mismatch."
        )

        record = records[(row.run_id, row.endpoint)]

        require(
            record["status"] == "PASSED",
            "Binary verification record did not pass."
        )

        path = Path(record["checkpoint"])

        data = path.read_bytes()

        require(
            hashlib.sha256(data).hexdigest() == record["sha256"],
            "Checkpoint binary changed."
        )

        checkpoint = torch.load(
            io.BytesIO(data),
            map_location="cpu",
            weights_only=False
        )

        require(
            checkpoint["run_identity"] == expected_identity,
            "Checkpoint configuration/source identity mismatch."
        )

        require(
            int(checkpoint["epoch"]) == int(row.epoch),
            "Checkpoint epoch mismatch."
        )

        dataset = str(meta["dataset"]).lower()

        require(
            dataset in {"cifar10", "cifar100"},
            f"Unexpected dataset: {dataset}"
        )

        num_classes = 100 if dataset == "cifar100" else 10

        model_name = meta["model"]
        norm_type = meta.get("norm_type", "batchnorm")

        model = build_model(
            model_name,
            num_classes=num_classes,
            norm_type=norm_type
        ).cpu()

        expected_state = model.state_dict()
        saved_state = checkpoint["model_state_dict"]

        require(
            set(expected_state) == set(saved_state),
            "Model-state keys differ."
        )

        for name, tensor in expected_state.items():

            saved = saved_state[name]

            require(
                tensor.shape == saved.shape,
                f"Tensor shape mismatch: {name}"
            )

            require(
                tensor.dtype == saved.dtype,
                f"Tensor dtype mismatch: {name}"
            )

        model.load_state_dict(
            saved_state,
            strict=True
        )

        model.eval()

        with torch.inference_mode():

            prediction = model(
                torch.zeros(2, 3, 32, 32)
            )

        require(
            tuple(prediction.shape) == (2, num_classes),
            "Unexpected model output dimensions."
        )

        require(
            bool(torch.isfinite(prediction).all()),
            "Non-finite model output."
        )

        result.update({
            "status": "PASSED",
            "dataset": dataset,
            "model": model_name,
            "norm_type": norm_type,
            "num_classes": num_classes,
            "config_hash": expected_hash,
            "source_sha256": source_sha,
            "epoch": int(checkpoint["epoch"]),
            "trainable_parameters": sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            ),
            "state_elements": sum(
                t.numel()
                for t in saved_state.values()
            ),
            "metadata_seed_checked": True,
            "strict_loading": True,
            "synthetic_forward_pass": True
        })

        architecture_counts[
            (model_name, dataset, norm_type)
        ] += 1

        del model, checkpoint, data
        del expected_state, saved_state, prediction

    except Exception as exc:

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        errors.append(result.copy())

        print(
            "FAILED:",
            row.run_id,
            row.endpoint,
            result["error"],
            flush=True
        )

    results.append(result)

    if i % 10 == 0 or i == len(df):

        print(
            f"Progress: {i}/{len(df)} | "
            f"Passed: {i-len(errors)} | "
            f"Failed: {len(errors)}",
            flush=True
        )

        gc.collect()

passed = sum(
    r["status"] == "PASSED"
    for r in results
)

report = {
    "status": "PASSED" if passed == 290 else "FAILED",
    "expected_checkpoints": 290,
    "verified_checkpoints": passed,
    "failed_checkpoints": len(errors),
    "dataset_evaluation_performed": False,
    "metadata_seed_checks": sum(
        r.get("metadata_seed_checked", False)
        for r in results
    ),
    "architectures": [
        {
            "model": model,
            "dataset": dataset,
            "norm_type": norm,
            "checkpoints": count
        }
        for (model, dataset, norm), count
        in architecture_counts.items()
    ],
    "errors": errors,
    "records": results
}

output = (
    root / "verification/"
    "checkpoint_compatibility_verification.json"
)

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL COMPATIBILITY SUMMARY ==========")

print("Expected:", 290)
print("Passed:", passed)
print("Failed:", len(errors))
print("Metadata seed checks:", report["metadata_seed_checks"])

for item in report["architectures"]:
    print(item)

print("\n========== TRAINABLE PARAMETERS ==========")

for item in sorted({
    (r["model"], r["dataset"], r["trainable_parameters"])
    for r in results
    if r["status"] == "PASSED"
}):
    print(item)

print("\nReport:", output)
print("Final status:", report["status"])

if errors:
    raise SystemExit(1)
