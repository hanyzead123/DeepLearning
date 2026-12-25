"""Long-tailed CIFAR split generation, balanced size-matched controls, and manifest persistence."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.datasets.cifar import load_cifar_arrays, normalize_dataset_name


def compute_exponential_counts(
    num_classes: int,
    n_max: int,
    imbalance_ratio: float,
) -> list[int]:
    """Compute exponential long-tailed sample counts n_c = max(1, floor(n_max * IR^(-c/(C-1))))."""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    if imbalance_ratio < 1.0:
        raise ValueError("imbalance_ratio must be >= 1.0")
    if n_max < 1:
        raise ValueError("n_max must be >= 1")

    counts: list[int] = []
    for rank in range(num_classes):
        val = math.floor(n_max * (imbalance_ratio ** (-rank / (num_classes - 1))))
        counts.append(max(1, int(val)))
    return counts


def compute_size_matched_balanced_counts(num_classes: int, total_size: int) -> list[int]:
    """Distribute `total_size` evenly across `num_classes` (difference <= 1 per class)."""
    if total_size < num_classes:
        raise ValueError(f"total_size ({total_size}) must be >= num_classes ({num_classes})")
    base, rem = divmod(int(total_size), int(num_classes))
    return [base + (1 if r < rem else 0) for r in range(num_classes)]


def assign_class_groups_by_rank(num_classes: int) -> dict[int, str]:
    """Assign ranks 0..C-1 into head (top 30%), medium (middle 40%), and tail (bottom 30%)."""
    n_head = max(1, round(0.30 * num_classes))
    n_tail = max(1, round(0.30 * num_classes))
    n_medium = num_classes - n_head - n_tail
    if n_medium < 0:
        raise ValueError(f"Invalid group partition for num_classes={num_classes}")

    rank_to_group: dict[int, str] = {}
    for rank in range(num_classes):
        if rank < n_head:
            rank_to_group[rank] = "head"
        elif rank < n_head + n_medium:
            rank_to_group[rank] = "medium"
        else:
            rank_to_group[rank] = "tail"
    return rank_to_group


def build_long_tailed_manifest(
    dataset_name: str,
    imbalance_ratio: float = 100.0,
    val_per_class: int | None = None,
    data_seed: int = 42,
    permute_classes: bool = False,
    permute_seed: int | None = None,
    balanced_total_size: int | None = None,
    data_root: str | Path = "data/raw",
    manifest_root: str | Path = "data/manifests",
    download: bool = True,
) -> dict[str, Any]:
    """Create deterministic train/val splits and long-tailed or size-matched balanced training subsets."""
    key = normalize_dataset_name(dataset_name)
    images, labels, class_names = load_cifar_arrays(
        key, split="train", data_root=data_root, download=download
    )
    _, test_labels, _ = load_cifar_arrays(
        key, split="test", data_root=data_root, download=download
    )

    num_classes = len(class_names)
    if val_per_class is None:
        val_per_class = 500 if num_classes == 10 else 50

    rng = np.random.default_rng(data_seed)

    # Step 1: Balanced validation split BEFORE constructing training subsets (independent of permute_classes)
    val_indices: list[int] = []
    train_pool_by_class: dict[int, np.ndarray] = {}
    for cls_id in range(num_classes):
        cls_indices = np.where(labels == cls_id)[0]
        shuffled = rng.permutation(cls_indices)
        if val_per_class >= len(shuffled):
            raise ValueError(
                f"val_per_class={val_per_class} leaves no training samples for class {cls_id}"
            )
        val_indices.extend(shuffled[:val_per_class].tolist())
        train_pool_by_class[cls_id] = shuffled[val_per_class:]

    val_indices.sort()
    n_max = min(len(v) for v in train_pool_by_class.values())

    # Step 2: Deterministic class rank ordering (uses independent permute_seed if provided)
    eff_permute_seed = int(data_seed if permute_seed is None else permute_seed)
    if permute_classes:
        perm_rng = np.random.default_rng(eff_permute_seed)
        rank_to_class = perm_rng.permutation(num_classes).tolist()
    else:
        rank_to_class = list(range(num_classes))

    if balanced_total_size is not None:
        if float(imbalance_ratio) != 1.0:
            raise ValueError("balanced_total_size is only valid for balanced controls (imbalance_ratio=1.0).")
        target_counts = compute_size_matched_balanced_counts(num_classes, int(balanced_total_size))
    else:
        target_counts = compute_exponential_counts(num_classes, n_max, float(imbalance_ratio))

    rank_to_group = assign_class_groups_by_rank(num_classes)
    is_balanced = bool(float(imbalance_ratio) == 1.0)
    group_semantics = (
        "arbitrary_reference_groups" if is_balanced else "frequency_ranked_groups"
    )

    train_indices: list[int] = []
    class_mapping: list[dict[str, Any]] = []
    for rank, cls_id in enumerate(rank_to_class):
        target_n = target_counts[rank]
        pool = train_pool_by_class[cls_id]
        if target_n > len(pool):
            raise ValueError(
                f"Requested {target_n} samples for class {cls_id}, but only {len(pool)} available."
            )
        selected = pool[:target_n].tolist()
        train_indices.extend(selected)
        class_mapping.append(
            {
                "class_id": int(cls_id),
                "class_name": class_names[cls_id],
                "rank": int(rank),
                "train_count": int(len(selected)),
                "val_count": int(val_per_class),
                "test_count": int(np.sum(test_labels == cls_id)),
                "group": rank_to_group[rank],
                "is_balanced_control": is_balanced,
                "group_semantics": group_semantics,
            }
        )

    train_indices.sort()

    # Double-check train and val are strictly disjoint
    overlap = set(train_indices).intersection(set(val_indices))
    if overlap:
        raise RuntimeError(f"Train/validation leakage detected: {len(overlap)} overlapping indices.")

    ir_label = str(int(imbalance_ratio)) if float(imbalance_ratio).is_integer() else str(imbalance_ratio)
    perm_tag = f"_perm{eff_permute_seed}" if permute_classes else ""
    size_tag = f"_n{int(balanced_total_size)}" if balanced_total_size is not None else ""
    manifest_id = f"{key}_ir{ir_label}_seed{data_seed}{size_tag}{perm_tag}"
    split_dir = Path(manifest_root) / manifest_id
    split_dir.mkdir(parents=True, exist_ok=True)

    # Save artifacts
    (split_dir / "train_indices.json").write_text(json.dumps(train_indices), encoding="utf-8")
    (split_dir / "validation_indices.json").write_text(json.dumps(val_indices), encoding="utf-8")
    (split_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2), encoding="utf-8"
    )

    with (split_dir / "class_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "rank",
                "train_count",
                "val_count",
                "test_count",
                "group",
                "is_balanced_control",
                "group_semantics",
            ],
        )
        writer.writeheader()
        for row in sorted(class_mapping, key=lambda r: r["class_id"]):
            writer.writerow(row)

    group_classes = {
        grp: [r["class_id"] for r in class_mapping if r["group"] == grp]
        for grp in ("head", "medium", "tail")
    }
    hash_payload = json.dumps(
        {
            "train_indices": train_indices,
            "val_indices": val_indices,
            "class_mapping": class_mapping,
        },
        sort_keys=True,
    )
    manifest_sha256 = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]

    manifest = {
        "manifest_id": manifest_id,
        "manifest_sha256": manifest_sha256,
        "dataset": key,
        "num_classes": num_classes,
        "imbalance_ratio": float(imbalance_ratio),
        "is_balanced_control": is_balanced,
        "is_size_matched_balanced_control": bool(balanced_total_size is not None),
        "balanced_total_size": int(balanced_total_size) if balanced_total_size is not None else None,
        "group_semantics": group_semantics,
        "n_max": int(max(r["train_count"] for r in class_mapping)),
        "n_min": int(min(r["train_count"] for r in class_mapping)),
        "train_size": int(len(train_indices)),
        "val_size": int(len(val_indices)),
        "test_size": int(len(test_labels)),
        "val_per_class": int(val_per_class),
        "data_seed": int(data_seed),
        "permute_classes": bool(permute_classes),
        "permute_seed": int(eff_permute_seed) if permute_classes else None,
        "group_classes": group_classes,
        "manifest_dir": str(split_dir.as_posix()),
    }
    (split_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_manifest(manifest_dir: str | Path) -> dict[str, Any]:
    """Load saved dataset_manifest.json, indices, and class_mapping.json."""
    d = Path(manifest_dir)
    manifest = json.loads((d / "dataset_manifest.json").read_text(encoding="utf-8"))
    train_indices = json.loads((d / "train_indices.json").read_text(encoding="utf-8"))
    val_indices = json.loads((d / "validation_indices.json").read_text(encoding="utf-8"))
    class_mapping = json.loads((d / "class_mapping.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256(json.dumps({
        "train_indices": train_indices, "val_indices": val_indices,
        "class_mapping": class_mapping,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    if manifest.get("manifest_sha256") and manifest["manifest_sha256"] != actual:
        raise ValueError(f"Dataset manifest integrity failure: {d}")
    return {
        "manifest": manifest,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "class_mapping": class_mapping,
    }
