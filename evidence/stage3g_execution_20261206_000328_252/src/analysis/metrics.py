"""Classification and minority-class disparity metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    num_classes: int,
    group_classes: dict[str, list[int]],
) -> dict[str, Any]:
    """Compute overall, balanced, macro/weighted, per-class, and Head/Medium/Tail metrics.

    Group accuracy is strictly defined as the arithmetic mean of per-class accuracies
    within each class group (never pooled sample accuracy).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    labels = list(range(num_classes))
    cm = confusion_matrix(yt, yp, labels=labels)
    overall_acc = float(np.mean(yt == yp))

    # Per-class accuracy = recall per class = diag(cm) / row_sum(cm)
    row_sums = cm.sum(axis=1)
    per_class_acc = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        per_class_acc[c] = float(cm[c, c]) / float(row_sums[c]) if row_sums[c] > 0 else 0.0

    prec, rec, f1, support = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )

    balanced_acc = float(np.mean(per_class_acc))
    macro_precision = float(np.mean(prec))
    macro_recall = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))

    total_support = float(np.sum(support))
    weighted_f1 = (
        float(np.sum(f1 * support) / total_support) if total_support > 0 else 0.0
    )
    worst_class_acc = float(np.min(per_class_acc))

    group_acc: dict[str, float] = {}
    for grp in ("head", "medium", "tail"):
        cls_ids = group_classes.get(grp, [])
        if cls_ids:
            group_acc[grp] = float(np.mean([per_class_acc[c] for c in cls_ids]))
        else:
            group_acc[grp] = 0.0

    head_tail_gap_pp = (group_acc["head"] - group_acc["tail"]) * 100.0

    per_class_rows = []
    for c in range(num_classes):
        grp_name = next((g for g, ids in group_classes.items() if c in ids), "unknown")
        per_class_rows.append(
            {
                "class_id": int(c),
                "group": grp_name,
                "support": int(support[c]),
                "accuracy": float(per_class_acc[c]),
                "precision": float(prec[c]),
                "recall": float(rec[c]),
                "f1": float(f1[c]),
            }
        )

    return {
        "overall_accuracy": overall_acc,
        "balanced_accuracy": balanced_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "worst_class_accuracy": worst_class_acc,
        "head_accuracy": group_acc["head"],
        "medium_accuracy": group_acc["medium"],
        "tail_accuracy": group_acc["tail"],
        "head_tail_gap_pp": float(head_tail_gap_pp),
        "per_class": per_class_rows,
        "confusion_matrix": cm.tolist(),
    }


def compute_compression_disparity(
    dense_head_acc: float,
    dense_tail_acc: float,
    compressed_head_acc: float,
    compressed_tail_acc: float,
) -> dict[str, float]:
    """Compute TailDrop, HeadDrop, and CompressionDisparity in percentage points.

    Positive CompressionDisparity indicates greater tail degradation than head degradation
    relative to the matched dense baseline.
    """
    tail_drop_pp = (float(dense_tail_acc) - float(compressed_tail_acc)) * 100.0
    head_drop_pp = (float(dense_head_acc) - float(compressed_head_acc)) * 100.0
    disparity_pp = tail_drop_pp - head_drop_pp
    return {
        "tail_drop_pp": tail_drop_pp,
        "head_drop_pp": head_drop_pp,
        "compression_disparity_pp": disparity_pp,
    }
