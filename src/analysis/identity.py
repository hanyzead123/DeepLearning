"""Experimental units and compatible comparator contexts (independent of metrics)."""
from __future__ import annotations

CONTEXT_FIELDS = [
    "execution_path", "stage", "dataset", "imbalance_ratio", "manifest_id", "manifest_sha256",
    "model", "norm_type", "epochs", "lr", "loss_type", "loss_weight_power",
    "batch_size", "momentum", "weight_decay", "num_virtual_workers", "bn_mode",
    "validation_only", "source_sha256", "code_version",
    "loader_num_workers", "pin_memory", "non_blocking",
    "matmul_allow_tf32", "cudnn_allow_tf32",
]
METHOD_FIELDS = [
    "method", "retention_ratio", "randomk_scale_mode", "alpha", "beta",
    "use_error_feedback", "norm_mode", "update_freq", "msgc_variant",
]


def assert_unique_units(df):
    """Repeated attempts with the same seed/config are not independent samples."""
    if df.empty:
        return
    keys = [k for k in CONTEXT_FIELDS + METHOD_FIELDS + ["seed"] if k in df]
    if df.duplicated(subset=keys).any():
        ids = df.loc[df.duplicated(subset=keys, keep=False), "run_id"].tolist()
        raise ValueError(f"Duplicate experimental units: {ids}")


def compatible(a, b, fields):
    import pandas as pd
    return all((pd.isna(a[k]) and pd.isna(b[k])) or a[k] == b[k] for k in fields)
