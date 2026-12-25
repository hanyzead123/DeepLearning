"""Communication payload accounting for dense and sparse gradient transmission."""

from __future__ import annotations

from typing import Any


def estimate_communication_payload(
    dim: int,
    selected_count: int,
    actual_nonzero_count: int | None = None,
    value_bytes: int = 4,
    index_bytes: int = 4,
    metadata_bytes: int = 16,
    is_dense: bool = False,
    num_workers: int = 1,
    total_steps: int | None = None,
) -> dict[str, Any]:
    """Estimate transmitted payload bytes for dense FP32 vs. sparse (value + uint32 index) format.

    Distinguishes coordinate retention ratio (K / d) from byte-level compression factor
    and labels all outputs explicitly as estimated payloads rather than measured network traffic.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    dense_bytes = int(dim) * int(value_bytes)
    if is_dense:
        transmitted_bytes = dense_bytes
        index_repr = "none (dense)"
        meta_bytes_used = 0
    else:
        transmitted_bytes = int(selected_count) * (int(value_bytes) + int(index_bytes)) + int(
            metadata_bytes
        )
        index_repr = "uint32"
        meta_bytes_used = int(metadata_bytes)

    compression_factor = float(dense_bytes) / float(max(1, transmitted_bytes))
    retention_ratio = float(selected_count) / float(dim)
    sparsity = 1.0 - retention_ratio
    agg_bytes_per_step = int(transmitted_bytes) * int(num_workers)
    cumulative_bytes = (
        int(agg_bytes_per_step) * int(total_steps) if total_steps is not None else None
    )
    return {
        "gradient_dim": int(dim),
        "selected_count": int(selected_count),
        "actual_nonzero_count": int(
            selected_count if actual_nonzero_count is None else actual_nonzero_count
        ),
        "retention_ratio": retention_ratio,
        "sparsity": sparsity,
        "value_representation": f"float{value_bytes * 8}",
        "index_representation": index_repr,
        "metadata_bytes": meta_bytes_used,
        "dense_reference_bytes": dense_bytes,
        "estimated_transmitted_bytes": int(transmitted_bytes),
        "estimated_aggregate_bytes_per_step": agg_bytes_per_step,
        "cumulative_estimated_bytes": cumulative_bytes,
        "estimated_compression_factor": compression_factor,
        "metric_scope": "estimated_communication_payload_not_measured_network",
    }
