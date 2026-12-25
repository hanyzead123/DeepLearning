"""Virtual multi-worker synchronous data-parallel gradient compression simulation (Mode B)."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.compression.base import BaseCompressor
from src.compression.gradient_utils import (
    assign_flattened_gradients,
    compute_tail_gradient_from_logits,
    flatten_gradients,
)
from src.compression.msgc import MSGCCompressor
from src.datasets.cifar import IndexedCIFARDataset
from src.datasets.partitioning import partition_indices_iid
from src.utils.reproducibility import make_generator


def build_virtual_worker_loaders(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    train_indices: list[int],
    train_tf: Any,
    num_workers: int,
    batch_size: int,
    seed: int,
    dl_num_workers: int = 0,
) -> tuple[list[DataLoader], list[torch.Generator]]:
    """Create IID worker-local DataLoaders and their isolated RNG generators."""
    worker_splits = partition_indices_iid(train_indices, num_workers=num_workers, seed=seed)
    per_worker_bs = max(1, batch_size // num_workers)
    loaders: list[DataLoader] = []
    generators: list[torch.Generator] = []
    for w_idx, w_indices in enumerate(worker_splits):
        ds = IndexedCIFARDataset(train_images, train_labels, indices=w_indices, transform=train_tf)
        gen = make_generator(seed + 1009 + w_idx, device="cpu")
        generators.append(gen)
        loaders.append(
            DataLoader(
                ds,
                batch_size=per_worker_bs,
                shuffle=True,
                num_workers=dl_num_workers,
                generator=gen,
                pin_memory=False,
            )
        )
    return loaders, generators


def _snapshot_bn_stats(model: nn.Module) -> list[tuple[nn.BatchNorm2d, Any, Any, Any]]:
    snaps = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and m.track_running_stats:
            snaps.append(
                (
                    m,
                    m.running_mean.clone() if m.running_mean is not None else None,
                    m.running_var.clone() if m.running_var is not None else None,
                    m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
                )
            )
    return snaps


def _restore_bn_stats(snaps: list[tuple[nn.BatchNorm2d, Any, Any, Any]]) -> None:
    for m, rm, rv, nb in snaps:
        if rm is not None and m.running_mean is not None:
            m.running_mean.copy_(rm)
        if rv is not None and m.running_var is not None:
            m.running_var.copy_(rv)
        if nb is not None and m.num_batches_tracked is not None:
            m.num_batches_tracked.copy_(nb)


def train_epoch_virtual_workers(
    model: nn.Module,
    worker_loaders: list[DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    compressors: list[BaseCompressor],
    tail_classes: Sequence[int],
    device: torch.device,
    bn_mode: str = "freeze",
    diag_step_indices: set[int] | None = None,
    probe_callback: Callable[[torch.Tensor, torch.Tensor], dict[str, float]] | None = None,
    sync_subtimers: bool = True,
) -> dict[str, Any]:
    """Run one synchronous data-parallel epoch across virtual workers on a single GPU."""
    num_workers = len(worker_loaders)
    if len(compressors) != num_workers:
        raise ValueError("Number of compressors must equal number of virtual workers.")

    model.train()
    if bn_mode == "freeze":
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    iterators = [iter(loader) for loader in worker_loaders]
    min_steps = min(len(loader) for loader in worker_loaders)

    loss_sum = 0.0
    sample_sum = 0
    step_times: list[float] = []
    comp_times: list[float] = []
    decomp_times: list[float] = []
    extra_times: list[float] = []
    grad_l2s: list[float] = []
    err_l2s: list[float] = []
    rel_errs: list[float] = []
    cos_sims: list[float] = []
    res_l2s: list[float] = []
    probe_samples: list[dict[str, float]] = []
    tail_batch_hits = 0
    valid_tail_updates = 0
    worker_steps = 0

    last_selected = None
    last_agg_grad = None
    last_k = 0
    last_dim = 0
    last_is_dense = True
    tail_cls_tensor = (
        torch.as_tensor(list(tail_classes), dtype=torch.long, device=device)
        if tail_classes
        else None
    )

    for step_idx in range(min_steps):
        step_t0 = time.perf_counter()
        worker_batches = [next(it) for it in iterators]
        total_batch_samples = sum(int(b[1].size(0)) for b in worker_batches)

        agg_compressed: torch.Tensor | None = None
        union_selected: list[torch.Tensor] = []
        bn_snap = _snapshot_bn_stats(model) if bn_mode == "snapshot_first" else []

        for w_idx, (inputs, targets) in enumerate(worker_batches):
            if bn_mode == "snapshot_first" and w_idx > 0:
                _restore_bn_stats(bn_snap)

            inputs = inputs.to(device)
            targets = targets.to(device)
            bs = int(targets.size(0))
            weight = float(bs) / float(max(1, total_batch_samples))
            worker_steps += 1
            if tail_cls_tensor is not None and bool(torch.isin(targets, tail_cls_tensor).any().item()):
                tail_batch_hits += 1

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)

            tail_grad = None
            extra_ms = 0.0
            comp = compressors[w_idx]
            if isinstance(comp, MSGCCompressor) and comp.should_update_importance():
                if sync_subtimers and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_ex0 = time.perf_counter()
                tail_grad, _ = compute_tail_gradient_from_logits(
                    model, logits, targets, tail_classes, retain_graph=True
                )
                if sync_subtimers and device.type == "cuda":
                    torch.cuda.synchronize(device)
                extra_ms = (time.perf_counter() - t_ex0) * 1000.0
                if tail_grad is not None:
                    valid_tail_updates += 1

            loss.backward()
            flat_g = flatten_gradients(model)

            if sync_subtimers and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_c0 = time.perf_counter()
            comp_res = comp.compress(
                flat_g, tail_grad=tail_grad, extra_compute_time_ms=extra_ms
            )
            if sync_subtimers and device.type == "cuda":
                torch.cuda.synchronize(device)
            measured_comp_total_ms = (time.perf_counter() - t_c0) * 1000.0

            if agg_compressed is None:
                agg_compressed = comp_res.compressed_grad * weight
            else:
                agg_compressed.add_(comp_res.compressed_grad, alpha=weight)
            union_selected.append(comp_res.selected_indices)

            loss_sum += float(loss.item()) * bs
            sample_sum += bs
            comp_times.append(
                measured_comp_total_ms if sync_subtimers else comp_res.compression_time_ms
            )
            decomp_times.append(comp_res.decompression_time_ms)
            extra_times.append(comp_res.extra_compute_time_ms)
            grad_l2s.append(comp_res.diagnostics["grad_l2_norm"])
            err_l2s.append(comp_res.diagnostics["compression_error_l2"])
            rel_errs.append(comp_res.diagnostics["relative_reconstruction_error"])
            cos_sims.append(comp_res.diagnostics["cosine_similarity"])
            res_l2s.append(comp_res.diagnostics["residual_l2_norm"])
            last_selected = comp_res.selected_indices
            last_k = comp_res.k
            last_dim = comp_res.dim
            last_is_dense = comp_res.is_dense

        assert agg_compressed is not None
        agg_indices = torch.unique(torch.cat(union_selected), sorted=False)

        # Evaluate probe gradient diagnostics at the exact pre-step weights
        if (
            probe_callback is not None
            and diag_step_indices is not None
            and step_idx in diag_step_indices
        ):
            probe_samples.append(probe_callback(agg_indices, agg_compressed))

        optimizer.zero_grad(set_to_none=True)
        assign_flattened_gradients(model, agg_compressed)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        step_times.append((time.perf_counter() - step_t0) * 1000.0)
        last_agg_grad = agg_compressed

    return {
        "train_loss": loss_sum / float(max(1, sample_sum)),
        "steps_in_epoch": int(min_steps),
        "step_duration_ms_mean": float(np.mean(step_times)) if step_times else 0.0,
        "compression_time_ms_mean": float(np.mean(comp_times)) if comp_times else 0.0,
        "decompression_time_ms_mean": float(np.mean(decomp_times)) if decomp_times else 0.0,
        "extra_compute_time_ms_mean": float(np.mean(extra_times)) if extra_times else 0.0,
        "grad_l2_mean": float(np.mean(grad_l2s)) if grad_l2s else 0.0,
        "compression_error_l2_mean": float(np.mean(err_l2s)) if err_l2s else 0.0,
        "relative_error_mean": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "cosine_similarity_mean": float(np.mean(cos_sims)) if cos_sims else 0.0,
        "residual_l2_mean": float(np.mean(res_l2s)) if res_l2s else 0.0,
        "tail_batch_presence_freq": float(tail_batch_hits) / float(max(1, worker_steps)),
        "valid_tail_updates_in_epoch": int(valid_tail_updates),
        "valid_tail_update_freq": float(valid_tail_updates) / float(max(1, worker_steps)),
        "probe_samples": probe_samples,
        "last_selected_indices": last_selected,
        "last_compressed_grad": last_agg_grad,
        "k": last_k,
        "dim": last_dim,
        "is_dense": last_is_dense,
        "actual_nonzero_count": int(torch.count_nonzero(last_agg_grad).item())
        if last_agg_grad is not None
        else 0,
        "uplink_workers": num_workers,
    }
