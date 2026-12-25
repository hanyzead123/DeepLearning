"""Model evaluation loop producing classification metrics and per-sample predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.analysis.metrics import compute_classification_metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    group_classes: dict[str, list[int]],
    collect_predictions: bool = False,
) -> dict[str, Any]:
    """Evaluate a model on a validation or test DataLoader."""
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    prediction_rows: list[dict[str, Any]] = []

    for batch in loader:
        if len(batch) == 3:
            inputs, targets, sample_ids = batch
        else:
            inputs, targets = batch
            sample_ids = None

        async_copy = bool(loader.pin_memory) and device.type == "cuda"
        inputs = inputs.to(device, non_blocking=async_copy)
        targets = targets.to(device, non_blocking=async_copy)
        logits = model(inputs)
        loss = criterion(logits, targets)

        bs = int(targets.size(0))
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs = F.softmax(logits, dim=1)
        confidences, preds = torch.max(probs, dim=1)

        t_np = targets.detach().cpu().numpy()
        p_np = preds.detach().cpu().numpy()
        c_np = confidences.detach().cpu().numpy()
        all_targets.append(t_np)
        all_preds.append(p_np)

        if collect_predictions:
            for idx in range(bs):
                sid = sample_ids[idx] if sample_ids is not None else f"idx_{total_samples - bs + idx}"
                prediction_rows.append(
                    {
                        "sample_id": str(sid),
                        "true_label": int(t_np[idx]),
                        "pred_label": int(p_np[idx]),
                        "confidence": round(float(c_np[idx]), 6),
                        "correct": int(t_np[idx] == p_np[idx]),
                    }
                )

    if was_training:
        model.train()

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=num_classes,
        group_classes=group_classes,
    )
    metrics["loss"] = total_loss / float(max(1, total_samples))
    metrics["num_samples"] = int(total_samples)
    if collect_predictions:
        metrics["predictions"] = prediction_rows
    return metrics
