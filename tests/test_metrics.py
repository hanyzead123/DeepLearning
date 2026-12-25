"""Tests for classification metrics, group accuracy definition, CompressionDisparity, and gradient energy retention."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.gradient_analysis import compute_energy_retention
from src.analysis.metrics import compute_classification_metrics, compute_compression_disparity


def test_group_accuracy_is_arithmetic_mean_not_pooled():
    # Class 0 (head): 10 samples, 10 correct -> 1.0
    # Class 1 (head): 2 samples, 0 correct -> 0.0
    # Arithmetic mean = 0.5, whereas pooled = 10/12 = 0.8333
    # Class 2 (tail): 4 samples, 2 correct -> 0.5
    y_true = np.array([0] * 10 + [1] * 2 + [2] * 4)
    y_pred = np.array([0] * 10 + [0] * 2 + [2] * 2 + [0] * 2)
    groups = {"head": [0, 1], "medium": [], "tail": [2]}

    m = compute_classification_metrics(y_true, y_pred, num_classes=3, group_classes=groups)
    assert m["head_accuracy"] == pytest.approx(0.5)
    assert m["tail_accuracy"] == pytest.approx(0.5)
    assert m["worst_class_accuracy"] == pytest.approx(0.0)
    assert m["overall_accuracy"] == pytest.approx(12.0 / 16.0)
    assert m["head_tail_gap_pp"] == pytest.approx(0.0)


def test_compression_disparity_sign_and_units():
    # Dense: Head=90%, Tail=60%. Compressed: Head=88% (drop 2pp), Tail=50% (drop 10pp)
    # CompressionDisparity = 10 - 2 = +8.0 pp
    d = compute_compression_disparity(0.90, 0.60, 0.88, 0.50)
    assert d["head_drop_pp"] == pytest.approx(2.0)
    assert d["tail_drop_pp"] == pytest.approx(10.0)
    assert d["compression_disparity_pp"] == pytest.approx(8.0)


def test_energy_retention_formula():
    h = torch.tensor([3.0, 4.0, 0.0, 0.0])  # ||h||^2 = 25
    idx = torch.tensor([0])  # ||M*h||^2 = 9
    ret = compute_energy_retention(h, idx, eps=1e-12)
    assert ret == pytest.approx(9.0 / 25.0)
