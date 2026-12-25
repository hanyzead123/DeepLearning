"""Tests for SimpleCNN, CIFAR ResNet-20, and CIFAR-adapted ResNet-18."""

from __future__ import annotations

import torch

from src.models.registry import build_model, count_trainable_parameters, get_parameter_metadata


def test_model_output_shapes_and_parameter_counts():
    x = torch.randn(4, 3, 32, 32)
    for model_name in ("simple_cnn", "resnet20", "resnet18"):
        for num_classes in (10, 100):
            m = build_model(model_name, num_classes=num_classes)
            y = m(x)
            assert y.shape == (4, num_classes)
            total = count_trainable_parameters(m)
            meta = get_parameter_metadata(m)
            assert total > 0
            assert meta[-1]["end"] == total


def test_groupnorm_models_forward_backward():
    x = torch.randn(2, 3, 32, 32)
    y = torch.tensor([0, 1])
    for model_name in ("simple_cnn", "resnet20", "resnet18"):
        m = build_model(model_name, num_classes=10, norm_type="groupnorm")
        logits = m(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
