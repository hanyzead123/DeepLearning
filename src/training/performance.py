"""Optional Stage 3G scratch workspace; never changes model/compressor state."""
from __future__ import annotations

import torch


def execution_path(training):
    path = training.get("execution_path", "reference")
    if path not in {"reference", "optimized"}:
        raise ValueError(f"Unknown execution_path: {path}")
    # These paths deliberately do not implement trajectory-changing accelerators.
    for option in ("amp", "torch_compile", "gpu_resident_data", "gpu_augmentation"):
        if training.get(option, False):
            raise ValueError(f"{option} is outside the Stage 3G conservative execution paths")
    return path


class GradientWorkspace:
    """Reusable FP32 cat output with cached canonical parameters and copy views.

    Scratch only: rebuild after loading checkpoints. Callers must consume flatten()
    before its next call; the returned buffer is overwritten on the next flatten().
    No parameter .grad is aliased to this buffer.
    """

    def __init__(self, model):
        self.params = tuple(p for p in model.parameters() if p.requires_grad)
        if not self.params or any(p.dtype != torch.float32 for p in self.params):
            raise ValueError("Workspace requires nonempty FP32 trainable parameters")
        self.device = self.params[0].device
        if any(p.device != self.device for p in self.params):
            raise ValueError("Workspace requires one device")
        self.sizes = tuple(p.numel() for p in self.params)
        self.flat = torch.empty(sum(self.sizes), dtype=torch.float32, device=self.device)
        self.zero_parts = {}  # Only allocate missing-gradient zeros if actually needed.
        self.offsets = []
        offset = 0
        for size in self.sizes:
            self.offsets.append((offset, offset + size))
            offset += size

    def flatten(self):
        parts = []
        for index, p in enumerate(self.params):
            if p.grad is None:
                if index not in self.zero_parts:
                    self.zero_parts[index] = torch.zeros(self.sizes[index], dtype=torch.float32, device=self.device)
                parts.append(self.zero_parts[index])
            else:
                parts.append(p.grad.detach().reshape(-1).to(torch.float32))
        torch.cat(parts, dim=0, out=self.flat)
        if not torch.isfinite(self.flat).all():
            raise FloatingPointError("Non-finite values detected in model gradients before compression.")
        return self.flat

    def assign(self, gradient):
        if gradient.ndim != 1 or gradient.numel() != self.flat.numel():
            raise ValueError("Gradient size mismatch")
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite values detected in reconstructed gradient.")
        for p, (start, stop) in zip(self.params, self.offsets):
            chunk = gradient[start:stop].view_as(p).to(dtype=p.dtype, device=p.device)
            if p.grad is None:
                p.grad = chunk.clone()
            else:
                p.grad.copy_(chunk)
