"""Strict Stage 3G comparisons. Timing/identity differences are handled by callers."""
from __future__ import annotations

import math
import numpy as np
import torch


def assert_exact(a, b, location="state"):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.cpu(), b.cpu()):
            raise AssertionError(f"{location}: tensor mismatch")
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or not np.array_equal(a, b):
            raise AssertionError(f"{location}: array mismatch")
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise AssertionError(f"{location}: dictionary keys mismatch")
        for key in a:
            assert_exact(a[key], b[key], f"{location}.{key}")
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError(f"{location}: sequence mismatch")
        for index, (x, y) in enumerate(zip(a, b)):
            assert_exact(x, y, f"{location}[{index}]")
    elif isinstance(a, float) and (not math.isfinite(a) or not math.isfinite(float(b))):
        raise AssertionError(f"{location}: non-finite scalar")
    elif a != b:
        raise AssertionError(f"{location}: {a!r} != {b!r}")
