"""Environment verification and hardware/software diagnostic utilities."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def get_nvidia_smi_info() -> dict[str, Any]:
    """Query nvidia-smi for driver version, GPU name, and memory details."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "memory_total_mib": float(parts[2]),
                        "memory_free_mib": float(parts[3]),
                    }
                )
        return {"available": True, "gpus": gpus, "raw": out}
    except Exception as exc:
        return {"available": False, "error": str(exc), "gpus": []}


def run_pip_check(python_executable: str) -> dict[str, Any]:
    """Run `pip check` and capture any dependency conflicts."""
    try:
        proc = subprocess.run(
            [python_executable, "-m", "pip", "check"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"passed": False, "error": str(exc)}


def get_installed_packages() -> dict[str, str]:
    """Return a sorted dictionary of installed distribution names and versions."""
    pkgs: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") or dist.name
        if name:
            pkgs[name] = dist.version
    return dict(sorted(pkgs.items(), key=lambda kv: kv[0].lower()))


def verify_cuda_operations() -> dict[str, Any]:
    """Verify actual CUDA tensor operations and a forward/backward pass on GPU."""
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "tensor_op_passed": False,
            "forward_backward_passed": False,
            "error": "torch.cuda.is_available() returned False.",
        }

    device = torch.device("cuda:0")
    try:
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        a = torch.randn(256, 256, device=device, dtype=torch.float32)
        b = torch.randn(256, 256, device=device, dtype=torch.float32)
        c = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        tensor_ok = bool(torch.isfinite(c).all().item())

        model = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        ).to(device)
        x = torch.randn(8, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (8,), device=device)
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        torch.cuda.synchronize(device)

        grad_finite = all(
            p.grad is not None and bool(torch.isfinite(p.grad).all().item())
            for p in model.parameters()
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
        return {
            "cuda_available": True,
            "tensor_op_passed": tensor_ok,
            "forward_backward_passed": bool(grad_finite and torch.isfinite(loss).item()),
            "test_loss": float(loss.item()),
            "elapsed_ms": round(elapsed_ms, 3),
            "peak_memory_allocated_mb": round(peak_alloc_mb, 3),
            "peak_memory_reserved_mb": round(peak_reserved_mb, 3),
        }
    except Exception as exc:
        return {
            "cuda_available": True,
            "tensor_op_passed": False,
            "forward_backward_passed": False,
            "error": repr(exc),
        }


def collect_environment_report(
    workspace_root: str | Path = ".",
    output_path: str | Path = "results/environment_report.json",
    require_cuda: bool = True,
) -> dict[str, Any]:
    """Collect full environment diagnostics and save to JSON."""
    root = Path(workspace_root).resolve()
    disk = shutil.disk_usage(root)

    cuda_available = torch.cuda.is_available()
    device_props = None
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        device_props = {
            "name": props.name,
            "major": props.major,
            "minor": props.minor,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": int(props.total_memory),
            "total_memory_gb": round(props.total_memory / (1024**3), 3),
            "multi_processor_count": int(props.multi_processor_count),
        }

    cuda_ops = verify_cuda_operations()
    pip_check = run_pip_check(sys.executable)
    nvidia_smi = get_nvidia_smi_info()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "architecture": platform.architecture()[0],
            "machine": platform.machine(),
            "executable": sys.executable,
            "in_virtualenv": sys.prefix != sys.base_prefix,
            "prefix": sys.prefix,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "pytorch": {
            "version": torch.__version__,
            "cuda_compiled_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None,
            "cuda_available": cuda_available,
            "device_count": torch.cuda.device_count() if cuda_available else 0,
            "device_0": device_props,
        },
        "nvidia_smi": nvidia_smi,
        "cuda_verification": cuda_ops,
        "disk": {
            "path": str(root),
            "total_gb": round(disk.total / (1024**3), 3),
            "used_gb": round(disk.used / (1024**3), 3),
            "free_gb": round(disk.free / (1024**3), 3),
        },
        "pip_check": pip_check,
        "installed_packages": get_installed_packages(),
    }

    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = root / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if require_cuda and (
        not cuda_available
        or not cuda_ops.get("tensor_op_passed", False)
        or not cuda_ops.get("forward_backward_passed", False)
    ):
        raise RuntimeError(
            "CUDA verification failed. Inspect results/environment_report.json for diagnostics. "
            "Experiments must not silently fall back to CPU."
        )

    return report
