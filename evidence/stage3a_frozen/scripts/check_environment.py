"""Command-line entry point to verify environment and GPU execution."""

from __future__ import annotations

import argparse
import json
import sys

from src.utils.environment import collect_environment_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python, PyTorch, CUDA, and GPU health.")
    parser.add_argument(
        "--output",
        default="results/environment_report.json",
        help="Path to save the JSON environment report.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Do not fail if CUDA is unavailable (for diagnostics only).",
    )
    args = parser.parse_args()

    try:
        report = collect_environment_report(
            workspace_root=".",
            output_path=args.output,
            require_cuda=not args.allow_cpu,
        )
    except Exception as exc:
        print(f"[ERROR] Environment verification failed: {exc}", file=sys.stderr)
        return 1

    pt = report["pytorch"]
    gpu = pt.get("device_0") or {}
    cv = report["cuda_verification"]
    print("=== MSGC Environment Verification ===")
    print(f"Python:           {report['python']['version']} ({report['python']['architecture']})")
    print(f"PyTorch:          {pt['version']} (CUDA {pt['cuda_compiled_version']})")
    print(f"CUDA available:   {pt['cuda_available']}")
    if gpu:
        print(
            f"GPU:              {gpu['name']} | CC {gpu['compute_capability']} | "
            f"{gpu['total_memory_gb']} GB VRAM"
        )
    print(
        f"GPU forward/back: {cv.get('forward_backward_passed')} "
        f"(loss={cv.get('test_loss')}, {cv.get('elapsed_ms')} ms)"
    )
    print(f"pip check passed: {report['pip_check'].get('passed')}")
    print(f"Disk free:        {report['disk']['free_gb']} GB")
    print(f"Report saved to:  {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
