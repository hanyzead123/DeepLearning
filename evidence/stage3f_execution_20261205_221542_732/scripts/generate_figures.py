"""Generate publication-quality figures (PNG 300 DPI, PDF, SVG) and underlying CSV data."""

from __future__ import annotations

import argparse
import json

from src.analysis.plotting import generate_all_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MSGC research figures.")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--aggregated-dir", default="results/aggregated")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--figures-dir", default="results/figures")
    parser.add_argument("--stage", default=None, help="Optional stage filter (e.g., pilot, core_validation).")
    args = parser.parse_args()

    files = generate_all_figures(
        runs_dir=args.runs_dir,
        aggregated_dir=args.aggregated_dir,
        manifests_dir=args.manifests_dir,
        figures_dir=args.figures_dir,
        stage_filter=args.stage,
    )
    print(json.dumps({"generated_file_count": len(files), "figures_dir": args.figures_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
