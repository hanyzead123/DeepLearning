"""Aggregate completed experimental runs into CSV summaries and CSV/Markdown/LaTeX tables."""

from __future__ import annotations

import argparse
import json

from src.analysis.aggregation import collect_all_runs


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate MSGC experimental results.")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--aggregated-dir", default="results/aggregated")
    parser.add_argument("--tables-dir", default="results/tables")
    parser.add_argument("--stage", default=None, help="Optional stage filter (e.g., pilot, core_validation).")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke test runs (not recommended for paper).")
    args = parser.parse_args()

    summary = collect_all_runs(
        runs_dir=args.runs_dir,
        manifests_dir=args.manifests_dir,
        aggregated_dir=args.aggregated_dir,
        tables_dir=args.tables_dir,
        include_smoke=args.include_smoke,
        stage_filter=args.stage,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
