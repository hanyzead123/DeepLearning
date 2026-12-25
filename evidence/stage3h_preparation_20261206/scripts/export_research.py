"""Automatically assemble and archive the complete research_export.zip evidence package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.aggregation import collect_all_runs
from src.analysis.plotting import generate_all_figures
from src.utils.logging import utc_now_iso


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _copy_tree_filtered(src: Path, dst: Path, ignore_names: set[str] | None = None) -> None:
    if not src.exists():
        return
    ignore_set = ignore_names or {"__pycache__", ".pytest_cache"}
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*ignore_set, "*.pyc", "*.pyo", "*.pt", "*.pth"),
    )


def _ensure_csv_or_empty(src: Path, dst: Path, default_cols: list[str]) -> None:
    if src.exists():
        shutil.copy2(src, dst)
    else:
        pd.DataFrame(columns=default_cols).to_csv(dst, index=False)


def build_research_export(
    workspace_root: str | Path = ".",
    export_dir: str | Path = "research_export",
    zip_path: str | Path = "research_export.zip",
) -> dict[str, Any]:
    """Build research_export/ directory, SHA-256 manifest, and research_export.zip."""
    root = Path(workspace_root).resolve()
    exp = Path(export_dir)
    if not exp.is_absolute():
        exp = root / exp
    if exp.exists():
        # Preserve earlier export directories as evidence, including audit-era analyses.
        import time
        exp = exp.with_name(f"{exp.name}_{time.time_ns()}")
    exp.mkdir(parents=True, exist_ok=True)

    # Export saved evidence without regenerating or overwriting historical pilot analyses.
    statuses = []
    for p in (root / "results/runs").glob("*/status.json"):
        meta = json.loads((p.parent / "metadata.json").read_text()) if (p.parent / "metadata.json").exists() else {}
        if not meta.get("is_smoke_test", False):
            statuses.append(json.loads(p.read_text())["status"])
    agg_summary = {"completed_runs": statuses.count("completed"),
                   "failed_or_incomplete_runs": len(statuses) - statuses.count("completed")}

    # Copy core research documents
    doc_map = {
        "RESEARCH_PLAN.md": "01_RESEARCH_PLAN.md",
        "PROJECT_LOG.md": "02_PROJECT_LOG.md",
        "RELATED_WORK.md": "03_RELATED_WORK.md",
        "EXPERIMENT_PROTOCOL.md": "04_EXPERIMENT_PROTOCOL.md",
        "results/environment_report.json": "05_ENVIRONMENT_REPORT.json",
        "RESULTS_SUMMARY.md": "06_RESULTS_SUMMARY.md",
        "results/aggregated/statistical_analysis.md": "14_STATISTICAL_ANALYSIS.md",
        "PAPER_OUTLINE.md": "18_PAPER_OUTLINE.md",
        "DECISIONS.md": "19_DECISIONS.md",
        "AUDIT_REPORT.md": "AUDIT_REPORT.md",
        "REFERENCES.bib": "REFERENCES.bib",
        "requirements-lock.txt": "requirements-lock.txt",
        "README.md": "README.md",
        "CHANGELOG.md": "CHANGELOG.md",
        "REPRODUCIBILITY.md": "REPRODUCIBILITY.md",
        "STAGE3A_REPORT.md": "STAGE3A_REPORT.md",
        "STAGE3F_IMPLEMENTATION_REPORT.md": "STAGE3F_IMPLEMENTATION_REPORT.md",
        "MANUAL_RUN_STAGE3F.md": "MANUAL_RUN_STAGE3F.md",
        "TUNING_RESULTS.md": "TUNING_RESULTS.md",
        "tuning_results.csv": "tuning_results.csv",
        "CORE_EXPERIMENT_PROPOSAL.md": "CORE_EXPERIMENT_PROPOSAL.md",
    }
    for src_rel, dst_name in doc_map.items():
        _copy_if_exists(root / src_rel, exp / dst_name)

    # Copy aggregated CSVs
    csv_map = {
        "07_ALL_RUNS.csv": (root / "results/aggregated/all_runs.csv", ["run_id"]),
        "08_AGGREGATED_RESULTS.csv": (root / "results/aggregated/aggregated_results.csv", ["method"]),
        "09_PER_CLASS_RESULTS.csv": (root / "results/aggregated/per_class_results.csv", ["run_id", "class_id"]),
        "10_GRADIENT_ANALYSIS.csv": (root / "results/aggregated/gradient_analysis.csv", ["run_id", "epoch"]),
        "11_ABLATION_RESULTS.csv": (root / "results/aggregated/ablation_results.csv", ["run_id"]),
        "12_COMMUNICATION_RESULTS.csv": (root / "results/aggregated/communication_results.csv", ["run_id"]),
        "13_RESOURCE_USAGE.csv": (root / "results/aggregated/resource_usage.csv", ["run_id"]),
        "15_DATASET_STATISTICS.csv": (root / "results/aggregated/dataset_statistics.csv", ["dataset"]),
    }
    for dst_name, (src_p, cols) in csv_map.items():
        _ensure_csv_or_empty(src_p, exp / dst_name, cols)

    # Generate 16_LIMITATIONS.md
    limitations_md = "\n".join(
        [
            "# Methodological and Experimental Limitations",
            "",
            "1. **Simulated Distributed Setting:** All experiments execute on a single physical GPU (RTX 4060 Laptop GPU). "
            "Communication numbers are estimated payloads (`K * (4 + 4) + metadata_bytes`), not measured multi-node network throughput or wall-clock latency.",
            "2. **Benchmark Scale:** Experiments use 32x32 image classification benchmarks (CIFAR-10/100 and exponential long-tailed variants) with ResNet-20/18 rather than large-scale ImageNet or foundation models.",
            "3. **Statistical Power:** Three seeds (`42, 123, 2026`) provide an initial variance estimate but do not guarantee high statistical power for small effect sizes.",
            "4. **MSGC Overhead:** Computing per-batch tail-class gradient importance introduces additional backward compute overhead relative to standard Top-K.",
            "5. **Class Group Definition:** Balanced controls (`IR = 1.0`) partition classes into Head/Medium/Tail purely as arbitrary rank buckets for comparison against long-tailed splits.",
        ]
    )
    (exp / "16_LIMITATIONS.md").write_text(limitations_md + "\n", encoding="utf-8")

    # Generate 17_FAILED_EXPERIMENTS.md
    failed_csv = root / "results/aggregated/failed_runs.csv"
    if failed_csv.exists() and failed_csv.stat().st_size > 0:
        fdf = pd.read_csv(failed_csv)
    else:
        fdf = pd.DataFrame()
    if fdf.empty:
        failed_md = "# Failed and Incomplete Experiments\n\nNo failed or interrupted runs recorded.\n"
    else:
        cols = list(fdf.columns)
        lines = [
            "# Failed and Incomplete Experiments",
            "",
            "| " + " | ".join(str(c) for c in cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for _, r in fdf.iterrows():
            vals = [str(r[c]).replace("\n", " ") for c in cols]
            lines.append("| " + " | ".join(vals) + " |")
        failed_md = "\n".join(lines) + "\n"
    (exp / "17_FAILED_EXPERIMENTS.md").write_text(failed_md, encoding="utf-8")

    # Copy structured folders (excluding raw data, .venv, checkpoints)
    _copy_tree_filtered(root / "configs", exp / "configs")
    _copy_tree_filtered(root / "src", exp / "source_code/src")
    _copy_tree_filtered(root / "scripts", exp / "source_code/scripts")
    _copy_tree_filtered(root / "tests", exp / "source_code/tests")
    _copy_tree_filtered(root / "results/figures", exp / "figures")
    _copy_tree_filtered(root / "results/tables", exp / "tables")
    _copy_tree_filtered(root / "logs", exp / "logs")
    _copy_tree_filtered(root / "evidence", exp / "evidence")
    _copy_tree_filtered(root / "results/runs", exp / "raw_runs")
    shutil.copytree(root / "checkpoints", exp / "checkpoints", dirs_exist_ok=True)
    _copy_tree_filtered(root / "results/stage3a", exp / "stage3a")
    _copy_tree_filtered(root / "results/stage3f", exp / "stage3f")
    _copy_tree_filtered(root / "results/aggregated/validation_only", exp / "validation_only/aggregated")
    _copy_tree_filtered(root / "results/tables/validation_only", exp / "validation_only/tables")
    _copy_tree_filtered(root / "data/manifests", exp / "manifests/dataset_manifests")
    for mf in (root / "results/aggregated").glob("*_manifest.json"):
        _copy_if_exists(mf, exp / "manifests" / mf.name)

    # Read experiment statuses for 00_START_HERE.md
    all_runs_df = pd.read_csv(exp / "07_ALL_RUNS.csv") if (exp / "07_ALL_RUNS.csv").exists() else pd.DataFrame()
    planned_suites = []
    for m_file in sorted((exp / "manifests").glob("*_manifest.json")):
        m_data = json.loads(m_file.read_text(encoding="utf-8"))
        planned_suites.append((m_file.name, m_data.get("total_runs", 0)))

    completed_by_stage = (
        all_runs_df.groupby("stage")["run_id"].count().to_dict()
        if not all_runs_df.empty and "stage" in all_runs_df.columns
        else {}
    )

    start_lines = [
        "# MSGC Research Export Package — Start Here",
        "",
        f"**Export Generated (UTC):** {utc_now_iso()}",
        "",
        "## 1. Research Objective",
        "Investigate whether conventional gradient compression (Top-K, Random-K, and Error Feedback) "
        "disproportionately degrades minority-class (tail) performance under class imbalance, and evaluate "
        "whether Minority-Sensitive Gradient Compression (MSGC) preserves minority-class accuracy and gradient "
        "signal at matched sparse coordinate budgets.",
        "",
        "## 2. Planned vs. Completed Experiments",
        f"- **Completed non-smoke research runs:** {agg_summary['completed_runs']}",
        f"- **Failed or incomplete runs:** {agg_summary['failed_or_incomplete_runs']}",
        f"- **Completed runs by stage:** `{json.dumps(completed_by_stage)}`",
        "",
        "### Suite Manifests Included",
    ]
    if planned_suites:
        for name, cnt in planned_suites:
            start_lines.append(f"- `{name}`: {cnt} planned runs")
    else:
        start_lines.append("- No suite manifests generated yet.")

    start_lines.extend(
        [
            "",
            "## 3. Package Organization",
            "- `01`–`06`, `14`, `16`–`19`: Research plan, project log, literature review, protocol, environment report, results summary, statistical analysis, limitations, failed runs, paper outline, and decisions.",
            "- `07`–`13`, `15`: Aggregated CSV datasets ready for statistical and visual analysis.",
            "- `configs/`, `source_code/`, `figures/`, `tables/`, `logs/`, `manifests/`: Full reproducible experimental artifacts.",
            "",
            "## 4. Readiness & Next Questions",
            "- Only completed runs are included in `07_ALL_RUNS.csv` and `08_AGGREGATED_RESULTS.csv`.",
            "- Inspect `17_FAILED_EXPERIMENTS.md` and `logs/errors.log` for any incomplete or failed runs.",
            "- Check `06_RESULTS_SUMMARY.md` and `14_STATISTICAL_ANALYSIS.md` for which hypotheses (H1–H5) currently have empirical support.",
        ]
    )
    (exp / "00_START_HERE.md").write_text("\n".join(start_lines) + "\n", encoding="utf-8")

    # Build SHA-256 export manifest over all files inside research_export/
    manifest_records: list[dict[str, Any]] = []
    for file_path in sorted(exp.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(exp).as_posix()
            manifest_records.append(
                {
                    "path": rel,
                    "size_bytes": file_path.stat().st_size,
                    "sha256": _sha256_file(file_path),
                }
            )
    exp_manifest_path = exp / "manifests/export_manifest.json"
    exp_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    exp_manifest_path.write_text(
        json.dumps(
            {
                "generated_at_utc": utc_now_iso(),
                "total_files": len(manifest_records),
                "files": manifest_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Create research_export.zip
    zip_out = Path(zip_path)
    if not zip_out.is_absolute():
        zip_out = root / zip_out
    if zip_out.exists():
        import time
        shutil.copy2(zip_out, zip_out.with_name(f"{zip_out.stem}_{time.time_ns()}.zip"))
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(exp.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(exp).as_posix())

    return {
        "export_dir": str(exp),
        "zip_path": str(zip_out),
        "zip_size_bytes": zip_out.stat().st_size,
        "exported_file_count": len(manifest_records) + 1,
        "completed_runs": agg_summary["completed_runs"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build research_export directory and research_export.zip.")
    parser.add_argument("--export-dir", default="research_export")
    parser.add_argument("--zip-path", default="research_export.zip")
    args = parser.parse_args()

    res = build_research_export(".", export_dir=args.export_dir, zip_path=args.zip_path)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
