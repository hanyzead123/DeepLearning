"""Batch experiment runner with manifest tracking, sequential GPU execution, and --resume."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from src.training.trainer import CODE_VERSION, run_single_experiment
from src.utils.config import deep_merge, load_config_with_defaults
from src.utils.logging import utc_now_iso
from src.utils.reproducibility import compute_config_hash, get_source_hash, validate_existing_run

UNCOMPRESSED_METHODS = {"dense", "b0", "weighted_ce", "b5"}


def _loss_for_method(method: str, base_loss: str) -> str:
    if method.lower() in {"weighted_ce", "b5", "weighted_topk_ef", "b6"}:
        return "weighted_ce"
    return base_loss


def expand_experiment_suite(suite_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a suite YAML (matrix, runs, or ablation_cases) into concrete run specs."""
    stage = suite_cfg.get("experiment", {}).get("stage", "suite")
    base_cfg = {
        k: v
        for k, v in suite_cfg.items()
        if k not in {"matrix", "runs", "ablation_cases", "seeds"}
    }
    specs: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}

    def _add_spec(
        ds_dict: dict[str, Any],
        mdl_dict: dict[str, Any],
        method: str,
        ret: float,
        seed: int,
        msgc_override: dict[str, Any] | None = None,
        num_workers: int = 1,
        bn_mode: str = "freeze",
        lr_override: float | None = None,
        tag: str | None = None,
    ) -> None:
        is_dense = method.lower() in UNCOMPRESSED_METHODS
        eff_ret = 1.0 if is_dense else float(ret)
        cfg = copy.deepcopy(base_cfg)
        cfg["dataset"] = deep_merge(cfg["dataset"], ds_dict)
        cfg["model"] = deep_merge(cfg["model"], mdl_dict)
        cfg["compression"]["method"] = method
        cfg["compression"]["retention_ratio"] = eff_ret
        if msgc_override:
            cfg["compression"]["msgc"] = deep_merge(cfg["compression"].get("msgc", {}), msgc_override)
        cfg["training"]["seed"] = int(seed)
        if lr_override is not None:
            cfg["training"]["lr"] = float(lr_override)
        cfg["training"]["loss_type"] = _loss_for_method(
            method, cfg["training"].get("loss_type", "cross_entropy")
        )
        cfg.setdefault("distributed", {})
        cfg["distributed"]["num_workers"] = int(num_workers)
        cfg["distributed"]["bn_mode"] = bn_mode

        ir = cfg["dataset"]["imbalance_ratio"]
        ir_str = str(int(ir)) if float(ir).is_integer() else str(ir)
        bal_sz = cfg["dataset"].get("balanced_total_size")
        size_tag = f"_n{int(bal_sz)}" if bal_sz is not None else ""
        perm_tag = f"_perm{cfg['dataset'].get('permute_seed', 42)}" if cfg["dataset"].get("permute_classes") else ""
        wk_tag = f"_w{num_workers}" if int(num_workers) > 1 else ""
        lr_tag = f"_lr{float(lr_override):g}" if lr_override is not None else ""
        label = tag.format(ret=eff_ret, lr=lr_override) if tag else f"{method}_r{eff_ret:g}{lr_tag}"
        stage_prefix = (
            "smoke_"
            if stage == "smoke_test"
            else (
                f"{stage}_"
                if stage.startswith(("stage3b", "stage3f", "stage3g")) or stage in {"pilot", "core_validation", "ablation", "distributed", "lr_tuning"}
                else ""
            )
        )
        run_id = (
            f"{stage_prefix}{cfg['dataset']['name']}_ir{ir_str}{size_tag}{perm_tag}_"
            f"{cfg['model']['name']}_{label}{wk_tag}_s{seed}"
        )

        if run_id in seen_ids:
            if seen_ids[run_id] != compute_config_hash(cfg):
                raise ValueError(f"Run ID collision between incompatible configurations: {run_id}")
            return
        seen_ids[run_id] = compute_config_hash(cfg)
        specs.append({"run_id": run_id, "config": cfg})

    if "matrix" in suite_cfg:
        m = suite_cfg["matrix"]
        lrs = m.get("lrs", [None])
        for ds in m["datasets"]:
            for mdl in m["models"]:
                mdl_d = mdl if isinstance(mdl, dict) else {"name": mdl}
                for method in m["methods"]:
                    rets = [1.0] if method.lower() in UNCOMPRESSED_METHODS else m["retention_ratios"]
                    workers_list = m.get("virtual_workers", [1])
                    bn_mode = m.get("bn_mode", "freeze")
                    for ret in rets:
                        for wk in workers_list:
                            for lr_val in lrs:
                                for seed in m["seeds"]:
                                    _add_spec(
                                        ds,
                                        mdl_d,
                                        method,
                                        ret,
                                        seed,
                                        num_workers=wk,
                                        bn_mode=bn_mode,
                                        lr_override=lr_val,
                                    )

    if "runs" in suite_cfg:
        for block in suite_cfg["runs"]:
            ds = block["dataset"]
            mdl_d = block["model"] if isinstance(block["model"], dict) else {"name": block["model"]}
            lrs = block.get("lrs", [None])
            for method in block["methods"]:
                rets = [1.0] if method.lower() in UNCOMPRESSED_METHODS else block["retention_ratios"]
                for ret in rets:
                    for lr_val in lrs:
                        for seed in block["seeds"]:
                            _add_spec(ds, mdl_d, method, ret, seed, lr_override=lr_val,
                                      msgc_override=block.get("msgc"), tag=block.get("tag"))

    if "ablation_cases" in suite_cfg:
        ds = suite_cfg["dataset"]
        mdl_d = suite_cfg["model"] if isinstance(suite_cfg["model"], dict) else {"name": suite_cfg["model"]}
        for case in suite_cfg["ablation_cases"]:
            for seed in suite_cfg["seeds"]:
                _add_spec(
                    ds,
                    mdl_d,
                    case["method"],
                    case["retention_ratio"],
                    seed,
                    msgc_override=case.get("msgc"),
                    tag=case.get("tag"),
                )

    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a configured suite of MSGC experiments sequentially.")
    parser.add_argument("--config", required=True, help="Path to suite YAML config.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted or incomplete runs.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry runs that previously failed.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop suite immediately if any run fails.")
    parser.add_argument("--dry-run", action="store_true", help="Generate experiment manifest without training.")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional limit on number of runs to execute.")
    args = parser.parse_args()

    suite_cfg = load_config_with_defaults(args.config)
    specs = expand_experiment_suite(suite_cfg)

    manifest_out = Path(
        suite_cfg.get("experiment", {}).get(
            "manifest_out", f"results/aggregated/{Path(args.config).stem}_manifest.json"
        )
    )
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    results_dir = Path(suite_cfg.get("output", {}).get("results_dir", "results/runs"))

    def _refresh_manifest(entries: list[dict[str, Any]]) -> None:
        manifest_out.write_text(
            json.dumps(
                {
                    "config_path": args.config,
                    "code_version": CODE_VERSION,
                    "generated_at_utc": utc_now_iso(),
                    "total_runs": len(entries),
                    "runs": entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    manifest_entries: list[dict[str, Any]] = []
    for sp in specs:
        rid = sp["run_id"]
        if args.retry_failed:
            old_path = results_dir / rid / "status.json"
            if old_path.exists() and json.loads(old_path.read_text())["status"] == "failed":
                attempt = 2
                while (results_dir / f"{rid}_attempt{attempt}").exists():
                    attempt += 1
                rid = f"{rid}_attempt{attempt}"
                sp["run_id"] = rid
        status_p = results_dir / rid / "status.json"
        st = "pending"
        if status_p.exists():
            st = json.loads(status_p.read_text(encoding="utf-8")).get("status", "pending")
        c = sp["config"]
        validate_existing_run(results_dir / rid, c, get_source_hash())
        manifest_entries.append(
            {
                "run_id": rid,
                "code_version": CODE_VERSION,
                "config_hash": compute_config_hash(c),
                "source_sha256": get_source_hash(),
                "dataset": c["dataset"]["name"],
                "imbalance_ratio": c["dataset"]["imbalance_ratio"],
                "model": c["model"]["name"],
                "method": c["compression"]["method"],
                "execution_path": c["training"].get("execution_path", "reference"),
                "msgc_config": c["compression"].get("msgc") if "msgc" in c["compression"]["method"] else None,
                "retention_ratio": c["compression"]["retention_ratio"],
                "lr": c["training"]["lr"],
                "epochs": c["training"]["epochs"],
                "seed": c["training"]["seed"],
                "status": st,
            }
        )
    _refresh_manifest(manifest_entries)

    print(f"Experiment manifest ({len(specs)} runs) written to: {manifest_out}")
    if args.dry_run:
        return 0

    executed = 0
    for idx, sp in enumerate(specs):
        if args.max_runs is not None and executed >= args.max_runs:
            break
        rid = sp["run_id"]
        current_status = manifest_entries[idx]["status"]
        if current_status == "completed":
            print(f"[{idx+1}/{len(specs)}] Skipping already completed run: {rid}")
            continue
        if current_status == "failed" and not args.retry_failed:
            print(f"[{idx+1}/{len(specs)}] Skipping previously failed run (use --retry-failed to rerun): {rid}")
            continue

        print(f"[{idx+1}/{len(specs)}] Running {rid} (resume={args.resume})...")
        manifest_entries[idx]["status"] = "running"
        _refresh_manifest(manifest_entries)

        try:
            res = run_single_experiment(sp["config"], run_id=rid, resume=args.resume)
            manifest_entries[idx]["status"] = res.get("status", "completed")
            if "status" not in res:
                manifest_entries[idx]["status"] = "completed"
            if res.get("status") == "interrupted":
                _refresh_manifest(manifest_entries)
                return 130
        except Exception as exc:
            manifest_entries[idx]["status"] = "failed"
            manifest_entries[idx]["error"] = repr(exc)
            _refresh_manifest(manifest_entries)
            print(f"[{idx+1}/{len(specs)}] Run {rid} FAILED: {exc}")
            if args.fail_fast:
                raise
        _refresh_manifest(manifest_entries)
        executed += 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
