"""Run a single training experiment from a YAML config or CLI overrides."""

from __future__ import annotations

import argparse
import json

from src.training.trainer import run_single_experiment
from src.utils.config import load_config_with_defaults


def build_default_run_id(cfg: dict) -> str:
    ds = cfg["dataset"]["name"]
    ir = cfg["dataset"]["imbalance_ratio"]
    ir_str = str(int(ir)) if float(ir).is_integer() else str(ir)
    mdl = cfg["model"]["name"]
    mth = cfg["compression"]["method"]
    ret = cfg["compression"]["retention_ratio"]
    seed = cfg["training"]["seed"]
    wk = cfg.get("distributed", {}).get("num_workers", 1)
    wk_tag = f"_w{wk}" if int(wk) > 1 else ""
    return f"{ds}_ir{ir_str}_{mdl}_{mth}_r{ret:g}{wk_tag}_s{seed}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single MSGC/baseline experiment.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--run-id", default=None, help="Explicit unique run ID.")
    parser.add_argument("--method", default=None, help="Override compression method.")
    parser.add_argument("--retention", type=float, default=None, help="Override retention ratio.")
    parser.add_argument("--dataset", default=None, help="Override dataset (cifar10/cifar100).")
    parser.add_argument("--ir", type=float, default=None, help="Override imbalance ratio.")
    parser.add_argument("--model", default=None, help="Override model (simple_cnn/resnet20/resnet18).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--alpha", type=float, default=None, help="Override MSGC alpha.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present.")
    parser.add_argument("--validation-only", action="store_true", help="Evaluate validation only; never evaluate official test data.")
    args = parser.parse_args()

    cfg = load_config_with_defaults(args.config)
    if args.validation_only:
        cfg.setdefault("evaluation", {})["validation_only"] = True
    if args.method is not None:
        cfg["compression"]["method"] = args.method
    if args.retention is not None:
        cfg["compression"]["retention_ratio"] = args.retention
    if args.dataset is not None:
        cfg["dataset"]["name"] = args.dataset
    if args.ir is not None:
        cfg["dataset"]["imbalance_ratio"] = args.ir
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.alpha is not None:
        cfg["compression"].setdefault("msgc", {})["alpha"] = args.alpha

    if cfg["compression"]["method"] in {"weighted_ce", "b5", "weighted_topk_ef", "b6"}:
        cfg["training"]["loss_type"] = "weighted_ce"

    run_id = args.run_id or build_default_run_id(cfg)
    result = run_single_experiment(cfg, run_id=run_id, resume=args.resume)
    print(json.dumps({"run_id": run_id, "status": result.get("status", "completed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
