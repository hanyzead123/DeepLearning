"""Common Dense reference trajectory; never compare diagnostics from different model states."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import torch

from src.analysis.matched_state import matched_state_metrics
from src.compression import build_compressor
from src.compression.gradient_utils import compute_tail_gradient_from_logits, flatten_gradients
from src.models.registry import build_model
from src.training.trainer import prepare_datasets_and_loaders
from src.utils.config import load_config_with_defaults
from src.utils.reproducibility import set_global_seed, get_source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage3b_references.yaml")
    parser.add_argument("--ir", type=float, choices=[10, 100], default=10)
    parser.add_argument("--retention", type=float, choices=[.01, .1], default=.01)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint", help="Optional model weights only; residuals start at zero")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_config_with_defaults(args.config)
    cfg["dataset"]["imbalance_ratio"] = args.ir
    cfg["evaluation"] = {"validation_only": True}
    cfg["dataset"]["download"] = False
    set_global_seed(42, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = prepare_datasets_and_loaders(cfg, 42)
    device = torch.device(cfg["training"]["device"])
    model = build_model("resnet20", num_classes=10, norm_type="batchnorm").to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    compressors = {}
    for method in ("dense", "topk", "topk_ef", "randomk_ef", "msgc", "msgc_alpha0", "random_importance"):
        msgc = copy.deepcopy(cfg["compression"]["msgc"])
        if method == "msgc_alpha0":
            msgc["alpha"] = 0.
        if method == "random_importance":
            msgc["variant"] = "random_importance"
        factory_method = "msgc" if method in {"msgc_alpha0", "random_importance"} else method
        compressors[method] = build_compressor(factory_method, args.retention, seed=42, msgc_cfg=msgc)
    rows = []
    model.train()
    for step, (x, y) in enumerate(bundle["train_loader"]):
        if step >= args.steps:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        h, _ = compute_tail_gradient_from_logits(model, logits, y,
                    bundle["manifest"]["group_classes"]["tail"], retain_graph=True)
        torch.nn.functional.cross_entropy(logits, y).backward()
        g = flatten_gradients(model)
        for name, comp in compressors.items():
            before = getattr(comp, "residual", None)
            before = None if before is None else before.clone()
            result = comp.compress(g, tail_grad=h if name == "msgc" else None)
            metrics = matched_state_metrics(g, h, result, before, getattr(comp, "residual", None))
            rows.append(dict(step=step, method=name, **metrics))
        # All compressors see exactly the same g/h. Their own EF states evolve on this
        # shared input sequence; only the Dense reference updates the model.
        optimizer.step()
    with (out / "matched_state.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "context.json").write_text(json.dumps(dict(config=cfg, arguments=vars(args),
        source_sha256=get_source_hash(), manifest=bundle["manifest"],
        semantics="shared Dense trajectory, training-mode shared logits, independent EF histories"), indent=2))


if __name__ == "__main__":
    main()
