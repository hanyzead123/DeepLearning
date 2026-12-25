"""Evaluate a saved checkpoint on validation or held-out test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.cifar import IndexedCIFARDataset, load_cifar_arrays
from src.datasets.long_tailed import load_manifest
from src.datasets.transforms import CIFAREvalTransform, get_cifar_stats
from src.models.registry import build_model
from src.training.checkpoints import load_checkpoint
from src.training.evaluator import evaluate_model
from src.utils.config import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint for a given run.")
    parser.add_argument("--run-dir", required=True, help="Path to results/runs/<run_id>.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint file path (defaults to checkpoints/<run_id>/best.pt).")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Split to evaluate.")
    parser.add_argument("--device", default="cuda", help="Device to run evaluation on.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg = load_yaml(run_dir / "config.yaml")
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path("checkpoints") / meta["run_id"] / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dev_str = args.device.lower()
    if dev_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for evaluation, but CUDA is not available.")
    device = torch.device("cuda:0" if dev_str == "cuda" else "cpu")

    ds_name = meta["dataset"]
    ir = float(meta["imbalance_ratio"])
    ir_str = str(int(ir)) if ir.is_integer() else str(ir)
    data_seed = int(cfg["dataset"].get("data_seed", 42))
    manifest_dir = Path(cfg["dataset"].get("manifest_root", "data/manifests")) / f"{ds_name}_ir{ir_str}_seed{data_seed}"
    loaded = load_manifest(manifest_dir)
    manifest = loaded["manifest"]

    mean, std = get_cifar_stats(ds_name)
    eval_tf = CIFAREvalTransform(mean=mean, std=std)

    data_root = cfg["dataset"].get("data_root", "data/raw")
    if args.split == "val":
        imgs, lbls, _ = load_cifar_arrays(ds_name, "train", data_root=data_root, download=False)
        ds = IndexedCIFARDataset(imgs, lbls, indices=loaded["val_indices"], transform=eval_tf, return_sample_id=True)
    else:
        imgs, lbls, _ = load_cifar_arrays(ds_name, "test", data_root=data_root, download=False)
        ds = IndexedCIFARDataset(imgs, lbls, indices=None, transform=eval_tf, return_sample_id=True)

    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    model = build_model(
        meta["model"],
        num_classes=manifest["num_classes"],
        norm_type=meta.get("norm_type", "batchnorm"),
    ).to(device)
    load_checkpoint(ckpt_path, model=model, map_location=device, restore_rng=False)

    metrics = evaluate_model(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        num_classes=manifest["num_classes"],
        group_classes=manifest["group_classes"],
        collect_predictions=False,
    )
    summary = {k: v for k, v in metrics.items() if k not in {"per_class", "confusion_matrix"}}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
