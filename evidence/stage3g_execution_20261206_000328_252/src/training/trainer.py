"""Single-GPU and virtual multi-worker training pipeline with deterministic resumption and diagnostics."""

from __future__ import annotations

import csv
import json
import signal
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.analysis.gradient_analysis import (
    compute_layerwise_retention,
    evaluate_probe_gradient_diagnostics,
)
from src.training.performance import GradientWorkspace, execution_path
from src.compression import build_compressor
from src.compression.accounting import estimate_communication_payload
from src.compression.gradient_utils import (
    assign_flattened_gradients,
    compute_tail_gradient_from_logits,
    flatten_gradients,
)
from src.compression.msgc import MSGCCompressor
from src.datasets.cifar import IndexedCIFARDataset, load_cifar_arrays, normalize_dataset_name
from src.datasets.long_tailed import build_long_tailed_manifest, load_manifest
from src.datasets.transforms import CIFAREvalTransform, CIFARTrainTransform, get_cifar_stats
from src.models.registry import build_model, count_trainable_parameters
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.training.loader_options import loader_options
from src.training.timing import RunTiming
from src.training.evaluator import evaluate_model
from src.training.losses import build_criterion
from src.utils.config import save_yaml
from src.utils.logging import append_jsonl, log_error_event, setup_logger, utc_now_iso
from src.utils.reproducibility import (
    compute_config_hash,
    get_git_commit,
    get_source_hash,
    validate_existing_run,
    make_generator,
    set_global_seed,
)

CODE_VERSION = "0.4.0-stage3b-untested"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _build_probe_batch(
    images: np.ndarray,
    labels: np.ndarray,
    train_indices: list[int],
    num_classes: int,
    eval_transform: CIFAREvalTransform,
    max_per_class: int = 12,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a fixed training-only probe batch balanced across classes present in train_indices."""
    rng = np.random.default_rng(seed)
    idx_arr = np.asarray(train_indices, dtype=np.int64)
    chosen: list[int] = []
    for c in range(num_classes):
        cls_pos = idx_arr[labels[idx_arr] == c]
        if len(cls_pos) == 0:
            continue
        take = min(max_per_class, len(cls_pos))
        picked = rng.choice(cls_pos, size=take, replace=False)
        chosen.extend(picked.tolist())

    if len(chosen) > 128:
        chosen = rng.choice(np.asarray(chosen), size=128, replace=False).tolist()

    xs = [eval_transform(images[i]) for i in chosen]
    ys = [int(labels[i]) for i in chosen]
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def prepare_datasets_and_loaders(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Prepare manifest, train/val/test datasets, DataLoaders, RNG generators, and training probe batch."""
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]

    dataset_name = normalize_dataset_name(ds_cfg["name"])
    ir = float(ds_cfg.get("imbalance_ratio", 100.0))
    data_seed = int(ds_cfg.get("data_seed", 42))
    val_per_class = ds_cfg.get("val_per_class", None)
    permute_classes = bool(ds_cfg.get("permute_classes", False))
    permute_seed = ds_cfg.get("permute_seed", None)
    balanced_total_size = ds_cfg.get("balanced_total_size", None)
    data_root = ds_cfg.get("data_root", "data/raw")
    manifest_root = ds_cfg.get("manifest_root", "data/manifests")
    download = bool(ds_cfg.get("download", True))

    validation_only = bool(cfg.get("evaluation", {}).get("validation_only", False))
    ir_label = str(int(ir)) if ir.is_integer() else str(ir)
    size_tag = f"_n{int(balanced_total_size)}" if balanced_total_size is not None else ""
    perm_tag = f"_perm{int(data_seed if permute_seed is None else permute_seed)}" if permute_classes else ""
    manifest_dir = Path(manifest_root) / f"{dataset_name}_ir{ir_label}_seed{data_seed}{size_tag}{perm_tag}"
    if (manifest_dir / "dataset_manifest.json").exists():
        manifest_meta = load_manifest(manifest_dir)["manifest"]
        if val_per_class is not None and int(val_per_class) != manifest_meta["val_per_class"]:
            raise ValueError("Existing manifest has incompatible validation split")
        manifest_meta = {**manifest_meta, "manifest_dir": str(manifest_dir)}
    elif validation_only:
        raise ValueError("Validation-only runs require a prepared, immutable dataset manifest")
    else:
        manifest_meta = build_long_tailed_manifest(
            dataset_name=dataset_name,
            imbalance_ratio=ir,
            val_per_class=val_per_class,
            data_seed=data_seed,
            permute_classes=permute_classes,
            permute_seed=permute_seed,
            balanced_total_size=balanced_total_size,
            data_root=data_root,
            manifest_root=manifest_root,
            download=download,
        )
    loaded = load_manifest(manifest_meta["manifest_dir"])
    manifest = loaded["manifest"]
    train_indices: list[int] = loaded["train_indices"]
    val_indices: list[int] = loaded["val_indices"]
    class_mapping: list[dict[str, Any]] = loaded["class_mapping"]

    train_images, train_labels, _ = load_cifar_arrays(
        dataset_name, split="train", data_root=data_root, download=download
    )
    validation_only = bool(cfg.get("evaluation", {}).get("validation_only", False))
    test_images, test_labels = None, []
    if not validation_only:
        test_images, test_labels, _ = load_cifar_arrays(
            dataset_name, split="test", data_root=data_root, download=download
        )

    subset_train = ds_cfg.get("subset_train_size", None)
    subset_eval = ds_cfg.get("subset_eval_size", None)
    if subset_train is not None and int(subset_train) < len(train_indices):
        rng_sub = np.random.default_rng(data_seed)
        sampled: list[int] = []
        by_cls: dict[int, list[int]] = {}
        for idx in train_indices:
            by_cls.setdefault(int(train_labels[idx]), []).append(idx)
        per_cls = max(2, int(subset_train) // manifest["num_classes"])
        for _, idxs in sorted(by_cls.items()):
            take = min(per_cls, len(idxs))
            sampled.extend(rng_sub.choice(idxs, size=take, replace=False).tolist())
        train_indices = sorted(sampled[: int(subset_train)])

    if subset_eval is not None and int(subset_eval) < len(val_indices):
        val_indices = val_indices[: int(subset_eval)]
    test_indices = (
        list(range(min(int(subset_eval), len(test_labels))))
        if subset_eval is not None
        else None
    )

    mean, std = get_cifar_stats(dataset_name)
    data_aug_gen = make_generator(seed + 17, device="cpu")
    loader_gen = make_generator(seed + 31, device="cpu")

    train_tf = CIFARTrainTransform(mean=mean, std=std, generator=data_aug_gen)
    eval_tf = CIFAREvalTransform(mean=mean, std=std)

    train_ds = IndexedCIFARDataset(
        train_images, train_labels, indices=train_indices, transform=train_tf
    )
    val_ds = IndexedCIFARDataset(
        train_images, train_labels, indices=val_indices, transform=eval_tf
    )
    test_ds = None if validation_only else IndexedCIFARDataset(
        test_images,
        test_labels,
        indices=test_indices,
        transform=eval_tf,
        return_sample_id=True,
        sample_id_prefix=f"{dataset_name}_test",
    )

    batch_size = int(tr_cfg.get("batch_size", 128))
    eval_batch_size = int(tr_cfg.get("eval_batch_size", 256))
    num_workers = int(tr_cfg.get("num_workers", 0))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
        **loader_options(tr_cfg),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        **loader_options(tr_cfg),
    )
    test_loader = None if validation_only else DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        **loader_options(tr_cfg),
    )

    class_counts_ordered = [
        int(row["train_count"]) for row in sorted(class_mapping, key=lambda r: r["class_id"])
    ]
    probe_x, probe_y = _build_probe_batch(
        train_images,
        train_labels,
        train_indices,
        manifest["num_classes"],
        eval_tf,
        seed=data_seed,
    )

    return {
        "manifest": manifest,
        "class_mapping": class_mapping,
        "class_counts": class_counts_ordered,
        "train_indices": train_indices,
        "train_images": train_images,
        "train_labels": train_labels,
        "train_tf": train_tf,
        "loader_gen": loader_gen,
        "data_aug_gen": data_aug_gen,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "probe_x": probe_x,
        "probe_y": probe_y,
    }


def _update_status(status_path: Path, status: str, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "status": status,
        "updated_at_utc": utc_now_iso(),
        **(extra or {}),
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _select_diag_steps(num_steps: int, num_samples: int) -> set[int]:
    if num_steps <= 0 or num_samples <= 0:
        return set()
    k = min(num_steps, num_samples)
    return set(np.linspace(0, num_steps - 1, num=k, dtype=int).tolist())


def run_single_experiment(
    cfg: dict[str, Any],
    run_id: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute a complete single-GPU or virtual-worker experiment run."""
    timing = RunTiming()
    tr_cfg = cfg["training"]
    path_mode = execution_path(tr_cfg)
    optimized = path_mode == "optimized"
    comp_cfg = cfg["compression"]
    model_cfg = cfg["model"]
    out_cfg = cfg.get("output", {})

    results_root = Path(out_cfg.get("results_dir", "results/runs"))
    ckpt_root = Path(out_cfg.get("checkpoints_dir", "checkpoints"))
    run_dir = results_root / run_id
    ckpt_dir = ckpt_root / run_id
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    source_hash = get_source_hash()
    validate_existing_run(run_dir, cfg, source_hash)
    timing_path = run_dir / "timing.json"
    previous_timing = json.loads(timing_path.read_text(encoding="utf-8")) if resume and timing_path.exists() else None
    validation_only = bool(cfg.get("evaluation", {}).get("validation_only", False))
    if str(cfg.get("experiment", {}).get("stage", "")).startswith(("stage3b", "stage3f", "stage3g")) and not validation_only:
        raise ValueError("Stages 3B/3F/3G require validation-only evaluation")
    status_path = run_dir / "status.json"
    if cfg.get("experiment", {}).get("stage") in {"core_validation", "lr_tuning"} and not validation_only:
        raise ValueError("Focused validation and tuning require validation-only evaluation")
    if status_path.exists() and not resume:
        old_status = json.loads(status_path.read_text(encoding="utf-8"))["status"]
        if old_status != "completed":
            raise ValueError("Existing failed/incomplete run preserved; resume or choose a new run ID")
    if status_path.exists():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return {"run_id": run_id, "status": "completed", "skipped": True}
        if resume:
            # Preserve the prior attempt before status, metadata, logs, or checkpoints change.
            archive = run_dir / "attempts" / str(time.time_ns())
            archive.mkdir(parents=True)
            for p in run_dir.iterdir():
                if p.is_file():
                    shutil.copy2(p, archive / p.name)
            for p in ckpt_dir.glob("*.pt"):
                shutil.copy2(p, archive / p.name)
            if not (ckpt_dir / "latest.pt").exists():
                raise ValueError("Cannot resume without a completed-epoch checkpoint; use a new attempt ID")

    seed = int(tr_cfg.get("seed", 42))
    set_global_seed(seed, deterministic=bool(tr_cfg.get("deterministic", True)))
    if str(cfg.get("experiment", {}).get("stage", "")).startswith(("stage3b", "stage3f", "stage3g")):
        # Stages 3B/3F/3G start in strict FP32; no AMP, TF32 or batch-size change.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if str(cfg.get("experiment", {}).get("stage", "")).startswith("stage3g"):
        if int(tr_cfg.get("batch_size", 128)) != 128 or not tr_cfg.get("deterministic", True):
            raise ValueError("Stage 3G primary verification requires batch128 and deterministic mode")
    requested_device = str(tr_cfg.get("device", "cuda")).lower()
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested for training, but torch.cuda.is_available() is False. "
            "Refusing to silently fall back to CPU."
        )
    device = torch.device(requested_device if requested_device == "cpu" else "cuda:0")
    sync_subtimers = bool(tr_cfg.get("sync_subtimers", True)) and device.type == "cuda"
    non_blocking = bool(tr_cfg.get("non_blocking", False)) and device.type == "cuda"

    logger = setup_logger(f"run.{run_id}", run_dir / "training.log")
    save_yaml(cfg, run_dir / "config.yaml")

    start_time_utc = utc_now_iso()
    _update_status(status_path, "running", {"run_id": run_id, "started_at_utc": start_time_utc})
    append_jsonl(
        "logs/experiment_log.jsonl",
        {"event": "run_resumed" if resume else "run_started", "run_id": run_id, "seed": seed},
    )

    interrupted = {"flag": False}

    def _handle_signal(signum, frame):
        interrupted["flag"] = True

    old_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        data_bundle = prepare_datasets_and_loaders(cfg, seed=seed)
        manifest = data_bundle["manifest"]
        num_classes = int(manifest["num_classes"])
        group_classes = manifest["group_classes"]
        tail_classes = group_classes["tail"]

        model = build_model(
            model_cfg["name"],
            num_classes=num_classes,
            norm_type=str(model_cfg.get("norm_type", "batchnorm")),
        ).to(device)
        total_params = count_trainable_parameters(model)

        loss_type = str(tr_cfg.get("loss_type", "cross_entropy"))
        criterion = build_criterion(
            loss_type=loss_type,
            class_counts=data_bundle["class_counts"],
            device=device,
            power=float(tr_cfg.get("loss_weight_power", 1.0)),
        )
        eval_criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(tr_cfg.get("lr", 0.1)),
            momentum=float(tr_cfg.get("momentum", 0.9)),
            weight_decay=float(tr_cfg.get("weight_decay", 5e-4)),
        )
        epochs = int(tr_cfg.get("epochs", 100))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        method = str(comp_cfg.get("method", "dense"))
        retention_ratio = float(comp_cfg.get("retention_ratio", 1.0))
        msgc_cfg = comp_cfg.get("msgc", {})
        randomk_scale_mode = comp_cfg.get("randomk_scale_mode", None)
        if not randomk_scale_mode:
            m_low = method.lower()
            if m_low in {"randomk", "b2"}:
                eff_scale_mode = "unbiased"
            elif m_low in {"randomk_ef", "b4", "randomk_unscaled", "b2_unscaled"}:
                eff_scale_mode = "unscaled"
            else:
                eff_scale_mode = "N/A"
        else:
            eff_scale_mode = str(randomk_scale_mode)

        dist_cfg = cfg.get("distributed", {})
        num_virtual_workers = int(dist_cfg.get("num_workers", 1))
        is_virtual_distributed = num_virtual_workers > 1
        if optimized and is_virtual_distributed:
            raise ValueError("Stage 3G optimized workspace is limited to single-worker training")
        if is_virtual_distributed and int(tr_cfg.get("num_workers", 0)) > 0:
            raise ValueError("Multiprocess DataLoader optimization is limited to single-worker training")
        worker_loader_gens: list[torch.Generator] = []

        if is_virtual_distributed:
            from src.training.virtual_workers import (
                build_virtual_worker_loaders,
                train_epoch_virtual_workers,
            )

            compressors = [
                build_compressor(
                    method=method,
                    retention_ratio=retention_ratio,
                    seed=seed + w * 977,
                    msgc_cfg=msgc_cfg,
                    randomk_scale_mode=randomk_scale_mode,
                )
                for w in range(num_virtual_workers)
            ]
            worker_loaders, worker_loader_gens = build_virtual_worker_loaders(
                train_images=data_bundle["train_images"],
                train_labels=data_bundle["train_labels"],
                train_indices=data_bundle["train_indices"],
                train_tf=data_bundle["train_tf"],
                num_workers=num_virtual_workers,
                batch_size=int(tr_cfg.get("batch_size", 128)),
                seed=seed,
                dl_num_workers=int(tr_cfg.get("num_workers", 0)),
            )
            compressor_state_target: Any = compressors
        else:
            compressor = build_compressor(
                method=method,
                retention_ratio=retention_ratio,
                seed=seed,
                msgc_cfg=msgc_cfg,
                randomk_scale_mode=randomk_scale_mode,
            )
            compressor_state_target = compressor

        targets = compressor_state_target if isinstance(compressor_state_target, list) else [compressor_state_target]
        for target in targets:
            if isinstance(target, MSGCCompressor) and target.variant == "shuffled_importance":
                target.set_parameter_numels([p.numel() for p in model.parameters() if p.requires_grad])

        workspace = GradientWorkspace(model) if optimized else None

        metadata = {
            "execution_path": path_mode,
            "run_id": run_id,
            "code_version": CODE_VERSION,
            "stage": cfg.get("experiment", {}).get("stage", "unspecified"),
            "is_smoke_test": bool(cfg.get("experiment", {}).get("is_smoke_test", False)),
            "dataset": manifest["dataset"],
            "imbalance_ratio": manifest["imbalance_ratio"],
            "is_balanced_control": manifest["is_balanced_control"],
            "is_size_matched_balanced_control": manifest.get("is_size_matched_balanced_control", False),
            "group_semantics": manifest.get("group_semantics", "frequency_ranked_groups"),
            "manifest_id": manifest.get("manifest_id"),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "model": model_cfg["name"],
            "norm_type": model_cfg.get("norm_type", "batchnorm"),
            "total_trainable_parameters": total_params,
            "method": method,
            "retention_ratio": retention_ratio,
            "randomk_scale_mode": eff_scale_mode,
            "loss_type": loss_type,
            "loss_weight_power": float(tr_cfg.get("loss_weight_power", 1.0)),
            "bn_mode": dist_cfg.get("bn_mode", "freeze"),
            "msgc_config": msgc_cfg if "msgc" in method else None,
            "num_virtual_workers": num_virtual_workers,
            "reference_baseline_id": cfg.get("experiment", {}).get("reference_baseline_id"),
            "seed": seed,
            "epochs": epochs,
            "batch_size": int(tr_cfg.get("batch_size", 128)),
            "lr": float(tr_cfg.get("lr", 0.1)),
            "momentum": float(tr_cfg.get("momentum", 0.9)),
            "weight_decay": float(tr_cfg.get("weight_decay", 5e-4)),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "gpu_timing_synchronized": sync_subtimers,
            "loader_num_workers": int(tr_cfg.get("num_workers", 0)),
            "pin_memory": bool(tr_cfg.get("pin_memory", False)),
            "non_blocking": non_blocking,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "subtimer_semantics": "synchronized_wall" if sync_subtimers else "host_enqueue_only",
            "config_hash": compute_config_hash(cfg),
            "git_commit": get_git_commit(),
            "source_sha256": source_hash,
            "validation_only": validation_only,
            "started_at_utc": start_time_utc,
        }
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        start_epoch = 1
        history: list[dict[str, Any]] = []
        grad_diag_rows: list[dict[str, Any]] = []
        comm_rows: list[dict[str, Any]] = []
        resource_rows: list[dict[str, Any]] = []
        last_layerwise: list[dict[str, Any]] = []
        cumulative_estimated_bytes = 0
        cumulative_wall_clock_sec = 0.0
        best_val_metrics: dict[str, Any] = {"balanced_accuracy": -1.0, "epoch": 0}

        latest_ckpt = ckpt_dir / "latest.pt"
        if resume and latest_ckpt.exists():
            payload = load_checkpoint(
                latest_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                compressor=compressor_state_target,
                map_location=device,
                restore_rng=True,
                loader_generator=data_bundle["loader_gen"],
                data_aug_generator=data_bundle["data_aug_gen"],
                worker_loader_generators=worker_loader_gens,
                run_identity={"config_hash": compute_config_hash(cfg), "source_sha256": source_hash},
            )
            start_epoch = int(payload["epoch"]) + 1
            history = list(payload.get("history", []))
            grad_diag_rows = list(payload.get("grad_diag_rows", []))
            comm_rows = list(payload.get("comm_rows", []))
            resource_rows = list(payload.get("resource_rows", []))
            last_layerwise = list(payload.get("last_layerwise", []))
            cumulative_estimated_bytes = int(payload.get("cumulative_estimated_bytes", 0))
            cumulative_wall_clock_sec = float(payload.get("cumulative_wall_clock_sec", 0.0))
            timing.restore(payload)
            if previous_timing is not None:
                # A clean interrupted/failed invocation may include work after latest.pt.
                timing.restore({"timing_state": previous_timing})
            best_val_metrics = dict(payload.get("best_val_metrics", best_val_metrics))
            logger.info(f"Resumed {run_id} cleanly from completed epoch {start_epoch - 1}.")

        probe_x = data_bundle["probe_x"].to(device)
        probe_y = data_bundle["probe_y"].to(device)
        diag_freq = int(tr_cfg.get("diag_freq", 10))
        diag_sample_steps = int(tr_cfg.get("diag_sample_steps", 5))
        ckpt_freq = int(tr_cfg.get("checkpoint_freq", 10))
        tail_cls_tensor = (
            torch.as_tensor(list(tail_classes), dtype=torch.long, device=device)
            if tail_classes
            else None
        )

        tail_cls_cpu = torch.tensor(list(tail_classes), dtype=torch.long) if tail_classes else None

        def _probe_cb(sel_indices: torch.Tensor, comp_grad: torch.Tensor) -> dict[str, float]:
            return evaluate_probe_gradient_diagnostics(
                model=model,
                probe_x=probe_x,
                probe_y=probe_y,
                group_classes=group_classes,
                selected_indices=sel_indices,
                compressed_grad=comp_grad,
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(start_epoch, epochs + 1):
            if interrupted["flag"]:
                raise KeyboardInterrupt("Training interrupted cleanly before epoch start.")

            epoch_t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            is_diag_epoch = (epoch == 1) or (epoch % diag_freq == 0) or (epoch == epochs)

            if is_virtual_distributed:
                num_steps_est = min(len(ldr) for ldr in worker_loaders)
                diag_steps = _select_diag_steps(num_steps_est, diag_sample_steps) if is_diag_epoch else set()
                step_stats = train_epoch_virtual_workers(
                    model=model,
                    worker_loaders=worker_loaders,
                    criterion=criterion,
                    optimizer=optimizer,
                    compressors=compressors,
                    tail_classes=tail_classes,
                    device=device,
                    bn_mode=str(dist_cfg.get("bn_mode", "freeze")),
                    diag_step_indices=diag_steps,
                    probe_callback=_probe_cb if is_diag_epoch else None,
                    sync_subtimers=sync_subtimers,
                )
            else:
                model.train()
                num_steps = len(data_bundle["train_loader"])
                diag_steps = _select_diag_steps(num_steps, diag_sample_steps) if is_diag_epoch else set()
                train_loss_sum = 0.0
                train_samples = 0
                step_times_ms: list[float] = []
                comp_times_ms: list[float] = []
                decomp_times_ms: list[float] = []
                extra_times_ms: list[float] = []
                grad_l2s: list[float] = []
                err_l2s: list[float] = []
                rel_errs: list[float] = []
                cos_sims: list[float] = []
                res_l2s: list[float] = []
                probe_samples: list[dict[str, float]] = []
                tail_batch_hits = 0
                valid_tail_updates = 0
                last_comp_res = None

                for step_idx, (inputs, targets) in enumerate(data_bundle["train_loader"]):
                    step_t0 = time.perf_counter()
                    cpu_targets = targets  # Original loader CPU labels, before any device copy.
                    inputs = inputs.to(device, non_blocking=non_blocking)
                    targets = targets.to(device, non_blocking=non_blocking)

                    if optimized:
                        if tail_cls_cpu is not None and bool(torch.isin(cpu_targets, tail_cls_cpu).any().item()):
                            tail_batch_hits += 1
                    elif tail_cls_tensor is not None and bool(torch.isin(targets, tail_cls_tensor).any().item()):
                        tail_batch_hits += 1

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(inputs)
                    loss = criterion(logits, targets)

                    tail_grad = None
                    extra_ms = 0.0
                    if isinstance(compressor, MSGCCompressor) and compressor.should_update_importance():
                        if sync_subtimers:
                            torch.cuda.synchronize(device)
                        t_ex0 = time.perf_counter()
                        tail_grad, _ = compute_tail_gradient_from_logits(
                            model, logits, targets, tail_classes, retain_graph=True
                        )
                        if sync_subtimers:
                            torch.cuda.synchronize(device)
                        extra_ms = (time.perf_counter() - t_ex0) * 1000.0
                        if tail_grad is not None:
                            valid_tail_updates += 1

                    loss.backward()
                    flat_grad = workspace.flatten() if optimized else flatten_gradients(model)

                    if sync_subtimers:
                        torch.cuda.synchronize(device)
                    t_c0 = time.perf_counter()
                    comp_res = compressor.compress(
                        flat_grad,
                        tail_grad=tail_grad,
                        extra_compute_time_ms=extra_ms,
                        batched_diagnostics=optimized,
                    )
                    if sync_subtimers:
                        torch.cuda.synchronize(device)
                    measured_comp_ms = (time.perf_counter() - t_c0) * 1000.0

                    # Multi-step gradient diagnostics at EXACT pre-step weights
                    if is_diag_epoch and step_idx in diag_steps:
                        probe_samples.append(_probe_cb(comp_res.selected_indices, comp_res.compressed_grad))

                    if optimized:
                        workspace.assign(comp_res.compressed_grad)
                    else:
                        assign_flattened_gradients(model, comp_res.compressed_grad)
                    optimizer.step()

                    if sync_subtimers:
                        torch.cuda.synchronize(device)
                    step_ms = (time.perf_counter() - step_t0) * 1000.0

                    bs = int(targets.size(0))
                    train_loss_sum += float(loss.item()) * bs
                    train_samples += bs
                    step_times_ms.append(step_ms)
                    comp_times_ms.append(measured_comp_ms if sync_subtimers else comp_res.compression_time_ms)
                    decomp_times_ms.append(comp_res.decompression_time_ms)
                    extra_times_ms.append(comp_res.extra_compute_time_ms)
                    grad_l2s.append(comp_res.diagnostics["grad_l2_norm"])
                    err_l2s.append(comp_res.diagnostics["compression_error_l2"])
                    rel_errs.append(comp_res.diagnostics["relative_reconstruction_error"])
                    cos_sims.append(comp_res.diagnostics["cosine_similarity"])
                    res_l2s.append(comp_res.diagnostics["residual_l2_norm"])
                    last_comp_res = comp_res

                assert last_comp_res is not None
                step_stats = {
                    "train_loss": train_loss_sum / float(max(1, train_samples)),
                    "steps_in_epoch": int(num_steps),
                    "step_duration_ms_mean": float(np.mean(step_times_ms)),
                    "compression_time_ms_mean": float(np.mean(comp_times_ms)),
                    "decompression_time_ms_mean": float(np.mean(decomp_times_ms)),
                    "extra_compute_time_ms_mean": float(np.mean(extra_times_ms)),
                    "grad_l2_mean": float(np.mean(grad_l2s)),
                    "compression_error_l2_mean": float(np.mean(err_l2s)),
                    "relative_error_mean": float(np.mean(rel_errs)),
                    "cosine_similarity_mean": float(np.mean(cos_sims)),
                    "residual_l2_mean": float(np.mean(res_l2s)),
                    "tail_batch_presence_freq": float(tail_batch_hits) / float(max(1, num_steps)),
                    "valid_tail_updates_in_epoch": int(valid_tail_updates),
                    "valid_tail_update_freq": float(valid_tail_updates) / float(max(1, num_steps)),
                    "probe_samples": probe_samples,
                    "last_selected_indices": last_comp_res.selected_indices,
                    "last_compressed_grad": last_comp_res.compressed_grad,
                    "k": last_comp_res.k,
                    "dim": last_comp_res.dim,
                    "is_dense": last_comp_res.is_dense,
                    "actual_nonzero_count": last_comp_res.diagnostics["actual_nonzero_count"],
                    "uplink_workers": 1,
                }

            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)  # End-to-end epoch timing remains accurate.
            epoch_dur = time.perf_counter() - epoch_t0
            cumulative_wall_clock_sec += epoch_dur
            peak_alloc_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            peak_res_mb = (
                torch.cuda.max_memory_reserved(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )

            val_metrics = evaluate_model(
                model=model,
                loader=data_bundle["val_loader"],
                criterion=eval_criterion,
                device=device,
                num_classes=num_classes,
                group_classes=group_classes,
                collect_predictions=False,
            )

            epoch_row = {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": step_stats["train_loss"],
                "val_loss": val_metrics["loss"],
                "val_overall_accuracy": val_metrics["overall_accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_head_accuracy": val_metrics["head_accuracy"],
                "val_medium_accuracy": val_metrics["medium_accuracy"],
                "val_tail_accuracy": val_metrics["tail_accuracy"],
                "val_worst_class_accuracy": val_metrics["worst_class_accuracy"],
                "val_head_tail_gap_pp": val_metrics["head_tail_gap_pp"],
                "epoch_duration_sec": round(epoch_dur, 4),
            }
            history.append(epoch_row)

            per_worker_comm = estimate_communication_payload(
                dim=step_stats["dim"],
                selected_count=step_stats["k"],
                actual_nonzero_count=step_stats["actual_nonzero_count"],
                is_dense=step_stats["is_dense"],
                num_workers=step_stats["uplink_workers"],
            )
            agg_step_bytes = int(per_worker_comm["estimated_aggregate_bytes_per_step"])
            epoch_bytes = agg_step_bytes * int(step_stats["steps_in_epoch"])
            cumulative_estimated_bytes += epoch_bytes
            comm_rows.append(
                {
                    "epoch": epoch,
                    "steps_in_epoch": step_stats["steps_in_epoch"],
                    "selected_count": step_stats["k"],
                    "actual_nonzero_count": step_stats["actual_nonzero_count"],
                    "dim": step_stats["dim"],
                    "is_dense": step_stats["is_dense"],
                    "num_workers": step_stats["uplink_workers"],
                    "per_worker_bytes_per_step": per_worker_comm["estimated_transmitted_bytes"],
                    "aggregate_bytes_per_step": agg_step_bytes,
                    "epoch_estimated_bytes": epoch_bytes,
                    "cumulative_estimated_bytes": cumulative_estimated_bytes,
                    "dense_reference_bytes_per_worker": per_worker_comm["dense_reference_bytes"],
                    "estimated_compression_factor": per_worker_comm["estimated_compression_factor"],
                    "retention_ratio_actual": per_worker_comm["retention_ratio"],
                }
            )

            resource_rows.append(
                {
                    "epoch": epoch,
                    "epoch_duration_sec": round(epoch_dur, 4),
                    "step_duration_ms_mean": round(step_stats["step_duration_ms_mean"], 4),
                    "compression_time_ms_mean": round(step_stats["compression_time_ms_mean"], 4),
                    "decompression_time_ms_mean": round(step_stats["decompression_time_ms_mean"], 4),
                    "extra_compute_time_ms_mean": round(step_stats["extra_compute_time_ms_mean"], 4),
                    "peak_gpu_memory_allocated_mb": round(peak_alloc_mb, 3),
                    "peak_gpu_memory_reserved_mb": round(peak_res_mb, 3),
                }
            )

            if is_diag_epoch and step_stats["probe_samples"]:
                ps = step_stats["probe_samples"]
                agg_probe = {
                    k: float(np.mean([sample[k] for sample in ps]))
                    for k in ps[0].keys()
                }
                grad_diag_rows.append(
                    {
                        "epoch": epoch,
                        "diag_steps_sampled": len(ps),
                        "tail_batch_presence_freq": step_stats["tail_batch_presence_freq"],
                        "valid_tail_updates_in_epoch": step_stats["valid_tail_updates_in_epoch"],
                        "valid_tail_update_freq": step_stats["valid_tail_update_freq"],
                        "grad_l2_mean": step_stats["grad_l2_mean"],
                        "compression_error_l2_mean": step_stats["compression_error_l2_mean"],
                        "relative_error_mean": step_stats["relative_error_mean"],
                        "cosine_similarity_mean": step_stats["cosine_similarity_mean"],
                        "residual_l2_mean": step_stats["residual_l2_mean"],
                        **agg_probe,
                    }
                )
                last_layerwise = compute_layerwise_retention(
                    model, step_stats["last_selected_indices"], step_stats["dim"]
                )

            if val_metrics["balanced_accuracy"] > best_val_metrics["balanced_accuracy"]:
                best_val_metrics = {
                    **{k: v for k, v in val_metrics.items() if k != "predictions"},
                    "epoch": epoch,
                    "overall_accuracy": val_metrics["overall_accuracy"],
                    "balanced_accuracy": val_metrics["balanced_accuracy"],
                    "macro_f1": val_metrics["macro_f1"],
                    "head_accuracy": val_metrics["head_accuracy"],
                    "tail_accuracy": val_metrics["tail_accuracy"],
                    "loss": val_metrics["loss"],
                }
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    compressor=compressor_state_target,
                    best_val_metrics=best_val_metrics,
                    history=history,
                    grad_diag_rows=grad_diag_rows,
                    comm_rows=comm_rows,
                    resource_rows=resource_rows,
                    last_layerwise=last_layerwise,
                    cumulative_estimated_bytes=cumulative_estimated_bytes,
                    cumulative_wall_clock_sec=cumulative_wall_clock_sec,
                    timing_state=timing.snapshot(cumulative_wall_clock_sec),
                    loader_generator=data_bundle["loader_gen"],
                    data_aug_generator=data_bundle["data_aug_gen"],
                    worker_loader_generators=worker_loader_gens,
                    run_identity={"config_hash": compute_config_hash(cfg), "source_sha256": source_hash},
                )

            # Always save latest.pt atomically ONLY at completed epoch boundaries
            save_checkpoint(
                latest_ckpt,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                compressor=compressor_state_target,
                best_val_metrics=best_val_metrics,
                history=history,
                grad_diag_rows=grad_diag_rows,
                comm_rows=comm_rows,
                resource_rows=resource_rows,
                last_layerwise=last_layerwise,
                cumulative_estimated_bytes=cumulative_estimated_bytes,
                cumulative_wall_clock_sec=cumulative_wall_clock_sec,
                timing_state=timing.snapshot(cumulative_wall_clock_sec),
                loader_generator=data_bundle["loader_gen"],
                data_aug_generator=data_bundle["data_aug_gen"],
                worker_loader_generators=worker_loader_gens,
                run_identity={"config_hash": compute_config_hash(cfg), "source_sha256": source_hash},
            )
            if (epoch % ckpt_freq == 0) and bool(tr_cfg.get("save_periodic_snapshots", False)):
                save_checkpoint(
                    ckpt_dir / f"epoch_{epoch:03d}.pt",
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    compressor=compressor_state_target,
                    best_val_metrics=best_val_metrics,
                    history=history,
                    grad_diag_rows=grad_diag_rows,
                    comm_rows=comm_rows,
                    resource_rows=resource_rows,
                    last_layerwise=last_layerwise,
                    cumulative_estimated_bytes=cumulative_estimated_bytes,
                    cumulative_wall_clock_sec=cumulative_wall_clock_sec,
                    timing_state=timing.snapshot(cumulative_wall_clock_sec),
                    loader_generator=data_bundle["loader_gen"],
                    data_aug_generator=data_bundle["data_aug_gen"],
                    worker_loader_generators=worker_loader_gens,
                    run_identity={"config_hash": compute_config_hash(cfg), "source_sha256": source_hash},
                )

            logger.info(
                f"Epoch {epoch:03d}/{epochs:03d} | tr_loss={step_stats['train_loss']:.4f} | "
                f"val_acc={val_metrics['overall_accuracy']*100:.2f}% | "
                f"val_bal={val_metrics['balanced_accuracy']*100:.2f}% | "
                f"val_head={val_metrics['head_accuracy']*100:.2f}% | "
                f"val_tail={val_metrics['tail_accuracy']*100:.2f}% | "
                f"{epoch_dur:.2f}s"
            )

            if interrupted["flag"]:
                raise KeyboardInterrupt(f"Training interrupted cleanly after completed epoch {epoch}.")

        evaluation_loader = data_bundle["val_loader"] if validation_only else data_bundle["test_loader"]
        final_test = evaluate_model(
            model=model,
            loader=evaluation_loader,
            criterion=eval_criterion,
            device=device,
            num_classes=num_classes,
            group_classes=group_classes,
            collect_predictions=True,
        )

        best_ckpt_path = ckpt_dir / "best.pt"
        best_val_test: dict[str, Any] | None = None
        if best_ckpt_path.exists():
            best_model = build_model(
                model_cfg["name"],
                num_classes=num_classes,
                norm_type=str(model_cfg.get("norm_type", "batchnorm")),
            ).to(device)
            load_checkpoint(best_ckpt_path, model=best_model, map_location=device, restore_rng=False)
            best_val_test_full = evaluate_model(
                model=best_model,
                loader=evaluation_loader,
                criterion=eval_criterion,
                device=device,
                num_classes=num_classes,
                group_classes=group_classes,
                collect_predictions=False,
            )
            best_val_test = {
                k: v for k, v in best_val_test_full.items() if k not in {"per_class", "confusion_matrix"}
            }

        _write_csv(run_dir / "epoch_metrics.csv", history)
        _write_csv(run_dir / "gradient_metrics.csv", grad_diag_rows)
        _write_csv(run_dir / "communication_metrics.csv", comm_rows)
        _write_csv(run_dir / "resource_metrics.csv", resource_rows)
        prefix = "validation_" if validation_only else ""
        _write_csv(run_dir / f"{prefix}per_class_metrics.csv", final_test["per_class"])
        _write_csv(run_dir / f"{prefix}predictions.csv", final_test["predictions"])
        if validation_only:
            _write_csv(run_dir / "validation_best_per_class_metrics.csv", best_val_metrics["per_class"])
            _write_csv(run_dir / "validation_best_confusion_matrix.csv", [
                {"true_class": i, **{f"pred_{j}": int(v) for j, v in enumerate(row)}}
                for i, row in enumerate(best_val_metrics["confusion_matrix"])
            ])
        if last_layerwise:
            _write_csv(run_dir / "layerwise_retention.csv", last_layerwise)

        group_rows = [
            {
                "group": "head",
                "num_classes": len(group_classes["head"]),
                "validation_accuracy" if validation_only else "test_accuracy": final_test["head_accuracy"],
                "val_accuracy_final": history[-1]["val_head_accuracy"] if history else 0.0,
            },
            {
                "group": "medium",
                "num_classes": len(group_classes["medium"]),
                "validation_accuracy" if validation_only else "test_accuracy": final_test["medium_accuracy"],
                "val_accuracy_final": history[-1]["val_medium_accuracy"] if history else 0.0,
            },
            {
                "group": "tail",
                "num_classes": len(group_classes["tail"]),
                "validation_accuracy" if validation_only else "test_accuracy": final_test["tail_accuracy"],
                "val_accuracy_final": history[-1]["val_tail_accuracy"] if history else 0.0,
            },
        ]
        _write_csv(run_dir / "group_metrics.csv", group_rows)

        cm_rows = []
        for idx_r, row_vals in enumerate(final_test["confusion_matrix"]):
            row_dict = {"true_class": idx_r}
            for idx_c, val in enumerate(row_vals):
                row_dict[f"pred_{idx_c}"] = int(val)
            cm_rows.append(row_dict)
        _write_csv(run_dir / f"{prefix}confusion_matrix.csv", cm_rows)

        total_steps_run = int(sum(r["steps_in_epoch"] for r in comm_rows))
        comm_summary = estimate_communication_payload(
            dim=total_params,
            selected_count=comm_rows[-1]["selected_count"],
            actual_nonzero_count=comm_rows[-1]["actual_nonzero_count"],
            is_dense=comm_rows[-1]["is_dense"],
            num_workers=comm_rows[-1]["num_workers"],
            total_steps=total_steps_run,
        )

        final_summary = {
            "run_id": run_id,
            "metadata": metadata,
            "best_val": best_val_metrics,
            "final_val": history[-1] if history else {},
            "validation" if validation_only else "test": {
                "overall_accuracy": final_test["overall_accuracy"],
                "balanced_accuracy": final_test["balanced_accuracy"],
                "macro_precision": final_test["macro_precision"],
                "macro_recall": final_test["macro_recall"],
                "macro_f1": final_test["macro_f1"],
                "weighted_f1": final_test["weighted_f1"],
                "worst_class_accuracy": final_test["worst_class_accuracy"],
                "head_accuracy": final_test["head_accuracy"],
                "medium_accuracy": final_test["medium_accuracy"],
                "tail_accuracy": final_test["tail_accuracy"],
                "head_tail_gap_pp": final_test["head_tail_gap_pp"],
                "loss": final_test["loss"],
                "num_samples": final_test["num_samples"],
            },
            "best_val_checkpoint_validation" if validation_only else "best_val_checkpoint_test": best_val_test,
            "communication": comm_summary,
            "system": {
                **timing.snapshot(cumulative_wall_clock_sec),
                "total_wall_clock_sec": round(cumulative_wall_clock_sec, 4),
                "mean_epoch_duration_sec": round(
                    float(np.mean([r["epoch_duration_sec"] for r in resource_rows])), 4
                ),
                "mean_step_duration_ms": round(
                    float(np.mean([r["step_duration_ms_mean"] for r in resource_rows])), 4
                ),
                "mean_compression_time_ms": round(
                    float(np.mean([r["compression_time_ms_mean"] for r in resource_rows])), 4
                ),
                "mean_extra_compute_time_ms": round(
                    float(np.mean([r["extra_compute_time_ms_mean"] for r in resource_rows])), 4
                ),
                "max_gpu_memory_allocated_mb": round(
                    float(max(r["peak_gpu_memory_allocated_mb"] for r in resource_rows)), 3
                ),
                "max_gpu_memory_reserved_mb": round(
                    float(max(r["peak_gpu_memory_reserved_mb"] for r in resource_rows)), 3
                ),
            },
            "completed_at_utc": utc_now_iso(),
        }
        (run_dir / "final_metrics.json").write_text(
            json.dumps(final_summary, indent=2), encoding="utf-8"
        )
        _update_status(
            status_path,
            "completed",
            {"run_id": run_id, "completed_at_utc": final_summary["completed_at_utc"]},
        )
        append_jsonl(
            "logs/experiment_log.jsonl",
            {
                "event": "run_completed",
                "run_id": run_id,
                "val_overall_acc" if validation_only else "test_overall_acc": final_test["overall_accuracy"],
                "val_tail_acc" if validation_only else "test_tail_acc": final_test["tail_accuracy"],
            },
        )
        return final_summary

    except KeyboardInterrupt as exc:
        # Never overwrite latest.pt with partial mid-epoch state; latest.pt remains at last completed epoch.
        _update_status(status_path, "interrupted", {"run_id": run_id, "error": str(exc)})
        append_jsonl("logs/experiment_log.jsonl", {"event": "run_interrupted", "run_id": run_id})
        return {"run_id": run_id, "status": "interrupted"}
    except Exception as exc:
        tb = traceback.format_exc()
        _update_status(
            status_path,
            "failed",
            {"run_id": run_id, "error": repr(exc), "traceback": tb},
        )
        log_error_event(f"Run {run_id} failed: {exc}", context={"run_id": run_id, "traceback": tb})
        append_jsonl(
            "logs/experiment_log.jsonl",
            {"event": "run_failed", "run_id": run_id, "error": repr(exc)},
        )
        raise
    finally:
        timing_path.write_text(json.dumps(timing.snapshot(
            locals().get("cumulative_wall_clock_sec", 0.0)), indent=2), encoding="utf-8")
        signal.signal(signal.SIGINT, old_sigint)
