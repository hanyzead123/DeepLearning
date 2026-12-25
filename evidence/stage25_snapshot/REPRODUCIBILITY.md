# Reproducibility Guide

## 1. Hardware & Software Baseline
- **OS:** Windows (64-bit)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (7.996 GB VRAM, Compute Capability 8.9)
- **Python:** 3.13.5 (64-bit)
- **PyTorch:** Local CUDA 12.6 wheel (`D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`, `torch==2.14.1+cu126`)
- **Dependencies:** Pinned in `requirements-lock.txt`.

## 2. Deterministic Controls & Seed Management
Every run configures and logs (`metadata.json` includes `code_version`, `config_hash`, `manifest_id`, `manifest_sha256`, `git_commit`, and `gpu_timing_synchronized`):
1. `random.seed(seed)`, `numpy.random.seed(seed)`, `torch.manual_seed(seed)`, `torch.cuda.manual_seed_all(seed)`
2. `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`
3. `torch.use_deterministic_algorithms(True, warn_only=True)`
4. Isolated `torch.Generator` instances:
   - DataLoader shuffling: `seed + 31` (or `seed + 1009 + w` per virtual worker)
   - Data augmentation (`CIFARTrainTransform`): `seed + 17`
   - Stochastic compressors (`RandomK`, `MSGC random_importance`): `seed + 100003`
5. Deterministic dataset manifests saved under `data/manifests/<manifest_id>/`.

## 3. Atomic Completed-Epoch Resumption
Checkpoints (`checkpoints/<run_id>/latest.pt`) are written atomically (`os.replace`) **only after an epoch completes cleanly** and persist:
- `epoch`
- `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`
- `compressor_state_dict` (residuals, MSGC importance EMA, step counters, and compressor RNG states)
- `rng_states` (Python, NumPy, PyTorch CPU/CUDA)
- `data_rng_states` (`loader_generator`, `data_aug_generator`, `worker_loader_generators`)
- `best_val_metrics`, `history`, `grad_diag_rows`, `comm_rows`, `resource_rows`, `last_layerwise`
- `cumulative_estimated_bytes`, `cumulative_wall_clock_sec`

Mid-epoch interruptions never overwrite `latest.pt`. Verified via `tests/test_audit_regressions.py::test_end_to_end_trainer_checkpoint_resumption_exact` (uninterrupted 4-epoch vs. 2+2 interrupted/resumed training match within `atol=1e-6` on CPU deterministic mode).

## 4. Limitations on Bitwise Determinism
While CPU deterministic execution matches within `atol=1e-6` across restarts, certain CUDA kernels (such as atomic reductions under `warn_only=True`) may exhibit tiny ULP-level floating-point variance on GPU. Primary multi-seed experiments therefore report all individual seed results alongside means, sample standard deviations, and paired CIs.
