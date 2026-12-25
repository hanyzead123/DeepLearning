# Stage 2.5 Research Integrity Audit Report

**Audit Date:** 2026-12-04  
**Code Version:** `0.2.0`  
**Scope:** Full methodological, statistical, reproducibility, checkpointing, diagnostic, and baseline-fairness audit conducted after Stage 2 Pilot (16 completed, 2 failed runs) and prior to launching Stage 3 core experiments.  
**Preservation Guarantee:** All original pilot raw outputs, logs, statuses, and failed Random-K runs under `results/runs/pilot_*` were preserved untouched.

---

## 1. Identified Issues, Root Causes, and Implemented Corrections

### 1.1 Statistical Aggregation, Cross-Stage Mixing, and Single-Seed Variance
- **Issue 1A (Incomplete Grouping Keys):** `src/analysis/aggregation.py` grouped `aggregated_results.csv` without `manifest_id`, `norm_type`, `epochs`, `lr`, `randomk_scale_mode`, `beta`, `use_error_feedback`, `norm_mode`, `update_freq`, or `msgc_variant`. Ablations varying `beta`, `update_freq`, `norm_mode`, or `variant` at `alpha=0.25` would have collapsed together.
- **Issue 1B (Many-to-Many Merge & Stage Mixing):** `aggregation.py` and `statistical_analysis.py` merged compressed runs against dense baselines only on `["dataset", "imbalance_ratio", "model", "seed", "num_virtual_workers"]`, omitting `stage`, `epochs`, `manifest_id`, `norm_type`, and `loss_type`. If both 20-epoch pilot and 100-epoch core runs existed, a Cartesian many-to-many join would occur.
- **Issue 1C (Plotting Cross-Contamination):** `src/analysis/plotting.py` averaged across different stages, imbalance ratios, and retention ratios in Figures 02–15 (`fig06`, `fig07`, `fig09`–`fig11`, `fig13`–`fig14`).
- **Issue 1D (Unavailable Variance Reported as Zero):** `src/analysis/statistical_analysis.py` returned `std = 0.0` and `std_diff = 0.0` for `n = 1` runs, formatting them as `+/- 0.00`.
- **Root Cause:** Initial aggregation/plotting helpers assumed a single homogeneous stage and relied on minimal merge keys.
- **Corrections Implemented:**
  - Enforced strict grouping across all 19 configuration/stage/manifest/ablation fields in [aggregation.py](file:///d:/Deep/src/analysis/aggregation.py).
  - Implemented `compute_matched_disparity_df(...)` with explicit `reference_baseline_id` support, strict 10-field match keys, and an explicit duplicate-baseline guard raising `ValueError` instead of silent many-to-many joins.
  - Added `--stage` filtering to [analyze_results.py](file:///d:/Deep/scripts/analyze_results.py) and [generate_figures.py](file:///d:/Deep/scripts/generate_figures.py), and stratified all figures in [plotting.py](file:///d:/Deep/src/analysis/plotting.py) by `(stage, manifest_id, model, epochs, retention_ratio)`.
  - Updated `summarize_group_stats` and `paired_comparison` in [statistical_analysis.py](file:///d:/Deep/src/analysis/statistical_analysis.py) to return `NaN` when `n < 2`, format single-seed values as `N/A`, report 95% Student-$t$ CIs when `n >= 2`, and list every individual seed run explicitly.

### 1.2 Checkpoint Resumption Gaps
- **Issue 2A (DataLoader & Augmentation Generators Not Saved):** `loader_gen`, `data_aug_gen`, and `worker_loader_generators` were not persisted in checkpoints, causing batch shuffling and data augmentations to reset upon resumption.
- **Issue 2B (Diagnostic/Resource Histories Lost on Resume):** `grad_diag_rows`, `comm_rows`, `resource_rows`, `last_layerwise`, `cumulative_estimated_bytes`, and `cumulative_wall_clock_sec` were initialized as empty lists after `load_checkpoint` and lost on resume.
- **Issue 2C (Partial-Epoch Checkpoint Overwrite):** The `KeyboardInterrupt` handler in `trainer.py` previously saved `latest.pt` using partially mutated mid-epoch model/optimizer/compressor states labeled as `epoch - 1`.
- **Root Cause:** Checkpointing only saved model/optimizer/scheduler/compressor tensors and scalar `history`.
- **Corrections Implemented:**
  - Extended `save_checkpoint` and `load_checkpoint` in [checkpoints.py](file:///d:/Deep/src/training/checkpoints.py) to atomically persist `loader_generator`, `data_aug_generator`, `worker_loader_generators`, all four history tables (`history`, `grad_diag_rows`, `comm_rows`, `resource_rows`, `last_layerwise`), and cumulative communication/wall-clock totals.
  - Updated [trainer.py](file:///d:/Deep/src/training/trainer.py) and [virtual_workers.py](file:///d:/Deep/src/training/virtual_workers.py) to write `latest.pt` atomically **only at completed epoch boundaries**, and removed the mid-epoch emergency save in `except KeyboardInterrupt`.
  - Verified exact equivalence between uninterrupted 4-epoch training and interrupted-then-resumed (2+2 epochs) training (`atol=1e-6` across weights, losses, probe diagnostics, and cumulative bytes).

### 1.3 Baseline Fairness & Random-K Controls
- **Issue 3:** Unbiased `randomk` ($d/K$ scaling) diverged at 1% retention (`100x` variance amplification at `lr=0.1`), while unscaled Random-K and validation-only LR tuning were not wired into standard suite configs.
- **Corrections Implemented:**
  - Added `randomk_unscaled` (`scale_mode="unscaled"`) alongside `randomk` (`scale_mode="unbiased"`) and `randomk_ef` (contractive unscaled Random-K + EF) in [src/compression/\_\_init\_\_.py](file:///d:/Deep/src/compression/__init__.py).
  - Extended [run_experiments.py](file:///d:/Deep/scripts/run_experiments.py) with `lrs` matrix support and created [randomk_lr_tuning.yaml](file:///d:/Deep/configs/randomk_lr_tuning.yaml) (`lrs: [0.1, 0.03, 0.01, 0.003]`, 20 epochs, selected strictly by validation balanced accuracy) with comparable tuning for `topk_ef`.
  - Preserved the two original failed pilot `randomk` runs untouched in `results/runs/` and `failed_runs.csv`.

### 1.4 Dataset Controls
- **Issue 4:** Missing size-matched balanced training controls (e.g., `18,388` and `11,165` samples matching `IR=10` and `IR=100` for CIFAR-10) and independent `permute_seed` for class-rank permutations; balanced group semantics were not explicitly propagated into `metadata.json`.
- **Corrections Implemented:**
  - Extended [long_tailed.py](file:///d:/Deep/src/datasets/long_tailed.py) with `balanced_total_size`, independent `permute_seed`, deterministic `manifest_id` + `manifest_sha256`, and `group_semantics` (`"arbitrary_reference_groups"` vs `"frequency_ranked_groups"`).
  - Updated [prepare_data.py](file:///d:/Deep/scripts/prepare_data.py) and generated 14 manifests (retaining the identical 5,000-image validation split and 10,000-image official test split across all controls).

### 1.5 Gradient-Level Diagnostics & GPU Timing
- **Issue 5A (Single End-of-Epoch Probe on Mismatched State):** Diagnostics previously ran once after the epoch completed (post-step weights) using `selected_indices` from the pre-step final batch.
- **Issue 5B (Asynchronous CUDA Sub-Timers):** Compression and tail-gradient extraction timers did not synchronize CUDA streams.
- **Issue 5C (Missing Cumulative Bytes & Tail Update Frequency):** `communication_metrics.csv` lacked per-epoch and cumulative byte totals; `gradient_metrics.csv` lacked tail-batch presence frequency, valid MSGC update frequency, and `tail_minus_head_energy_retention`.
- **Corrections Implemented:**
  - Updated [trainer.py](file:///d:/Deep/src/training/trainer.py) and [virtual_workers.py](file:///d:/Deep/src/training/virtual_workers.py) to evaluate probe diagnostics across `diag_sample_steps=5` evenly spaced training steps **before `optimizer.step()`** at the exact weights that produced `selected_indices` and `compressed_grad`.
  - Hardened [gradient_analysis.py](file:///d:/Deep/src/analysis/gradient_analysis.py) to snapshot and restore `.grad`, BatchNorm running stats, `model.training`, and global RNG states, and added `tail_minus_head_energy_retention`.
  - Wrapped GPU compression and tail-gradient extraction timers with `torch.cuda.synchronize(device)` (`gpu_timing_synchronized: true`), and recorded `steps_in_epoch`, `epoch_estimated_bytes`, and `cumulative_estimated_bytes` in [accounting.py](file:///d:/Deep/src/compression/accounting.py) and `communication_metrics.csv`.

---

## 2. Files Changed / Added
- **Modified:** [aggregation.py](file:///d:/Deep/src/analysis/aggregation.py), [statistical_analysis.py](file:///d:/Deep/src/analysis/statistical_analysis.py), [plotting.py](file:///d:/Deep/src/analysis/plotting.py), [gradient_analysis.py](file:///d:/Deep/src/analysis/gradient_analysis.py), [checkpoints.py](file:///d:/Deep/src/training/checkpoints.py), [trainer.py](file:///d:/Deep/src/training/trainer.py), [virtual_workers.py](file:///d:/Deep/src/training/virtual_workers.py), [long_tailed.py](file:///d:/Deep/src/datasets/long_tailed.py), [accounting.py](file:///d:/Deep/src/compression/accounting.py), [src/compression/\_\_init\_\_.py](file:///d:/Deep/src/compression/__init__.py), [prepare_data.py](file:///d:/Deep/scripts/prepare_data.py), [run_experiments.py](file:///d:/Deep/scripts/run_experiments.py), [analyze_results.py](file:///d:/Deep/scripts/analyze_results.py), [generate_figures.py](file:///d:/Deep/scripts/generate_figures.py), [export_research.py](file:///d:/Deep/scripts/export_research.py), [core.yaml](file:///d:/Deep/configs/core.yaml), [smoke_test.yaml](file:///d:/Deep/configs/smoke_test.yaml).
- **Added:** [core_validation.yaml](file:///d:/Deep/configs/core_validation.yaml), [randomk_lr_tuning.yaml](file:///d:/Deep/configs/randomk_lr_tuning.yaml), [test_audit_regressions.py](file:///d:/Deep/tests/test_audit_regressions.py), [AUDIT_REPORT.md](file:///d:/Deep/AUDIT_REPORT.md).

---

## 3. Verification Commands and Actual Outcomes

| Check | Command | Actual Outcome |
|---|---|---|
| **Full Unit & Regression Suite** | `.\.venv\Scripts\python.exe -m pytest tests -v` | **32 passed in 31.71s** (26 existing + 6 new audit regression tests; 0 failed, 0 skipped). |
| **Control Dataset Manifests** | `.\.venv\Scripts\python.exe -m scripts.prepare_data` | **14 manifests generated** cleanly (CIFAR-10 & CIFAR-100: IR $\in \{1, 10, 50, 100\}$, 4 size-matched balanced controls, 2 permuted-rank splits). |
| **GPU Smoke Verification** | `.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/smoke_test.yaml` & `scripts.train --run-id smoke_audit_v2_msgc` | **Passed on RTX 4060 GPU** (`randomk_unscaled` `0.60s`/ep; `smoke_audit_v2_msgc` `0.57s`/ep with `gpu_timing_synchronized: true`, `diag_steps_sampled=5`, cumulative bytes recorded). |
| **Pilot-Only Re-Analysis** | `.\.venv\Scripts\python.exe -m scripts.analyze_results --stage pilot` & `scripts.generate_figures --stage pilot` | **Passed** — 16 completed + 2 failed pilot runs isolated cleanly; `N/A` reported for `n=1` std; raw pilot directories untouched. |

---

## 4. Revised Experiment Counts & Computational Budget (RTX 4060 Laptop GPU)

Based on measured Stage 2 pilot timings (~`4.2–6.5s`/epoch for `IR=100` / `IR=10` on ResNet-20; ~`222–255 MiB` peak VRAM):

| Suite | Config File | Runs | Epochs/Run | Estimated Wall-Clock Time |
|---|---|---:|---:|---|
| **Stage 3A (Focused Validation)** | `configs/core_validation.yaml` | **14** | 100 | **~2.1 hours** (`IR` 10 & 100, seed 42, `dense`, `topk`, `topk_ef`, `msgc`) |
| **Random-K LR Tuning (Val-Only)** | `configs/randomk_lr_tuning.yaml` | **32** | 20 | **~1.1 hours** (`lrs: [0.1, 0.03, 0.01, 0.003]`, `IR=10`) |
| **Stage 3 (Full Core + Controls)** | `configs/core.yaml` | **252** | 100 | **~55–60 hours** (6 splits × 14 method/ret conditions × 3 seeds) |
| **Stage 4 (Generalization)** | `configs/generalization.yaml` | **51** | 100 | **~10–14 hours** |
| **Stage 5 (Ablations)** | `configs/ablation.yaml` | **42** | 100 | **~5–7 hours** |
| **Stage 6 (Virtual Multi-Worker)** | `configs/distributed.yaml` | **18** | 100 | **~2.5–3.5 hours** |

> **Recommendation:** Execute **Stage 3A** (`configs/core_validation.yaml`, ~2.1 hours) and `configs/randomk_lr_tuning.yaml` (~1.1 hours) first before committing to the ~55–60 hour full `configs/core.yaml` matrix (which can also be trimmed to prioritized splits after Stage 3A).

---

## 5. Remaining Limitations
1. Existing Stage 2 pilot runs (`results/runs/pilot_*`) were preserved unmodified and therefore reflect the original 20-epoch schedule, single end-of-epoch probe diagnostic, and unsynchronized sub-timers; all future runs (`0.2.0`) use the corrected pipeline.
2. Three random seeds (`42, 123, 2026`) provide initial variance estimates but limited statistical power for small effect sizes.
3. Communication metrics remain estimated payload sizes (`K*(4+4) + 16` bytes), not physical network measurements.
4. `test_end_to_end_trainer_checkpoint_resumption_exact` documents deterministic tolerance `atol=1e-6` on CPU (`deterministic=True`); CUDA atomic ops may exhibit tiny ULP differences across runs.
