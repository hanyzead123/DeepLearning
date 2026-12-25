## Stage 3A and preliminary LR tuning — completed evidence

Stage3A: 14/14 completed; LR tuning: 30/32 completed, 2 failed attempts retained. Both stages use validation-only evaluation. No official test metric was used for tuning or exposed by these runs.

See STAGE3A_REPORT.md, TUNING_RESULTS.md, tuning_results.csv and CORE_EXPERIMENT_PROPOSAL.md. Dedicated tables and figures are in results/stage3a and results/aggregated/validation_only. Exact executed sources/configs/tests are in evidence/stage3a_frozen; raw runs, checkpoint states and actual command logs are preserved. logs/stage3a/execution_measurements.json records test/suite end-to-end timings; frozen_source_manifest.json records source integrity. Historical pilot/audit outputs were not regenerated.

Single-seed differences are descriptive, with no significance claim. LR selection is predefined by validation balanced accuracy among finite full-budget completions (ties to lower LR). The 20-epoch IR10 choices require comparable MSGC/baseline tuning and transfer checks before the final LR map is frozen. Core/generalization/ablation/distributed suites remain unlaunched pending review.

---

> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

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

## Stage 3A preflight � 2026-12-04

The Python access block was resolved through approved execution outside the sandbox.
The existing Python 3.13.5 environment and local PyTorch 2.14.1+cu126 wheel were retained;
CUDA identifies NVIDIA GeForce RTX 4060 Laptop GPU. No dependency reinstall was needed.
Full pytest verification: 54 passed in 69.25 s, followed by 57 passed in 25.14 s after
additional validation guard/export regressions. Actual logs are in logs/stage3a/.
CPU and CUDA end-to-end checkpoint tests compare final model, optimizer, scheduler,
compressor and loader/augmentation RNG state. A real-data two-epoch validation-only
MSGC smoke test completed successfully on CUDA (gpu_smoke_v1.log).

Configuration/source hashes now gate skip/resume, checkpoints carry run identity,
explicit baseline IDs require compatible contexts, and duplicate experimental units
are rejected. Comparisons distinguish LR, model/compressor normalization, loss,
worker count, manifest hash and MSGC hyperparameters. Validation-only runs do not
load or evaluate official test arrays and are exported in separate namespaces.
Fixed balanced training probes in evaluation mode measure coordinate coverage and
directional alignment, not exact decomposition of the original augmented,
training-mode batch gradient. Probe execution preserves parameters, gradients,
normalization state, modes and RNG; non-intrusiveness is regression tested.

Only Stage 3A (14 runs) and preliminary LR tuning (32 attempts) are authorized.
Tuning maximizes best-checkpoint validation balanced accuracy among finite,
full-budget completions, breaking exact ties toward smaller LR; failed attempts
remain reported. No official test metrics enter selection. Freeze and verify an
isolated execution snapshot before training; preserve original pilot/audit evidence.
Full core, generalization, ablations and distributed suites remain unlaunched.

## Stage 3A preflight update — 2026-12-04

Stage 3A execution is blocked before verification. The existing `.venv` points to
Python 3.13.5 at `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe`,
which this session cannot execute (`Access is denied`, exit 103). The complete pytest
command and CUDA-resumption test command were attempted, but neither reached test
collection. They must not be reported as passing checks. Actual outputs are in
`evidence/stage3a_preflight/`. No dependencies were reinstalled.

Preflight source changes are written but unverified: configuration/source identity
checks before skipping or resuming; checkpoint identity checks; full source SHA-256
metadata; immutable existing manifest reuse and content-hash checks; comparison
contexts including LR, norm, loss, worker count and manifest hash; duplicate-unit
rejection; explicit-reference compatibility; validation-only evaluation and separate
validation CSV exports; and CPU/CUDA regression cases comparing model, optimizer,
scheduler, compressor and data-generator state. CUDA RNG states are restored from
CPU byte tensors. Probe diagnostics restore state through a finally block.

Validation-only runs do not construct an official test loader or write test results.
Final-epoch and best-checkpoint validation metrics, per-class tables and confusion
matrices are saved separately. Fixed balanced training probes in evaluation mode
measure coordinate coverage and directional alignment, not an exact decomposition
of the original training-batch gradient.

Planned Stage 3A: 14 runs; preliminary LR grid: 32 runs. Newly attempted training
runs: 0; newly completed: 0. All new metrics and selected learning rates remain
unavailable. No full core, generalization, ablation or distributed suite was launched.
See STAGE3A_REPORT.md, TUNING_RESULTS.md, and CORE_EXPERIMENT_PROPOSAL.md.
The original pilot/audit evidence remains preserved; the prior export is backed up
as evidence/stage3a_preflight/research_export_stage25.zip. Export packaging does
not regenerate historical pilot analyses. Current changes require verification
before any training launch.

### Required verification and execution commands after interpreter access is restored

Run each command with stdout/stderr saved to a fresh persistent log. Stop on any
critical test failure; GPU checks must actually execute on the RTX 4060, not skip.
The previous Stage 2.5 passing checks apply to the previous code only.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m pytest tests/test_audit_regressions.py -v -k 'checkpoint_resumption_exact and cuda'
.\.venv\Scripts\python.exe -m scripts.train --config configs/stage3a_gpu_smoke.yaml --run-id stage3a_preflight_gpu_msgc
```

Only after those gates pass, execute the two authorized suites sequentially, with
an end-to-end wall-clock timer and command outputs persisted:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/core_validation.yaml
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/randomk_lr_tuning.yaml
.\.venv\Scripts\python.exe -m scripts.analyze_results --stage core_validation
.\.venv\Scripts\python.exe -m scripts.analyze_results --stage lr_tuning
.\.venv\Scripts\python.exe -m scripts.summarize_tuning
```

Dedicated validation CSVs are placed under results/aggregated/validation_only and
results/tables/validation_only. The old generic plotting script is intended for
historical test-result aggregates; Stage 3A still needs dedicated validation figures.
Source/config mismatch is an error: do not bypass it by editing stored metadata.
Use a new run ID for changed configurations, and retain failed attempts and tracebacks.
Same-source/config interrupted runs may use --resume; earlier attempt files and
checkpoints are archived under the run's attempts directory. --retry-failed assigns
a new attempt ID. Duplicate completed attempts must never increase seed counts.
Do not execute configs/core.yaml until a final protocol has been reviewed.
