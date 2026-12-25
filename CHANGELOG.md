> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

# Changelog

All notable changes to the MSGC research repository will be documented in this file.

## [0.1.0] - 2026-12-04
### Added
- Initialized repository structure, environment tooling (`setup.ps1`, `requirements.txt`, `pyproject.toml`, `.gitignore`).
- Created research planning, decision log, protocol, reproducibility, literature review, and project log documents.

## [0.2.0] - 2026-12-04 (Stage 2.5 Research Integrity Audit)
### Changed
- Enforced strict stage/manifest/config isolation and duplicate-baseline checks in `src/analysis/aggregation.py`, `statistical_analysis.py`, and `plotting.py`.
- Fixed `n=1` sample std/CI reporting to return `NaN` (`N/A`) rather than `0.0`.
- Fixed checkpoint resumption in `src/training/checkpoints.py`, `trainer.py`, and `virtual_workers.py` to persist DataLoader/augmentation RNGs, all metric histories, and atomic completed-epoch checkpoints.
- Moved gradient probe diagnostics to 5 sampled pre-step points per diagnostic epoch with full state/RNG restoration and CUDA-synchronized sub-timers.
- Added cumulative byte tracking in `src/compression/accounting.py` and `communication_metrics.csv`.
### Added
- `randomk_unscaled` baseline, `configs/randomk_lr_tuning.yaml`, and `configs/core_validation.yaml` (Stage 3A).
- Size-matched balanced controls and independent `permute_seed` support in `src/datasets/long_tailed.py`.
- `tests/test_audit_regressions.py` and `AUDIT_REPORT.md`.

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


## Stage 3A and preliminary LR tuning — completed evidence

Stage3A: 14/14 completed; LR tuning: 30/32 completed, 2 failed attempts retained. Both stages use validation-only evaluation. No official test metric was used for tuning or exposed by these runs.

See STAGE3A_REPORT.md, TUNING_RESULTS.md, tuning_results.csv and CORE_EXPERIMENT_PROPOSAL.md. Dedicated tables and figures are in results/stage3a and results/aggregated/validation_only. Exact executed sources/configs/tests are in evidence/stage3a_frozen; raw runs, checkpoint states and actual command logs are preserved. logs/stage3a/execution_measurements.json records test/suite end-to-end timings; frozen_source_manifest.json records source integrity. Historical pilot/audit outputs were not regenerated.

Single-seed differences are descriptive, with no significance claim. LR selection is predefined by validation balanced accuracy among finite full-budget completions (ties to lower LR). The 20-epoch IR10 choices require comparable MSGC/baseline tuning and transfer checks before the final LR map is frozen. Core/generalization/ablation/distributed suites remain unlaunched pending review.
## 0.4.0-stage3b — 2026-12-05 — UNTESTED

- Separate completed training, active invocation and calendar timing; persist timing
  in checkpoints and a clean-stop ledger, with explicit unavailable legacy history.
- Prepare deterministic epoch-boundary worker reseeding, optional pinning/prefetch,
  asynchronous CUDA copies and reduced explicit synchronization; suppress redundant
  inner EF diagnostics. Keep numerical method and existing Random-K+EF convention.
- Add real-data FP32 batch128 profiling and common-Dense-trajectory diagnostics for
  minority energy, direction, sign agreement and error-feedback residuals.
- Add regression specifications and isolated validation configs: 20 LR runs,
  12 alpha candidates, 4 random-importance controls and 14 matched references.
- Add Stage3B analysis/compact-export helper, implementation report and exact manual
  PowerShell runbook. Preserve all historical evidence and frozen Stage3A sources.
- Edit-only delivery: no verification or experiment commands executed; no passing
  checks, measured speedup or new research result claimed.

---

