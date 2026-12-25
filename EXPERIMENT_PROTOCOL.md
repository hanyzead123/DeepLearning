## Stage 3A and preliminary LR tuning — completed evidence

Stage3A: 14/14 completed; LR tuning: 30/32 completed, 2 failed attempts retained. Both stages use validation-only evaluation. No official test metric was used for tuning or exposed by these runs.

See STAGE3A_REPORT.md, TUNING_RESULTS.md, tuning_results.csv and CORE_EXPERIMENT_PROPOSAL.md. Dedicated tables and figures are in results/stage3a and results/aggregated/validation_only. Exact executed sources/configs/tests are in evidence/stage3a_frozen; raw runs, checkpoint states and actual command logs are preserved. logs/stage3a/execution_measurements.json records test/suite end-to-end timings; frozen_source_manifest.json records source integrity. Historical pilot/audit outputs were not regenerated.

Single-seed differences are descriptive, with no significance claim. LR selection is predefined by validation balanced accuracy among finite full-budget completions (ties to lower LR). The 20-epoch IR10 choices require comparable MSGC/baseline tuning and transfer checks before the final LR map is frozen. Core/generalization/ablation/distributed suites remain unlaunched pending review.

---

> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

# Experiment Protocol

## 1. Experimental Integrity Rules
1. **No test leakage:** Validation splits are used exclusively for hyperparameter selection (including Random-K LR tuning), checkpoint selection, and configuration choices. The official CIFAR-10 / CIFAR-100 test sets (10,000 balanced images each) are evaluated only once on finalized runs.
2. **Identical splits across methods:** For each dataset and imbalance ratio (`IR`), the exact same `train_indices.json`, `validation_indices.json`, and `class_mapping.json` (verified by `manifest_id` and `manifest_sha256`) are shared across competing methods.
3. **Stage & configuration isolation:** Runs from different stages (`pilot`, `core_validation`, `core`, `ablation`, `generalization`, `distributed`, `lr_tuning`) or different epoch budgets/manifests are never silently mixed or cross-merged against mismatched baselines.
4. **Separate RNG streams:** Stochastic compressors use an isolated `torch.Generator` (`seed + 100003`) separate from DataLoader shuffling (`seed + 31`) and data augmentation (`seed + 17`). All generator states are persisted in checkpoints.
5. **Run unit:** Each training run (`run_id`) is the experimental unit. Single-seed variance (`n=1`) is reported as `N/A`, never `0.0`.

## 2. Dataset & Class Grouping Protocol
- Original CIFAR-10 / CIFAR-100 training set (50,000 images) is first partitioned deterministically using `data_seed` into:
  - Fixed balanced validation split: 500/class (CIFAR-10: 5,000) or 50/class (CIFAR-100: 5,000).
  - Remaining training pool: 4,500/class (CIFAR-10) or 450/class (CIFAR-100).
- Long-tailed training sets use exponential decay for class rank $c \in \{0, \dots, C-1\}$:
  $$n_c = \max\left(1, \left\lfloor n_{\max} \cdot \text{IR}^{-c / (C - 1)} \right\rfloor\right)$$
- **Controls:**
  - *Size-matched balanced controls* (`balanced_total_size`): match the exact total training size of `IR=10` or `IR=100` uniformly across classes while keeping the identical validation and test sets.
  - *Class-rank permutations* (`permute_classes=true`, `permute_seed`): permute class-to-rank assignment independently of `data_seed` so validation splits remain identical.
- Class groups are defined **before training begins** from recorded training frequencies:
  - **Head:** Highest-frequency 30% of classes (CIFAR-10: 3; CIFAR-100: 30).
  - **Medium:** Middle 40% of classes (CIFAR-10: 4; CIFAR-100: 40).
  - **Tail:** Lowest-frequency 30% of classes (CIFAR-10: 3; CIFAR-100: 30).
  - Balanced controls (`IR = 1`) explicitly label these as `arbitrary_reference_groups`.

## 3. Compression, Timing & Communication Protocol
- Global retention ratio $r \in \{1.0, 0.1, 0.05, 0.01, 0.001\}$ determines exact coordinate budget $K = \max(1, \lfloor r \cdot d \rfloor)$.
- Estimated sparse payload (FP32 values + uint32 indices + 16-byte metadata):
  $$\text{sparse\_bytes} = K \times (4 + 4) + 16, \qquad \text{dense\_bytes} = d \times 4$$
- Reports per-worker step bytes, epoch bytes, and cumulative training bytes, explicitly labeled as **estimated communication payloads**, never measured network throughput.
- GPU step, compression, and MSGC extra-compute sub-timers are CUDA-stream synchronized (`torch.cuda.synchronize`).

## 4. Staged Execution Plan
- **Stage 0:** Environment & CUDA verification, dataset integrity check, full `pytest` suite (32 tests).
- **Stage 1 (`configs/smoke_test.yaml`):** Simple CNN on small subset (2 epochs). Excluded from paper tables.
- **Stage 2 (`configs/pilot.yaml`):** 20-epoch ResNet-20 pilot on CIFAR-10-LT (`IR` 10 & 100, seed 42). Completed (16 completed, 2 failed Random-K).
- **Stage 2.5 (Audit):** Research integrity audit and methodological corrections (completed).
- **Stage 3A (`configs/core_validation.yaml`) & LR Tuning (`configs/randomk_lr_tuning.yaml`):** Focused 100-epoch seed-42 validation on CIFAR-10-LT (`IR` 10 & 100; ~2.1 hrs) + validation-only LR tuning for Random-K (~1.1 hrs).
- **Stage 3 (`configs/core.yaml`):** Full 3-seed CIFAR-10 matrix with balanced, size-matched balanced, and permuted controls.
- **Stage 4 (`configs/generalization.yaml`):** CIFAR-100-LT (ResNet-20) and CIFAR-10-LT (ResNet-18).
- **Stage 5 (`configs/ablation.yaml`):** Sensitivity to $\alpha$, EF, $\beta$, update frequency, normalization, budget-split, and random-importance negative control.
- **Stage 6 (`configs/distributed.yaml`):** Virtual multi-worker simulation (2 and 4 workers).
- **Stage 7:** Aggregation, statistical tests, figures, tables, and `research_export.zip`.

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
