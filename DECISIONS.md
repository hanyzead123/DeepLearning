> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

# Methodological & Engineering Decisions Log

This file records important architectural, experimental, and methodological decisions, along with their rationale and implications.

## D-001: Native CIFAR Loader & Transformations (Avoiding Torchvision Dependency Conflicts)
- **Date:** 2026-12-04
- **Context:** The project uses a pre-built local PyTorch wheel (`torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`) on Python 3.13.5 / Windows. Installing `torchvision` from PyPI risks downgrading or replacing the local CUDA-enabled PyTorch wheel or failing due to ABI mismatches.
- **Decision:** Implement native PyTorch / Python CIFAR-10 and CIFAR-100 download, SHA-256/MD5 integrity verification, binary parsing, and tensor/PIL-free or NumPy/PIL-backed standard CIFAR data augmentation (`RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `Normalize`) directly in `src/datasets/`.
- **Rationale:** Guarantees zero dependency conflict with the local PyTorch CUDA wheel while providing full control over deterministic split indexing, validation split isolation, and reproducibility.

## D-002: Validation Split Creation Prior to Long-Tailed Subsampling
- **Date:** 2026-12-04
- **Context:** CIFAR-10 and CIFAR-100 provide 50,000 training images and 10,000 test images, with no official validation split.
- **Decision:** Deterministically split the 50,000 original training images into a balanced validation pool (e.g., 500 images/class for CIFAR-10 = 5,000 total; 50 images/class for CIFAR-100 = 5,000 total) and a remaining training pool (4,500/class for CIFAR-10; 450/class for CIFAR-100) *before* applying exponential long-tailed subsampling to the training pool.
- **Rationale:** Ensures the validation set remains completely balanced (matching the balanced official test set) and strictly disjoint from the training set, preventing test leakage during hyperparameter tuning and checkpoint selection.

## D-003: Global Gradient Compression Scope
- **Date:** 2026-12-04
- **Context:** Compression can be applied globally across all trainable parameters or layer-wise.
- **Decision:** Use global gradient compression across all trainable model parameters (weights, biases, BatchNorm affine parameters, and classifier head) as the primary protocol, flattened in a deterministic canonical parameter order. Layer-wise retention diagnostics are still recorded from the global mask.
- **Rationale:** Matches standard Top-$K$ / Deep Gradient Compression global thresholding conventions and guarantees exact global coordinate budget $K = \max(1, \lfloor r \cdot d \rfloor)$ across all baselines and MSGC. Parameter inclusion rules are identical across all methods.

## D-004: Controlled BatchNorm Handling in MSGC Importance & Virtual Workers
- **Date:** 2026-12-04
- **Context:** MSGC computes a separate tail-class gradient $h_t = \nabla_\theta \mathcal{L}_{\text{tail}}$ via `torch.autograd.grad`. Running an extra forward pass in `.train()` mode would update BatchNorm running mean/variance statistics twice (or bias them toward tail batches). Similarly, in multi-worker simulation, BatchNorm running stats would drift if updated sequentially per worker without care.
- **Decision:**
  1. For MSGC tail-gradient computation: temporarily freeze BatchNorm running stats (`track_running_stats` or saving/restoring `running_mean`, `running_var`, `num_batches_tracked`) or compute per-sample/tail loss directly from the *already computed* forward pass logits of the training batch!Wait: computing $\mathcal{L}_{\text{tail}}$ directly from the training batch's forward logits (restricted to tail-class indices) via `torch.autograd.grad(..., retain_graph=True)` uses the exact same forward activations and BatchNorm statistics as $\mathcal{L}_{\text{full}}$ — **zero extra forward pass and zero extra BatchNorm updates**! When `update_freq > 1`, on steps where tail importance is not updated, `retain_graph=False` saves memory and compute.
  2. For virtual multi-worker simulation (Mode B): freeze/restore BatchNorm running statistics across workers or support GroupNorm/eval-BN options cleanly, and aggregate synchronized BN stats or use standard worker-averaged BN updates documented explicitly.
- **Rationale:** Reusing the forward pass logits for $\mathcal{L}_{\text{tail}}$ avoids an extra forward pass, eliminates BatchNorm running-stat drift, and leaves `param.grad` from $\mathcal{L}_{\text{full}}$ completely untouched.

## D-005: Separate RNG Streams for Data vs. Compressor Randomness
- **Date:** 2026-12-04
- **Context:** Random-$K$ and stochastic compressors consume random numbers every training step. If they share the global PyTorch/NumPy RNG stream, data shuffling and data augmentation diverge from Dense SGD / Top-$K$.
- **Decision:** Pass a dedicated `torch.Generator` (seeded deterministically from the run seed) exclusively to stochastic compressors (e.g., Random-$K$). Keep data loader shuffling and augmentation isolated from compressor RNG consumption.
- **Rationale:** Ensures paired runs (Dense SGD vs. Top-$K$ vs. Random-$K$ vs. MSGC) see the exact same batch ordering and augmentations for a given seed.

## D-006: Communication Payload Accounting Convention
- **Date:** 2026-12-04
- **Context:** Reporting 1% retention as "100x compression" ignores index overhead.
- **Decision:** Estimate sparse payload as $\text{sparse\_bytes} = K \times (4 + 4) + \text{metadata\_bytes}$ (FP32 values + uint32 indices + 16-byte header) vs. $\text{dense\_bytes} = d \times 4$, and label all communication figures explicitly as **estimated communication payloads** rather than measured network throughput.
- **Rationale:** Provides realistic communication accounting (e.g., 1% retention yields $\approx 50\times$ payload reduction, not $100\times$) and maintains scientific accuracy.

## D-007: Strict Stage/Manifest/Config Isolation and Non-Zero-Variance Guard
- **Date:** 2026-12-04
- **Context:** Stage 2.5 audit found `aggregation.py` and `statistical_analysis.py` could cross-merge runs from different stages, epoch budgets, dataset manifests, or loss types, and reported `std = 0.0` when `n = 1`.
- **Decision:** Require strict matching on `(stage, dataset, imbalance_ratio, manifest_id, model, norm_type, epochs, loss_type, seed, num_virtual_workers)` (or explicit `reference_baseline_id`), raise `ValueError` on duplicate dense baselines, stratify all plots per stage/manifest/retention, and return `NaN` (rendered `N/A`) for `n < 2` sample variance.

## D-008: Completed-Epoch-Only Atomic Checkpointing with Full Data-RNG Persistence
- **Date:** 2026-12-04
- **Context:** DataLoader/augmentation generator states and diagnostic/communication/resource histories were not saved in checkpoints, and `KeyboardInterrupt` risked overwriting `latest.pt` with partial mid-epoch weights.
- **Decision:** Save `latest.pt` atomically (`os.replace`) **only at completed epoch boundaries**, persisting `loader_generator`, `data_aug_generator`, `worker_loader_generators`, and all history tables. Never write partial mid-epoch state on interrupt.

## D-009: Size-Matched Balanced Controls and Independent Permutation Seeds
- **Date:** 2026-12-04
- **Context:** Standard balanced CIFAR-10 (`45,000` samples) has 2.45x–4.03x more training examples than `IR=10` (`18,388`) and `IR=100` (`11,165`).
- **Decision:** Add size-matched balanced training manifests (`balanced_total_size`) and independent `permute_seed` class-rank permutations while sharing the identical fixed 5,000-sample balanced validation split and 10,000-sample test split, and label balanced groups explicitly as `arbitrary_reference_groups`.

## D-010: Pre-Step Multi-Step Probe Diagnostics and Synchronized GPU Sub-Timers
- **Date:** 2026-12-04
- **Context:** End-of-epoch probe diagnostics evaluated post-step weights against pre-step final-batch compression masks, and CUDA sub-timers lacked stream synchronization.
- **Decision:** Sample 5 evenly spaced training steps on diagnostic epochs **before `optimizer.step()`** at the exact pre-step model weights, restore all `.grad`/BN/RNG states afterward, and wrap GPU compression/tail-grad timers with `torch.cuda.synchronize()`.

## D-011: Staged Gate via Stage 3A (`core_validation.yaml`) and Validation-Only Random-K LR Tuning
- **Date:** 2026-12-04
- **Context:** Full `core.yaml` expanded with balanced/permuted controls (`252` runs × 100 epochs) requires ~55–60 hours on a single RTX 4060 Laptop GPU.
- **Decision:** Introduce `configs/core_validation.yaml` (14 runs, ~2.1 hours) and `configs/randomk_lr_tuning.yaml` (32 short runs, ~1.1 hours, validation-only selection) prior to launching multi-day full-matrix runs.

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
## Stage 3B decisions — 2026-12-05 — implementation UNTESTED

1. **Separate timing semantics.** Completed training intervals, cumulative active
   invocations and calendar elapsed time are different quantities. Keep old training
   time fields as compatibility aliases. Persist new timing state and a clean-stop
   ledger; do not fabricate missing legacy execution history or rewrite old tables.
2. **Preserve the scientific method.** The original MSGC score/EMA/EF and existing
   budget-split variant are unchanged. Existing unscaled Random-K+EF is the sole
   Random-K+EF baseline. Random importance uses the existing MSGC variant.
3. **Profile before adopting workers.** Research configs keep zero loader workers;
   worker0/2/4 are profiling settings. Reseed explicit augmentation generators at
   worker startup and restart workers each epoch. Reject persistent workers and
   multiprocess loaders in virtual-worker training until their RNG state is supported.
   Exact continuation applies to an identical loader configuration, not across counts.
4. **Retain FP32/batch128.** Disable TF32 in Stage3B. Pinning, asynchronous transfers
   and fewer explicit barriers preserve operation order. Finite checks stay enabled.
   Unsynchronized component timers are host/enqueue observations; use epoch wall
   timing and separate CPU/CUDA traces for performance interpretation.
5. **Match gradient states explicitly.** Replay identical full/minority gradients
   into compressors on a common Dense trajectory, maintaining independent EF/RNG/EMA
   histories. Keep training-mode shared-logit diagnostics distinct from fixed eval-mode
   probes and from separately trained accuracy experiments.
6. **Isolate Stage3B.** Use new run/checkpoint/analysis/export paths and strict source/
   config identity checks. Do not resume frozen Stage3A checkpoints under new code or
   reuse historical results as matched new-source references without an equivalence audit.
7. **Predefine validation selection.** Prepare 20 IR10/20-epoch LR runs; fixed-LR .1,
   100-epoch alpha/control/reference blocks contain 12/4/14 runs. Select within complete
   planned LR or three-alpha groups by best validation balanced accuracy among finite
   full-budget completions, ties to lower LR/alpha. Retain failures. Alpha0/.25 references
   and random controls are descriptive anchors, not extra selectable candidates.
   Do not infer transfer or freeze final core hyperparameters from seed42 alone.
8. **Honor edit-only execution.** All Stage3B functionality, tests and commands are
   untested until the user executes MANUAL_RUN_STAGE3B.md. No installations, tests,
   smoke checks, profiling, training, analysis, exports or full suite were executed.

See STAGE3B_IMPLEMENTATION_REPORT.md for limitations and exact file responsibilities.

---

