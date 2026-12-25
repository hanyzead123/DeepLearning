> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

# Project Development and Research Log

This file is an append-only scientific and engineering log. Earlier entries are never deleted to conceal errors or negative results.

## Entry 001 — Phase 1: Foundation & Environment Initialization

- **Date:** 2026-12-04 18:40 (UTC+2)
- **Stage:** Phase 1 — Foundation
- **Task ID:** P1-001
- **Status:** In progress

### Objective
Verify compatibility between Python 3.13.5, the local CUDA 12.6 PyTorch wheel (`D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`), and the NVIDIA GeForce RTX 4060 Laptop GPU, and establish the modular repository structure and foundation documentation.

### Actions Performed
- Inspected preinstalled Python 3.13.5 and NVIDIA GPU via `nvidia-smi`.
- Confirmed presence of `D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`.
- Created `.venv` using Python 3.13.5.
- Initiated installation of the local PyTorch CUDA wheel into `.venv`.
- Conducted literature verification via web search for foundational and recent gradient compression, error feedback, long-tailed recognition, and compression-bias papers (including verification of the indexed query *"Who Gets Dropped by Gradient Compression? Minority Groups in Sparsified Federated Learning"*).
- Created foundation documents: `RESEARCH_PLAN.md`, `DECISIONS.md`, `CHANGELOG.md`, `RESULTS_SUMMARY.md`, `PAPER_OUTLINE.md`, `EXPERIMENT_PROTOCOL.md`, `REPRODUCIBILITY.md`, `RELATED_WORK.md`, `REFERENCES.bib`, `.gitignore`, `pyproject.toml`, `requirements.txt`.

### Commands Executed
- `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe --version`
- `nvidia-smi`
- `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m venv .venv`
- `.\.venv\Scripts\python.exe -m pip install --upgrade pip; .\.venv\Scripts\python.exe -m pip install "D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl"`

### Observations
- `nvidia-smi` reports `NVIDIA GeForce RTX 4060 ...` with `8188 MiB` VRAM, Driver `617.42`, CUDA UMD `13.4`.
- Python version confirmed as `Python 3.13.5`.
- Sandboxed `py -0p` could not discover Python installations via the Windows launcher, whereas invoking `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe` directly succeeded.
- Literature search confirmed *"Who Gets Dropped by Gradient Compression? Minority Groups in Sparsified Federated Learning"* does not correspond to a verified published paper verbatim and is treated as an open empirical hypothesis.

### Errors & Solutions
- *Error:* Initial `pip install` inside standard sandbox failed with `NewConnectionError` (`getaddrinfo failed`) when fetching PyTorch dependencies (`filelock`).
- *Solution:* Re-ran `pip install` with network access (`BypassSandbox: true`) while still pointing strictly to the local PyTorch wheel.

### Decisions
- Recorded D-001 through D-006 in `DECISIONS.md` (native CIFAR loader to protect the local PyTorch wheel, pre-subsampling balanced validation split, global compression scope, zero-overhead forward-logit reuse for MSGC tail gradients, isolated compressor RNG stream, and realistic sparse payload accounting).

### Current Limitations
- PyTorch wheel installation and general dependency installation are still completing; CUDA forward/backward verification has not yet run.

### Next Steps
- Complete dependency installation and lock `requirements-lock.txt`.
- Implement `setup.ps1`, `src/utils/environment.py`, and `scripts/check_environment.py`.
- Execute CUDA verification and generate `results/environment_report.json`.

---

## Entry 002 — Stage 0 & Stage 1: Environment Verification, Unit Tests, Data Prep, and Smoke Tests

- **Date:** 2026-12-04 19:17 (UTC+2)
- **Stage:** Stage 0 & Stage 1
- **Task ID:** P1-002
- **Status:** Completed

### Objective
Install all project dependencies without altering the local PyTorch CUDA wheel, verify CUDA forward/backward execution, run the full unit test suite, download and verify CIFAR-10/100 splits, and validate the end-to-end training pipeline via Stage 1 smoke tests.

### Actions Performed
- Installed `D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl` and `requirements.txt` into `.venv`.
- Locked exact installed versions into `requirements-lock.txt`.
- Implemented native CIFAR-10/100 downloader with MD5 verification and retry logic (`src/datasets/cifar.py`), transforms (`src/datasets/transforms.py`), exponential long-tailed splitting (`src/datasets/long_tailed.py`), models (`SimpleCNN`, `ResNet-20`, `ResNet-18`), baselines (`dense`, `topk`, `randomk`, `topk_ef`, `randomk_ef`, `weighted_ce`, `weighted_topk_ef`), MSGC (`src/compression/msgc.py`), single-GPU & virtual-worker trainers, statistical/plotting/export tools, and 26 unit tests across 8 test modules.
- Executed `scripts.check_environment`, `pytest tests -v`, `scripts.prepare_data`, and `scripts.run_experiments --config configs/smoke_test.yaml`.

### Commands Executed
- `.\.venv\Scripts\python.exe -m scripts.check_environment`
- `.\.venv\Scripts\python.exe -m pip freeze | Out-File -FilePath requirements-lock.txt -Encoding utf8`
- `.\.venv\Scripts\python.exe -m pytest tests -v`
- `.\.venv\Scripts\python.exe -m scripts.prepare_data`
- `.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/smoke_test.yaml`

### Observed Results
- `scripts.check_environment`: Python 3.13.5 (64bit), PyTorch `2.14.1+cu126` (CUDA 12.6), `NVIDIA GeForce RTX 4060 Laptop GPU` (CC 8.9, 7.996 GB VRAM), GPU forward/backward passed (`loss=2.4619`, `2336.07 ms`), `pip check` passed, `129.329 GB` disk free. Saved to `results/environment_report.json`.
- `pytest tests -v`: **26 passed in 48.75s** (0 failures, 0 skipped).
- `scripts.prepare_data`: Verified MD5 and prepared 8 manifests (`cifar10` and `cifar100` for `IR` in `{1, 10, 50, 100}`, balanced `val=5000`, `test=10000`).
- Smoke tests (`configs/smoke_test.yaml`): 6 runs (`dense`, `topk`, `randomk`, `topk_ef`, `randomk_ef`, `msgc`) completed cleanly on GPU, generating all required run artifacts.

### Errors & Solutions
- *Error:* `urllib.request.urlretrieve` hit `ConnectionResetError: [WinError 10054]` during initial `cifar10` download from `cs.toronto.edu`.
- *Solution:* Added chunked streaming with User-Agent header, 60s timeout, and 4x retry backoff in `src/datasets/cifar.py`; subsequent download and MD5 checks succeeded.

### Decisions
- Smoke tests are marked `is_smoke_test: true` in metadata and automatically excluded from research aggregation tables/figures.

### Next Steps
- Execute Stage 2 pilot suite (`configs/pilot.yaml`, 18 runs, 20 epochs each) to profile runtime, GPU memory, and initial compression disparity behavior.

---

## Entry 003 — Stage 2: Pilot Study Execution, Failure Logging, and Resource Profiling

- **Date:** 2026-12-04 19:56 (UTC+2)
- **Stage:** Stage 2 — Pilot Investigation
- **Task ID:** P2-001
- **Status:** Completed

### Objective
Execute `configs/pilot.yaml` (CIFAR-10-LT, ResNet-20, `IR` 10 & 100, retention 10% & 1%, 20 epochs, seed 42) to profile GPU memory, epoch duration, and preliminary compression disparity before launching full 100-epoch suites.

### Actions Performed
- Executed `configs/pilot.yaml` (`18` planned runs).
- Updated `scripts/run_experiments.py` after run 5 failed so subsequent runs continue and failed runs are preserved cleanly (with `--fail-fast` and `--retry-failed` flags added).
- Resumed `configs/pilot.yaml --resume` to finish all 18 runs (`16` completed, `2` failed due to numerical divergence).
- Ran `scripts.analyze_results` and `scripts.generate_figures`.
- Updated `RESULTS_SUMMARY.md` with exact pilot metrics and runtime/VRAM budget estimates.

### Commands Executed
- `.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/pilot.yaml`
- `.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/pilot.yaml --resume`
- `.\.venv\Scripts\python.exe -m scripts.analyze_results`
- `.\.venv\Scripts\python.exe -m scripts.generate_figures`

### Observed Results
- **Completed:** 16/18 runs; **Failed (preserved):** 2/18 runs (`randomk` at 1% retention for `IR=10` and `IR=100`, both diverged to non-finite gradients at Epoch 2 due to `100x` unbiased $d/K$ scaling at `lr=0.1`).
- **Disparity:** 1% `topk` without EF at `IR=10` produced `+28.73 pp` Compression Disparity (`TailDrop = +42.50 pp` vs `HeadDrop = +13.77 pp`).
- **MSGC vs Top-K+EF (20 epochs):** MSGC ($\alpha=0.25$) improved tail accuracy at 10% retention (`+3.80 pp` at `IR=10`, `+2.20 pp` at `IR=100`), while at 1% retention it gained `+1.38 pp` overall at `IR=10` but trailed `topk_ef` on tail accuracy (`-1.07 pp` at `IR=10`, `-2.13 pp` at `IR=100`).
- **System usage:** Peak GPU memory `222–255 MiB`; MSGC wall-clock overhead ~20–24% vs `topk_ef`. Estimated full 100-epoch `core.yaml` (108 runs) runtime: ~15–20 hours.
- **Outputs:** 92 figure files generated in `results/figures/` and Tables 1–6 in `results/tables/`.

### Errors & Solutions
- *Error:* `pilot_cifar10_ir10_resnet20_randomk_r0.01_s42` raised `FloatingPointError` (non-finite gradients) and stopped the batch runner before runs 6–18.
- *Solution:* Added per-run exception catching and `--fail-fast` / `--retry-failed` flags in `scripts/run_experiments.py`; resumed suite cleanly.

### Decisions
- Per Section 15 ("Do not launch every extended experiment automatically before reviewing pilot resource usage"), pause after Stage 2 pilot + research export verification to present the ~15–20 hour `core.yaml` runtime budget to the user before launching multi-hour 100-epoch suites.

### Next Steps
- Run `scripts.export_research` to verify `research_export/` and `research_export.zip`.
- Present Phase 1–5 verified progress and exact commands for the user to launch `core.yaml`, `generalization.yaml`, `ablation.yaml`, and `distributed.yaml` (or confirm running them).

---

## Entry 004 — Stage 2.5: Research Integrity Audit and Methodological Corrections

- **Date:** 2026-12-04 20:43 (UTC+2)
- **Stage:** Stage 2.5 — Research Integrity Audit
- **Task ID:** P2.5-001
- **Status:** Completed

### Objective
Conduct a comprehensive audit of statistical aggregation, checkpoint resumption, baseline fairness, dataset controls, gradient-level diagnostics, and communication/resource reporting prior to launching Stage 3 core experiments, while preserving all Stage 2 pilot evidence intact.

### Actions Performed
- Audited `src/analysis/{aggregation,statistical_analysis,plotting,gradient_analysis}.py`, `src/training/{trainer,checkpoints,virtual_workers}.py`, `src/datasets/long_tailed.py`, `src/compression/{__init__,accounting}.py`, and `scripts/{run_experiments,analyze_results,generate_figures,prepare_data,export_research}.py`.
- Fixed stage/manifest/ablation isolation, duplicate-baseline guards, `n=1` `NaN`/`N/A` variance reporting, and stratified plotting.
- Fixed checkpoint resumption to persist DataLoader/augmentation/worker RNG generators and all metric histories atomically at completed-epoch boundaries only.
- Added `randomk_unscaled`, `configs/randomk_lr_tuning.yaml` (`lrs: [0.1, 0.03, 0.01, 0.003]`), size-matched balanced dataset controls, and independent `permute_seed` support.
- Upgraded gradient probe diagnostics to evaluate 5 evenly spaced pre-step training steps with full weight/`.grad`/BN/RNG preservation, synchronized GPU sub-timers (`torch.cuda.synchronize`), and cumulative byte tracking.
- Created `configs/core_validation.yaml` (Stage 3A: 14 runs, 100 epochs, seed 42), `tests/test_audit_regressions.py`, and `AUDIT_REPORT.md`.
- Updated `README.md`, `EXPERIMENT_PROTOCOL.md`, `REPRODUCIBILITY.md`, `DECISIONS.md`, `CHANGELOG.md`, and `RESULTS_SUMMARY.md`.

### Commands Executed
- `.\.venv\Scripts\python.exe -m pytest tests -v`
- `.\.venv\Scripts\python.exe -m scripts.prepare_data`
- `.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/smoke_test.yaml`
- `.\.venv\Scripts\python.exe -m scripts.train --config configs/smoke_test.yaml --run-id smoke_audit_v2_msgc --method msgc --retention 0.1 --epochs 2`
- `.\.venv\Scripts\python.exe -m scripts.run_experiments --config <suite> --dry-run` (all 6 suites)
- `.\.venv\Scripts\python.exe -m scripts.analyze_results --stage pilot`
- `.\.venv\Scripts\python.exe -m scripts.generate_figures --stage pilot`

### Observed Results
- `pytest tests -v`: **32 passed in 31.71s** (26 existing + 6 new audit regression tests).
- `prepare_data`: **14 manifests** prepared (including size-matched balanced controls and permuted-rank splits).
- GPU smoke checks: `randomk_unscaled` (`0.60s` ep2) and `smoke_audit_v2_msgc` (`0.57s` ep2) completed cleanly on RTX 4060 with `gpu_timing_synchronized: true`, `diag_steps_sampled: 5`, `valid_tail_update_freq`, and `cumulative_estimated_bytes`.
- Pilot-only re-analysis: 16 completed + 2 failed runs isolated cleanly; 164 stratified figure files generated; raw pilot directories preserved untouched.
- Revised manifest counts: `core_validation.yaml` (14 runs, ~2.1h), `randomk_lr_tuning.yaml` (32 runs, ~1.1h), `core.yaml` (252 runs, ~55–60h), `generalization.yaml` (51 runs), `ablation.yaml` (42 runs), `distributed.yaml` (18 runs).

### Errors & Solutions
- *Error:* Initial `test_probe_diagnostics_non_intrusive` assertion failed because `torch_rng_before` was captured prior to `comp_g = torch.randn(dim)`.
- *Solution:* Moved `torch_rng_before` capture immediately before `evaluate_probe_gradient_diagnostics`; all 32 tests subsequently passed.

### Decisions
- Recorded D-007 through D-011 in `DECISIONS.md`.
- Halted before launching Stage 3 multi-hour experiments pending review of `AUDIT_REPORT.md`.

### Next Steps
- Regenerate `research_export.zip` (`scripts.export_research`) and await user review before launching Stage 3A (`configs/core_validation.yaml`).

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
## 2026-12-05 — Stage 3B edit-only implementation (UNTESTED)

User authorized edits only. Read project documentation and Stage3A/tuning reports;
prepared timing separation, checkpoint timing ledger, reproducible loader-worker
options, pinned/asynchronous transfers, reduced synchronization and duplicate EF
diagnostic removal. Added FP32 batch128 profiling, common-state gradient/residual
diagnostics, regression specifications and isolated validation configurations.

Prepared 20 LR runs, 12 alpha candidates, 4 random-importance controls and 14 matched
references; three separate smoke conditions. No full core suite launch. Existing
unscaled Random-K+EF is reused as an implementation, with no duplicate baseline.
MSGC mathematical formulation unchanged. Historical evidence/results/checkpoints/
exports and `evidence/stage3a_frozen` were not modified.

Deliverables: STAGE3B_IMPLEMENTATION_REPORT.md and MANUAL_RUN_STAGE3B.md, plus source,
tests, configurations and README/CHANGELOG/DECISIONS updates. No Python, test,
benchmark, smoke, installation, training, analysis or export command was executed.
All new functionality is UNTESTED. Only filesystem reading and file editing were
performed. The user must execute the sequential manual runbook before drawing
correctness, runtime or research conclusions. Earlier passing tests apply only to
their recorded historical snapshots.

---



## 2026-12-05 — Stage 3F edit-only implementation (UNTESTED)

User requested the final exploratory stage before optimization/protocol freeze and
explicitly prohibited terminal commands, tests, benchmarks and training. Only file
inspection, byte-preserving copies, file hashing and edits were performed.

Before executable edits, archived all 55 src/scripts Python files, plus 19 existing
configurations and 12 test files, under evidence/stage3f_pre_edit_20261205.
SOURCE_MANIFEST.json lists every preserved file. Previous executable source SHA-256:
9cb9574b3e7faf2a99173bc7416399682d460ad460ebc48dcd5af927dff7844f.

Implemented shuffled_importance using real minority EMA and a fixed seeded
per-parameter coordinate permutation applied only to selection importance; saved
permutation/layout survive compressor checkpoints. Existing global K, original
transmitted values, alpha, beta, normalization and EF equations are retained.
Periodic score MSGC uses existing update_freq=5 and pre-autograd trainer gates;
compress also enforces the update schedule for supplied tail gradients.

Added unique same-directory flushed checkpoint candidates and bounded exponential
backoff for transient Windows replacement errors, preserving the previous valid
checkpoint and propagating permanent/exhausted errors.

Prepared configs/stage3b_final_msgc.yaml: exactly twelve runs across Top-K+EF,
standard MSGC, shuffled MSGC and periodic MSGC, seeds42/123/2026, full Stage 3B
FP32 validation-only settings and requested IR100/.01/100epoch/.1LR/batch128.
Baseline/standard reruns share the changed executable hash. Added four isolated
smoke conditions, permutation/budget/alpha-zero/resume/call-count/file-lock
regression specifications, dedicated analysis and raw/source/config export.

Deliverables: STAGE3F_IMPLEMENTATION_REPORT.md, MANUAL_RUN_STAGE3F.md and README
entry. evidence/stage3f_edit_manifest.json identifies all delivery files.
No historical results, checkpoints, configurations, exports or frozen sources
were changed; no new scientific findings, test passes or speedups are claimed.
All manual verification and execution remain for the user. No optimization or
protocol freeze has been performed.


## 2026-12-05 — Stage 3G performance optimization preparation (EDIT-ONLY, UNTESTED)

User reports all twelve Stage 3F runs successful with verified executable SHA-256
406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1.
Filesystem hashing matched that source before editing; runtime results were not
reanalyzed during this edit-only task.

Archived ninety current source/config/test files before edits in
evidence/stage3g_pre_edit_20261205, with per-file SHA-256 manifest.
Previous results/checkpoints/configurations/tests/frozen snapshots and exports
remain intact. Stage 3F checkpoint retry implementation is byte-identical.

Inspected GPU scalar reads, finite/normalization branches, repeated gradient cat
allocation/reassignment, diagnostic reductions, loader and CPU augmentation,
validation transfers and timing. Prepared opt-in optimized execution using a
reusable cat output/cached offsets, grouped diagnostic host transfers and CPU
tail-presence bookkeeping. Retained default reference path and all mathematical
selection/EF/EMA/permutation/update-frequency logic, safety checks, augmentation
streams and sequential loss accumulation.

Prepared a controlled real-data paired benchmark with warmup/repeats, alternating
path order, synchronized boundaries, wall time/throughput/memory and optional
separate profiler traces. Exactly six full-split three-epoch verification runs
cover reference/optimized Dense, Top-K+EF and standard MSGC, matched seed42,
FP32/TF32-off/batch128/deterministic/validation-only settings. Additional compressor
behaviors are covered by exact unit/resumption/metric specifications and optional
step benchmarks, with no new research hypotheses or sweeps.

Added strict verification/export tools, STAGE3G_IMPLEMENTATION_REPORT.md,
MANUAL_RUN_STAGE3G.md and README entry. New executable source SHA-256:
717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e.
evidence/stage3g_edit_manifest.json records delivery identities.

No terminal command, Python project import, test, benchmark, training, installation
or long-running process was executed. Only filesystem inspection/copy/hash/edit
operations were performed. All correctness/performance claims require the user to
run the manual procedure; no Stage 3H freeze or default-path switch occurred.


## 2026-12-06 — Stage 3G completed; Stage 3H final protocol/server preparation

User reports and local saved artifacts corroborate144passing regressions, nine exact
benchmark comparisons and three exact verification pairs across six runs.
Saved median speedups: Dense1.0442x, Top-K+EF1.0377x, MSGC .9809x.
Decision: main research protocol retains reference execution; optimized stays optional.

Verified training source remains unchanged:
717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e.
Before edits,99source/config/test/README/log files were preserved with SHA256 records
in evidence/stage3h_preparation_20261206. Historical evidence/results/checkpoints/
configurations/tests/source snapshots/exports remain untouched.

Prepared RESEARCH_PROTOCOL.md, STAGE4_EXPERIMENT_MATRIX.md, SERVER_DEPLOYMENT.md,
MANUAL_RUN_STAGE4.md and STAGE3H_IMPLEMENTATION_REPORT.md. Proposed fresh paired
seeds314159/271828/161803/141421/173205 had no hits in audited old config/metadata
records. Mandatory A/B/C total60runs/6000epochs; optional D–H85runs/8500epochs,
all-tier bounded ceiling145/14500. No old large matrix is automatically approved.
Primary contrasts address minority degradation, matched-size imbalance and EF;
MSGC/controls are secondary with no superiority assumption.

Added isolated configs/stage4 and separately hashed deployment/stage4 preparation:
portable package manifest/recipe, explicit false approval templates, guarded
validation-only/reference/FP32 launcher, immutable-manifest reuse, independent
GPU shards, resumable jobs and raw export. No src/scripts/training implementation
was edited; checkpoint retry protections are unchanged.

Disclosed prior official CIFAR test reuse, unsafe balanced/permuted paths in the
old standalone evaluator, manifest rewriting in generic prepare_data and the
gap between the legacy statistical helper and the proposed final analysis plan.
No held-out command is supplied; release remains separately unapproved.
Linux artifact/driver compatibility and literature novelty remain unresolved.

Only filesystem inspection/copy/hash/edit operations were performed. No terminal
command, test, benchmark, installation, training, server action or held-out
evaluation ran. Deployment helpers and proposal YAML expansion remain untested.
Stage3H is the final preparation stage; protocol and Stage4 tiers remain proposed
until explicit review/approval. No additional exploratory stage was introduced.
