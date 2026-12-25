> **Stage 3H status — 2026-12-06: proposal awaiting review.**
> Stage3G completed with144regressions, nine exact benchmark comparisons and six
> numerically equivalent verification runs. The main protocol retains
> training.execution_path=reference; optimized remains optional.
> Start with [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md),
> [STAGE4_EXPERIMENT_MATRIX.md](STAGE4_EXPERIMENT_MATRIX.md),
> [SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md) and
> [MANUAL_RUN_STAGE4.md](MANUAL_RUN_STAGE4.md).
> **No Stage4 run or held-out evaluation is approved.** Older core/generalization/
> distributed launch examples below are historical instructions, not Stage4
> authorization. Mandatory proposal60runs/6000epochs; optional85runs/8500epochs.
> Use only the separate approval-gated deployment launcher after review.
> [Stage3H report](STAGE3H_IMPLEMENTATION_REPORT.md) records all files and limitations.

## Stage 3B — prepared, UNTESTED (2026-12-05)

Stage 3B source, regression tests, profiling and matched-state diagnostics are prepared
in edit-only mode. No new code, tests, training, analysis or exports were executed.
Use [MANUAL_RUN_STAGE3B.md](MANUAL_RUN_STAGE3B.md) for sequential PowerShell commands
with the existing Python 3.13.5 `.venv`, PyTorch and RTX4060. Read
[STAGE3B_IMPLEMENTATION_REPORT.md](STAGE3B_IMPLEMENTATION_REPORT.md) for limitations.

New configurations isolate 20 LR runs, 12 alpha candidates, 4 random-importance controls
and 14 matched references under `results/stage3b` and `checkpoints/stage3b`. FP32,
batch128 and validation-only evaluation are retained. Historical results, checkpoints,
exports and `evidence/stage3a_frozen` remain preserved. Do not launch the full core suite.

Training summaries now distinguish cumulative completed training time, cumulative active
execution time and calendar elapsed time. The legacy `total_wall_clock_sec` remains a
training-only alias. Worker/pinned-memory/transfer/synchronization changes are untested
performance options; no speedup or numerical-equivalence result is claimed.

This section is the current implementation status. Historical Stage3A/preflight entries
below describe earlier snapshots and do not verify Stage3B.

## Stage 3A and preliminary LR tuning — completed evidence

Stage3A: 14/14 completed; LR tuning: 30/32 completed, 2 failed attempts retained. Both stages use validation-only evaluation. No official test metric was used for tuning or exposed by these runs.

See STAGE3A_REPORT.md, TUNING_RESULTS.md, tuning_results.csv and CORE_EXPERIMENT_PROPOSAL.md. Dedicated tables and figures are in results/stage3a and results/aggregated/validation_only. Exact executed sources/configs/tests are in evidence/stage3a_frozen; raw runs, checkpoint states and actual command logs are preserved. logs/stage3a/execution_measurements.json records test/suite end-to-end timings; frozen_source_manifest.json records source integrity. Historical pilot/audit outputs were not regenerated.

Single-seed differences are descriptive, with no significance claim. LR selection is predefined by validation balanced accuracy among finite full-budget completions (ties to lower LR). The 20-epoch IR10 choices require comparable MSGC/baseline tuning and transfer checks before the final LR map is frozen. Core/generalization/ablation/distributed suites remain unlaunched pending review.

---

> Current workspace status: another session has passed 57 tests on a recorded source
> snapshot and started Stage 3A. Subsequent source/config changes require reconciliation.
> Earlier blocked/zero-run notes below are stale for the overall workspace. See
> [concurrent-session handoff](evidence/stage3a_preflight/CONCURRENT_SESSION_HANDOFF.md).

# Minority-Sensitive Gradient Compression (MSGC)

**Provisional Research Title:** *Does Gradient Compression Forget Minority Classes? An Empirical Study and Minority-Aware Sparsification Approach*

---

## 1. Research Motivation
Distributed deep learning relies on workers exchanging gradient updates at every optimization step, creating communication bottlenecks when training deep models. Gradient compression techniques—such as Top-$K$ sparsification, Random-$K$ sparsification, quantization, and error feedback—reduce transmitted payloads by dropping or compressing gradient coordinates.

However, conventional gradient compressors are **class-agnostic**: coordinate selection depends solely on aggregate gradient magnitude or uniform random sampling. When training data exhibit **class imbalance** (long-tailed distributions), minority (tail) classes contribute to fewer batches and may produce different gradient patterns than majority (head) classes. This project investigates whether gradient compression disproportionately degrades minority-class accuracy beyond the degradation caused by class imbalance itself, and evaluates an experimental minority-aware sparsification method (**MSGC**) under strictly matched communication budgets.

---

## 2. Research Questions
- **RQ1:** Does gradient compression disproportionately reduce minority-class accuracy compared with majority-class accuracy?
- **RQ2:** How does the degree of class imbalance affect the consequences of gradient compression?
- **RQ3:** How does the gradient retention ratio affect minority-class performance?
- **RQ4:** Does standard error feedback sufficiently mitigate minority-class degradation?
- **RQ5:** Are minority-class gradient signals retained less effectively by magnitude-based sparsification?
- **RQ6:** Can a minority-aware gradient selection mechanism improve minority-class performance without increasing the transmitted gradient budget?
- **RQ7:** What trade-offs exist between classification performance, minority-class performance, estimated communication cost, computation time, and memory consumption?

---

## 3. Proposed Method (Provisional)
**MSGC** augments magnitude-based error-feedback sparsification with a running estimate of minority-class gradient importance:
1. Compute the standard training loss $\mathcal{L}_{\text{full}}$ and obtain the full-batch gradient $g_t = \nabla_\theta \mathcal{L}_{\text{full}}$.
2. When tail-class samples exist in the batch, reuse the forward logits (avoiding extra forward passes and BatchNorm running-statistic updates) to compute the tail-class gradient $h_t = \nabla_\theta \mathcal{L}_{\text{tail}}$ via `torch.autograd.grad`.
3. Update an exponential moving average of normalized absolute tail gradients:
   $$m_t = \beta m_{t-1} + (1 - \beta)\,\text{normalize}(|h_t|)$$
   Retain $m_{t-1}$ if no tail samples appear in the batch, and fall back to standard Top-$K$ until a valid tail estimate is observed.
4. Apply error feedback $u_t = g_t + e_t$.
5. Score coordinates via:
   $$\text{score}_i = (1 - \alpha)\,\text{normalize}(|u_t|)_i + \alpha\,\text{normalize}(m_t)_i$$
6. Select the top $K = \max(1, \lfloor r \cdot d \rfloor)$ coordinates by score, transmit **only** the original values from $u_t$ at those indices, and update $e_{t+1} = u_t - q_t$.

At $\alpha = 0$, MSGC reduces identically to Top-$K$ with error feedback. At $r = 1.0$, it reduces to Dense SGD.

---

## 4. Project Architecture
- `configs/` — YAML experiment suites (`default.yaml`, `smoke_test.yaml`, `pilot.yaml`, `core.yaml`, `generalization.yaml`, `ablation.yaml`, `distributed.yaml`).
- `src/datasets/` — Native CIFAR-10/100 download/MD5 verification, transforms, exponential long-tailed splitting, and IID virtual-worker partitioning.
- `src/models/` — Simple CNN, CIFAR ResNet-20, CIFAR-adapted ResNet-18, and parameter registry.
- `src/compression/` — Dense, Top-$K$, Random-$K$, Error Feedback wrapper, MSGC, gradient utilities, and byte-level communication accounting.
- `src/training/` — Single-GPU trainer, virtual multi-worker simulator, evaluator, atomic checkpointing, and class-weighted losses.
- `src/analysis/` — Classification/disparity metrics, gradient diagnostics, statistical comparisons, aggregation/tables, and publication plots.
- `scripts/` — CLI entry points for environment checks, data preparation, training, batch execution, evaluation, analysis, figure generation, and research export.
- `tests/` — Automated unit tests (`pytest`).

---

## 5. Hardware and Software Requirements
- **OS:** Windows 10/11 (64-bit)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM; CUDA 12.6 target)
- **Python:** Preinstalled Python 3.13.5 (64-bit)
- **Local PyTorch Wheel:** `D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`

---

## 6. Windows Installation Instructions
Open Windows PowerShell in the repository root (`d:\Deep`) and run:

```powershell
.\setup.ps1
```

Or execute steps 7–10 manually below.

---

## 7. Exact Local PyTorch Wheel Installation
Never replace the local CUDA-enabled PyTorch wheel with a CPU or PyPI wheel:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl"
```

---

## 8. Virtual Environment Setup
```powershell
py -0p
py -3.13 --version
nvidia-smi
py -3.13 -m venv .venv
```
*(If the `py` launcher is unavailable in a restricted shell, invoke `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m venv .venv`.)*

---

## 9. Dependency Installation
General dependencies are managed separately from PyTorch in `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

---

## 10. CUDA Verification
Verify GPU detection, CUDA tensor math, forward/backward execution, disk space, and dependency health:

```powershell
.\.venv\Scripts\python.exe -m scripts.check_environment
```

This writes `results/environment_report.json` and exits with an error if CUDA verification fails.

---

## 11. Dataset Preparation
Download CIFAR-10 and CIFAR-100, verify MD5 integrity, and generate deterministic balanced/long-tailed splits (`IR` in `1, 10, 50, 100`):

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_data
```

---

## 12. How to Run Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## 13. How to Run a Smoke Test
Smoke tests run Simple CNN for 2 epochs on a small CIFAR-10 subset across all core compressors and are automatically excluded from paper tables:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/smoke_test.yaml
```

---

## 14. How to Run Pilot Experiments
Run the 20-epoch ResNet-20 pilot on CIFAR-10-LT (`IR` 10 & 100, retention 10% & 1%, seed 42) to profile VRAM and epoch runtime:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/pilot.yaml
```

---

## 15. How to Run Core Experiments
```powershell
# Stage 3A: Focused 100-epoch validation (recommended first)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/core_validation.yaml

# Validation-only Random-K / Top-K+EF learning-rate tuning
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/randomk_lr_tuning.yaml

# Full Core experiments (all splits & controls, 3 seeds)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/core.yaml
```

Additional suites:
```powershell
# Generalization experiments (CIFAR-100-LT and ResNet-18)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/generalization.yaml

# Ablation studies (alpha, EF, beta, update frequency, normalization, random-importance control)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/ablation.yaml

# Virtual multi-worker simulation (2 and 4 virtual workers)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/distributed.yaml
```

---

## 16. How to Run Individual Experiments
```powershell
.\.venv\Scripts\python.exe -m scripts.train --config configs/default.yaml --dataset cifar10 --ir 100 --model resnet20 --method msgc --retention 0.01 --alpha 0.25 --epochs 100 --seed 42
```

Evaluate a saved checkpoint separately:
```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --run-dir results/runs/<run_id> --split test
```

---

## 17. How to Resume Interrupted Experiments
Resume a suite (skips completed runs and resumes interrupted runs from `checkpoints/<run_id>/latest.pt`):

```powershell
# Stage 3A: Focused 100-epoch validation (recommended first)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/core_validation.yaml

# Validation-only Random-K / Top-K+EF learning-rate tuning
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/randomk_lr_tuning.yaml

# Full Core experiments (all splits & controls, 3 seeds)
.\.venv\Scripts\python.exe -m scripts.run_experiments --config configs/core.yaml --resume
```

Resume an individual run:
```powershell
.\.venv\Scripts\python.exe -m scripts.train --config configs/default.yaml --run-id <run_id> --resume
```

---

## 18. How to Generate Plots
```powershell
.\.venv\Scripts\python.exe -m scripts.generate_figures
# Optional stage filter (e.g. pilot only):
.\.venv\Scripts\python.exe -m scripts.generate_figures --stage pilot
```
Exports PNG (300 DPI), PDF, SVG, and underlying `*_data.csv` files to `results/figures/` (strictly stratified by stage, dataset manifest, model, and budget).

---

## 19. How to Aggregate Results
```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_results
# Optional stage filter (e.g. pilot only):
.\.venv\Scripts\python.exe -m scripts.analyze_results --stage pilot
```
Generates summary CSVs under `results/aggregated/` and Tables 1–6 (CSV, Markdown, and LaTeX) under `results/tables/`.

---

## 20. How to Export the Research Package
```powershell
.\.venv\Scripts\python.exe -m scripts.export_research
```
Generates `research_export/`, a SHA-256 file manifest, and `research_export.zip` (excluding raw datasets, `.venv`, and large checkpoints).

---

## 21. Explanation of Output Files
- `results/environment_report.json` — Hardware, Python, PyTorch, CUDA verification, and `pip check` diagnostics.
- `data/manifests/<split>/` — `dataset_manifest.json`, `class_distribution.csv`, `train_indices.json`, `validation_indices.json`, `class_mapping.json`.
- `results/runs/<run_id>/` — `config.yaml`, `metadata.json`, `status.json`, `training.log`, `epoch_metrics.csv`, `final_metrics.json`, `per_class_metrics.csv`, `group_metrics.csv`, `gradient_metrics.csv`, `communication_metrics.csv`, `resource_metrics.csv`, `confusion_matrix.csv`, `predictions.csv`.
- `results/aggregated/` — Cross-run CSVs (`all_runs.csv`, `aggregated_results.csv`, `per_class_results.csv`, `gradient_analysis.csv`, `ablation_results.csv`, `communication_results.csv`, `resource_usage.csv`, `dataset_statistics.csv`, `failed_runs.csv`) and `statistical_analysis.md`.
- `results/tables/` — Tables 1–6 in `.csv`, `.md`, and `.tex` formats.
- `results/figures/` — Publication figures in `.png`, `.pdf`, `.svg`, and `*_data.csv`.
- `logs/` — `development.log`, `experiment_log.jsonl`, `errors.log`.

---

## 22. Troubleshooting Common Errors
- **CUDA unavailable:** Ensure NVIDIA drivers are loaded and the local CUDA wheel (`torch-2.14.1+cu126`) is installed rather than a CPU wheel. Re-run `.\.venv\Scripts\python.exe -m scripts.check_environment`.
- **Network timeout downloading CIFAR:** Re-run `.\.venv\Scripts\python.exe -m scripts.prepare_data`; partial downloads with MD5 mismatch are automatically cleaned and retried.
- **DataLoader multiprocessing errors on Windows:** Keep `training.num_workers: 0` in YAML configs (the default).
- **Virtual environment replaced or broken:** Delete `.venv` and re-run `.\setup.ps1`.

---

## 23. How to Reduce GPU Memory Consumption
- Reduce `training.batch_size` from `128` to `64` in your YAML config (e.g., `configs/default.yaml`).
- Increase `compression.msgc.update_freq` (e.g., `5` or `10`) to compute tail gradients less frequently.
- Run experiments sequentially (the default in `scripts/run_experiments.py`).

---

## 24. Known Limitations
- Communication savings are **estimated payloads**, not physical multi-node network throughput measurements.
- Primary benchmarks are 32×32 CIFAR-10/100 rather than large-scale datasets.
- Three random seeds (`42, 123, 2026`) provide initial variance estimates with limited statistical power for subtle effects.
- MSGC incurs additional backward computation when estimating tail-class gradient importance.

---

## 25. References
See [RELATED_WORK.md](RELATED_WORK.md) and [REFERENCES.bib](REFERENCES.bib) for the full verified bibliography.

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


## Stage 3F — final exploratory MSGC controls (edit-only, UNTESTED)

Stage 3F prepares exactly twelve matched validation-only CIFAR-10-LT/ResNet20 IR100
runs: Top-K+EF, standard MSGC, shuffled-importance MSGC and periodic MSGC
(update_freq=5), each with seeds 42,123,2026. All use retention .01, 100 epochs,
LR .1, batch128, data seed42, alpha .25 and beta .95 with the Stage 3B settings.
Baseline and standard MSGC are rerun because executable source changed.

The new shuffled_importance variant retains real minority gradients/EMA and EF,
permuting only importance scores within each parameter tensor using a fixed seeded,
checkpointed permutation. Periodic training gates minority autograd before computing
it. Checkpoint replacement now has bounded transient-lock retries and preserves the
previous valid destination on failure.

Use [MANUAL_RUN_STAGE3F.md](MANUAL_RUN_STAGE3F.md) for exact PowerShell test,
smoke, dry-run, training, resume and export commands.
[STAGE3F_IMPLEMENTATION_REPORT.md](STAGE3F_IMPLEMENTATION_REPORT.md) lists every
changed file, decisions, known limitations and required verification.
The twelve-run suite is [configs/stage3b_final_msgc.yaml](configs/stage3b_final_msgc.yaml);
outputs are isolated under results/stage3f and checkpoints/stage3f.
The new scripts.analyze_stage3f preserves raw metrics and variant/config/source identities.

Previous executable source SHA-256:
9cb9574b3e7faf2a99173bc7416399682d460ad460ebc48dcd5af927dff7844f.
Exact pre-edit sources/configs/tests are preserved in
[evidence/stage3f_pre_edit_20261205/SOURCE_MANIFEST.json](evidence/stage3f_pre_edit_20261205/SOURCE_MANIFEST.json).

No terminal commands, tests, benchmarks, smoke tests or training were executed
during this implementation. Historical passing tests apply to their recorded
snapshots. Stage 3F remains unverified; optimization and protocol freeze follow
manual verification and review of the exploratory results.


## Stage 3G — optional performance path and verification preparation

The user reports Stage 3F complete: all twelve experiments succeeded under executable
SHA-256 406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1.
Earlier Stage 3F edit-only notes above describe the status at their original dates.

Stage 3G adds explicit training.execution_path=optimized; reference remains the
default. Optimized mode reuses flat-gradient scratch storage, caches reassignment
offsets, batches diagnostic scalar transfers and counts tail batches from CPU
labels. Selection, budgets, EF, real minority EMA, permutations, update frequency,
augmentation and checkpoint retry code retain their reference behavior.

Exactly six matched three-epoch verification runs are prepared: Dense, Top-K+EF
and standard MSGC under each path, seed42, full original IR100 splits, FP32,
TF32 disabled, batch128 and validation-only evaluation. There is a separate
warmup/repeated real-data step benchmark and strict state/metric comparison.
GPU data/augmentation, AMP and compile flags remain false and unsupported by
these conservative paths; no trajectory-changing option is silently enabled.

See [MANUAL_RUN_STAGE3G.md](MANUAL_RUN_STAGE3G.md) for exact PowerShell commands
and [STAGE3G_IMPLEMENTATION_REPORT.md](STAGE3G_IMPLEMENTATION_REPORT.md) for
decisions, every changed file, verification criteria and limitations.
The compact review export is prepared through scripts.verify_stage3g --export;
raw results will only exist after manual execution.

New executable SHA-256:
717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e.
Pre-edit source/config/test preservation is enumerated in
[evidence/stage3g_pre_edit_20261205/SOURCE_MANIFEST.json](evidence/stage3g_pre_edit_20261205/SOURCE_MANIFEST.json).

Status: EDIT-ONLY, UNTESTED. No terminal commands, tests, benchmarks, training or
installation ran during implementation. No speedup or verification pass is claimed.
Keep reference as default pending manual evidence; Stage 3H freeze is separate.
