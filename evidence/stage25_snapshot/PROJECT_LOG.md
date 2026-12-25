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
