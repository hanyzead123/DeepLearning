# Manual Stage 3B runbook — UNTESTED commands

Nothing below has been executed by Codex. Use the existing Python 3.13.5 `.venv`,
PyTorch and RTX4060. Do not reinstall anything. Run sequentially in one PowerShell
session. Stop on any failure and retain its output. Do not launch `configs/core.yaml`.
Freeze source/config edits before experiments: source/config hashes gate resumption.
See STAGE3B_IMPLEMENTATION_REPORT.md for timing definitions and selection rules.

## 1. Setup and tests

```powershell
Set-Location 'D:\Deep'
$ErrorActionPreference = 'Stop'
$Stage3BPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force 'results\stage3b' | Out-Null
$Stage3BStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
Start-Transcript -Path "results\stage3b\manual_$Stage3BStamp.txt"
function Invoke-Stage3B {
    & $script:Stage3BPython @args
    if ($LASTEXITCODE -ne 0) { throw "Stage 3B command failed (exit $LASTEXITCODE): $args" }
}
Invoke-Stage3B -m pytest tests/test_stage3b.py -v --basetemp "results/stage3b/pytest_new_$Stage3BStamp"
Invoke-Stage3B -m pytest tests -v --basetemp "results/stage3b/pytest_all_$Stage3BStamp"
```

The full test command includes existing CPU/CUDA checkpoint and probe-state tests.
Inspect skips: CUDA equivalence/resumption must run on the RTX4060 before proceeding.
Tests may use synthetic or mocked training; they are verification, not research runs.
If either command fails, stop here and retain the transcript. No package installs.

## 2. Manifest expansion and GPU smoke checks

```powershell
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_lr.yaml --dry-run
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_alpha.yaml --dry-run
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_random_importance.yaml --dry-run
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_references.yaml --dry-run
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_smoke.yaml --fail-fast
```

Expected manifests: 20, 12, 4, 14 runs respectively; smoke: 3 completions. Confirm
`validation_only=true`, batch128, no test metrics, separate Stage3B paths and finite
losses in smoke outputs. No dataset download is enabled. Existing prepared IR10/100
manifests and raw CIFAR train data must be present. Smoke uses a reduced, roughly
class-balanced subset and does not estimate long-tail accuracy.

## 3. FP32 profiling

Use AC power and a consistent power mode. Allow comparable thermal conditions between
calls. Every output directory below must be new; the timestamp allows a fresh session.
First compare the same zero-worker setting with and without transfer optimizations;
then compare worker counts. Compare synchronized timing separately. Do not infer GPU
kernel durations from unsynchronized host sub-timers.

```powershell
Invoke-Stage3B -m scripts.profile_stage3b --workers 0 --epochs 3 --repeats 3 --output "results/stage3b/profile_baseline_$Stage3BStamp"
Invoke-Stage3B -m scripts.profile_stage3b --workers 0 2 4 --pin-memory --non-blocking --epochs 3 --repeats 3 --output "results/stage3b/profile_transfers_workers_$Stage3BStamp"
Invoke-Stage3B -m scripts.profile_stage3b --workers 0 --pin-memory --non-blocking --sync-subtimers --epochs 3 --repeats 3 --output "results/stage3b/profile_sync_$Stage3BStamp"
Invoke-Stage3B -m scripts.profile_stage3b --workers 0 --pin-memory --non-blocking --trace --epochs 2 --repeats 1 --output "results/stage3b/profile_trace_$Stage3BStamp"
```

`profile.csv` excludes epoch1 from each run. Compare epoch-duration distributions by
method and settings across repeats, not a single minimum. Trace JSON can be opened
manually in a Chrome-trace compatible viewer; it includes CPU/CUDA operations, shapes
and memory, plus validation/I/O context, and carries instrumentation overhead.
These calls use IR10, 1% sparse retention, ResNet20, FP32 and batch128. Optional follow-up
calls may pass `--ir 100 --retention 0.1` with a new output directory. Research configs
retain zero workers; changing them after profiling requires a fresh frozen experiment
namespace and matching references because augmentation streams change with worker count.

## 4. Matched-state gradient diagnostics

```powershell
Invoke-Stage3B -m scripts.matched_diagnostics_stage3b --ir 10 --retention 0.01 --steps 20 --output "results/stage3b/diag_ir10_r001_$Stage3BStamp"
Invoke-Stage3B -m scripts.matched_diagnostics_stage3b --ir 10 --retention 0.1 --steps 20 --output "results/stage3b/diag_ir10_r01_$Stage3BStamp"
Invoke-Stage3B -m scripts.matched_diagnostics_stage3b --ir 100 --retention 0.01 --steps 20 --output "results/stage3b/diag_ir100_r001_$Stage3BStamp"
Invoke-Stage3B -m scripts.matched_diagnostics_stage3b --ir 100 --retention 0.1 --steps 20 --output "results/stage3b/diag_ir100_r01_$Stage3BStamp"
```

Inspect `matched_state.csv` with `context.json`: minority energy, energy retention,
cosines, sign agreement and residual conservation must be interpreted at the common
step. MSGC alpha0 and Top-K+EF should match selections/outputs; their residual norms
and metrics should coincide. Missing-tail metrics are NaN, not zero. This is a common
Dense trajectory starting from initialization, not a comparison of trained accuracies.
To probe a trained Stage3B model, repeat with `--checkpoint` pointing to its `best.pt`
and a fresh output directory. That loads weights only and starts new compressor states.

## 5. Validation-only research experiments

These are 50 runs: 20 preliminary LR runs, 14 matched references, 12 alpha candidates,
4 random-importance controls. The latter three blocks share 100-epoch fixed LR .1
settings. They do not automatically consume LR winners. All use seed42 only.

```powershell
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_lr.yaml --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_references.yaml --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_alpha.yaml --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_random_importance.yaml --fail-fast
```

After reviewing a numerical-divergence failure, the same command without `--fail-fast`
will preserve/skip failed cells and continue pending cells. No winner is selected until
every planned cell in its group is terminal. Do not retry failed conditions selectively
to improve their scores. The standard runner can return zero after recorded per-run
failures without `--fail-fast`; always inspect manifests and candidate inventory.

For an actual interrupted suite with unchanged source/config, use the corresponding
command below **instead of** restarting or deleting run directories:

```powershell
# Recovery commands only; run the one corresponding to the interrupted block.
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_lr.yaml --resume --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_references.yaml --resume --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_alpha.yaml --resume --fail-fast
Invoke-Stage3B -m scripts.run_experiments --config configs/stage3b_random_importance.yaml --resume --fail-fast
```

Resume requires `latest.pt` at a completed epoch; do not use these commands on historical
Stage3A runs or bypass source hashes. Prior attempts are archived automatically.
`timing.json` records clean invocation totals; checkpoint timing records committed
observations. Hard-kill time after the last observation cannot be recovered.

## 6. Analysis and review

```powershell
Invoke-Stage3B -m scripts.analyze_stage3b --output "results/stage3b/analysis_$Stage3BStamp"
```

Review `candidate_inventory.csv`, `selection.json` and the validation-only tables under
that directory. They retain failures and incomplete conditions; require full budget and
finite losses/accuracies. Maximize best validation balanced accuracy, exact ties to lower
LR or lower alpha within the predefined family. References/controls have no selected
winner. Matched-reference tables retain LR/source/data/worker compatibility and report
final and best metrics separately. Do not pool smoke/profile outputs or count repeats
as independent scientific seeds. No held-out test evaluation, final LR freeze or full
core launch is part of this runbook. A second analysis invocation needs a new output path.

## 7. Compact result export

Stop the transcript first so its contents are complete, then create a new compact zip.
This command does not invoke historical export tooling or overwrite existing exports.

```powershell
Stop-Transcript
Invoke-Stage3B -m scripts.analyze_stage3b --export "research_review_stage3b_$Stage3BStamp.zip"
```

The zip contains a SHA256 manifest, current code/config/tests/docs and small Stage3B
metrics/logs. It excludes model checkpoints, data, `.venv`, predictions, traces, attempt
archives and individual Stage3B files over2MB. Keep the full local Stage3B directories
and checkpoints: this review package is intentionally not a complete backup.
