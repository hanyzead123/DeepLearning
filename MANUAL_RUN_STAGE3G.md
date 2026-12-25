# Manual Stage 3G runbook

No commands in this runbook were executed during implementation. Use the existing Windows/Python environment. Do not reinstall dependencies. Stop on failures and preserve their artifacts. This stage has only six planned three-epoch verification training runs; benchmark blocks are step-limited measurements, not exploratory training suites.

## 1. Session paths, archive integrity and source hash

```powershell
Set-Location -LiteralPath 'D:\Deep'
$ErrorActionPreference = 'Stop'
$py = 'D:\Deep\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw 'Set $py to the existing Python executable.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$logDir = "D:\Deep\logs\stage3g\$stamp"
New-Item -ItemType Directory -Path $logDir | Out-Null
$checkArchive = @'
import hashlib
import json
from pathlib import Path
root = Path("evidence/stage3g_pre_edit_20261205")
manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
assert manifest["previous_source_sha256"] == "406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1"
assert len(manifest["files"]) == 90
for row in manifest["files"]:
    content = (root / row["path"]).read_bytes()
    assert len(content) == row["size_bytes"]
    assert hashlib.sha256(content).hexdigest() == row["sha256"], row["path"]
print("All 90 pre-edit archive files match their hashes.")
'@
& $py -c $checkArchive 2>&1 | Tee-Object -FilePath "$logDir\archive_integrity.log"
if ($LASTEXITCODE -ne 0) { throw 'Pre-edit archive mismatch.' }
& $py -c "from src.utils.reproducibility import get_source_hash; h=get_source_hash(); print(h); assert h == '717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e'" 2>&1 | Tee-Object -FilePath "$logDir\source_hash.log"
if ($LASTEXITCODE -ne 0) { throw 'Stage 3G source mismatch; reconcile edits before execution.' }
& $py -c "import sys,torch; print(sys.version); print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" 2>&1 | Tee-Object -FilePath "$logDir\environment.log"
if ($LASTEXITCODE -ne 0) { throw 'Expected existing CUDA environment is unavailable.' }
```

Keep Stage 3F results/checkpoints/evidence unchanged. The original source is archived, not executable in place for Stage 3G: both paths run from the new common source hash. Config/test hashes are listed separately because the executable hash covers only src/scripts Python files.

## 2. Targeted correctness and full regression suite

```powershell
& $py -m pytest tests/test_stage3g.py tests/test_stage3f.py tests/test_checkpointing.py tests/test_msgc.py tests/test_error_feedback.py -v 2>&1 | Tee-Object -FilePath "$logDir\targeted_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Targeted correctness tests failed.' }
& $py -m pytest tests -v 2>&1 | Tee-Object -FilePath "$logDir\full_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Full regression suite failed.' }
```

Require CUDA cases to pass on the RTX4060; a CUDA skip is not GPU verification. Review exact selection/K, residual/EMA/permutation, optimizer, disk-resume and metric comparisons. Stage 3F transient/exhausted/permanent file-lock and serialization-preservation tests remain required. Do not relax tolerances or skip a failure to obtain a benchmark.

## 3. Inspect the six-run protocol without training

```powershell
foreach ($mode in @('reference', 'optimized')) {
    & $py -m scripts.run_experiments --config "configs/stage3g_verification_$mode.yaml" --dry-run 2>&1 | Tee-Object -FilePath "$logDir\dry_run_$mode.log"
    if ($LASTEXITCODE -ne 0) { throw "Dry-run failed for $mode." }
}
$ref = Get-Content -Raw -LiteralPath '.\results\stage3g\manifests\reference.json' | ConvertFrom-Json
$opt = Get-Content -Raw -LiteralPath '.\results\stage3g\manifests\optimized.json' | ConvertFrom-Json
if ($ref.total_runs -ne 3 -or $opt.total_runs -ne 3) { throw 'Expected three runs per path.' }
$planned = @($ref.runs) + @($opt.runs)
if (@($planned.run_id | Sort-Object -Unique).Count -ne 6) { throw 'Expected six unique IDs.' }
$planned | Format-Table run_id, execution_path, method, seed, epochs, lr, config_hash -AutoSize
$planned | Select-Object run_id, source_sha256, msgc_config | ConvertTo-Json -Depth 8
```

Require Dense, Top-K+EF and standard MSGC for both paths, seed42, three epochs, batch128, LR .1, full original CIFAR10-LT IR100 split/data-seed42, validation only, CPU augmentation/workers0, FP32/TF32 disabled and deterministic mode. Dense retains all coordinates; sparse methods retain .01. MSGC alpha .25/beta .95, L2 and EF. There are no subsets or parameter sweeps. Inspect both YAMLs before running. Dry-run only writes new Stage 3G manifests.

## 4. Controlled unprofiled benchmark

Close other GPU workloads and keep AC power, GPU power mode and cooling conditions stable across paths. These are manual environmental controls, not code changes.

```powershell
$benchmarkDir = "results/stage3g/benchmark_$stamp"
& $py -m scripts.benchmark_stage3g --output $benchmarkDir --warmup 5 --steps 20 --repeats 3 --methods dense topk_ef msgc 2>&1 | Tee-Object -FilePath "$logDir\benchmark.log"
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed; inspect status/raw measurements before proceeding.' }
Get-Content -Raw -LiteralPath "$benchmarkDir\status.json"
Get-Content -Raw -LiteralPath "$benchmarkDir\correctness.json"
Get-Content -Raw -LiteralPath "$benchmarkDir\summary.json"
Import-Csv -LiteralPath "$benchmarkDir\measurements.csv" | Format-Table case, execution_path, repeat, wall_sec, samples_per_sec, peak_allocated_mb, peak_reserved_mb -AutoSize
```

Expected: 18 measured blocks (3 methods x 2 paths x 3 repeats), nine exact paired checks. Each path has five warmup and twenty measured steps. Models/SGD/loaders/RNG reset identically per pair. Paths alternate order by repeat; cases rotate. Warmup/reset/cache cleanup and output writes occur outside timing. CUDA is synchronized before/after each measured block. Throughput uses actual samples, including a possible partial last batch.

Timing includes loader wait, CPU augmentation, H2D, forward/backward, compression/diagnostics, SGD and the original loss scalar bookkeeping. It excludes setup/data-array loading, validation, fixed diagnostic probes, scheduler and checkpoint I/O. CUDA-event elapsed time includes idle gaps and is not total kernel execution time.

The step benchmark also supports Top-K/shuffled/periodic implementation checks if needed, without adding verification training suites:

```powershell
$controlBenchmarkDir = "results/stage3g/benchmark_controls_$stamp"
& $py -m scripts.benchmark_stage3g --output $controlBenchmarkDir --warmup 5 --steps 20 --repeats 3 --methods topk msgc_shuffled msgc_periodic 2>&1 | Tee-Object -FilePath "$logDir\benchmark_controls.log"
if ($LASTEXITCODE -ne 0) { throw 'Optional compressor-control benchmark failed.' }
```

This second benchmark is optional. Unit tests already cover all six compressor behaviors. Do not interpret it as a new research hypothesis or full training experiment.

## 5. Optional separate profiler capture

Do not combine profiled timings with the unprofiled speed comparison.

```powershell
$traceDir = "results/stage3g/profile_$stamp"
& $py -m scripts.benchmark_stage3g --output $traceDir --warmup 5 --steps 10 --repeats 2 --methods msgc --trace 2>&1 | Tee-Object -FilePath "$logDir\profile.log"
if ($LASTEXITCODE -ne 0) { throw 'Separate profiling run failed.' }
```

Inspect *_trace.json in a Chrome-trace-compatible profiler. Compare CPU scalar/transfer boundaries, cat allocation, reassignment copies, kernel launches and loader gaps. Trace runs are explicitly marked perturbed; four traces are expected here. They are excluded from the compact ZIP, but retain them locally.

## 6. Preserve the candidate execution snapshot

```powershell
$snapshot = "D:\Deep\evidence\stage3g_execution_$stamp"
New-Item -ItemType Directory -Path $snapshot | Out-Null
Copy-Item -LiteralPath @('.\src', '.\scripts', '.\configs', '.\tests') -Destination $snapshot -Recurse
Copy-Item -LiteralPath @('.\STAGE3G_IMPLEMENTATION_REPORT.md', '.\MANUAL_RUN_STAGE3G.md') -Destination $snapshot
& $py -c "from src.utils.reproducibility import get_source_hash; print(get_source_hash())" | Set-Content -LiteralPath "$snapshot\source_sha256.txt"
if ($LASTEXITCODE -ne 0) { throw 'Snapshot source hash capture failed.' }
$snapshotHashes = Get-ChildItem -LiteralPath $snapshot -Recurse -File | Get-FileHash -Algorithm SHA256
$snapshotHashes | Export-Csv -LiteralPath "$snapshot\file_hashes.csv" -NoTypeInformation
```

The source hash must still match the delivery hash. Keep the pre-edit snapshot and this candidate snapshot distinct. A later source/config correction requires a new hash/cohort and new artifact destinations; never overwrite the old evidence.

## 7. Execute only the six three-epoch verification runs

```powershell
& $py -m scripts.run_experiments --config configs/stage3g_verification_reference.yaml --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\verification_reference.log"
if ($LASTEXITCODE -ne 0) { throw 'Reference verification stopped.' }
& $py -m scripts.run_experiments --config configs/stage3g_verification_optimized.yaml --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\verification_optimized.log"
if ($LASTEXITCODE -ne 0) { throw 'Optimized verification stopped.' }
```

Keep data/manifests and augmentation settings fixed. These run on full existing training/validation splits, not the official test set. They are verification runs, not Stage 3F reruns or research samples.

For a real-trainer continuation check, optionally interrupt one of these existing runs with Ctrl+C during an early epoch, allow the trainer to stop at a completed epoch, and use the resume commands below. This resumes the same planned run, not a seventh run. The end comparison must remain exact including RNG and metric histories.

```powershell
$resumeStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
& $py -m scripts.run_experiments --config configs/stage3g_verification_reference.yaml --resume --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\resume_reference_$resumeStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Reference resume failed.' }
& $py -m scripts.run_experiments --config configs/stage3g_verification_optimized.yaml --resume --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\resume_optimized_$resumeStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Optimized resume failed.' }
```

Completed compatible runs are skipped. Resumption archives prior per-run files and checkpoints first. Never change execution_path in an existing run or delete failed evidence. Runs marked failed are skipped by the generic runner unless explicitly reconciled; inspect statuses, do not treat exit0 alone as six successes, and do not use --retry-failed blindly.

## 8. Exact full-pipeline verification

```powershell
$verificationAnalysis = "results/stage3g/verification/analysis_$stamp"
& $py -m scripts.verify_stage3g --output $verificationAnalysis 2>&1 | Tee-Object -FilePath "$logDir\verification_analysis.log"
if ($LASTEXITCODE -ne 0) { throw 'Exact verification failed; keep reference as default.' }
Get-Content -Raw -LiteralPath "$verificationAnalysis\verification.json"
```

Require status=passed and three exact pairs. The tool checks all six source/config identities, full three-epoch histories, saved latest/best model/optimizer/scheduler/compressor and RNG/data-generator states, diagnostics, communication, byte counts and final/best/per-class/confusion/prediction metrics. Timing fields and per-path run identities are excluded. Numeric comparisons are exact, including diagnostic scalar values; do not silently add tolerances.

Acceptance criteria before considering optimized mode for Stage 3H:

1. All required CPU/CUDA and checkpoint-lock regressions pass.
2. All six runs complete with unchanged primary settings and no official test evaluation.
3. All three full-pipeline pairs and all benchmark path pairs pass exact comparisons.
4. Unprofiled repeated measurements demonstrate a repeatable benefit in the relevant methods, with acceptable memory and no OOM. Inspect raw per-repeat values; a median ratio alone is insufficient if one outlier drives it. If results are noisy, retain the reference default and report the uncertainty.
5. Real Windows checkpoint saves/resumption work, prior checkpoints remain valid on simulated failure, and all source/config identities are reconciled.

There is no predetermined speedup claim. Optimized remains opt-in even after passing this procedure; Stage 3H protocol freeze is a separate decision.

## 9. Compact review export

```powershell
$exportStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$reviewZip = "research_review_stage3g_$exportStamp.zip"
& $py -m scripts.verify_stage3g --export $reviewZip 2>&1 | Tee-Object -FilePath "$logDir\export_$exportStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Compact export failed.' }
Get-FileHash -LiteralPath $reviewZip -Algorithm SHA256
```

The new ZIP refuses overwrite. It contains source/configs/tests/docs, pre-edit archive, edit manifest, raw benchmark/verification metrics and status files, effective benchmark configs and logs, plus SHA256_MANIFEST.json. It also records local checkpoint paths/hashes/sizes. Checkpoint binaries and profiler traces are excluded; keep them locally with the execution snapshot. No raw result size cutoff or precision rounding is applied.

Failed/incomplete statuses are preserved in exports; exporting is not verification success. The export command's own active log may not yet contain its final output when read, so keep the final local log too. Review the manifest, raw measurements, exact-check artifacts and limitations before planning Stage 3H.
