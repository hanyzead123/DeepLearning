# Manual Stage 3F runbook

Everything below is for the user to run manually in PowerShell. None of these commands was executed during implementation. Use the existing Python environment; no reinstall is needed. Stop on any failed check. Do not edit executable files or configurations between matched runs.

## 1. Set up paths and unique logs

```powershell
Set-Location -LiteralPath 'D:\Deep'
$ErrorActionPreference = 'Stop'
$py = 'D:\Deep\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw 'Set $py to your existing Python executable.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$logDir = "D:\Deep\logs\stage3f\$stamp"
New-Item -ItemType Directory -Path $logDir | Out-Null
Get-Content -LiteralPath '.\evidence\stage3f_pre_edit_20261205\SOURCE_MANIFEST.json'
& $py -c "from src.utils.reproducibility import get_source_hash; h=get_source_hash(); print(h); assert h == '406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1'"
if ($LASTEXITCODE -ne 0) { throw 'Delivered source hash mismatch.' }
```

Previous hash must be 9cb9574b3e7faf2a99173bc7416399682d460ad460ebc48dcd5af927dff7844f. The preserved source predates Stage 3F. Inspect its manifest and retain it unchanged. If the current source hash differs, reconcile edits and choose a new execution cohort before training.

## 2. Targeted tests, then full tests

```powershell
& $py -m pytest tests/test_stage3f.py tests/test_checkpointing.py tests/test_msgc.py tests/test_stage3b.py -v 2>&1 | Tee-Object -FilePath "$logDir\targeted_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Targeted tests failed.' }
& $py -m pytest tests -v 2>&1 | Tee-Object -FilePath "$logDir\full_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Full tests failed.' }
```

CUDA resume cases skip when CUDA is unavailable; that skip does not verify GPU continuation. The intended machine must pass CUDA cases before GPU training. Check actual minority-gradient call-count tests for both trainer paths, permutation invariants, alpha=0 equivalence, disk checkpoint continuation and all simulated permanent/transient failures.

## 3. Dry-run and inspect the exact 12-run manifest

```powershell
& $py -m scripts.run_experiments --config configs/stage3b_final_msgc.yaml --dry-run 2>&1 | Tee-Object -FilePath "$logDir\dry_run.log"
if ($LASTEXITCODE -ne 0) { throw 'Dry-run failed.' }
$manifest = Get-Content -Raw -LiteralPath '.\results\stage3f\manifests\final_msgc.json' | ConvertFrom-Json
if ($manifest.total_runs -ne 12) { throw 'Expected exactly 12 runs.' }
if (@($manifest.runs.run_id | Sort-Object -Unique).Count -ne 12) { throw 'Run IDs are not unique.' }
$manifest.runs | Format-Table run_id, method, seed, lr, epochs, source_sha256 -AutoSize
$manifest.runs | Select-Object run_id, config_hash, source_sha256, msgc_config | ConvertTo-Json -Depth 8
```

Require three Top-K+EF, three score/frequency1 MSGC, three shuffled_importance/frequency1 MSGC and three score/frequency5 MSGC. Seeds in each condition must be 42,123,2026. All hashes must match the delivered source. Inspect configuration hashes and settings: CIFAR10, ResNet20, IR100, retention .01, 100 epochs, LR .1, batch128, data seed42, alpha .25/beta .95. The suite filename is Stage 3B-compatible; its stage and output namespace are Stage 3F.

Dry-run writes only the Stage 3F manifest; it does not train. Existing configurations and older experiment directories must remain unchanged. Completed compatible runs are skipped; source/config mismatches must fail.

## 4. Four real-data GPU smoke runs

Existing CIFAR files and immutable IR100/data-seed42 manifest must already be prepared. The suite has download=false; a missing manifest should fail rather than create an altered validation protocol.

```powershell
& $py -m scripts.run_experiments --config configs/stage3f_smoke.yaml --dry-run 2>&1 | Tee-Object -FilePath "$logDir\smoke_dry_run.log"
if ($LASTEXITCODE -ne 0) { throw 'Smoke dry-run failed.' }
& $py -m scripts.run_experiments --config configs/stage3f_smoke.yaml --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\smoke_training.log"
if ($LASTEXITCODE -ne 0) { throw 'Smoke training failed.' }
```

This runs four conditions, seed42, two epochs, batch128, requested train subset1536/evaluation subset128. The existing stratified subset sampler can return fewer training examples than requested. Smoke IDs/results/checkpoints are isolated from the twelve research runs.

Inspect actual checkpoint and validation artifacts:

```powershell
$inspectSmoke = @'
import json
import math
from pathlib import Path
import torch
runs = list(Path("results/stage3f/smoke/runs").glob("*"))
assert len(runs) == 4
for run in runs:
    meta = json.loads((run / "metadata.json").read_text())
    status = json.loads((run / "status.json").read_text())
    final = json.loads((run / "final_metrics.json").read_text())
    assert status["status"] == "completed"
    assert meta["validation_only"] and meta["is_smoke_test"]
    assert not meta["matmul_allow_tf32"] and not meta["cudnn_allow_tf32"]
    assert "validation" in final and not any("test" in key for key in final)
    checkpoint = torch.load(Path("checkpoints/stage3f/smoke") / run.name / "latest.pt",
                            map_location="cpu", weights_only=False)
    state = checkpoint["compressor_state_dict"]
    if meta["method"] == "msgc":
        frequency = meta["msgc_config"]["update_freq"]
        assert 0 < state["tail_update_count"] <= math.ceil(state["step_count"] / frequency)
        if meta["msgc_config"]["variant"] == "shuffled_importance":
            permutation = state["importance_permutation"]
            assert permutation is not None
            offset = 0
            for size in state["parameter_numels"]:
                assert torch.equal(permutation[offset:offset+size].sort().values,
                                   torch.arange(offset, offset+size))
                offset += size
            assert offset == permutation.numel()
        print(run.name, state["step_count"], state["tail_update_count"])
    print(run.name, final["validation"]["balanced_accuracy"], meta["source_sha256"])
'@
& $py -c $inspectSmoke 2>&1 | Tee-Object -FilePath "$logDir\smoke_artifact_checks.log"
if ($LASTEXITCODE -ne 0) { throw 'Smoke artifact checks failed.' }
```

Also inspect training logs and resource/communication CSVs. Successful minority updates may be fewer than scheduled requests because some scheduled batches have no tail examples. The regression call-count tests verify skipped computation; smoke timings alone cannot prove it. Mocked replacement failures do not replace observation of saves on the real Windows checkpoint drive.

## 5. Preserve the execution snapshot, then train

After all checks pass, preserve the exact working source/config/tests without changing them. This execution snapshot is distinct from the pre-edit historical archive.

```powershell
$snapshot = "D:\Deep\evidence\stage3f_execution_$stamp"
New-Item -ItemType Directory -Path $snapshot | Out-Null
Copy-Item -LiteralPath @('.\src', '.\scripts', '.\configs', '.\tests') -Destination $snapshot -Recurse
Copy-Item -LiteralPath @('.\STAGE3F_IMPLEMENTATION_REPORT.md', '.\MANUAL_RUN_STAGE3F.md') -Destination $snapshot
& $py -c "from src.utils.reproducibility import get_source_hash; print(get_source_hash())" | Set-Content -LiteralPath "$snapshot\source_sha256.txt"
if ($LASTEXITCODE -ne 0) { throw 'Snapshot hash capture failed.' }
$snapshotHashes = Get-ChildItem -LiteralPath $snapshot -Recurse -File | Get-FileHash -Algorithm SHA256
$snapshotHashes | Export-Csv -LiteralPath "$snapshot\file_hashes.csv" -NoTypeInformation
& $py -m scripts.run_experiments --config configs/stage3b_final_msgc.yaml --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\training.log"
if ($LASTEXITCODE -ne 0) { throw 'Stage 3F stopped; inspect failure and retain all evidence.' }
```

The twelve research runs use full training data and 100 epochs. Do not launch older core/generalization/distributed suites as part of this stage.

If interrupted, resume only with identical executable source and configuration:

```powershell
$resumeStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
& $py -m scripts.run_experiments --config configs/stage3b_final_msgc.yaml --resume --fail-fast 2>&1 | Tee-Object -FilePath "$logDir\resume_$resumeStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Resume failed; inspect preserved attempt evidence.' }
```

Existing completed runs are skipped. Resumption archives previous per-run files/checkpoints before continuing from the last completed epoch. A failed run with no latest.pt needs a deliberately reconciled new attempt ID; do not remove or overwrite its evidence. Do not use --retry-failed blindly: the dedicated analysis inventories planned IDs and does not automatically substitute _attemptN IDs.

## 6. Analyze and export into new destinations

```powershell
$exportStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$analysisDir = "results/stage3f/analysis_$exportStamp"
& $py -m scripts.analyze_stage3f --output $analysisDir 2>&1 | Tee-Object -FilePath "$logDir\analysis_$exportStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Stage 3F analysis failed.' }
Get-Content -Raw -LiteralPath "$analysisDir\inventory.json"
Import-Csv -LiteralPath "$analysisDir\inventory.csv" | Format-Table run_id, status, full_budget, msgc_variant, update_freq, source_sha256 -AutoSize
& $py -m scripts.analyze_stage3f --export "research_review_stage3f_$exportStamp.zip" 2>&1 | Tee-Object -FilePath "$logDir\compact_export_$exportStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Compact export failed.' }
```

Require twelve full-budget completions before interpreting the full comparison. Inspect all source/config identities and the nine MSGC-vs-Top-K+EF paired rows (three variants times three seeds) when all source cohorts match. Inspect raw per-class, final/best-checkpoint validation, gradient, communication and resource metrics. No dense comparator is present; absent dense disparity rows are expected.

Compact ZIP includes sources/configs/tests/docs, pre-edit archive, Stage 3F manifests, all raw text metrics and analysis outputs, with SHA-256 manifests. Checkpoints and binary traces are excluded. Keep the checkpoint tree locally.

For a complete export including checkpoints and historical evidence, use unique paths:

```powershell
& $py -m scripts.export_research --export-dir "research_export_stage3f_$exportStamp" --zip-path "research_export_stage3f_$exportStamp.zip" 2>&1 | Tee-Object -FilePath "$logDir\complete_export_$exportStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Complete export failed.' }
```

Complete export can be large. Its historical top-level counts do not replace the Stage 3F inventory. Preserve all logs and manifests. Record observed failures and measured outcomes separately; optimization and protocol freeze require reviewing this exploratory evidence.
