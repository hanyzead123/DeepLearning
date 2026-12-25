# Windows Stage 4 — explicit review required

This separate `windows4060-v1` profile executes the frozen A–H matrix: 145 experiments, 14,500 epochs, seeds 314159, 271828, 161803, 141421, 173205, cohort `local4060_confirm_v1`. Linux `manage.py`, `server.py`, approvals and package remain unchanged. No confirmatory execution is authorized by this document or by a successful preflight.

Use Windows PowerShell 5.1 in a normal console with the existing environment. Do not reinstall dependencies. Keep AC power connected and cooling unobstructed. Close memory-heavy applications before preflight. The launcher requires 80 GiB free disk, and 6000 MiB free GPU memory. These are conservative admission floors, not measured maximum requirements. WDDM memory use varies. A reported/nominal 132 W limit is not a measured power draw; unsupported NVIDIA fields remain `[N/A]` in evidence.

```powershell
Set-Location -LiteralPath D:\Project\Deep
$py = '.\.venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
New-Item -ItemType Directory -Force logs\stage4\windows_verification | Out-Null
& $py deployment\stage4\windows.py check
& $py deployment\stage4\windows.py plan | Out-File -Encoding utf8 "logs\stage4\windows_verification\plan-$stamp.json"
& $py deployment\stage4\windows.py preflight --output "logs\stage4\windows_verification\preflight-$stamp.json"
```

All commands must return exit code zero before proceeding (`$LASTEXITCODE`). Preflight records failure evidence and never starts training. It binds the installed pip freeze, Python, PyTorch/CUDA/cuDNN, GPU UUID, driver, machine, OS build and interpreter path. Package hashes independently bind training code, frozen configuration and data manifests; raw training inputs are hashed again before launch. Only the official training split and its frozen validation partition are used. There is no held-out release command.

Smoke checks use the existing trainer in separate `NONCONFIRM_` runs, never the confirmatory cohort. All 29 distinct matrix configurations are covered, including all four ResNet-18 compression methods, with ResNet-18 MSGC first. Capacity checks retain FP32, batch 128, reference path, diagnostics, and validation-only evaluation, but use one epoch and 256-example subsets. Their short epoch durations cannot predict sustainable full-epoch throughput. The full-epoch variant uses the entire frozen training/validation partitions for one diagnostic epoch. Neither changes any frozen file. OOM or any worker error stops the matrix without reducing settings.

```powershell
& $py deployment\stage4\windows.py smoke --threads 1
# Full epochs are needed for representative throughput and memory evidence:
& $py deployment\stage4\windows.py smoke --threads 1 --full-epoch
```

Outputs: `results\stage4\windows4060_nonconfirmatory\t1-capacity` and `t1-full`, checkpoints in the corresponding separate `checkpoints` namespace. Each worker has a process log, timestamped NVIDIA telemetry at roughly two-second intervals, receipt and exit record. Training `resource_metrics.csv` contains synchronized epoch duration and peak allocated/reserved VRAM; `final_metrics.json` contains memory and timing summaries. The launcher report computes training epochs/hour from recorded duration and summarizes utilization, temperature, power and allocator peaks. NVIDIA telemetry includes utilization, temperature, board power draw, free/total VRAM and power limit. Peak allocator measurements cover the trainer's recorded training intervals; telemetry additionally covers diagnostics/evaluation. Sampling does not establish an absolute hardware memory peak.

For sustainable CPU feeding, repeat full-epoch smoke with `--threads 2` and `--threads 4` **sequentially**, after checking capacity. Compare complete epochs and telemetry, choose the fastest stable setting with acceptable temperature/power over repeated full-epoch checks. There is no claim that the default one thread maximizes this laptop's throughput. The selected thread count is approval-bound. Pinning, asynchronous transfers and the frozen loader settings remain unchanged. No AMP/FP16/BF16, TF32, compilation, GPU augmentation, batch-size change or concurrent GPU workers are introduced. The trainer's existing deterministic `warn_only=True` policy is preserved; inspect warnings. Bitwise equivalence across OS/GPU environments is not asserted.

## Explicit approval and all 145 experiments

After reviewing preflight, successful smoke report(s), logs, resource measurements and the frozen assignment, copy the disabled template. **A human reviewer must fill and explicitly approve the local copy.** No command here sets `approved=true` automatically.

```powershell
Copy-Item -LiteralPath deployment\stage4\windows.approval.template.json -Destination deployment\stage4\windows.approval.local.json
Get-Content -Raw deployment\stage4\WINDOWS_PACKAGE_IDENTITY.json
Get-FileHash -Algorithm SHA256 deployment\stage4\PACKAGE_MANIFEST.json
Get-FileHash -Algorithm SHA256 deployment\stage4\WINDOWS_PACKAGE_MANIFEST.json
Get-Content -Raw "logs\stage4\windows_verification\preflight-$stamp.json"
& $py deployment\stage4\windows.py plan
Get-ChildItem results\stage4\windows4060_nonconfirmatory\t1-full\report-*.json
```

Fill `review_id`, package hashes, environment SHA256, assignment SHA256, selected `cpu_threads`, absolute successful full-epoch smoke report path and its SHA256 (`Get-FileHash`); retain all five seeds, eight tiers and `held_out_test_authorized=false`. The launcher requires matching successful **full-epoch** smoke evidence. Approval is an explicit local research review record, not a cryptographic signature. Changing the environment, package, assignment or thread count invalidates it. Do not edit the template. A failed preflight or failed/incomplete smoke is a readiness blocker.

Only after explicit approval, start the complete matrix in the foreground:

```powershell
& $py deployment\stage4\windows.py launch --approval deployment\stage4\windows.approval.local.json --threads 1
```

If a different measured thread count was approved, use that same value in launch and resume. Every experiment gets a fresh process, Windows Job Object, separate working directory and validated directory junctions; no administrator symlink privilege is needed. Kernel locks prevent cooperating duplicate launchers, including other project copies in the same Windows account. The full immutable assignment includes every configuration and hash. It cannot be changed within this cohort. A launcher crash kills its owned worker, preserving the last atomically committed epoch; it does not terminate unrelated applications.

## Monitor, interrupt, resume, export

In a second PowerShell console:

```powershell
Set-Location -LiteralPath D:\Project\Deep
$py = '.\.venv\Scripts\python.exe'
& $py deployment\stage4\windows.py status
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw,power.limit --format=csv -l 2
# Ctrl+C stops this monitoring command only.
Get-ChildItem results\stage4\local4060_confirm_v1\workers -Directory | ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Filter 'process-*.log' -File } | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content -Tail 25 -Wait
```

Stop the cohort safely with either Ctrl+C in the launch console or:

```powershell
& $py deployment\stage4\windows.py stop
```

Wait for the active epoch to complete, `latest.pt` to save and the launcher to exit. Do not close the console or force-kill processes while waiting. Repeated Ctrl+C requests keep waiting. Smoke runs can be stopped with Ctrl+C in their launch console. Their stop file is under their own `tN-capacity`/`tN-full` directory. An early interruption before the first completed checkpoint cannot be resumed exactly and requires review; no new identity or overwritten evidence is generated automatically.

After reviewing the interruption/failure receipt, remove only the cohort stop request, then resume:

```powershell
Remove-Item -LiteralPath results\stage4\local4060_confirm_v1\STOP -ErrorAction SilentlyContinue
& $py deployment\stage4\windows.py launch --approval deployment\stage4\windows.approval.local.json --threads 1 --resume
```

Completed experiments are skipped only after validating configuration/source identity, validation-only CUDA/TF32 metadata, final summary, every epoch record and final checkpoint identity. Incomplete runs require `--resume` and a complete epoch checkpoint. The unchanged trainer restores model, optimizer, scheduler, compressor/error feedback, RNGs, data generators and histories, and archives the previous attempt. A failed worker stops subsequent experiments. Inspect its process log and status; never edit scientific settings to bypass OOM. Re-running after a checkpoint-free failure requires a reviewed recovery decision outside this launcher.

Export only while launchers are stopped (the export command enforces the GPU lock). It includes raw cohort/smoke evidence, worker logs, telemetry, verification logs and checkpoint bytes, with SHA256 hashes; it can be large. No inferential analysis or test evaluation occurs.

```powershell
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
& $py deployment\stage4\windows.py export --output "stage4_windows_raw_$stamp.zip"
Get-FileHash -Algorithm SHA256 "stage4_windows_raw_$stamp.zip"
```

## Reproduce deployment verification

```powershell
& $py -m pytest tests deployment\stage4\test_manage.py deployment\stage4\test_server.py deployment\stage4\test_windows.py -p no:cacheprovider --basetemp "logs\stage4\windows_verification\pytest-$stamp" *> "logs\stage4\windows_verification\pytest-$stamp.log"
$LASTEXITCODE
& $py deployment\stage4\windows.py check
```

`build_windows.py` regenerates only the additive Windows manifest and identity after intentional deployment edits; it first verifies the unchanged Linux package. It never grants approval. Rebuilding invalidates existing Windows approvals and smoke evidence, requiring re-review. Historical evidence, source, scripts, scientific configurations and the original package identity are preserved.

To produce a new transferable deployment ZIP after intentional edits, use `& $py deployment\stage4\build_windows.py --output stage4_windows4060_new.zip`. It refuses to overwrite the archive, verifies every archived file's bytes and writes an archive SHA256 identity sidecar. The Linux archive is not replaced. Raw verification and runtime evidence are exported separately with the export command.
