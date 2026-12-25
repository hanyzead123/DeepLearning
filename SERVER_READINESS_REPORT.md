# Stage 4 server readiness report — 2026-12-08

**Status: portable deployment prepared; production execution is NOT yet verified/released.** Training and held-out evaluation remain unauthorized. No confirmatory run, new exploratory stage, official test evaluation, source rewrite, WSL installation, system setting change or Windows venv reinstall occurred. Python and WSL access restrictions prevented the requested runtime verification. The report distinguishes completed byte/inventory checks from blocked runtime checks.

## Package identity and preservation

Final prepared archive: **stage4_server_final_20261208.zip**. Its exact ZIP SHA256, byte length, file count and embedded manifest SHA256 are recorded alongside it in **stage4_server_final_20261208.zip.identity.json** and **stage4_server_final_20261208.zip.sha256**. These external receipts are authoritative for transfer. A ZIP cannot embed its own SHA256 without recursion; the report names the final archive and its external identity receipts instead. `deployment/stage4/PACKAGE_MANIFEST.json` gives per-file SHA256/size identities. The build reopens every archived member and verifies its uncompressed SHA256 against the manifest before producing receipts.

Verified source identity remains **717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e**, over the relative names and bytes of all60 `src/**/*.py` and `scripts/**/*.py` files. No executable training-source change was necessary or made. The new deployment code lives under `deployment/stage4`; numerical implementation, optimizer, augmentation, precision, batch sizes and scientific YAMLs are preserved. Historical results/checkpoints/exports/evidence are retained in place. A pre-edit deployment/runbook snapshot is in `evidence/stage4_final_pre_edit_20261208`; the previous ZIP remains untouched. Large historical checkpoints and exports are excluded from the portable deployment and require their own backup.

## Completed checks and actual results

| Check | Actual result/evidence |
| --- | --- |
| Existing package/source/config audit | All files in the preceding manifest were checked against their preserved identities. Changes are restricted to the listed deployment/runbook files; frozen source, scientific configs and manifests match. `logs/stage4/final_preparation_20261208/static_audit.json`. |
| Reference source bytes | PASS:60 files match the source SHA256 above. Independent Node crypto calculation, not a Python test. |
| All-tier inventory | PASS: independently enumerated145 unique IDs,14500epochs, seeds314159/271828/161803/141421/173205; A30/B20/C10/D15/E10/F20/G20/H20. `MATRIX_INVENTORY.json` is a review inventory, not Python's expanded execution plan. |
| Immutable required split hashes | PASS: CIFAR10 IR100 `f692c42afc4c37db`, balanced N11165 `8f1d1b1bf37f1a2e`, IR10 `a224504e9666c0ad`, perm101 `8d3b4e1aa0e4b79e`; CIFAR100 IR100 `6088906e59bb63ca`. Canonical hash independently reproduced; unique indices and no train/validation overlap. No manifests rewritten. |
| Raw inputs | SHA256 identities captured for eight training/metadata files, without unpickling official test arrays. `RAW_TRAIN_MANIFEST.json`. |
| Existing archives | PASS: both local archive MD5s match official values. CIFAR10 SHA256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`; CIFAR100 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`. `raw_archive_checks.json`. |
| Authorization state | Both shipped templates remain false; matrix remains proposed. Wrapper now requires explicit `held_out_test_authorized=false` and binds the actual installed Linux environment before training. |
| Previous verification evidence | Read existing logs:4 deployment tests passed in4.63s and144 regressions passed in22.60s on the earlier Windows package. These are historical results, not final-wrapper or Linux passes. Original logs remain under `logs/stage4/preparation_20261206_004142_995`. |
| Current Python test attempt | BLOCKED before collection, exit103: base interpreter `C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe` access denied. `python_tests_attempt.log`. **No current pytest pass is claimed.** |
| Existing Linux discovery | BLOCKED: `wsl --list --verbose` returned `WSL/E_ACCESSDENIED`, exit-1. `wsl_discovery.log`. No usable Linux environment was established. No WSL/system installation attempted. |
| Packaging tooling | Node audit/builder syntax checks passed. PowerShell builder syntax parsed successfully, but running its `.ps1` was blocked by existing execution policy, exit1; policy was not changed. The stdlib Node ZIP builder avoids this dependency. `powershell_policy_attempt.log`. |
| Linux artifact discovery | Official cu126 index explicitly lists `torch-2.14.1+cu126-cp313-cp313-manylinux_2_28_x86_64.whl`. This is independent Linux artifact evidence; no inference from the Windows wheel. Binary payload download, dependency resolution, import and execution were not verified. |
| Tiny ImageNet assessment | Exact proposed counts computed locally:19381 IR100 examples, endpoints450/4, balanced181classes x97 +19classes x96. No images accessed; extension excluded. |
| Portable ZIP | Build script verifies every member against the freshly generated manifest and emits external SHA256/identity receipts only after successful verification. Inspect those receipts for the final archive bytes. This integrity check is not a runtime compatibility check. |

## Linux compatibility assessment and dependency specification

The selected artifact is Linux **torch2.14.1+cu126**, standard **cp313/cp313** ABI, **manylinux_2_28_x86_64**, official index `https://download.pytorch.org/whl/cu126`. Ubuntu20.04's usual glibc2.31 meets that wheel tag; verify actual `platform.libc_ver()` on the server. Driver570.181 exceeds CUDA12.6's published560-series toolkit-driver requirement. A4000 is an Ampere GPU; actual supported architecture/kernel execution must be checked on each allocated device. Python3.13.9 standard Miniconda should match cp313; free-threaded cp313t is rejected. No nvcc/toolkit is needed for the existing reference path. Driver-reported12.8 is not proof of an installed toolkit.

Keep exact direct pins in `requirements-linux.txt` and reusable reference pins in `constraints-linux.txt`; torch is installed from the selected Linux index. **The complete exact transitive Linux dependency lock is unresolved**, because no Linux resolver/runtime could be used here. The offline builder produces a pinned, hashed Linux lock from actual wheel metadata and tests a no-index reinstall. Wheelhouse download and offline install were not performed. No CUDA13/default latest-PyTorch substitution, Windows wheel reuse, silent pin relaxation or scientific setting changes are allowed. If a binary pin is unavailable for this platform, stop and document it.

Sources checked: [official cu126 wheel listing](https://download.pytorch.org/whl/cu126/torch/), [NVIDIA CUDA12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html). Availability of the recorded scientific versions was additionally checked through PyPI metadata for [NumPy2.5.5](https://pypi.org/pypi/numpy/2.5.5/json), [pandas3.1.2](https://pypi.org/pypi/pandas/3.1.2/json), [SciPy1.18.1](https://pypi.org/pypi/scipy/1.18.1/json), and [scikit-learn1.9.1](https://pypi.org/pypi/scikit-learn/1.9.1/json). These page checks do not verify the full wheel dependency closure or every scientific pin on Ubuntu20.04.

## Launcher, contention and checkpoint audit

The earlier launcher used modulo sharding, per-run exclusive files removed in `finally`, no explicit availability/storage/RAM checks, no environment-bound approval and shared root legacy log files. Its archive preparation helper could return existing extracted directories without checking raw archive identity. The final wrapper addresses these separately from the trainer:

- Require1-4 distinct allocated numeric physical GPU IDs; mask each worker to one GPU. Reject unexpected hardware/driver, active compute processes, >5% utilization, or <14000MiB free. Advisory locks cover each GPU and run; no GPU reset, process killing, CPU fallback or use of unallocated IDs. Locks coordinate this launcher; unrelated users still require institutional allocation. Another user's inaccessible lock fails closed.
- Freeze a cohort assignment using atomic publication, binding ordered tiers, package, actual Linux freeze hash, GPU IDs, shard count and LPT-v1 schedule. Resume must preserve those identities. Approximate long-job-first weighting balances H/G/MSGC against lighter jobs without changing run settings. Planning weights are estimates, not measured A4000 timings. Exact coverage and balancing tests are supplied but unexecuted.
- Launch each experiment in a separate process, keeping `logs/experiment_log.jsonl` and `logs/errors.log` under that run's worker directory. Symlinks resolve datasets/results/checkpoints back to the package root. No concurrent writes to shared legacy logs. Parent GPU logs, per-attempt receipts, child exit codes, trainer statuses and checkpoints survive failures. Cohort export includes the worker text records; it does not recursively follow worker directory symlinks.
- Set torch intra-op/inter-op, OMP/MKL/OpenBLAS/NumExpr threads to1 per experiment; dataloader workers stay0. Four workers use a bounded CPU thread budget on14cores/28threads and leave headroom for other users. Set `PYTHONHASHSEED` before child startup and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; retain FP32 and both TF32 flags off. These are recorded execution-environment controls; no Windows/Linux bitwise equivalence is claimed.
- Require80GiB free on the project/output filesystem and8GiB base +8GiB available host RAM per worker. Existing full CIFAR arrays are private to workers; budget up to40GiB available RAM for four workers, plus OS/other users. Reference data remains CPU-side; no GPU-resident caching. H/ResNet18 batch128/MSGC peak16GiB feasibility remains server-only. Stop on OOM; do not reduce batch or precision.
- Existing checkpoint writer remains byte-identical: unique same-directory temp file, flush/fsync, atomic replace/retry, previous valid latest preserved on failure; completed-epoch RNG/model/optimizer/scheduler/compressor state retained. Resumption archives previous attempts. No valid completed-epoch checkpoint means fail and review, not deletion/reseeding. Prior `.lock` files cause a stop for owner review. Linux flock files remain as evidence but kernel locks release after process exit.

All-tier existing budget remains24.45GPU-h,31.785with30% reserve, as an RTX4060-equivalent planning proxy. Ideal reserve occupancy lower bounds are31.8/15.9/10.6/7.95h on1/2/3/4GPUs; no A4000 throughput was measured.26.25GiB artifacts + backup/attempts/environment/raw data support the80GiB minimum. Actual quota, system scratch, disk I/O and shared load must be checked. `/data` has the suitable reported3.1TiB capacity;304GiB system free is not a reason to place four workers' artifacts there.

## Outstanding release blockers and server-only checks

1. Run the final Python syntax check, all existing regressions and deployment tests. Supplied new tests cover allocation validation, busy GPUs, missing raw inputs, held-out guard,1-4way scheduling, duplicate flock exclusion/release, rejected launch and synthetic child success/failure records. **None of these new tests ran here.** Linux flock/link behavior and real launcher dispatch remain unverified. Tests with synthetic children do not prove full scientific training.
2. Resolve/install the complete Linux dependency closure; retain pip check/freeze, hashed wheelhouse and offline reinstall evidence if restricted internet is possible. Verify glibc/symbol imports; no full Linux lock or wheelhouse can be represented as delivered/validated yet.
3. On the actual allocated A4000 IDs, run preflight finite FP32 CUDA forward/backward and intended CUDA regression cases. Confirm driver, memory, architecture, threading and process isolation. Skips cannot count as CUDA passes. Inspect a short synthetic reference-model/optimizer/checkpoint path using the supplied regression suite; no100epoch trial is needed or authorized.
4. Verify145-run **Python** expansion and exact config hashes after extraction, immutable manifests/raw hashes, disk quota and RAM availability. Node's passed inventory check does not replace Python expansion.
5. Obtain research review and a separately created approval record only after all checks pass. Neither training nor held-out evaluation is approved by this preparation. New deployment/source/environment changes invalidate the corresponding reviewed identity.

The package is useful for transfer and review, but these blockers prevent an honest claim that it is production-ready today. The college visit can be minimized by running the commands below and building/testing the wheelhouse on an existing accessible Linux host beforehand. No approval request to install WSL or repair the Windows venv is made.

## Changed and added files

Modified existing files: `deployment/stage4/manage.py` (delegation, approval/evaluation guard, offline raw verification), `setup_linux.sh` (selected artifact and offline install), `requirements-linux.txt` (clarified exact direct specification), `approval.template.json` (disabled environment-bound approval), `test_manage.py` (status docstring), `PACKAGE_MANIFEST.json` (new package identities); `SERVER_DEPLOYMENT.md` and `MANUAL_RUN_STAGE4.md` (supersession notices; earlier text and snapshots retained).

Added deployment files: `server.py`, `ops.sh`, `build_wheelhouse.sh`, `wheelhouse_lock.py`, `constraints-linux.txt`, `raw_transfer.py`, `RAW_TRAIN_MANIFEST.json`, `MATRIX_INVENTORY.json`, `test_server.py`, `audit_static.mjs`, `build_final.ps1`, `build_final.mjs`. Added documents: this report, `SERVER_QUICK_START.md`, `OFFLINE_TRANSFER.md`, `TINY_IMAGENET_LT_ASSESSMENT.md`. Added evidence: pre-edit snapshot and `logs/stage4/final_preparation_20261208/{static_audit.json,raw_archive_checks.json,python_tests_attempt.log,wsl_discovery.log}`. Added archive/identity/SHA256 sidecars named above. No scientific YAML, training source, historical result or existing checkpoint was changed.

## Exact remaining Windows commands

Run in your own accessible PowerShell session. The existing venv is reused. These commands perform syntax/tests, dataset integrity, dry expansion, a small CUDA arithmetic check and packaging; they do not authorize training or official test evaluation.

```powershell
Set-Location -LiteralPath 'D:\Deep'
$ErrorActionPreference = 'Stop'
$py = 'D:\Deep\.venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$log = "logs/stage4/final_preparation_20261208/manual_$stamp"
New-Item -ItemType Directory -Path $log | Out-Null
& $py --version
if ($LASTEXITCODE -ne 0) { throw 'Python inaccessible; preserve the environment and resolve access in your own session.' }
& $py deployment/stage4/manage.py check
if ($LASTEXITCODE -ne 0) { throw 'Package integrity failed' }
& $py -m compileall -q deployment/stage4
if ($LASTEXITCODE -ne 0) { throw 'Deployment syntax check failed' }
& $py -m pytest tests deployment/stage4/test_manage.py deployment/stage4/test_server.py -ra --basetemp "$log/pytest_tmp" 2>&1 | Tee-Object "$log/tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Tests failed; retain logs' }
& $py deployment/stage4/raw_transfer.py
if ($LASTEXITCODE -ne 0) { throw 'Raw archive verification failed' }
& $py deployment/stage4/manage.py prepare-data
if ($LASTEXITCODE -ne 0) { throw 'Immutable data verification failed' }
$tiers = @('a_core','b_msgc_controls','c_class_balanced','d_ir10','e_retention','f_permutation','g_cifar100','h_resnet18')
& $py deployment/stage4/manage.py dry-run --tiers $tiers --cohort server_confirm_v1 --output "$log/all145.json"
if ($LASTEXITCODE -ne 0) { throw 'Python matrix expansion failed' }
$plan = Get-Content -Raw -LiteralPath "$log/all145.json" | ConvertFrom-Json
if (@($plan.runs).Count -ne 145 -or @($plan.runs.run_id | Sort-Object -Unique).Count -ne 145 -or $plan.status -ne 'PROPOSED_NOT_AUTHORIZED') { throw 'Invalid matrix' }
$plan.runs | Group-Object tier | Format-Table Name,Count
# Select your explicitly available local GPU for the short arithmetic check:
$priorGpuMask = $env:CUDA_VISIBLE_DEVICES
try {
  $env:CUDA_VISIBLE_DEVICES = '0'
  & $py deployment/stage4/manage.py environment --output "$log/windows_cuda_arithmetic.json"
  if ($LASTEXITCODE -ne 0) { throw 'Local CUDA arithmetic failed' }
} finally { $env:CUDA_VISIBLE_DEVICES = $priorGpuMask }
& $py deployment/stage4/server.py launch --gpus 0 --cohort server_confirm_v1 --approval deployment/stage4/approval.template.json 2>&1 | Tee-Object "$log/expected_approval_rejection.log"
if ($LASTEXITCODE -eq 0) { throw 'Disabled approval unexpectedly accepted' }
# Verify the rejection log says No matching explicit review approval.
node deployment/stage4/audit_static.mjs
if ($LASTEXITCODE -ne 0) { throw 'Preservation audit failed' }
node deployment/stage4/build_final.mjs "stage4_server_verified_$stamp.zip"
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
Get-Content -Raw -LiteralPath "stage4_server_verified_$stamp.zip.identity.json"
Get-FileHash -LiteralPath "stage4_server_verified_$stamp.zip" -Algorithm SHA256
```

Do not treat a Windows pass as Linux verification. If WSL is already installed and accessible to your manual session, inspect without installation:

```powershell
wsl --list --verbose
# Only for an existing Ubuntu-20.04 distribution; use its actual listed name:
wsl -d Ubuntu-20.04 -- bash -lc 'uname -a; ldd --version; command -v python3.13; python3.13 --version; nvidia-smi'
```

Then use SERVER_QUICK_START.md inside that existing Linux environment, or an existing college-equivalent Linux host. No distro installation or settings change is included. Retain the Linux receipts, run offline wheelhouse verification, and rebuild a new package after any file changes. If Linux remains inaccessible, the blockers remain outstanding even if the ZIP integrity check succeeds.
