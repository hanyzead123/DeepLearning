# Linux server deployment package — proposed, not deployed

> Superseded operational instructions: use SERVER_QUICK_START.md, OFFLINE_TRANSFER.md and SERVER_READINESS_REPORT.md for the final 2026-12-08 package. The text below is retained for provenance. In particular its untested-status statements, torch placeholders, modulo sharding and shared-log instructions describe the earlier wrapper, not the final deployment. The original file is also preserved under evidence/stage4_final_pre_edit_20261208.

No server commands, installation or training ran during preparation. No Stage4 execution is approved. Training source remains717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e; reference execution is mandatory. New deployment code has separate PACKAGE_MANIFEST.json hashes and remains untested.

## Package contents and portability

The prepared package command includes source/scripts/tests, Stage4 YAMLs, protocol/report/runbooks, dependency recipes, immutable dataset manifests, Stage3G pre-edit evidence required by its preservation regression, Stage3H pre-edit snapshot and audit/delivery ledgers. It excludes .venv, Windows wheels, raw CIFAR data, credentials, historical checkpoints and previous export ZIPs. Historical evidence remains local and must be backed up separately.

The Windows torch2.14.1+cu126 cp313 win_amd64 wheel cannot be used on Linux. Prefer Python3.13.5. The actual server GPU/driver and a pinned compatible Linux CUDA PyTorch artifact remain unresolved. No assumption is made that the Windows build exists for Linux. The setup requires reviewed torch package/index inputs and never falls back to CPU or another version silently. A different Python/PyTorch build is a separately recorded environment requiring approval/regression checks, not guaranteed bitwise portability.

requirements-linux.txt pins direct scientific dependencies to the recorded versions but omits torch. Linux wheel availability and transitive resolution were not tested. Resolution failure is a blocker, not permission to loosen versions. Save the resulting full freeze, driver/runtime/GPU details and compatibility receipt.

## 1. Build and transfer manually

On Windows, from D:\Deep:

```powershell
$py = 'D:\Deep\.venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
& $py deployment/stage4/manage.py check
if ($LASTEXITCODE -ne 0) { throw 'Package integrity failure.' }
& $py deployment/stage4/manage.py package --output "stage4_server_package_$stamp.zip"
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
Get-FileHash -LiteralPath "stage4_server_package_$stamp.zip" -Algorithm SHA256
```

Transfer the exact ZIP and its recorded SHA256 using college-approved transport. After replacing the account/host/path, an example is:

```powershell
scp "stage4_server_package_$stamp.zip" 'ACCOUNT@HOST:/srv/research/incoming/'
```

Do not copy .venv or the Windows wheel. No connection or transfer was attempted here.

## 2. Extract into a new server directory

Bash templates below require actual reviewed paths/checksums; replace placeholders.

```bash
set -euo pipefail
PACKAGE_ZIP='/srv/research/incoming/REPLACE_WITH_UPLOADED_PACKAGE.zip'
EXPECTED_SHA256='REPLACE_WITH_RECORDED_ZIP_HASH'
printf '%s  %s\n' "$EXPECTED_SHA256" "$PACKAGE_ZIP" | sha256sum --check
DEEP_ROOT='/srv/research/deep-stage4-v1'
test ! -e "$DEEP_ROOT"
mkdir -p "$DEEP_ROOT"
python3 -m zipfile -e "$PACKAGE_ZIP" "$DEEP_ROOT"
cd "$DEEP_ROOT"
python3 deployment/stage4/manage.py check
nvidia-smi
```

manage.py check uses the standard library and verifies shipped file hashes plus the training source hash. The manifest is itself bound by the recorded ZIP hash and later approval. Never extract over an existing checkout. Quota/free disk must cover the matrix/backup estimates.

## 3. Linux environment setup and regression checks

Obtain administrator/reviewer confirmation of Python/GPU/driver and Linux wheel compatibility first. The placeholders below intentionally prevent an unreviewed default choice:

```bash
export STAGE4_PYTHON='python3.13'
export STAGE4_TORCH_SPEC='torch==REPLACE_WITH_REVIEWED_LINUX_VERSION'
export STAGE4_TORCH_INDEX_URL='https://download.pytorch.org/whl/REPLACE_WITH_REVIEWED_CUDA_CHANNEL'
bash deployment/stage4/setup_linux.sh
```

The script refuses an existing .venv-linux-stage4. It creates a new Linux venv, installs pinned torch separately from the scientific requirements, runs pip check, records a full lock and nvidia-smi output and executes a small FP32 CUDA forward/backward compatibility check. This is not a scientific training run or benchmark and does not prove every kernel or Windows/Linux equivalence. Do not run the setup script to reinstall an existing environment.

After successful setup, or when reusing that validated environment:

```bash
PY="$PWD/.venv-linux-stage4/bin/python"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p logs/stage4/environment
"$PY" -m pip check
"$PY" deployment/stage4/manage.py environment --output "logs/stage4/environment/cuda-receipt-$STAMP.json"
"$PY" -m pytest tests -v 2>&1 | tee "logs/stage4/environment/regressions-$STAMP.log"
"$PY" -m pytest deployment/stage4/test_manage.py -v 2>&1 | tee "logs/stage4/environment/deployment-checks-$STAMP.log"
```

Keep pipefail enabled so tee does not hide failures. Require GPU tests to run on the assigned GPU; skips do not verify CUDA. The historical144/144 result is Windows evidence, not a Linux pass claim. Keep the full environment lock and GPU/driver details with all results. If exact checks fail, retain the failure evidence and stop; do not rebaseline tolerances automatically.

## 4. Raw dataset preparation without resplitting

```bash
"$PY" deployment/stage4/manage.py prepare-data
```

This downloads/verifies existing CIFAR archives and checks the shipped manifests/disjointness. Archives contain official test arrays; no test metrics are computed. It does not regenerate manifests. Do not run generic scripts.prepare_data over frozen directories because its builder rewrites files. A missing/mismatched split is a package error.

## 5. Proposal dry-run

```bash
COHORT='server_confirm_v1'
mkdir -p "logs/stage4/$COHORT"
"$PY" deployment/stage4/manage.py dry-run --tiers a_core b_msgc_controls c_class_balanced \
  --cohort "$COHORT" --output "results/stage4/$COHORT/plans/proposed-$STAMP.json" \
  2>&1 | tee "logs/stage4/$COHORT/dry-run-$STAMP.log"
```

Require60unique runs/6000epochs, the exact five fresh seeds, validation-only, reference, batch128, LR .1 and disabled trajectory-changing flags. All eight tiers total145runs/14500epochs; optional tiers need separate advance approval. The manifest is labeled PROPOSED_NOT_AUTHORIZED.

Do not use generic scripts.run_experiments for Stage4. Its Stage3-specific guards do not cover Stage4. The separate wrapper validates settings, disables both TF32 flags before calling unchanged training code, isolates cohort outputs, uses exclusive locks and stops on incomplete runs.

## 6. Approval and resumable execution — only after explicit review

approval.template.json stays approved=false. After review, an authorized reviewer creates a **new** approval.local.json with approved=true, nonempty review_id, exact source hash, SHA256 of PACKAGE_MANIFEST.json, cohort, exact five-seed list and explicit approved_tiers. held_out_test_authorized remains false. Do not edit proposal/template/scientific files after approval; their package hashes are frozen. The approval record documents authorization, not an adversarial security barrier. Original YAML status labels remain proposed provenance; the separate ledger records execution authority.

Only after a reviewed matching record exists:

```bash
APPROVAL='deployment/stage4/approval.local.json'
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES=0 "$PY" deployment/stage4/manage.py run \
  --tiers a_core b_msgc_controls c_class_balanced --cohort "$COHORT" --approval "$APPROVAL" \
  --output "results/stage4/$COHORT/plans/run-$RUN_STAMP.json" \
  2>&1 | tee "logs/stage4/$COHORT/run-$RUN_STAMP.log"
```

To resume with unchanged identities and new plan/log names:

```bash
RESUME_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES=0 "$PY" deployment/stage4/manage.py run \
  --tiers a_core b_msgc_controls c_class_balanced --cohort "$COHORT" --approval "$APPROVAL" --resume \
  --output "results/stage4/$COHORT/plans/resume-$RESUME_STAMP.json" \
  2>&1 | tee "logs/stage4/$COHORT/resume-$RESUME_STAMP.log"
```

Completed compatible runs are validated/skipped. Failed/incomplete runs without a valid completed-epoch checkpoint fail; never delete their evidence to restart. Source/config mismatches require review. The unchanged trainer archives previous attempts before resumption and retains Stage3F checkpoint retry protections.

Use the college scheduler or tmux according to policy. A hard kill can leave a stale lock: establish that its recorded PID/host is no longer active, then archive the lock manually before resuming. No automatic stale-lock removal. Valid latest.pt remains the last completed epoch.

## 7. Independent runs on multiple GPUs

This is independent-run parallelism, **not DDP or virtual-worker simulation**. Use the same ordered tiers/cohort/environment/shard count in two separately allocated sessions. One process owns one GPU and a disjoint set of runs.

GPU0 session:

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" deployment/stage4/manage.py run --tiers a_core b_msgc_controls c_class_balanced \
  --cohort "$COHORT" --approval "$APPROVAL" --shards 2 --shard-index 0 --resume \
  --output "results/stage4/$COHORT/plans/gpu0-$RUN_STAMP.json" \
  2>&1 | tee "logs/stage4/$COHORT/gpu0-$RUN_STAMP.log"
```

GPU1 session:

```bash
CUDA_VISIBLE_DEVICES=1 "$PY" deployment/stage4/manage.py run --tiers a_core b_msgc_controls c_class_balanced \
  --cohort "$COHORT" --approval "$APPROVAL" --shards 2 --shard-index 1 --resume \
  --output "results/stage4/$COHORT/plans/gpu1-$RUN_STAMP.json" \
  2>&1 | tee "logs/stage4/$COHORT/gpu1-$RUN_STAMP.log"
```

Each process sees its selected physical GPU as cuda:0. Stable expanded-order index modulo2 defines shards. Do not change tier order/shard count while workers are active. First-launch --resume on a nonexistent run starts normally; an existing failed run still needs a valid checkpoint. Exclusive per-run locks prevent duplicate writers.

Shared legacy JSONL/error logs are convenience logs; retain authoritative per-process/per-run files and validate merged records. No all-reduce/network performance is measured. GPU-hours are summed occupancy, not a claimed distributed wall-time speedup. Prefer homogeneous GPUs/software for paired comparisons; heterogeneous environments require separate cohorts and a reviewed reuse decision. Repeated seed/config runs on another platform do not increase n.

## 8. Export and backup

```bash
EXPORT_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REVIEW_ZIP="stage4-$COHORT-review-$EXPORT_STAMP.zip"
"$PY" deployment/stage4/manage.py export --cohort "$COHORT" --output "$REVIEW_ZIP"
sha256sum "$REVIEW_ZIP"
```

The exclusive ZIP includes cohort text metrics/configs/status/plans/logs and SHA256 identities, including checkpoint hashes/sizes but not binaries. Keep the deployment ZIP, approval and logs/stage4/environment alongside it. Back up checkpoints/stage4/$COHORT separately through approved transport and verify hashes; do not delete originals.

Exporting does not establish study completion. Check every expected status, paired-seed completeness and source/config/data/environment identity. The final statistical analysis must implement RESEARCH_PROTOCOL.md; historical generic aggregation is not a replacement for the predeclared contrasts/multiplicity/degenerate-case rules.

## Held-out release and local fallback

There is no test-evaluation subcommand. heldout_release.template.json stays false. After protocol approval and validation-selected checkpoint registry freeze, separately review a manifest-aware evaluator; scripts.evaluate currently ignores balanced/permuted manifest suffixes. Historical official-test reuse remains a disclosed limitation. No held-out command is provided.

If server compatibility cannot be established, use the existing Windows RTX4060/.venv with MANUAL_RUN_STAGE4.md, cohort local4060_confirm_v1. Run A, then B/C serially: mandatory6.60GPU-h planning,8.58with reserve. Do not silently lower batch/precision or merge duplicate server/local seeds. Optional tiers remain optional; ResNet18 can be deferred if memory is inadequate.
