# Manual Stage 4 runbook — proposed only

> For final server deployment and remaining Windows verification commands use SERVER_QUICK_START.md and SERVER_READINESS_REPORT.md. The new training wrapper requires Linux, a bound environment receipt and allocated GPUs; the earlier Windows training fallback commands below no longer apply to this deployment. Historical text is retained as provenance and an original copy is preserved in evidence/stage4_final_pre_edit_20261208.

No commands below ran during preparation. Stage4 training and held-out evaluation remain unapproved. Use the existing D:\Deep\.venv; do not reinstall it. Linux setup/execution is in SERVER_DEPLOYMENT.md.

## 1. Source/package integrity and proposal review

```powershell
Set-Location -LiteralPath 'D:\Deep'
$ErrorActionPreference = 'Stop'
$py = 'D:\Deep\.venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$prepLog = "logs\stage4\preparation_$stamp"
New-Item -ItemType Directory -Path $prepLog | Out-Null
& $py deployment/stage4/manage.py check 2>&1 | Tee-Object -FilePath "$prepLog\package_check.log"
if ($LASTEXITCODE -ne 0) { throw 'Package/source integrity mismatch.' }
& $py -c "from src.utils.reproducibility import get_source_hash; h=get_source_hash(); print(h); assert h == '717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e'"
if ($LASTEXITCODE -ne 0) { throw 'Verified training source changed.' }
Get-Content -Raw -LiteralPath '.\deployment\stage4\PROPOSED_MATRIX.json'
Get-FileHash -LiteralPath '.\deployment\stage4\PACKAGE_MANIFEST.json' -Algorithm SHA256
```

Review RESEARCH_PROTOCOL.md, STAGE4_EXPERIMENT_MATRIX.md, SERVER_DEPLOYMENT.md and the Stage3H report. Historical README commands for large matrices do not authorize Stage4. No training implementation change is proposed.

## 2. Manually test the wrapper and existing regressions

```powershell
& $py -m pytest deployment/stage4/test_manage.py -v 2>&1 | Tee-Object -FilePath "$prepLog\deployment_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Deployment tests failed.' }
& $py -m pytest tests -v 2>&1 | Tee-Object -FilePath "$prepLog\regression_tests.log"
if ($LASTEXITCODE -ne 0) { throw 'Regressions failed.' }
& $py deployment/stage4/manage.py environment --output "$prepLog\cuda_environment.json" 2>&1 | Tee-Object -FilePath "$prepLog\cuda_check.log"
if ($LASTEXITCODE -ne 0) { throw 'CUDA compatibility check failed.' }
```

These are manual checks, not a claimed new pass. Require intended CUDA cases, not skips. The environment check is a small FP32 forward/backward matrix operation, not a scientific training run or benchmark.

## 3. Preserve splits and inspect dry-run manifests

```powershell
& $py deployment/stage4/manage.py prepare-data 2>&1 | Tee-Object -FilePath "$prepLog\data_check.log"
if ($LASTEXITCODE -ne 0) { throw 'Data/manifest check failed.' }
$cohort = 'local4060_confirm_v1'
& $py deployment/stage4/manage.py dry-run --tiers a_core b_msgc_controls c_class_balanced --cohort $cohort --output "results/stage4/$cohort/plans/proposed_$stamp.json" 2>&1 | Tee-Object -FilePath "$prepLog\dry_run.log"
if ($LASTEXITCODE -ne 0) { throw 'Mandatory proposal dry-run failed.' }
$plan = Get-Content -Raw -LiteralPath "results/stage4/$cohort/plans/proposed_$stamp.json" | ConvertFrom-Json
if ($plan.status -ne 'PROPOSED_NOT_AUTHORIZED') { throw 'Unexpected authorization state.' }
if (@($plan.runs).Count -ne 60) { throw 'Expected 60 mandatory runs.' }
if (@($plan.runs.run_id | Sort-Object -Unique).Count -ne 60) { throw 'Duplicate IDs.' }
$plan.runs | Group-Object tier | Format-Table Name, Count
$plan.runs | Select-Object run_id, tier, config_hash, source_sha256 | Format-Table -AutoSize
```

Require A30/B20/C10,100epochs, fresh seeds314159/271828/161803/141421/173205, reference/FP32/TF32off/batch128/LR .1/data-seed42/deterministic/workers0 and validation-only. No subsets. prepare-data downloads/verifies archives and reuses shipped manifests; it does not resplit or evaluate the official test arrays. Do not run generic scripts.prepare_data over frozen manifests.

Optional all-tier **dry-run only**:

```powershell
& $py deployment/stage4/manage.py dry-run --tiers a_core b_msgc_controls c_class_balanced d_ir10 e_retention f_permutation g_cifar100 h_resnet18 --cohort $cohort --output "results/stage4/$cohort/plans/all_proposed_$stamp.json"
if ($LASTEXITCODE -ne 0) { throw 'All-tier expansion failed.' }
$allPlan = Get-Content -Raw -LiteralPath "results/stage4/$cohort/plans/all_proposed_$stamp.json" | ConvertFrom-Json
if (@($allPlan.runs).Count -ne 145) { throw 'Expected 145 maximum proposed runs.' }
```

The ceiling is145runs/14500epochs; this is not approval. Do not launch the older large matrices.

## 4. Explicit review record; no automatic approval command

Review protocol/outcomes/statistical plan, seeds, whole tiers, resource budget, reused-test-data limitation and local/server environment. approval.template.json remains approved=false. After explicit approval, the reviewer creates a **new UTF-8 approval.local.json** with:
approved=true, nonempty review_id, exact source_sha256, SHA256 of PACKAGE_MANIFEST.json, cohort, exact five-seed list in its specified order and approved_tiers. Keep held_out_test_authorized=false.

No command here creates an approved record. Do not edit the template or scientific package after approval; their hashes are frozen. If proposal contents change, rebuild the package manifest and review the new identity before execution. Original YAML proposal labels remain provenance; the separate ledger documents authority. heldout_release.template.json also stays false.

## 5. Local RTX4060 fallback — only after approval

Run A first, then B/C serially under the existing environment. Mandatory planning6.60GPU-h,8.58with reserve, not a guarantee. Keep at least25GiB free for new artifacts/environment/data/backup headroom in addition to historical evidence. Retain AC power and identical settings; do not reduce batch/precision or alter augmentation/LR to fit.

Only after the matching reviewed record exists:

```powershell
$approval = 'deployment/stage4/approval.local.json'
$env:CUDA_VISIBLE_DEVICES = '0'
$runStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
New-Item -ItemType Directory -Path "logs\stage4\$cohort" -Force | Out-Null
& $py deployment/stage4/manage.py run --tiers a_core --cohort $cohort --approval $approval --output "results/stage4/$cohort/plans/a_run_$runStamp.json" 2>&1 | Tee-Object -FilePath "logs\stage4\$cohort\a_run_$runStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Tier A stopped; preserve all evidence.' }
& $py deployment/stage4/manage.py run --tiers b_msgc_controls c_class_balanced --cohort $cohort --approval $approval --output "results/stage4/$cohort/plans/bc_run_$runStamp.json" 2>&1 | Tee-Object -FilePath "logs\stage4\$cohort\bc_run_$runStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Tier B/C stopped; preserve all evidence.' }
```

If approval covers only A, do not run B/C. Optional tiers require explicit advance approval, not favorable results. ResNet18 can be deferred on resource grounds; an OOM does not authorize shrinking its batch/architecture.

Resume across sessions with unchanged identities and new filenames:

```powershell
$resumeStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
& $py deployment/stage4/manage.py run --tiers a_core b_msgc_controls c_class_balanced --cohort $cohort --approval $approval --resume --output "results/stage4/$cohort/plans/resume_$resumeStamp.json" 2>&1 | Tee-Object -FilePath "logs\stage4\$cohort\resume_$resumeStamp.log"
if ($LASTEXITCODE -ne 0) { throw 'Resume stopped; inspect status and latest valid checkpoint.' }
```

Completed compatible runs are validated/skipped. Resuming archives previous per-run files/checkpoints and continues from the last completed epoch. Repeated attempts do not add samples. A failed run without valid latest.pt requires review, not deletion/reseeding. A hard kill may leave an exclusive lock: confirm its PID/host is no longer active and archive the stale lock manually before resumption. Checkpoint protections remain unchanged.

For a server use SERVER_DEPLOYMENT.md and distinct server_confirm_v1 outputs. Prefer a homogeneous environment for all paired main-study runs. Do not pool duplicate Windows/Linux seed runs. Optional E reuses A Dense only within a compatible cohort; moving environments can require a reviewed extra comparator budget.

## 6. Completion and raw result export

Inspect expected raw statuses/config/source/manifest/environment identities and100epoch histories. Unresolved failures make the planned five-seed primary analysis incomplete and descriptive; no failure is imputed as an accuracy.

```powershell
$statuses = Get-ChildItem -LiteralPath "results\stage4\$cohort\runs" -Filter status.json -Recurse | ForEach-Object { Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json }
$statuses | Group-Object status | Format-Table Name, Count
$exportStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$reviewZip = "stage4-{0}-review-{1}.zip" -f $cohort, $exportStamp
& $py deployment/stage4/manage.py export --cohort $cohort --output $reviewZip
if ($LASTEXITCODE -ne 0) { throw 'Raw review export failed.' }
Get-FileHash -LiteralPath $reviewZip -Algorithm SHA256
```

The new ZIP refuses overwrite and includes cohort text metrics/config/plans/logs plus hashes without rounding. Checkpoint hashes/sizes are included; back up checkpoints/stage4/$cohort separately and retain originals. Handoff the deployment ZIP, reviewed approval, environment/prep logs and Linux lock if applicable too. Export does not certify inference or completion.

The protocol specifies seed-level CD contrasts, uncertainty/effect sizes, Holm correction and n=5/sign-flip limitations. The existing legacy statistical helper is not a full implementation of this final plan; review final analysis code against its formulas before interpreting confirmatory p-values.

## 7. Held-out and literature boundaries

Do not execute scripts.evaluate --split test. No Stage4 test command is supplied. The old evaluator ignores balanced/permuted manifest suffixes. After approval and selected-checkpoint registry freeze, separately review a manifest-aware evaluator and test-release ledger. Historical official CIFAR test reuse remains disclosed.

Before any novelty claim, verify overlap with current fairness/imbalance-aware gradient compression, EF, importance selection and long-tail recognition against primary papers. No new literature search or novelty conclusion was made here. Stage3H is the final preparation stage; remaining engineering/review requirements do not authorize extra exploratory stages.
