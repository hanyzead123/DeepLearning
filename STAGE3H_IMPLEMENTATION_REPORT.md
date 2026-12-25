# Stage 3H implementation report

Prepared2026-12-06. **PROPOSAL ONLY; STAGE4 NOT APPROVED OR LAUNCHED.** Stage3H is the final preparation stage. No training, benchmark, test, installation, terminal/server command or held-out evaluation ran. Only filesystem inspection, byte-preserving copying, hashing and file editing were performed.

## Audit and decision

Read the repository structure, README/PROJECT_LOG, historical protocol/proposals/tuning/related-work documents, split/metric/loss implementations, runner/evaluator/checkpoint behavior, Stage3F timing/checkpoint sizes and Stage3G raw correctness/summary artifacts.

The Stage3G full-test log records144passed in31.59s; benchmark correctness contains nine exact pairs; verification.json records three exact pairs across six runs. Median speedups read from the summary: Dense1.0441973, Top-K+EF1.0376663, MSGC .9808862. These are historical file observations, not newly executed checks. Retain reference as the main protocol, optimized optional only outside the proposed confirmatory matrix.

Old and new **training executable** SHA256 are identical:
717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e.

No src/, scripts/ or existing tests/configurations were changed. No critical blocker required an executable training edit. Stage3F checkpoint protections remain unchanged. New deployment helpers live outside src/scripts and have separate package hashes; they are new untested executable preparation code, not covered by the historical144test result.

Before editing,99current source/config/test/README/log files were copied to evidence/stage3h_preparation_20261206 with per-file SHA256 and size records in SOURCE_MANIFEST.json. Historical results/checkpoints/frozen snapshots/exports and old document entries remain. README gains a prominent proposed-status notice and links; PROJECT_LOG gains an appended entry.

## Important audit findings handled without changing training source

1. The generic runner lacks Stage4-specific validation/TF32 enforcement and its automatic Stage-prefix rule does not include Stage4. The separate launcher validates reference/validation-only/FP32 settings, sets both TF32 flags false, uses s4_* tags and isolated cohort outputs. Do not bypass it with the generic runner.
2. Generic prepare_data calls a builder that rewrites existing manifests. The deployment prepare-data action only verifies/downloads raw archives and loads packaged immutable manifests.
3. scripts.evaluate derives unsuffixed manifest paths, so balanced/permuted groups are unsafe through that entry point. No held-out evaluation command is supplied. The separate release template remains false; a manifest-aware audited evaluator is required before any later approved test release.
4. Historical exploratory runs already used the official CIFAR test set. The new protocol explicitly discloses benchmark test reuse; fresh training seeds do not make the dataset pristine.
5. The legacy statistical helper's zero-variance handling and generic comparisons are not the complete final statistical plan. Final contrast/multiplicity/degenerate-case analysis requires review against the new plan; no confirmatory p-values were generated.

These are documented operational/evaluation/analysis boundaries, not permission for extra exploratory stages. The evaluator issue remains a held-out-release blocker; it did not require editing the training implementation now.

## Proposed protocol and bounded matrix

RESEARCH_PROTOCOL.md defines questions/contributions, three primary CD contrasts, secondary MSGC/control outcomes, exact group/disparity definitions, fixed splits/selection, fresh seeds, failure/reproducibility rules, statistical plan and limitations. MSGC superiority/novelty is not presumed.

Proposed training seeds314159/271828/161803/141421/173205 had no hits in audited prior YAML configs or run metadata. The audit scope and external/unindexed-trial caveat are in evidence/stage3h_audit_20261206.json. Existing42/123/2026 are exploratory, not added to confirmatory n.

Mandatory A+B+C:60runs/6000epochs; optional D–H:85runs/8500epochs; bounded all-tier ceiling145runs/14500epochs. Tier A prioritizes minority degradation, matched-N imbalance effect and EF. B includes real/shuffled/periodic MSGC and unscaled Random-K; C provides effective-number CB Dense/Top-K+EF. Optional tiers cover IR10, .1retention, rank permutation, CIFAR100-LT and ResNet18 without a large factorial. All proposed rates are .1; unbiased Random-K and preliminary .003 transfers are excluded with justification, not silently retuned.

Mandatory planning budget6.60RTX4060-equivalent GPU-h,8.58with30%reserve; all tiers24.45base/31.785reserve. These are conservative assumptions anchored in inspected prior100epoch active times, not new measurements or server speed predictions. Measured versus assumed inputs and exact tier budgets/storage allowances are in STAGE4_EXPERIMENT_MATRIX.md. Static text/block arithmetic confirmed the proposed30/20/10/15/10/20/20/20run counts without importing/running project code; actual YAML expansion must be manually tested.

Selection remains highest validation balanced accuracy over100epochs, earliest exact tie, best.pt retained independently per method; final-epoch sensitivity remains separate. FP32/TF32off/batch128/LR .1/CPU augmentation/workers0/deterministic/reference/validation-only stay fixed. Test release remains separate and unapproved.

## Portable package design

deployment/stage4/manage.py provides standard-library file checking/packaging and guarded manual environment, data, dry-run, run/resume and raw export actions. It refuses mismatched package/source hashes; new manifests and ZIPs are exclusive. Training requires a reviewed external approval record binding source/package/cohort/seeds/tiers. Templates remain false; no approval record was fabricated. Per-run exclusive locks and stable index-modulo shards support independent GPU-assigned jobs, not DDP. Stale locks require human verification/archive. Existing completed/failed attempts are preserved by the unchanged trainer.

setup_linux.sh creates only a new .venv-linux-stage4 and refuses existing environments. Windows .venv/wheel are excluded. Linux torch artifact/channel and server driver/GPU compatibility are unresolved inputs requiring review; no claim that the Windows build exists on Linux. Direct scientific dependency candidates match the recorded lock; availability/transitive portability are unverified. Compatibility and regression commands are prepared, not run.

PACKAGE_MANIFEST.json enumerates every shipped file and hash; manual package creation produces the portable ZIP. No ZIP-producing Python command was executed in this edit-only task. Raw result export includes cohort text artifacts/hashes and checkpoint identities, excluding binaries; checkpoint backups remain separate. It does not run statistical inference or evaluate test data.

The RTX4060 fallback keeps the same source/settings/fresh seeds in a separate cohort, serial A then B/C, resumable across sessions. No automatic batch/precision changes, no deletion of historical evidence, and no pooling of duplicate platform runs.

## Modified and added files

Existing files modified:
- README.md: prominent Stage3H proposed-status notice, navigation and explicit reference-path decision; historical contents retained.
- PROJECT_LOG.md: append Stage3G completion audit and Stage3H edit-only preparation.

New required documents:
- RESEARCH_PROTOCOL.md.
- STAGE4_EXPERIMENT_MATRIX.md.
- SERVER_DEPLOYMENT.md.
- MANUAL_RUN_STAGE4.md.
- STAGE3H_IMPLEMENTATION_REPORT.md.

New isolated proposed configs:
- configs/stage4/a_core.yaml.
- configs/stage4/b_msgc_controls.yaml.
- configs/stage4/c_class_balanced.yaml.
- configs/stage4/d_ir10.yaml.
- configs/stage4/e_retention.yaml.
- configs/stage4/f_permutation.yaml.
- configs/stage4/g_cifar100.yaml.
- configs/stage4/h_resnet18.yaml.

New deployment files:
- deployment/stage4/manage.py: guarded package/environment/data/plan/run/export manager.
- deployment/stage4/setup_linux.sh: new-environment-only Linux recipe.
- deployment/stage4/requirements-linux.txt: pinned direct scientific dependency candidates, torch excluded.
- deployment/stage4/test_manage.py: unexecuted count/ID/seed/approval/path/hash checks.
- deployment/stage4/approval.template.json: false training-approval template.
- deployment/stage4/heldout_release.template.json: false checkpoint/test-release registry template.
- deployment/stage4/PROPOSED_MATRIX.json: exact tier/count/epoch/resource ledger.
- deployment/stage4/PACKAGE_MANIFEST.json: every portable payload file SHA256/size.

New evidence:
- evidence/stage3h_audit_20261206.json: historical measurement/log pointers, seed audit, source hash and known limitations.
- evidence/stage3h_delivery_manifest.json: identities of new/modified working files and preservation result.
- evidence/stage3h_preparation_20261206/SOURCE_MANIFEST.json plus99exact pre-edit copies, individually enumerated in that manifest.

Package self-hash is not embedded recursively. ZIP SHA256 and the externally reviewed approval record bind PACKAGE_MANIFEST.json itself. Approval.local.json, generated logs, plans and future results are not pre-created or hashed as static proposal inputs.

## Manual verification and unresolved limitations

Required next steps are review, source/package integrity, new wrapper tests, existing CPU/CUDA regressions in the intended environment, immutable data checks and dry-run manifest inspection. Approval is the last decision before any actual Stage4 launch, not implied by this preparation. Linux setup must be validated on the actual server and receive an exact environment lock. No training/testing/installation command is authorized or executed by this report.

Small n=5, one fixed data split, rank-sensitive arbitrary balanced groups, single rank permutation, nominal-versus-realized CIFAR100 imbalance, prior official-test reuse, checkpoint-selection optimism, incomplete baseline LR coverage, cross-platform variation and uncertain generalization remain explicit. Sign-flip sensitivity has minimum two-sided p=.0625 at n=5; do not misrepresent it as capable of .05 rejection. Five seed differences, not classes/epochs/retries, determine n.

Literature novelty remains unverified against current fairness/tail-aware compression, importance selection, EF under imbalance and long-tailed recognition. Historical RELATED_WORK/REFERENCES are starting points, not exhaustive proof; no “first” or superiority claim is approved. Confirmatory inferential implementation and manifest-aware held-out release need review before use. There are no new exploratory stages, sweeps or automatically approved old large matrices.
