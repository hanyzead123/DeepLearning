# Stage 3F implementation report

Date: 2026-12-05. Status: IMPLEMENTED, UNTESTED. Final exploratory training stage before optimization and protocol freeze. No terminal command, Python import, test, smoke test, benchmark, training, analysis or export was executed by the agent. File inspection, copying, hashing and editing used filesystem APIs only. No new results or passing-test claims.

## Preservation and identities

Before editing executable files, exact bytes of all 55 Python files under src/ and scripts/ were copied to evidence/stage3f_pre_edit_20261205/. All 19 existing configurations and 12 existing test files were also copied before Stage 3F edits. SOURCE_MANIFEST.json lists every archived path, byte size and SHA-256. No prior results, checkpoints, configurations, exports or frozen sources were changed. README and PROJECT_LOG were appended to.

Previous executable source SHA-256:
9cb9574b3e7faf2a99173bc7416399682d460ad460ebc48dcd5af927dff7844f

Stage 3F executable source SHA-256 at delivery:
406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1

Hash convention matches get_source_hash: sorted src/**/*.py and scripts/**/*.py, each relative POSIX path followed by exact file bytes. Configs/tests/docs are outside that hash; run configuration hashes and preservation/export manifests cover those separately. These hashes were computed from files without importing project code. Manual Python verification is required.

## Implementation decisions

1. Use method msgc with variant shuffled_importance. Real minority gradients, first-valid-batch initialization, EMA beta, global normalization, alpha, global Top-K budget, transmitted values and EF equations remain those of standard score MSGC. Only the importance vector used for scoring is permuted. Stored EMA and gradient values retain their original coordinates.
2. Trainer binds canonical trainable-parameter sizes in flatten_gradients order for single and virtual-worker compressors. An isolated CPU generator seeded with random_seed+15485863 generates one randperm per parameter. The existing factory supplies random_seed=training_seed+100003. Ordinary permutations may include fixed points; scalar parameters necessarily remain unchanged. Selection remains global and retains exactly max(1,floor(retention*dimension)).
3. Compressor checkpoints store actual CPU int64 permutation and canonical sizes. Loading checks dimensions, bijection and tensor boundaries. Device copies are cached, not serialized. Reset clears the permutation for deterministic regeneration. Alpha=0, dense retention and no-valid-importance branches retain existing behavior without requiring a permutation. Direct callers must supply parameter_numels or call set_parameter_numels; trainer does so automatically. Old non-shuffled states accept absent fields; existing source/config guards still prevent incompatible training resumption.
4. Periodic MSGC uses the existing score variant with update_freq=5, starting at global step 0, then 5,10,... across epochs and checkpoints. Both existing training paths gate minority autograd before calling it. compress now also ignores off-schedule supplied tail gradients. Empty/invalid scheduled batches leave EMA unchanged, with no unscheduled catch-up. Alpha=0 does not request/update importance. Frequency-1 scoring and baseline equations remain unchanged.
5. Checkpoints serialize to a unique same-directory candidate, flush, fsync and close before os.replace. Six total attempts retry Windows errors 5/32/33 and busy/text-busy errno with waits .05,.10,.20,.40,.80 seconds (1.55 seconds total). Error 5 may also mean permanent ACL denial; exhaustion raises it. Other permanent errors propagate immediately. Never unlink/truncate the previous destination. Failed candidates are removed; cleanup failures emit a warning while the original failure propagates. Serialization failures are not retried. Concurrent writers to the same run are unsupported.
6. Requested filename configs/stage3b_final_msgc.yaml uses stage stage3f_final_msgc. Four blocks times seeds 42,123,2026 produce exactly 12 runs. Tags topk_ef_matched, msgc_standard, msgc_shuffled and msgc_periodic5 produce unique IDs. Baseline and standard MSGC are rerun under the changed hash. Results/checkpoints use results/stage3f/runs and checkpoints/stage3f; existing identity and attempt-preservation guards remain.
7. CIFAR-10-LT, ResNet20/BatchNorm, IR100, retention .01, 100 epochs, LR .1, batch128, data seed42, alpha .25, beta .95, L2 and EF. Preserve Stage 3B SGD momentum .9, weight decay .0005, cross entropy, cosine schedule, eval batch256, loader workers0, pinned/nonblocking transfers, deterministic mode, checkpoint/diagnostic frequencies10 and host sub-timers. Extend Stage 3B FP32/TF32-disabled and validation-only guards to Stage 3F.
8. Dedicated analysis inventories all planned IDs including pending/failed/interrupted states, variant, frequency, seed, config hash and recorded source hash. It rejects configuration/final identity mismatches, validation violations and completed runs without full epoch history. Reuse existing validation comparisons, which already distinguish variant/frequency and match source/seed/training context. Retain historical run hashes separately from analysis/export source hash; do not pool variants or source cohorts.
9. Analysis copies all raw CSV/JSON/YAML/log artifacts byte-for-byte without size cutoffs or rounding, including configurations, final metrics, per-class/confusion metrics, resource/communication metrics and predictions. Raw/export SHA-256 manifests identify every file. New analysis directories and compact ZIPs refuse overwrite. Complete export now includes Stage 3F results/reports and already copies all checkpoints.

## Every modified or added file

Existing files modified:

| File | Change |
| --- | --- |
| src/compression/msgc.py | Variant, layout, fixed permutation/cache/state validation, periodic update gate. |
| src/training/trainer.py | Bind shuffled parameter sizes; Stage 3F FP32 and validation guards. |
| src/training/checkpoints.py | Unique flushed candidates, bounded replacement retries and explicit failures. |
| scripts/run_experiments.py | Stage 3F ID prefix and MSGC configuration in manifests. |
| scripts/export_research.py | Include Stage 3F reports and result tree. |
| README.md | Append Stage 3F scope, untested status and links. |
| PROJECT_LOG.md | Append edit-only progress entry. |

New working files:

| File | Purpose |
| --- | --- |
| configs/stage3b_final_msgc.yaml | Exactly 12 matched exploratory runs. |
| configs/stage3f_smoke.yaml | Four isolated two-epoch subset smoke runs, seed42. |
| scripts/analyze_stage3f.py | Inventory, validation comparisons, lossless raw export, exclusive compact ZIP. |
| tests/test_stage3f.py | Regression specifications below. |
| STAGE3F_IMPLEMENTATION_REPORT.md | This report. |
| MANUAL_RUN_STAGE3F.md | Exact sequential PowerShell commands. |

New preservation files: evidence/stage3f_pre_edit_20261205/SOURCE_MANIFEST.json and 86 historical file copies under its src/, scripts/, configs/ and tests/ subtrees. Every individual path is enumerated in that manifest; no historical original was edited. A separate evidence/stage3f_edit_manifest.json records delivery file identities and source hashes.

## Tests written, not run

- Tensor-local permutation bijection/boundaries, fixed across steps, seeded reproducibility, different seeds, scoring equation, unchanged real EMA and isolated global RNG.
- Exact K, original transmitted values, EF conservation, dense retention and multi-step alpha=0 Top-K+EF equivalence.
- Missing/mismatched layout and corrupt cross-tensor checkpoint rejection.
- Real-minority-gradient disk checkpoint continuation, exact model/optimizer/scheduler/compressor comparisons; CPU and optional CUDA, shuffled frequencies1/5 and score frequency5.
- Periodic EMA schedule with an empty-tail scheduled batch; actual minority autograd call counts in single training (standard/shuffled) and virtual training. Twelve virtual steps require 12 calls at frequency1 and 3 at frequency5.
- Simulated errors5/32/33: transient success, exhaustion preserving byte-identical valid checkpoint, immediate disk-full failure and failed serialization preservation.
- Twelve suite identities/settings; analysis/export round-trip for all variants, full raw precision, source/config hashes and overwrite refusal.

## Limitations and required manual verification

All changes remain unexecuted. Syntax, imports, CPU correctness, CUDA behavior, runtime and scientific outcomes require manual verification. Follow MANUAL_RUN_STAGE3F.md sequentially, retaining logs and stopping on failure. Verify the source hash through the Python helper, run targeted/full tests, inspect the twelve-run manifest, run all four real-CIFAR GPU smoke conditions, and inspect saved permutation/step-count and validation-only artifacts. CPU/CUDA resume tests use synthetic real gradients; existing full trainer resumption tests remain in the full suite.

Mocked locks verify retry logic but cannot reproduce every antivirus/network filesystem behavior. Verify saving on the actual Windows drive. Locks longer than the retry window fail visibly and retain the prior checkpoint. Filesystem atomic replacement does not promise power-loss durability of the directory entry.

Periodic training skips minority-gradient requests; scheduled batches can have no tail samples, and separate diagnostic probes still compute their own gradients. Fivefold fewer requests does not imply fivefold faster training. Existing host-enqueue sub-timers are not synchronized GPU kernel times. No speedup is claimed.

Permutation storage adds a CPU int64 index per coordinate plus a device cache and checkpoint overhead. Exact same-device continuation is the intended check; CPU-to-CUDA or cross-version bitwise equivalence is not promised. Existing deterministic mode warns on unsupported kernels. Parameter layout relies on canonical sizes plus existing model/config/source identities.

No dense run is included, so use matched MSGC-vs-Top-K+EF comparisons; do not borrow historical dense runs for new-source disparity claims. Three seeds and exploratory validation-only evidence do not establish confirmatory significance. Optimization and protocol freeze remain future work.

Analysis inventories the twelve planned IDs. Optional _attemptN retries are preserved in the compact export but not automatically substituted into that inventory. Resume the original ID from a valid completed-epoch checkpoint, or reconcile retry identities explicitly before analysis. Never pool repeated attempts. Missing compatible source cohorts yield missing paired comparisons; inspect inventory/hashes.

Compact export omits checkpoints and binary traces; retain checkpoints locally or use complete export. Complete-export top-level counts still describe its historical default run tree; use the dedicated Stage 3F inventory for Stage 3F counts. No historical results summary or protocol was rewritten to imply success.
