# Stage 3B implementation — UNTESTED

Prepared 2026-12-05 in edit-only mode. No Python, tests, smoke checks, profiling,
training, installations, analysis or export commands were executed. Every new or
modified behavior below is **untested**. Commands in MANUAL_RUN_STAGE3B.md are for
the user to execute with the existing Python 3.13.5 `.venv`, PyTorch and RTX 4060.

Read the existing README, Stage 3A report, preliminary tuning report, protocol,
reproducibility notes, core proposal, decision log and project history before editing.
Stage 3A reports 14/14 completions and preliminary tuning 30/32 completions. Those
observations remain historical evidence, not validation of these changes.

## Timing

`src/training/timing.py`, trainer and checkpoint integration introduce explicit fields:

| Field | Meaning |
| --- | --- |
| cumulative_training_sec | Sum of completed training epoch intervals, including training diagnostics and epoch-end CUDA drain; excludes validation, setup and checkpoint I/O |
| active_execution_sec | Sum of monotonic invocation intervals through the saved observation; includes setup, validation, I/O and cleanly recorded discarded work; excludes downtime |
| calendar_elapsed_sec | Calendar time since the first invocation, including downtime; unavailable for legacy checkpoints |
| active_history_complete | False for legacy checkpoints whose full execution history cannot be recovered |

The legacy `total_wall_clock_sec` summary and checkpoint `cumulative_wall_clock_sec`
remain aliases for cumulative training time for reader compatibility. They must not
be presented as end-to-end execution time. Checkpoints carry `timing_state`; clean
completion, interruption or failure writes a newer `timing.json` ledger in `finally`.
Resume prefers that ledger for active time while training time follows the committed
checkpoint. The final summary is sampled before its own serialization; `timing.json`
is sampled later. These observation boundaries differ slightly by design.

Hard termination, power loss, and OS process kill cannot run `finally`: execution
after the latest persisted observation is not recoverable. Calendar time depends on
the system clock and may be affected by clock corrections. Legacy calendar origin
and prior active execution time are not inferred from overwritten timestamps.
Source/config resume identity checks remain strict: do not resume Stage 3A checkpoints
with the changed Stage 3B source. Historical timing tables are not rewritten.

## Performance preparation

- `loader_options.py` adds optional DataLoader workers, prefetch factor and pinned
  memory. A top-level Windows-spawn initializer seeds Python, NumPy and each worker's
  explicit transform generator from the loader seed. Workers restart each epoch;
  checkpointed loader generator state determines the next worker streams.
- Persistent workers are rejected because their augmentation RNG state is not
  checkpointed. Multiprocess loading with virtual distributed workers is rejected.
  Worker counts are profiling options; scientific configurations retain zero workers.
  Reproducibility is intended for identical worker settings at epoch boundaries;
  different worker counts do not promise the same augmentation trajectory.
- Pinned-memory/nonblocking transfers are enabled in Stage 3B configurations.
  Evaluation uses nonblocking transfers for pinned CUDA loaders. No custom streams
  or premature host-buffer reuse is introduced.
- Stage 3B disables TF32 and uses FP32, batch 128. No AMP, compilation or installation
  is introduced. Other numerical choices and the original MSGC score, importance
  initialization/EMA, EF and budget-split formulas remain unchanged.
- `sync_subtimers=false` removes explicit training-step and component barriers;
  an epoch-end barrier retains valid epoch wall timing. Existing finite checks,
  scalar diagnostics and loss collection still synchronize implicitly. This is
  preparation for measurement, not a demonstrated speed improvement. Unsynchronized
  component/step timers are host/enqueue observations and cannot support GPU-kernel
  timing claims. Default historical configuration behavior retains synchronized timers.
- EF wrappers suppress discarded inner compressor diagnostics and retain the outer
  diagnostics against the original gradient. Values, selections and residual updates
  are unchanged. Existing `randomk_ef` remains the unscaled Random-K+EF baseline;
  no second baseline is created.
- Metadata and comparison context include loader, transfer and TF32 settings.

## Profiling and matched-state diagnostics

`scripts/profile_stage3b.py` compares Dense, Top-K+EF and MSGC on actual CIFAR10-LT
training data with validation-only evaluation. Defaults are FP32, batch128, three
epochs and three repetitions; epoch1 is discarded from the profile CSV. Method order
rotates between repetitions. Workers 0/2/4, pinned memory, asynchronous transfers,
synchronization and optional Torch CPU/CUDA traces are configurable. Training probes
are disabled for throughput comparison; compressor diagnostics remain enabled.
Trace runs carry profiler overhead and are separate from throughput runs. Epoch CSVs
exclude setup/validation/checkpoint I/O; full run summaries and timing ledgers retain
those costs. Startup costs from nonpersistent workers remain part of each epoch.
Keep power mode, AC power and thermal conditions comparable; report repeated measurements.

`scripts/matched_diagnostics_stage3b.py` computes one full gradient and one minority
gradient from shared training-mode logits at each sampled batch on a **common Dense
trajectory**. It replays them into Dense, Top-K, Top-K+EF, existing Random-K+EF,
MSGC, alpha0 MSGC and random importance. Each compressor has its own evolving state;
none updates the shared model except the Dense reference optimizer. These are
training-batch matched comparisons, distinct from the existing fixed eval-mode probes.
An optional checkpoint supplies model weights only; optimizer and compressor histories
start fresh. Diagnostics do not modify the supplied checkpoint.

Metrics include minority squared gradient energy, selected-coordinate energy fraction,
minority/transmitted cosine, full-gradient and accumulated-gradient cosine, sign
agreement, EF residual norms/relative norms, residual/minority cosine and conservation
error. Sign agreement excludes zero reference coordinates, counts dropped nonzero
coordinates as disagreements, and separately reports selected-coordinate agreement.
Missing minority batches produce NaN metrics and an explicit presence flag. Conservation
error is meaningful for EF methods (and Dense identity); a non-EF sparsifier deliberately
has unretained error. A direction cosine is not an accuracy guarantee. The common
trajectory isolates selection behavior but does not replace independently trained runs.

## Validation configurations and selection rules

| Config | Runs | Purpose |
| --- | --- | --- |
| stage3b_lr.yaml | 20 | IR10, 20 epochs, Dense:4; Top-K:8; MSGC:8; LR .1/.03/.01/.003; sparse retention .01/.1 |
| stage3b_alpha.yaml | 12 | Alpha .05/.1/.5 × IR10/100 × retention .01/.1; 100 epochs, fixed LR .1 |
| stage3b_random_importance.yaml | 4 | Existing random-importance variant; alpha .25, both IR/budgets, fixed LR .1, 100 epochs |
| stage3b_references.yaml | 14 | Dense:2; Top-K+EF:4; standard MSGC alpha .25:4; alpha0 MSGC:4; fixed LR .1, 100 epochs |
| stage3b_smoke.yaml | 3 | Separate two-epoch reduced-data checks; excluded from research analysis |

All use data seed42, training seed42, immutable existing splits, ResNet20 BatchNorm,
SGD momentum .9, weight decay .0005, cosine schedule, unweighted CE and validation-only
evaluation. There are **50 research runs**, plus smoke/profile/diagnostic work. No full
core suite is scheduled. Outputs are under `results/stage3b` and `checkpoints/stage3b`.
Suite tags identify distinct alphas/variants without collisions. Baseline Dense is
deduplicated across retentions. The 14 references are new-source matches; historical
Stage 3A outputs are not silently reused or counted as independent matched evidence.

Wait for terminal completed/failed status in every planned cell of a selection group.
Require every epoch and finite training/validation losses and validation balanced
accuracies. Among eligible completions maximize best-checkpoint validation balanced
accuracy; exact LR ties favor lower LR, exact alpha ties favor lower alpha. Failed
conditions stay reported and ineligible; pending/interrupted groups have no winner.
References and random-importance controls are not selected based on favorable outcomes.
Alpha .25 references and alpha0 controls are descriptive anchors, excluded from the
predefined three-alpha selection family. Do not substitute tail accuracy for the
selection metric. Report final-epoch and best-checkpoint outcomes separately.

LR selection is preliminary IR10/20-epoch evidence. The alpha/control/reference block
is deliberately a fixed-LR factorial comparison; it does not consume selected LRs.
Any later selected-LR alpha study requires newly matched reference configurations,
not edits to already executed runs. Transfer to IR100 and 100 epochs, multiple paired
seeds, weighted controls and final held-out test evaluation remain future work.
No significance, final LR map or core protocol can be claimed from this preparation.

## Tests, analysis, export and preservation

`tests/test_stage3b.py` specifies simulated timing-gap/repeated-resume/legacy tests,
multi-step alpha0 identity, existing unscaled Random-K+EF conservation, random importance
RNG isolation, budget overlap/exact-K, checkpoint continuation of compressor/model/
optimizer/scheduler/timing, loader augmentation continuation for 0/2 workers, known
diagnostic values, suppression of inner EF diagnostics, suite counts/collision/isolation
and CUDA pinned/asynchronous numerical equivalence. Existing CPU/CUDA full training
resumption and probe non-intrusiveness tests remain part of the manual full test command.
None have been executed against these edits. Coverage is not proof of correctness.

`scripts/analyze_stage3b.py` inventories all planned cells, rejects source/config
mismatches and test leakage, applies provisional selection rules, and invokes existing
strict validation comparisons. It refuses to overwrite an existing analysis directory.
Its export mode creates a new compact zip with SHA256 manifest, working source/config/
tests/docs and small Stage3B evidence. It excludes checkpoints, raw data, environments,
prediction dumps, traces, attempt archives and files over 2MB; it is not a full archival
backup. Historical results/checkpoints/exports and `evidence/stage3a_frozen` were not edited.

Only documentation was read and source/config/test/document files were edited in this
session. Execution status: **UNTESTED; awaiting the user's manual verification**.
