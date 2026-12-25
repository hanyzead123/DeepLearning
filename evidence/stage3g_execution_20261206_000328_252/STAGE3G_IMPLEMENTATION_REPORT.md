# Stage 3G implementation report

Date: 2026-12-05. Status: EDIT-ONLY, UNTESTED. This stage prepares conservative performance optimization and short correctness verification before Stage 3H. No terminal commands, Python imports, tests, benchmark, training, installation or long-running processes were executed. Inspection, copying, hashing and editing used filesystem APIs only. There are no new timing results or passing-test claims.

## Preserved evidence and source identities

The user reports Stage 3F complete with all twelve runs successful. Filesystem hashing independently matched its supplied executable hash before edits:

- Previous: 406eb48fce038d10e3d7d8876effa709ba01db88f0017c919ab30d3faa77bbe1
- Stage 3G delivery: 717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e

Before editing, archived 90 files (42 src Python files, 14 scripts Python files, 21 configurations, 13 tests) under evidence/stage3g_pre_edit_20261205. SOURCE_MANIFEST.json enumerates every path, size and SHA-256. Executable hashes use the existing get_source_hash convention: sorted src/**/*.py and scripts/**/*.py relative POSIX paths followed by exact file bytes. The hash was calculated from bytes without running project code; the runbook asks the user to verify it through Python.

Every archived copy was checked against its manifest by file hashing. No existing results, checkpoints, configurations, tests, source snapshots or research exports were overwritten. README/PROJECT_LOG additions are append-only. The new delivery manifest is evidence/stage3g_edit_manifest.json. All Stage 3F checkpoint retry code is byte-identical to its pre-edit copy.

## Inspection findings and decisions

These are code-level candidates, not measured bottlenecks.

| Area inspected | Observation and Stage 3G action |
| --- | --- |
| GPU scalar synchronization | Compression diagnostics performed separate norm/count host reads. Optional batched diagnostics pack the same six scalar reductions into one host transfer; cosine retains its original Python-rounded norm arithmetic and conditional branch. |
| FP32 preservation | All model, gradient, EMA, residual, optimizer and diagnostic reductions stay FP32. FP64 is used only to pack scalar transfer values so FP32 norm values and integer counts remain exactly representable; no FP64 training arithmetic is introduced. |
| Tail-presence bookkeeping | The reference path counts tail batches by reading a GPU predicate. Optimized mode computes this bookkeeping predicate from original CPU loader labels. The real minority-gradient/autograd gate and GPU masking remain unchanged. |
| Flattening | Repeated torch.cat output allocation and parameter traversal can be avoided. GradientWorkspace caches canonical trainable parameters, sizes and offsets, and uses torch.cat(..., out=buffer). Missing-gradient zero chunks are allocated lazily. |
| Gradient reassignment | Cache offsets and parameter objects, retaining the same copy_/clone semantics. Parameter gradients never alias the reusable buffer. |
| Other .item() calls | Keep finite checks, safe_normalize branches, minority validity decisions, loss.item(), sequential Python FP64 loss accumulation and accumulated-gradient diagnostics unchanged. Removing these could change fail-fast behavior or metric rounding. |
| Diagnostics and probes | Do not reduce diagnostic sampling, drop fields or skip probe gradients. Full verification uses the same two sampled probe steps per epoch in both paths. Benchmark scope excludes probes and states that explicitly. |
| Compressor allocation | Keep fresh reconstructed gradients, indices, score tensors and EF update order; reusing these would create additional aliasing/state risks. Only gradient flatten scratch storage is reused. |
| Data loading/augmentation | Keep CPU transforms, per-image RNG call order, loader generator, workers=0, pinned memory and nonblocking transfers. RandomCrop/flip scalar reads occur on CPU. Worker-count changes alter augmentation streams and are not silently enabled. |
| Validation | Keep the evaluator, prediction collection, confidence rounding and per-batch scalar reads untouched. |
| Checkpoints | Keep src/training/checkpoints.py unchanged, including unique flushed temporary candidates, six replacement attempts, exponential backoff, previous valid destination preservation and permanent error propagation. |

Reference execution remains the default: training.execution_path=reference. Optimizations require training.execution_path=optimized. Unknown paths fail. AMP, torch_compile, gpu_resident_data and gpu_augmentation are explicit false configuration flags; setting them true raises an error. These trajectory-changing paths are not implemented or benchmarked here and require separately authorized protocols. There is no automatic fallback.

Optimized GradientWorkspace is intentionally limited to a static, single-device FP32 model and single-worker training. Virtual-worker training retains the reference path; requesting optimized virtual training fails explicitly. Scratch state is rebuilt around the model at each invocation/resumption and is never checkpointed. The existing checkpoint/config/source identity guards prevent changing paths mid-run. Generic analysis contexts now include execution_path to prevent pooling reference and optimized units.

Dense, Top-K, Top-K+EF, standard score MSGC, shuffled MSGC and periodic MSGC all retain their original compression selection/value code, K calculation, EF/EMA equations, normalization, isolated RNG, importance permutation and update schedule. Only diagnostic transfer scheduling changes inside compressors when requested. Random-K and other paths are outside primary Stage 3G verification.

## Controlled benchmark preparation

scripts/benchmark_stage3g.py uses the real immutable CIFAR10-LT IR100 manifest, ResNet20, LR .1, retention .01 (Dense=1), FP32, TF32 disabled, batch128, seed42/data-seed42, deterministic mode and CPU augmentation/workers0. Each case/path/repeat rebuilds model, SGD and data RNG from the same seed. A path pair must pass exact comparison of final model/optimizer/compressor/RNG/data-generator states, recorded losses/diagnostics, tail counts, last selected coordinates and last reconstructed gradient.

Defaults: five warmup steps, twenty measured steps, three repeats for Dense, Top-K+EF and standard MSGC. Alternate path order by repeat and rotate method order. Clear unused allocator cache before setup, outside timing; reset peak memory after warmup and record baseline/peak allocated/reserved memory. Wall timing synchronizes CUDA at measurement boundaries, includes loader/augmentation/H2D/forward/backward/compression/diagnostics/SGD/loss bookkeeping and reports actual sample throughput. A CUDA-event interval is recorded, but includes stream idle time and is not summed kernel duration.

Setup, dataset loading, validation, scheduler-at-epoch-boundary work, fixed probe diagnostics and checkpoint I/O are excluded from this step benchmark. Six short full-pipeline runs provide those checks. Optional profiler traces are separate, visibly marked perturbed, synchronized at measurement boundaries, and must not be used to claim production speedup. Additional supported benchmark cases topk/msgc_shuffled/msgc_periodic are implementation controls, not new research suites.

Raw measurements.csv, context.json, per-block effective configurations/config hashes, dataset identities, correctness.json, summary.json and status.json are saved in a new exclusive output directory. Failures preserve existing rows and write a failed status. No samples are fabricated. Speedups are descriptive median ratios and per-repeat paired ratios; no significance claim or new hypothesis is introduced.

## Six verification training runs only

Two configurations each expand to three runs:

- configs/stage3g_verification_reference.yaml
- configs/stage3g_verification_optimized.yaml

Methods are Dense, Top-K+EF and standard MSGC, matched seed42, three epochs, full original IR100 training split, LR .1, batch128, eval batch256, data seed42, SGD momentum .9/weight decay .0005, cosine schedule, alpha .25/beta .95, L2/EF, deterministic mode, TF32 disabled, validation-only. No subsets, new data split, GPU augmentation, AMP, compile or loader-worker sweep. Checkpoints every epoch; identical two-step probe diagnostics every epoch. Runs are marked verification/smoke so they are not pooled with scientific runs.

Results: results/stage3g/verification/runs. Checkpoints: checkpoints/stage3g/verification. Stage-prefixed IDs distinguish paths. Existing completed/incompatible run preservation applies.

scripts/verify_stage3g.py requires all six completions, full epoch histories, saved config/metadata/final/source identities, matching FP32 flags and no official test metrics. It compares latest/best checkpoint model, optimizer, scheduler, compressor, RNG, data generators, best metrics, diagnostic/communication histories, layer retention and byte counts; epoch metrics excluding duration; final/best validation metrics; per-class/confusion/prediction/group CSVs. Timing, per-path run identity and config hashes are deliberately excluded from numerical equality. Any numerical mismatch fails; tolerances are not silently loosened.

## Tests prepared, not run

tests/test_stage3g.py covers CPU and optional CUDA paths for all six required compressor behaviors. It checks exact flattening, selected indices/K/reconstructed values, residual/EMA/permutation state, loss, optimizer/model/scheduler updates, disk checkpoint continuation with rebuilt workspace, and evaluator metrics/predictions. It also covers zero/degenerate/random diagnostic inputs, absent/noncontiguous gradients, scratch reuse/non-aliasing, nonfinite errors, explicit option rejection, exact six-run configurations, checkpoint-module byte preservation, compact export raw precision/hashes and overwrite refusal.

The existing Stage 3F lock retry/failure tests and full test suite remain required. Six manually executed real-data runs test the actual trainer integration; direct small-model tests do not alone prove complete ResNet20 equivalence.

## Every modified and new file

Existing files modified:

| File | Change |
| --- | --- |
| src/compression/base.py | Optional batched host-transfer diagnostic implementation; reference branch retained. |
| src/compression/dense.py | Forward optional diagnostic transfer mode. |
| src/compression/topk.py | Forward optional diagnostic transfer mode. |
| src/compression/error_feedback.py | Forward mode to final EF diagnostics. |
| src/compression/msgc.py | Forward mode to final MSGC diagnostics; selection/EMA unchanged. |
| src/training/trainer.py | Explicit path, optional scratch workspace/CPU counter, Stage 3G validation/FP32 guards and metadata. |
| src/analysis/identity.py | Include execution_path in unit/context identities. |
| src/analysis/aggregation.py | Retain execution_path when reading run metadata; historical missing paths mean reference. |
| scripts/run_experiments.py | Stage 3G ID prefix and execution-path manifests. |
| README.md | Append Stage 3G status/entry links and hashes. |
| PROJECT_LOG.md | Append user-reported Stage 3F completion and edit-only Stage 3G progress. |

New files:

| File | Purpose |
| --- | --- |
| src/training/performance.py | Explicit path validation and reusable gradient workspace. |
| src/training/verification.py | Strict tensor/nested/metric equality helper. |
| scripts/benchmark_stage3g.py | Real-data paired step benchmark with raw measurements and exact checks. |
| scripts/verify_stage3g.py | Six-run verification analysis and compact review export. |
| configs/stage3g_verification_reference.yaml | Three short reference runs. |
| configs/stage3g_verification_optimized.yaml | Three matched optimized runs. |
| tests/test_stage3g.py | Correctness, continuation, configuration and export tests. |
| STAGE3G_IMPLEMENTATION_REPORT.md | This report. |
| MANUAL_RUN_STAGE3G.md | Exact user-run PowerShell procedure and acceptance criteria. |
| evidence/stage3g_edit_manifest.json | Delivery hashes and status, excluding its own recursive hash. |
| evidence/stage3g_pre_edit_20261205/SOURCE_MANIFEST.json | All ninety archived file identities. |

Ninety additional exact archive copies are enumerated individually in SOURCE_MANIFEST.json. They are new preservation files, not modifications of historical originals. Historical configurations and tests remain unchanged.

## Export and limitations

The compact export is prepared as a manual command, because raw benchmark/verification results do not exist until the user executes them. scripts.verify_stage3g --export writes an exclusive ZIP containing working source/configs/tests/docs, pre-edit archive, all Stage 3G raw text metrics/results/logs and file/source SHA-256 manifests. There is no raw metric size cutoff or rounding. Checkpoint hashes/sizes are embedded; binaries and profiler traces remain local to keep the package compact. Preserve checkpoint binaries and traces separately. Export does not imply that verification passed; inspect status artifacts.

No syntax/import tests, runtime measurements or correctness checks have run. File read-back/hash checks are the only completed verification. The optimized path may be slower: cat allocation savings, FP64 scalar packing overhead, CPU bookkeeping and remaining finite/scalar synchronizations must be measured on the RTX4060. Scratch adds a persistent model-sized FP32 buffer and optional zero chunks; report actual peak memory.

Exact same-device equivalence is the acceptance target, not CPU-to-CUDA or cross-version identity. Existing deterministic mode uses warn_only for unsupported kernels. Stop and investigate any mismatch or warning affecting reproducibility. Do not freeze the protocol or enable optimized execution by default unless tests, all six full-pipeline comparisons, checkpoint continuation and unprofiled repeated performance measurements pass. Stage 3H freeze remains separate work.
