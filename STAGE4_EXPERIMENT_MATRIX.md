# Stage 4 bounded experiment matrix — proposed, not approved

This replaces neither historical evidence nor the approval status of older matrices. Do not launch configs/core.yaml, generalization.yaml, ablation.yaml or distributed.yaml as part of this proposal. Stage 3H is the final preparation stage, followed only by reviewed Stage 4 execution.

All proposed runs use100epochs and paired training seeds314159/271828/161803/141421/173205. Common primary settings are in RESEARCH_PROTOCOL.md: reference path, FP32, TF32 off, batch128, LR .1, deterministic CPU augmentation/workers0, data seed42, validation-only training. Sparse retention .01 except tier E (.1); Dense is budget1. ResNet20/CIFAR10 unless stated. Five seeds provide an initial paired uncertainty estimate, not guaranteed power.

## Exact membership and counts

| Tier/config in configs/stage4 | Priority | Conditions per seed | Runs | Total epochs | Purpose/dependency |
| --- | --- | --- | ---: | ---: | --- |
| a_core.yaml | Mandatory first | Dense/Top-K/Top-K+EF on LT IR100 and balanced N11165 (6) | 30 | 3000 | All three primary contrasts: minority degradation, size-matched imbalance effect and EF attenuation. |
| b_msgc_controls.yaml | Mandatory | Standard MSGC, shuffled real importance, periodic MSGC(freq5), unscaled Random-K on LT IR100 (4) | 20 | 2000 | Controlled comparisons using Dense/Top-K+EF from A; no assumed MSGC superiority. |
| c_class_balanced.yaml | Mandatory | Class-balanced effective-number CE, Dense and Top-K+EF, LT IR100 (2) | 10 | 1000 | Separate label-imbalance learning baseline; compare compressed against CB Dense. |
| d_ir10.yaml | Optional | Dense/Top-K/Top-K+EF on IR10 (3) | 15 | 1500 | Moderate imbalance sensitivity; N changes, so not a pure imbalance contrast. |
| e_retention.yaml | Optional | Top-K/Top-K+EF at retention .1, LT IR100 (2) | 10 | 1000 | Budget sensitivity; reuse A Dense without duplicate dense retention runs. |
| f_permutation.yaml | Optional | Dense/Top-K/Top-K+EF/standard MSGC on LT IR100, rank seed101 (4) | 20 | 2000 | Semantic-class/rank assignment control; distinct from shuffled coordinates. |
| g_cifar100.yaml | Optional | Dense/Top-K/Top-K+EF/standard MSGC, CIFAR100-LT IR100 (4) | 20 | 2000 | Dataset/class-count generalization; nominal IR100 realizes450/4. |
| h_resnet18.yaml | Optional | Dense/Top-K/Top-K+EF/standard MSGC, CIFAR10-LT IR100/ResNet18 (4) | 20 | 2000 | Architecture generalization with its own dense/EF comparators. |
| Mandatory total A+B+C | Proposed minimum complete study | 12 conditions x5 | **60** | **6000** | Budget/tier approval still required. |
| Optional total D–H | Separate advance approval | 17 conditions x5 | **85** | **8500** | Select whole tiers, not favorable cells after results. |
| All proposed tiers | Bounded ceiling, not authorization | 29 conditions x5 | **145** | **14500** | No reuse of exploratory seeds/runs. |

There are no extra LR/alpha/beta/worker/batch-size sweeps. Full balanced N45000, every-IR-by-every-budget factorials, multiple class permutations, extra MSGC variants and actual/virtual distributed suites are deliberately outside this bound. If optional tiers are not approved, state the corresponding limits rather than claiming generalization.

Random-K here is uniform unscaled selection at LR .1 without EF/d/K scaling. This offers a same-rate contractive selection control. Previously divergent unbiased Random-K at .01 is excluded, and preliminary .003 rates are not silently transferred to100epochs/IR100. Effective-number CB CE uses the existing fixed beta .9999; no loss hyperparameter sweep. All proposed baseline rates are .1. Any future exception requires a protocol amendment and a matched-rate comparator budget before execution.

## Runtime evidence versus assumptions

Read-only evidence used in preparation:

- Stage3F100epoch Top-K+EF active execution:294.948–328.837s (three seeds); standard MSGC415.589–421.105s; shuffled413.046–421.231s; periodic319.604–321.571s. Source: results/stage3f/runs/*/final_metrics.json, system.active_execution_sec. These are actual recorded runs, not new measurements. They used the preceding Stage3F source; Stage3G verified reference/optimized mathematics under the current source, not identical long-run speed.
- Stage3G benchmark medians show small/mixed optional optimization gains, including .9809x for MSGC. These step measurements are not100epoch costs.
- Training-only total_wall_clock_sec excludes validation/checkpoint overhead; it is not substituted for active execution in this budget.

**Assumed planning rates**, rounded conservatively above the recorded short ResNet20/CIFAR10 costs: ordinary Dense/Top-K/Top-K+EF .10GPU-h per100epoch run; standard/shuffled MSGC .14; periodic .11; unscaled Random-K .11; CB Dense/EF .11. IR10 conventional .17 (N18388/11165≈1.647 plus rounding). CIFAR100 conventional .15/standard MSGC .21 (assumed1.5x, not measured). ResNet18 conventional .40/standard MSGC .56 (assumed4x, not measured). No server GPU speed factor has been measured; the table is an RTX4060-equivalent serial proxy, not a server promise.

| Tier | Planning GPU-hours | With30% reserve | Training artifacts allowance (GiB) |
| --- | ---: | ---: | ---: |
| A | 3.00 | 3.900 | 1.50 |
| B | 2.50 | 3.250 | 1.00 |
| C | 1.10 | 1.430 | .50 |
| Mandatory total | **6.60** | **8.580** | **3.00** |
| D | 2.55 | 3.315 | .75 |
| E | 1.00 | 1.300 | .50 |
| F | 2.20 | 2.860 | 1.00 |
| G | 3.30 | 4.290 | 1.00 |
| H | 8.80 | 11.440 | 20.00 |
| Optional total | **17.85** | **23.205** | **23.25** |
| All tiers | **24.45** | **31.785** | **26.25** |

GPU-hours are summed device occupancy, not multi-GPU wall time or network speedup. Download/environment/tests, queue delays and separately released test evaluation are not included. Keep the30% reserve and revise only the budget receipt using actual server completed-run timings; do not use timing observations to change the approved scientific matrix.

## Storage assumptions

Sampled actual Stage3F checkpoint files: standard/periodic MSGC approximately4.44–4.46MB each and shuffled6.60–6.62MB each, including optimizer/EMA/permutation. Best+latest shuffled is about13.2MB. Filesystem sizes were inspected; binaries were not loaded during preparation.

Use .05GiB/run for ResNet20 (two checkpoints, raw CSV/JSON/predictions/logs and headroom) and1GiB/run for ResNet18 (conservative unmeasured allowance; large model/optimizer/EF/EMA states). save_periodic_snapshots=false; latest is still saved every completed epoch and best on improvement. Periodic named snapshots are not accumulated.

These are planning allowances, not measured output sizes for Stage4. Retries/attempt archives and duplicate exports add storage. Reserve another full copy of the training artifact allowance for backup/export; assume2GiB raw CIFAR/archive/cache and6GiB Linux environment, plus source/manifests/log headroom. Recommend at least25GiB free for mandatory tiers and80GiB for all tiers before starting. Existing historical artifacts require their own retained space; never reclaim them by deletion. Interrupted attempts can exceed these budgets.

## Cohorts, approval and fallback

The same source, environment lock, manifest hashes and GPU family should cover all paired main-study runs in one cohort. New deployment launch commands bind a reviewed package hash and approved tier list, enforce validation-only/reference/FP32 settings and provide unique manifests. Cohort names isolate server/local outputs. Do not merge repeated seed/config runs across environments as extra samples.

If the server is unavailable, the RTX4060 fallback runs A first, then B/C serially with the same settings. Mandatory budget is6.60GPU-h plus reserve8.58h; schedule multiple sessions with completed-epoch resumption. If only A is approved/completed, report a narrower30run study and withhold MSGC/CB conclusions. Optional ResNet18 is the first tier to defer if memory/time is inadequate; do not silently shrink its batch or architecture. No additional exploratory stage is introduced.
