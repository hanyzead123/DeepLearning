# Prioritized core experiment proposal

Proposal only. No full core, generalization, ablation or distributed suite has been launched. The current core.yaml uniform LR 0.1 is not approved for execution.

## Priority and scientific coverage

1. Complete comparable validation-only LR tuning for MSGC, Dense and Top-K, plus weighted-loss controls. Use identical grids, seeds, budget and selection rules. Check all finalists at IR100 and the intended 100-epoch budget; include a second tuning seed if resources permit. The preliminary 20-epoch IR10 results below do not freeze final learning rates.

| method | dataset | imbalance_ratio | retention_ratio | selected_learning_rate |
| --- | --- | --- | --- | --- |
| randomk | cifar10 | 10.000 | 0.100 | 0.010 |
| randomk | cifar10 | 10.000 | 0.010 | 0.003 |
| randomk_unscaled | cifar10 | 10.000 | 0.100 | 0.100 |
| randomk_unscaled | cifar10 | 10.000 | 0.010 | 0.100 |
| randomk_ef | cifar10 | 10.000 | 0.100 | 0.003 |
| randomk_ef | cifar10 | 10.000 | 0.010 | 0.003 |
| topk_ef | cifar10 | 10.000 | 0.100 | 0.100 |
| topk_ef | cifar10 | 10.000 | 0.010 | 0.100 |

2. Primary study: IR10 and IR100, all nine methods listed below, both sparse retentions, three paired seeds (96 runs).
3. Control study: both size-matched balanced controls (96 runs), IR100 permutation with rank seed 101 (48), and full balanced control (48). Preserve these control questions and matrix membership independently of whether MSGC wins or loses.

Methods: Dense; Top-K; unbiased Random-K; unscaled Random-K; Random-K+EF; Top-K+EF; MSGC; weighted CE; weighted Top-K+EF. Dense and weighted CE each run once per split/seed; all seven sparse methods run at 0.1 and 0.01. This is 16 conditions per split/seed, 288 total across six splits and three seeds. The original 252 matrix omitted the unbiased Random-K scaling control; include it with suitable validation-based tuning and retain divergence evidence. Random-K scaling and EF controls answer different questions and are not redundant.

If computational constraints require a smaller first paper, complete and report the primary 96 as an explicitly narrower LT study and label remaining controls as deferred; do not claim those controls have been satisfied. Do not prune particular unfavorable method/IR/retention cells.

## Redundancy and reuse rule

Avoid duplicate Dense or weighted-CE runs per retention, repeated identical seed/config attempts treated as independent observations, and redundant regeneration of immutable dataset manifests. Do not discard failed configurations, severe imbalance, 1% retention or unfavorable controls.

Reuse a completed run only when all scientifically relevant training fields, seed, data/validation indices and manifest content hashes, initialization, augmentation, normalization, loss/weights, optimizer, schedule, worker semantics, MSGC settings and training-source hash match a frozen protocol. Require intact final/best checkpoints, exact metadata, successful integrity verification and a reuse ledger. Differences in stage labels or output paths may be excluded only in an explicitly audited training-equivalence fingerprint; do not bypass current strict config/source skip/resume checks. Existing pilot runs have different budgets/code and cannot substitute. Stage3A checkpoints may be reused only after exact training equivalence is independently established; this proposal conservatively budgets zero reuse. Evaluate held-out test only after review and final freeze. Repeated attempts from a single seed remain one experimental unit.

## Computational budget from actual Stage3A measurements

Mean measured end-to-end duration per 100-epoch run: IR10 944.2 s; IR100 300.9 s. Method-specific times are in results/stage3a/efficiency.csv. The estimates below extrapolate those averages; balanced-size controls use matched sample counts, and the 45,000-sample balanced split scales IR10 by sample count. Methods not in Stage3A (Random-K and weighted controls) and thermal changes may alter runtime; reserve at least 30% contingency. Validation tuning is additional.

| Priority phase | Runs | Estimated GPU hours |
| --- | --- | --- |
| Primary IR10 + IR100 | 96 | 16.601 |
| Two size-matched balanced controls | 96 | 16.601 |
| IR100 class-rank permutation | 48 | 4.012 |
| Full balanced control | 48 | 30.810 |

Estimated total 68.0 GPU hours; with 30% reserve 88.4 hours. These are single-GPU serial estimates, not distributed throughput measurements.

## Proposed frozen protocol for subsequent review

The non-LR configuration is in results/stage3a/proposed_frozen_core.json: CIFAR10 splits above, ResNet20 BatchNorm, 100 epochs, batch 128, SGD momentum 0.9 / weight decay 0.0005, cosine schedule, data seed42, training seeds42/123/2026, MSGC alpha0.25 beta0.95 L2 EF frequency1. Use the same fixed balanced training probes and validation split, with official test metrics isolated until final confirmation. Report all attempted conditions, final-epoch and validation-selected checkpoint outcomes, paired seed differences with N/A inference for n=1, per-class/group metrics and resource costs.

The learning-rate map is deliberately unresolved pending comparable tuning and review. A scientifically defensible final configuration cannot freeze untested 100-epoch/IR100 transfers from a single 20-epoch tuning seed. Review the proposed matrix and fill that map before generating an executable final suite; this document does not authorize it.
