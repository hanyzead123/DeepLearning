# Research protocol — Stage 4 proposal v1

**PROPOSED, NOT APPROVED.** Prepared 2026-12-06. No Stage 4 run or held-out evaluation is authorized by this document. Stage 3H is the final preparation stage; there are no additional exploratory stages. Review the protocol, tier membership, seed audit, environment and package hashes before approving any execution.

## Scope and evidential status

Study whether fixed-budget gradient sparsification changes minority-class performance under controlled class imbalance, and whether error feedback and minority-gradient importance affect this pattern. The empirical unit is an independently initialized training seed, paired across methods. This is single-GPU centralized training, not actual federated/distributed training.

Historical pilot, Stage 3A–3F tuning/controls and Stage 3G verification are exploratory or engineering evidence. They cannot become confirmatory samples by relabeling. Stage 3G artifacts record 144 passing regressions, nine exact benchmark pairs and three exact full-pipeline pairs across six runs. Median optimized/reference speedups were Dense 1.0442, Top-K+EF 1.0377 and MSGC .9809. Therefore the main protocol explicitly uses reference execution; optimized remains optional outside the confirmatory matrix.

Verified training source, unchanged by Stage 3H:
717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e.
Deployment code, proposal configurations and documents have a separate PACKAGE_MANIFEST.json. Approval binds both identities.

## Questions, hypotheses and intended contributions

RQ1: At the same sparse coordinate budget, does Top-K induce more tail than head degradation relative to matched Dense?
RQ2: Is this compression disparity larger under IR100 than under a training-size-matched balanced control?
RQ3: Does Top-K+EF attenuate this disparity relative to Top-K?
RQ4 (secondary): How do MSGC, shuffled real-importance scores, periodic importance updates, random selection and class-balanced learning compare at the same budget? Positive, null and negative outcomes are equally reportable.
RQ5 (optional generalization): How do the predeclared patterns transfer to IR10, 10% retention, rank-permuted CIFAR10, CIFAR100-LT and ResNet18?

Three primary directional expectations are predeclared, but testing is two-sided to expose contrary effects:
H1: CD(Top-K, CIFAR10-LT IR100) > 0.
H2: CD(Top-K, IR100) - CD(Top-K, balanced N11165) > 0.
H3: CD(Top-K, IR100) - CD(Top-K+EF, IR100) > 0.

Intended contributions are a controlled empirical characterization, reproducible attribution/control design, gradient-level diagnostics and fully reported resource/accuracy tradeoffs. MSGC is an experimental comparison, not an assumed improvement or established novel algorithm. No superiority margin, noninferiority claim or theoretical convergence result is asserted.

## Outcomes and formula

Let A_H and A_T be arithmetic means of per-class recalls within the head and tail groups, each on the same evaluation split. Accuracies are fractions; differences below are percentage points:

TailDrop(m) = 100 [A_T(Dense) - A_T(m)]
HeadDrop(m) = 100 [A_H(Dense) - A_H(m)]
CD(m) = TailDrop(m) - HeadDrop(m).

Positive CD means relatively greater tail degradation. A negative CD does not by itself mean good overall or tail accuracy; always show both drops and absolute accuracies.

The primary outcome family comprises the three seed-level contrasts H1–H3 above, on a separately authorized test release using each run's validation-selected checkpoint. The training/validation phase produces the same contrasts as **fresh-seed validation replication**, not a substitute for an untouched test endpoint. Test-phase estimates and validation-phase estimates must never be pooled or used to select methods.

Secondary outcomes: tail recall, balanced accuracy, macro-F1, overall accuracy, worst-class recall, head/medium recall, head-tail gap, final-epoch sensitivity, best-validation epoch, failure rate, actual active/training time and GPU memory. Gradient diagnostics include class-group coordinate/energy coverage and alignment, reconstruction error, residual norms and layer retention. Probes use fixed balanced training examples in evaluation mode; they are not an exact decomposition of the original augmented training-mode minibatch gradient. Communication is theoretical sparse payload accounting, not measured link latency or throughput.

## Data, groups and controls

CIFAR10 and CIFAR100 have 50,000 original training and 10,000 official test examples. Data seed42 fixes a balanced validation split before long-tail subsampling: 500/class for CIFAR10 and 50/class for CIFAR100 (5,000 validation examples each). Remaining maximum per-class training pools are 4,500 and 450. For rank c in 0..C-1 use max(1,floor(n_max * IR^(-c/(C-1)))); realized integer IR is reported.

CIFAR10 IR100 has N11165, counts4500..45; IR10 N18388, counts4500..450. CIFAR100 IR100 N9754, counts450..4 (realized max/min112.5, despite nominal IR100). Do not silently relabel its nominal construction parameter as an exact realized ratio.

Ranks define head30%, medium40%, tail30%: 3/4/3 classes for CIFAR10 and 30/40/30 for CIFAR100. Canonical ranks follow class IDs. Balanced N11165 distributes 1117 to five classes and1116 to five, retaining the same arbitrary reference groups; these groups are not literal minority groups. Training counts, groups, validation indices and manifest hashes are frozen. Balanced and LT controls match sample count and epoch/batch schedule, not per-class content or minibatch identity.

The optional permutation uses independent rank seed101, preserving validation indices and the frequency schedule while changing semantic class identities assigned to ranks. It is distinct from shuffled coordinate importance. One rank permutation is a sensitivity control, not an independent sample of semantic assignments. Optional IR10-versus-IR100 comparisons also change N and cannot alone identify a pure imbalance effect; the mandatory size-matched comparison is the primary attribution control.

Reuse the existing immutable manifests, including balanced/permuted suffixes. Do not run the generic prepare_data command over historical manifests: its builder rewrites files. The deployment prepare-data action only downloads/verifies archives and loads the shipped manifests; it does not regenerate them or evaluate test data.

## Methods and fixed parameters

Mandatory tier A: Dense, Top-K and Top-K+EF on LT IR100 and balanced N11165, retention .01 for sparse methods.
Mandatory B: standard MSGC, shuffled_importance MSGC, score MSGC with update_freq5, and unscaled Random-K on LT IR100/.01.
Mandatory C: effective-number class-balanced CE with Dense and Top-K+EF on LT IR100/.01.

All run 100 epochs, batch128/eval256, ResNet20 BatchNorm unless explicitly ResNet18 tier, SGD LR .1, momentum .9, weight decay .0005, existing cosine schedule, ordinary CE except tier C. CPU RandomCrop(padding4)/horizontal-flip/normalization semantics, loader workers0, pinned/nonblocking transfer, deterministic warn-only settings and RNG handling are unchanged. No AMP, TF32, compile, GPU data/augmentation, early stopping or silent batch reduction. Reference execution only. The separate launcher explicitly disables both TF32 flags because generic Stage 4 labels do not trigger the existing trainer's Stage 3 guards.

MSGC uses alpha .25, beta .95, L2 normalization, EF, global exact K=max(1,floor(r*d)), unchanged original transmitted gradient+residual values, real minority gradients and EMA initialization/update rules. Standard and shuffled use frequency1; periodic uses5 with no unscheduled catch-up when a scheduled batch has no minority examples. Shuffled importance permutes EMA scores within each trainable parameter using fixed isolated seeded permutations saved in checkpoints. It does not shuffle gradient values or class identities.

Random-K is the existing **unscaled** implementation, fixed LR .1 and isolated RNG: uniform selection with original selected values, without d/K amplification or EF. It is a contractive biased selection control, not unbiased stochastic compression. All primary methods share LR .1. No new baseline-specific LR is proposed. Unbiased Random-K at 1% previously diverged at .1/.03 and preliminary .003 tuning used IR10/20epochs; Random-K+EF also had preliminary .003 results. Neither transfers as a validated final rate. These extra variants/rates are excluded rather than hidden behind an unfair unreported adjustment. Any later rate change is a protocol amendment, not authorized tuning.

Tier C uses the existing class_balanced loss: w_c=(1-.9999)/(1-.9999^n_c), normalized to mean1, PyTorch weighted-mean CE; all validation uses ordinary CE. This is effective-number weighted CE, not a sampler, focal loss or logit-adjusted baseline. It addresses label imbalance independently of gradient selection. Compare compressed CB against Dense CB, not only against unweighted Dense.

## Seeds, selection and separation

Proposed independent training seeds: 314159,271828,161803,141421,173205. These do not occur in the audited prior run metadata/configuration seed records; the audit is recorded in the Stage 3H evidence ledger. A reviewer must confirm there are no unindexed external trials using them. Data seed remains42 and rank seed101 is a control, not an independent training replicate. Exploratory seeds42/123/2026 must not increase confirmatory n. Five runs of the same seed/config, retries, epochs, classes and diagnostic steps are not five independent experimental units.

Select best.pt by highest validation balanced accuracy over the fixed100epochs; the existing strict greater-than update retains the earliest epoch on exact ties. No tail-accuracy selection, checkpoint averaging or favorable-seed exclusion. Retain latest.pt as final-epoch state and report final-epoch sensitivity separately. No Stage 4 hyperparameter/model selection using validation results beyond this checkpoint rule.

Maintain three namespaces: historical exploratory evidence; Stage4 fresh-seed validation training/results; separately authorized test release. Important limitation: historical pilots already evaluated the official CIFAR test set, so it is **not pristine never-observed data**. A later locked fresh-seed test analysis is an out-of-training evaluation under reused benchmarks, not an unconditional claim of previously unseen test-data confirmation.

Held-out release remains disabled. After protocol/tier approval and completion, freeze a registry of every included run/config/source/environment/manifest identity and best.pt hash/selected epoch. Obtain separate approval before any test access. The old scripts.evaluate constructs an unsuffixed manifest path and cannot safely evaluate balanced/permuted groups as-is; do not use it for that release. A manifest-aware audited evaluation route is required before release. No test command is provided here. This is a remaining engineering requirement, not a new exploratory stage.

## Statistical analysis plan

Use paired per-seed quantities within the same dataset/model/loss/budget/environment/source context. Tier E reuses tier A Dense only in the same cohort. Cross-platform repeats of one seed remain one unit; do not pool Windows/Linux or different wheel/GPU cohorts automatically.

For each primary contrast show all five d_s, mean difference in pp, sample SD and paired Student-t95% CI: mean ± t(.975,n-1)*SD/sqrt(n). Report Cohen's d_z=mean/SD as secondary standardized effect, N/A for zero variance. Report missing/failed seeds explicitly; n<2 yields no CI/test. Never impute a failure as an accuracy, silently replace a seed, or treat zero variance as automatic p=0.

The primary family consists of exactly three two-sided paired t-tests against zero, Holm correction at familywise .05. Also provide conservative simultaneous98.3333% t intervals (1-.05/3) for the three contrasts, distinguishing these from marginal95% intervals. If a directional expectation is contradicted, report the sign. No method ranking or superiority claim is based on a secondary p-value.

With n=5, normality cannot be assessed reliably and power may be low. Include a sign-flip sensitivity analysis over all32 sign assignments, two-sided absolute mean statistic; the smallest attainable nonzero two-sided p is .0625, so it cannot independently reject .05. This limitation must be stated, not bypassed with one-sided post hoc testing. Bootstrap CIs are optional descriptive sensitivity, not a fix for n=5.

Secondary MSGC comparisons are paired tail/balanced differences versus Top-K+EF; shuffled versus standard and periodic versus standard are predeclared controls. Random-K and CB contrasts remain secondary. Optional tier comparisons have their own clearly labeled secondary families; no unplanned factorial pooling, subgroup fishing or retrospective promotion to primary. Per-class plots are descriptive; classes are not independent seed replicates.

Report complete-case paired estimates only with the missingness ledger. A complete five-seed primary family is the planned endpoint; unresolved algorithmic divergence renders it incomplete and descriptive. Identical-settings retries of environmental failures do not add n. The decision to run optional tiers is based on budget approval before their results are inspected, not whether MSGC appears favorable.

The legacy generic statistical helper has special zero-variance behavior that is not the above plan. Do not call it blindly as the final inferential analysis. Final contrast code and multiplicity/degenerate-case handling require review against this plan; this preparation does not claim those inferential outputs already exist.

## Reproducibility, failure handling and limitations

Source and deployment/package hashes, exact configs, raw curves/diagnostics, final/best checkpoint identities, data/augmentation/loader/global RNG, environment locks, CUDA/driver/GPU details, status and actual command logs are required. All run IDs/output cohorts are isolated. Keep checkpoint serialization and Windows replacement retries unchanged. Resume at completed-epoch boundaries only, with matching identities; preserve earlier attempts. Locks prevent concurrent writers; inspect stale locks after a verified dead process, archive them manually rather than automatically deleting them.

Divergence/nonfinite gradients, OOM, disk-full, missing CUDA wheels and lock exhaustion remain failures. Never lower LR/batch size, enable AMP, drop an unfavorable condition or change update frequency automatically. Infrastructure interruptions may resume the identical run from a valid checkpoint. Otherwise record an amendment and retain original evidence. Mandatory tiers are not complete merely because the launcher exits or a subset succeeded.

One GPU handles one independent run. Multi-GPU servers may run disjoint seed/config shards; there is no DDP/all-reduce, federated optimization or measured network speedup. Virtual-worker simulation remains outside this matrix.

Limitations include benchmark scale, one fixed split/rank control, small seed n, reused official test data, validation-based checkpoint selection, incomplete LR fairness across all conceivable baselines, no guaranteed MSGC advantage, static CPU augmentation overhead, cross-platform numerical variation, and unverified Linux dependency availability. Remaining literature novelty work must verify overlap with tail/fairness-aware gradient compression, importance-guided sparsification, EF under imbalance and long-tail recognition using current literature and primary papers. RELATED_WORK/REFERENCES are historical starting points, not proof of exhaustive novelty. No “first” claim is approved.
