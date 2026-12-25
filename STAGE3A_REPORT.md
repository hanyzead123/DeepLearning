# Stage 3A focused validation

Planned 14; completed 14; failed 0. Seed 42 only; no statistical significance claim, seed variance, confidence interval or p-value is supported.

## Exact configuration and provenance

CIFAR-10-LT, IR 10 and 100; ResNet-20 with BatchNorm; 100 epochs; batch 128; SGD LR 0.1, momentum 0.9, weight decay 0.0005; cosine schedule over 100 epochs. Dense once per IR; Top-K, Top-K+EF and MSGC at retention 0.1 and 0.01. MSGC alpha 0.25, beta 0.95, L2 importance normalization, update frequency 1, score variant, error feedback enabled. Unweighted cross-entropy; one worker. Validation split is the pre-existing balanced 5,000-example split. Official test arrays were not loaded or evaluated.

Exact expanded configurations: results/stage3a/exact_configurations.json. Dataset manifest hashes, configuration hashes and code hashes appear in individual_results.csv and per-run metadata. Absolute path resolution and download=false are the only execution-snapshot changes to suite defaults. Source snapshot: evidence/stage3a_frozen; source SHA-256: b23b1cb1c4edfc324de9c58ea27cd65224d76a44cf7134db1492fa0cb5bcea28.

## Individual final-epoch and best-checkpoint validation results

| run_id | imbalance_ratio | method | retention_ratio | Final acc % | Best bal % | Head % | Medium % | Tail % | Macro F1 % | Worst % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 100.000 | dense | 1.000 | 67.660 | 69.120 | 91.800 | 66.950 | 44.467 | 66.989 | 36.400 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 100.000 | msgc | 0.010 | 67.620 | 68.080 | 92.400 | 65.300 | 45.933 | 67.062 | 41.000 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 100.000 | msgc | 0.100 | 69.400 | 70.900 | 92.467 | 67.150 | 49.333 | 69.053 | 43.800 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 100.000 | topk_ef | 0.010 | 68.320 | 69.760 | 91.733 | 66.500 | 47.333 | 67.883 | 42.400 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 100.000 | topk_ef | 0.100 | 68.240 | 69.400 | 93.267 | 65.600 | 46.733 | 67.699 | 39.400 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 100.000 | topk | 0.010 | 57.520 | 58.860 | 90.400 | 54.150 | 29.133 | 55.261 | 18.600 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 100.000 | topk | 0.100 | 69.300 | 70.080 | 90.800 | 65.600 | 52.733 | 69.142 | 48.600 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 10.000 | dense | 1.000 | 85.620 | 85.940 | 94.067 | 80.700 | 83.733 | 85.738 | 74.200 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 10.000 | msgc | 0.010 | 85.420 | 85.660 | 92.733 | 81.500 | 83.333 | 85.510 | 73.600 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 10.000 | msgc | 0.100 | 85.620 | 85.780 | 93.400 | 80.750 | 84.333 | 85.699 | 73.200 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 10.000 | topk_ef | 0.010 | 85.420 | 85.840 | 93.400 | 80.400 | 84.133 | 85.521 | 72.200 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 10.000 | topk_ef | 0.100 | 85.840 | 86.100 | 93.333 | 81.600 | 84.000 | 85.953 | 75.400 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 10.000 | topk | 0.010 | 76.980 | 77.360 | 87.933 | 70.900 | 74.133 | 77.099 | 62.000 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 10.000 | topk | 0.100 | 83.640 | 84.420 | 92.467 | 78.550 | 81.600 | 83.713 | 75.000 |

All head/medium/tail, macro F1 and worst-class values above refer to the final epoch; Best bal uses the best validation checkpoint. Full metrics, confusion matrices and per-class results are saved for both final and best checkpoints in each raw run.

## Dense versus compressed validation performance and disparity

Compression disparity (percentage points) = (Dense tail − compressed tail) − (Dense head − compressed head). Positive values indicate greater tail degradation. References match seed, LR, training budget, normalization, loss, manifest/source hashes and worker context.

| run_id | reference_baseline_id | tail_drop_pp | head_drop_pp | compression_disparity_pp | imbalance_ratio | method | retention_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | -1.467 | -0.600 | -0.867 | 100.000 | msgc | 0.010 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | -4.867 | -0.667 | -4.200 | 100.000 | msgc | 0.100 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | -2.867 | 0.067 | -2.933 | 100.000 | topk_ef | 0.010 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | -2.267 | -1.467 | -0.800 | 100.000 | topk_ef | 0.100 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 15.333 | 1.400 | 13.933 | 100.000 | topk | 0.010 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | core_validation_cifar10_ir100_resnet20_dense_r1_s42 | -8.267 | 1.000 | -9.267 | 100.000 | topk | 0.100 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 0.400 | 1.333 | -0.933 | 10.000 | msgc | 0.010 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | -0.600 | 0.667 | -1.267 | 10.000 | msgc | 0.100 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | -0.400 | 0.667 | -1.067 | 10.000 | topk_ef | 0.010 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | -0.267 | 0.733 | -1.000 | 10.000 | topk_ef | 0.100 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 9.600 | 6.133 | 3.467 | 10.000 | topk | 0.010 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 2.133 | 1.600 | 0.533 | 10.000 | topk | 0.100 |

## MSGC versus Top-K+EF at matched retention

| run_id | reference_baseline_id | delta_overall_accuracy_pp | delta_balanced_accuracy_pp | delta_macro_f1_pp | delta_worst_class_accuracy_pp | delta_head_accuracy_pp | delta_medium_accuracy_pp | delta_tail_accuracy_pp | imbalance_ratio | method | retention_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | -0.700 | -0.700 | -0.821 | -1.400 | 0.667 | -1.200 | -1.400 | 100.000 | msgc | 0.010 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 1.160 | 1.160 | 1.355 | 4.400 | -0.800 | 1.550 | 2.600 | 100.000 | msgc | 0.100 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 0.000 | 0.000 | -0.011 | 1.400 | -0.667 | 1.100 | -0.800 | 10.000 | msgc | 0.010 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | -0.220 | -0.220 | -0.254 | -2.200 | 0.067 | -0.850 | 0.333 | 10.000 | msgc | 0.100 |

Positive deltas favor MSGC. These are descriptive within-seed differences; equal LR 0.1 does not establish equally tuned methods.

## Per-class performance

| run_id | class_id | group | support | accuracy | f1 |
| --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 0 | head | 500 | 0.964 | 0.640 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 1 | head | 500 | 0.960 | 0.769 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 2 | head | 500 | 0.830 | 0.731 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 3 | medium | 500 | 0.746 | 0.624 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 4 | medium | 500 | 0.728 | 0.737 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 5 | medium | 500 | 0.568 | 0.645 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 6 | medium | 500 | 0.636 | 0.754 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 7 | tail | 500 | 0.580 | 0.713 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 8 | tail | 500 | 0.364 | 0.529 |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 9 | tail | 500 | 0.390 | 0.556 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 0 | head | 500 | 0.964 | 0.643 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 1 | head | 500 | 0.968 | 0.798 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 2 | head | 500 | 0.840 | 0.725 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 3 | medium | 500 | 0.742 | 0.621 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 4 | medium | 500 | 0.714 | 0.711 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 5 | medium | 500 | 0.532 | 0.611 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 6 | medium | 500 | 0.624 | 0.753 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 7 | tail | 500 | 0.552 | 0.680 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 8 | tail | 500 | 0.416 | 0.584 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 9 | tail | 500 | 0.410 | 0.580 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 0 | head | 500 | 0.974 | 0.663 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 1 | head | 500 | 0.976 | 0.814 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 2 | head | 500 | 0.824 | 0.726 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 3 | medium | 500 | 0.754 | 0.623 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 4 | medium | 500 | 0.726 | 0.741 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 5 | medium | 500 | 0.546 | 0.628 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 6 | medium | 500 | 0.660 | 0.764 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 7 | tail | 500 | 0.576 | 0.708 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 8 | tail | 500 | 0.466 | 0.632 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 9 | tail | 500 | 0.438 | 0.606 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 0 | head | 500 | 0.974 | 0.656 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 1 | head | 500 | 0.966 | 0.797 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 2 | head | 500 | 0.812 | 0.717 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 3 | medium | 500 | 0.756 | 0.624 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 4 | medium | 500 | 0.732 | 0.737 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 5 | medium | 500 | 0.548 | 0.623 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 6 | medium | 500 | 0.624 | 0.754 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 7 | tail | 500 | 0.550 | 0.682 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 8 | tail | 500 | 0.446 | 0.609 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 9 | tail | 500 | 0.424 | 0.590 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 0 | head | 500 | 0.974 | 0.652 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 1 | head | 500 | 0.976 | 0.804 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 2 | head | 500 | 0.848 | 0.730 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 3 | medium | 500 | 0.752 | 0.613 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 4 | medium | 500 | 0.708 | 0.738 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 5 | medium | 500 | 0.536 | 0.623 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 6 | medium | 500 | 0.628 | 0.747 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 7 | tail | 500 | 0.576 | 0.702 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 8 | tail | 500 | 0.394 | 0.563 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 9 | tail | 500 | 0.432 | 0.599 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 0 | head | 500 | 0.952 | 0.603 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 1 | head | 500 | 0.960 | 0.728 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 2 | head | 500 | 0.800 | 0.614 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 3 | medium | 500 | 0.624 | 0.536 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 4 | medium | 500 | 0.554 | 0.571 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 5 | medium | 500 | 0.478 | 0.538 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 6 | medium | 500 | 0.510 | 0.648 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 7 | tail | 500 | 0.422 | 0.562 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 8 | tail | 500 | 0.266 | 0.415 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 9 | tail | 500 | 0.186 | 0.311 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 0 | head | 500 | 0.956 | 0.669 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 1 | head | 500 | 0.960 | 0.820 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 2 | head | 500 | 0.808 | 0.703 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 3 | medium | 500 | 0.750 | 0.624 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 4 | medium | 500 | 0.710 | 0.728 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 5 | medium | 500 | 0.548 | 0.627 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 6 | medium | 500 | 0.616 | 0.731 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 7 | tail | 500 | 0.558 | 0.680 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 8 | tail | 500 | 0.486 | 0.640 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 9 | tail | 500 | 0.538 | 0.692 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 0 | head | 500 | 0.956 | 0.858 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 1 | head | 500 | 0.974 | 0.915 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 2 | head | 500 | 0.892 | 0.840 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 3 | medium | 500 | 0.784 | 0.738 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 4 | medium | 500 | 0.860 | 0.860 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 5 | medium | 500 | 0.742 | 0.773 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 6 | medium | 500 | 0.842 | 0.895 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 7 | tail | 500 | 0.836 | 0.887 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 8 | tail | 500 | 0.854 | 0.913 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 9 | tail | 500 | 0.822 | 0.893 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 0 | head | 500 | 0.948 | 0.852 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 1 | head | 500 | 0.968 | 0.908 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 2 | head | 500 | 0.866 | 0.835 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 3 | medium | 500 | 0.814 | 0.757 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 4 | medium | 500 | 0.860 | 0.857 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 5 | medium | 500 | 0.736 | 0.776 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 6 | medium | 500 | 0.850 | 0.897 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 7 | tail | 500 | 0.834 | 0.879 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 8 | tail | 500 | 0.872 | 0.916 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 9 | tail | 500 | 0.794 | 0.874 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 0 | head | 500 | 0.942 | 0.857 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 1 | head | 500 | 0.976 | 0.909 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 2 | head | 500 | 0.884 | 0.857 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 3 | medium | 500 | 0.806 | 0.746 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 4 | medium | 500 | 0.850 | 0.853 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 5 | medium | 500 | 0.732 | 0.776 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 6 | medium | 500 | 0.842 | 0.888 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 7 | tail | 500 | 0.852 | 0.889 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 8 | tail | 500 | 0.878 | 0.918 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 9 | tail | 500 | 0.800 | 0.876 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 0 | head | 500 | 0.948 | 0.859 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 1 | head | 500 | 0.968 | 0.906 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 2 | head | 500 | 0.886 | 0.845 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 3 | medium | 500 | 0.798 | 0.738 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 4 | medium | 500 | 0.862 | 0.856 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 5 | medium | 500 | 0.722 | 0.774 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 6 | medium | 500 | 0.834 | 0.885 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 7 | tail | 500 | 0.860 | 0.893 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 8 | tail | 500 | 0.850 | 0.907 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 9 | tail | 500 | 0.814 | 0.890 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 0 | head | 500 | 0.952 | 0.858 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 1 | head | 500 | 0.980 | 0.925 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 2 | head | 500 | 0.868 | 0.832 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 3 | medium | 500 | 0.802 | 0.746 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 4 | medium | 500 | 0.856 | 0.863 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 5 | medium | 500 | 0.754 | 0.785 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 6 | medium | 500 | 0.852 | 0.894 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 7 | tail | 500 | 0.818 | 0.877 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 8 | tail | 500 | 0.884 | 0.926 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 9 | tail | 500 | 0.818 | 0.890 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 0 | head | 500 | 0.924 | 0.780 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 1 | head | 500 | 0.956 | 0.851 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 2 | head | 500 | 0.758 | 0.733 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 3 | medium | 500 | 0.696 | 0.637 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 4 | medium | 500 | 0.732 | 0.746 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 5 | medium | 500 | 0.620 | 0.673 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 6 | medium | 500 | 0.788 | 0.838 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 7 | tail | 500 | 0.758 | 0.785 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 8 | tail | 500 | 0.778 | 0.860 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 9 | tail | 500 | 0.688 | 0.807 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 0 | head | 500 | 0.936 | 0.839 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 1 | head | 500 | 0.972 | 0.899 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 2 | head | 500 | 0.866 | 0.813 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 3 | medium | 500 | 0.750 | 0.735 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 4 | medium | 500 | 0.824 | 0.816 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 5 | medium | 500 | 0.754 | 0.769 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 6 | medium | 500 | 0.814 | 0.861 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 7 | tail | 500 | 0.826 | 0.878 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 8 | tail | 500 | 0.834 | 0.892 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 9 | tail | 500 | 0.788 | 0.868 |

## Learning curves

![Training loss and validation curves](results/stage3a/figures/training_validation_curves.png)

![Head, medium and tail validation accuracy](results/stage3a/figures/group_accuracy.png)

![Per-class validation accuracy](results/stage3a/figures/per_class_accuracy.png)

## Gradient energy, alignment, residuals and valid tail updates

| run_id | tail_batch_presence_freq | valid_tail_update_freq | cosine_similarity_mean | residual_l2_mean | head_energy_retention | head_direction_cosine | medium_energy_retention | medium_direction_cosine | tail_energy_retention | tail_direction_cosine | tail_minus_head_energy_retention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 0.936 | 0.000 | 1.000 | 0.000 | 1.000 | 0.034 | 1.000 | 0.020 | 1.000 | 0.015 | 0.000 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 0.936 | 0.936 | 0.324 | 4.555 | 0.134 | 0.029 | 0.154 | 0.012 | 0.144 | 0.011 | 0.011 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 0.936 | 0.936 | 0.682 | 0.966 | 0.391 | 0.029 | 0.419 | 0.024 | 0.402 | 0.015 | 0.011 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 0.936 | 0.000 | 0.299 | 3.929 | 0.072 | 0.015 | 0.076 | 0.012 | 0.068 | 0.011 | -0.004 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 0.936 | 0.000 | 0.674 | 0.911 | 0.319 | 0.018 | 0.334 | 0.019 | 0.293 | 0.005 | -0.026 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 0.936 | 0.000 | 0.662 | 0.000 | 0.171 | 0.027 | 0.205 | 0.018 | 0.150 | 0.019 | -0.021 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 0.936 | 0.000 | 0.878 | 0.000 | 0.426 | 0.033 | 0.450 | 0.014 | 0.393 | 0.021 | -0.032 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.031 | 1.000 | 0.030 | 1.000 | 0.025 | 0.000 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 1.000 | 1.000 | 0.310 | 5.210 | 0.127 | 0.009 | 0.132 | 0.011 | 0.137 | 0.010 | 0.009 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 1.000 | 1.000 | 0.672 | 1.203 | 0.367 | 0.025 | 0.381 | 0.024 | 0.381 | 0.026 | 0.014 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 1.000 | 0.000 | 0.302 | 4.426 | 0.074 | 0.012 | 0.079 | 0.023 | 0.069 | 0.015 | -0.005 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 1.000 | 0.000 | 0.674 | 1.144 | 0.322 | 0.024 | 0.345 | 0.033 | 0.321 | 0.028 | -0.001 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 1.000 | 0.000 | 0.716 | 0.000 | 0.211 | 0.018 | 0.217 | 0.022 | 0.203 | 0.020 | -0.008 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 1.000 | 0.000 | 0.861 | 0.000 | 0.393 | 0.035 | 0.414 | 0.024 | 0.390 | 0.022 | -0.003 |

![Gradient and residual diagnostic curves](results/stage3a/figures/gradient_and_residual_diagnostics.png)

Diagnostics sample five evenly spaced pre-step batches at each diagnostic epoch (every 10 epochs, plus trainer boundary epochs). Means above average recorded diagnostic epochs. Valid tail-importance update frequency uses all steps within those diagnostic epochs; it is not a count over every training epoch. Non-MSGC methods have no importance-update mechanism; their zero update frequency is not a failure. Residual L2 refers to the untransmitted error-feedback buffer, not a communication payload.

Fixed balanced training probes run in evaluation mode and measure coordinate coverage and directional alignment. They are not an exact decomposition of the original augmented training-batch gradient, which uses training-mode normalization. Probe code restores gradients, normalization state, module modes and RNG; non-intrusiveness and checkpoint continuation are regression tested.

## Communication, resource use and measured duration

| run_id | comm_estimated_transmitted_bytes | comm_estimated_compression_factor | comm_cumulative_estimated_bytes | system_total_wall_clock_sec | end_to_end_sec | system_max_gpu_memory_allocated_mb | system_max_gpu_memory_reserved_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| core_validation_cifar10_ir100_resnet20_dense_r1_s42 | 1078888 | 1.000 | 9494214400 | 226.510 | 268.779 | 251.706 | 290.000 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.01_s42 | 21592 | 49.967 | 190009600 | 317.101 | 357.916 | 255.699 | 294.000 |
| core_validation_cifar10_ir100_resnet20_msgc_r0.1_s42 | 215792 | 5.000 | 1898969600 | 316.542 | 357.422 | 256.069 | 294.000 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.01_s42 | 21592 | 49.967 | 190009600 | 226.141 | 266.556 | 245.944 | 292.000 |
| core_validation_cifar10_ir100_resnet20_topk_ef_r0.1_s42 | 215792 | 5.000 | 1898969600 | 222.117 | 262.100 | 246.500 | 292.000 |
| core_validation_cifar10_ir100_resnet20_topk_r0.01_s42 | 21592 | 49.967 | 190009600 | 214.830 | 254.200 | 245.298 | 292.000 |
| core_validation_cifar10_ir100_resnet20_topk_r0.1_s42 | 215792 | 5.000 | 1898969600 | 287.590 | 339.070 | 245.853 | 292.000 |
| core_validation_cifar10_ir10_resnet20_dense_r1_s42 | 1078888 | 1.000 | 15535987200 | 901.923 | 999.889 | 252.266 | 278.000 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.01_s42 | 21592 | 49.967 | 310924800 | 968.662 | 1047.721 | 254.083 | 278.000 |
| core_validation_cifar10_ir10_resnet20_msgc_r0.1_s42 | 215792 | 5.000 | 3107404800 | 784.241 | 849.004 | 254.453 | 278.000 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.01_s42 | 21592 | 49.967 | 310924800 | 675.050 | 748.604 | 245.944 | 278.000 |
| core_validation_cifar10_ir10_resnet20_topk_ef_r0.1_s42 | 215792 | 5.000 | 3107404800 | 736.423 | 815.863 | 246.500 | 278.000 |
| core_validation_cifar10_ir10_resnet20_topk_r0.01_s42 | 21592 | 49.967 | 310924800 | 1232.470 | 187.537 | 246.898 | 278.000 |
| core_validation_cifar10_ir10_resnet20_topk_r0.1_s42 | 215792 | 5.000 | 3107404800 | 1799.686 | 1960.860 | 245.853 | 278.000 |

Bytes are estimated per-worker sparse payloads (float32 values plus 32-bit indices and metadata), not measured network traffic. Compression factors therefore differ from inverse retention. Dense has no coordinate-index overhead. Cumulative bytes cover all recorded steps. GPU memory is allocated/reserved MiB. system_total_wall_clock_sec sums timed training epochs, including training diagnostics but excluding validation, setup and checkpoint I/O; end_to_end_sec comes from actual start/completion timestamps and includes those costs.

Timing caveat: the first Dense run slowed during execution. A saved telemetry sample showed about 10.7 W, 870 MHz GPU clock and 50 C; a later battery query reported status 2 (AC available), with 80% charge. The cause of the slowdown was not established. Actual durations include this machine timing variation; method timing differences must not be interpreted as controlled causal overhead estimates. Telemetry is in logs/stage3a/gpu_telemetry.csv and battery_telemetry.json.

## Failures and unexpected behavior

No available observations.

Every failed, interrupted and resumed record is preserved; no successful run is removed because its outcome is unfavorable. Tuning failures are separately reported in TUNING_RESULTS.md and tuning_results.csv. The original sandbox Python failure is retained in logs/stage3a and was resolved by approved runtime access.

## Supported conclusions and remaining uncertainties

- IR 100, retention 0.01: MSGC − Top-K+EF final validation accuracy -0.70 pp; tail -1.40 pp; macro F1 -0.82 pp.
- IR 100, retention 0.1: MSGC − Top-K+EF final validation accuracy +1.16 pp; tail +2.60 pp; macro F1 +1.35 pp.
- IR 10, retention 0.01: MSGC − Top-K+EF final validation accuracy +0.00 pp; tail -0.80 pp; macro F1 -0.01 pp.
- IR 10, retention 0.1: MSGC − Top-K+EF final validation accuracy -0.22 pp; tail +0.33 pp; macro F1 -0.25 pp.

Interpret these measurements as focused validation at a fixed LR, not a confirmatory finding. Three or more paired seeds, comparable LR tuning for MSGC/Dense/Top-K, imbalance and budget transfer checks, balanced size controls and class-rank permutation controls remain necessary. Tail accuracy depends on the chosen frequency-ranked classes. No official test result or broad generalization claim is supported. Full suites remain unlaunched pending review.
