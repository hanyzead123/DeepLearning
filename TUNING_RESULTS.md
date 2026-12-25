# Preliminary learning-rate tuning

Within each method/dataset/IR/retention group, require all planned configurations to have a terminal status. Among completed 20-epoch runs with finite training and validation losses, maximize best-checkpoint validation balanced accuracy; break exact ties by smaller learning rate. Failed runs remain reported and are ineligible. No official test metric is read.

Planned: 32; completed: 30; failed: 2.

All accuracies in tuning_results.csv are fractions; tail/head/F1 refer to the final epoch. Best balanced accuracy is selected over validation epochs. Finite losses do not establish convergence.

These single-seed, 20-epoch IR=10 results are preliminary. Repeat comparable LR searches for MSGC, Top-K, and Dense with equal validation access and budget; validate finalists at IR=100 and 100 epochs. Do not assume LR transfer across imbalance or budget. No final core configuration is approved by this report.

## Selected preliminary learning rates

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

## All attempted configurations

| run_id | method | dataset | imbalance_ratio | retention_ratio | learning_rate | training_status | training_stability | final_validation_accuracy | best_validation_balanced_accuracy | validation_tail_accuracy | validation_head_accuracy | validation_macro_f1 | selected_learning_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.1_lr0.1_s42 | randomk | cifar10 | 10.000 | 0.100 | 0.100 | completed | finite_full_budget | 0.100 | 0.113 | 0.000 | 0.333 | 0.018 | 0.010 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.1_lr0.03_s42 | randomk | cifar10 | 10.000 | 0.100 | 0.030 | completed | finite_full_budget | 0.105 | 0.136 | 0.000 | 0.350 | 0.037 | 0.010 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.1_lr0.01_s42 | randomk | cifar10 | 10.000 | 0.100 | 0.010 | completed | finite_full_budget | 0.599 | 0.599 | 0.459 | 0.800 | 0.596 | 0.010 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.1_lr0.003_s42 | randomk | cifar10 | 10.000 | 0.100 | 0.003 | completed | finite_full_budget | 0.470 | 0.470 | 0.209 | 0.748 | 0.441 | 0.010 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.01_lr0.1_s42 | randomk | cifar10 | 10.000 | 0.010 | 0.100 | failed | failed; inspect status traceback and training log | N/A | N/A | N/A | N/A | N/A | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.01_lr0.03_s42 | randomk | cifar10 | 10.000 | 0.010 | 0.030 | failed | failed; inspect status traceback and training log | N/A | N/A | N/A | N/A | N/A | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.01_lr0.01_s42 | randomk | cifar10 | 10.000 | 0.010 | 0.010 | completed | finite_full_budget | 0.103 | 0.115 | 0.065 | 0.250 | 0.069 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_r0.01_lr0.003_s42 | randomk | cifar10 | 10.000 | 0.010 | 0.003 | completed | finite_full_budget | 0.406 | 0.410 | 0.149 | 0.733 | 0.362 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.1_lr0.1_s42 | randomk_unscaled | cifar10 | 10.000 | 0.100 | 0.100 | completed | finite_full_budget | 0.652 | 0.652 | 0.568 | 0.845 | 0.653 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.1_lr0.03_s42 | randomk_unscaled | cifar10 | 10.000 | 0.100 | 0.030 | completed | finite_full_budget | 0.482 | 0.482 | 0.241 | 0.753 | 0.456 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.1_lr0.01_s42 | randomk_unscaled | cifar10 | 10.000 | 0.100 | 0.010 | completed | finite_full_budget | 0.371 | 0.371 | 0.103 | 0.708 | 0.321 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.1_lr0.003_s42 | randomk_unscaled | cifar10 | 10.000 | 0.100 | 0.003 | completed | finite_full_budget | 0.283 | 0.283 | 0.000 | 0.660 | 0.195 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.01_lr0.1_s42 | randomk_unscaled | cifar10 | 10.000 | 0.010 | 0.100 | completed | finite_full_budget | 0.337 | 0.337 | 0.013 | 0.728 | 0.261 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.01_lr0.03_s42 | randomk_unscaled | cifar10 | 10.000 | 0.010 | 0.030 | completed | finite_full_budget | 0.276 | 0.277 | 0.000 | 0.649 | 0.190 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.01_lr0.01_s42 | randomk_unscaled | cifar10 | 10.000 | 0.010 | 0.010 | completed | finite_full_budget | 0.226 | 0.226 | 0.000 | 0.667 | 0.136 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_unscaled_r0.01_lr0.003_s42 | randomk_unscaled | cifar10 | 10.000 | 0.010 | 0.003 | completed | finite_full_budget | 0.198 | 0.200 | 0.000 | 0.601 | 0.115 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.1_lr0.1_s42 | randomk_ef | cifar10 | 10.000 | 0.100 | 0.100 | completed | finite_full_budget | 0.257 | 0.257 | 0.000 | 0.713 | 0.156 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.1_lr0.03_s42 | randomk_ef | cifar10 | 10.000 | 0.100 | 0.030 | completed | finite_full_budget | 0.287 | 0.287 | 0.000 | 0.737 | 0.187 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.1_lr0.01_s42 | randomk_ef | cifar10 | 10.000 | 0.100 | 0.010 | completed | finite_full_budget | 0.391 | 0.391 | 0.141 | 0.753 | 0.342 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.1_lr0.003_s42 | randomk_ef | cifar10 | 10.000 | 0.100 | 0.003 | completed | finite_full_budget | 0.397 | 0.401 | 0.109 | 0.748 | 0.345 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.01_lr0.1_s42 | randomk_ef | cifar10 | 10.000 | 0.010 | 0.100 | completed | finite_full_budget | 0.100 | 0.111 | 0.000 | 0.333 | 0.018 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.01_lr0.03_s42 | randomk_ef | cifar10 | 10.000 | 0.010 | 0.030 | completed | finite_full_budget | 0.100 | 0.114 | 0.000 | 0.333 | 0.018 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.01_lr0.01_s42 | randomk_ef | cifar10 | 10.000 | 0.010 | 0.010 | completed | finite_full_budget | 0.210 | 0.211 | 0.000 | 0.646 | 0.117 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_randomk_ef_r0.01_lr0.003_s42 | randomk_ef | cifar10 | 10.000 | 0.010 | 0.003 | completed | finite_full_budget | 0.258 | 0.258 | 0.000 | 0.715 | 0.174 | 0.003 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.1_lr0.1_s42 | topk_ef | cifar10 | 10.000 | 0.100 | 0.100 | completed | finite_full_budget | 0.772 | 0.774 | 0.734 | 0.902 | 0.774 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.1_lr0.03_s42 | topk_ef | cifar10 | 10.000 | 0.100 | 0.030 | completed | finite_full_budget | 0.742 | 0.743 | 0.689 | 0.881 | 0.744 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.1_lr0.01_s42 | topk_ef | cifar10 | 10.000 | 0.100 | 0.010 | completed | finite_full_budget | 0.641 | 0.644 | 0.557 | 0.816 | 0.642 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.1_lr0.003_s42 | topk_ef | cifar10 | 10.000 | 0.100 | 0.003 | completed | finite_full_budget | 0.489 | 0.492 | 0.283 | 0.753 | 0.471 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.01_lr0.1_s42 | topk_ef | cifar10 | 10.000 | 0.010 | 0.100 | completed | finite_full_budget | 0.744 | 0.744 | 0.724 | 0.879 | 0.745 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.01_lr0.03_s42 | topk_ef | cifar10 | 10.000 | 0.010 | 0.030 | completed | finite_full_budget | 0.733 | 0.733 | 0.680 | 0.875 | 0.734 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.01_lr0.01_s42 | topk_ef | cifar10 | 10.000 | 0.010 | 0.010 | completed | finite_full_budget | 0.634 | 0.634 | 0.541 | 0.826 | 0.634 | 0.100 |
| lr_tuning_cifar10_ir10_resnet20_topk_ef_r0.01_lr0.003_s42 | topk_ef | cifar10 | 10.000 | 0.010 | 0.003 | completed | finite_full_budget | 0.478 | 0.479 | 0.260 | 0.759 | 0.456 | 0.100 |
