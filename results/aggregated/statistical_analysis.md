# Statistical Analysis

> **Methodological Note:** Each training run (unique random seed) is treated as the experimental unit. Comparisons are strictly stratified by `stage`, `epochs`, `manifest_id`, `model`, `norm_type`, `loss_type`, and `num_virtual_workers` (or explicit `reference_baseline_id`). Single-seed runs (`n=1`) report sample standard deviation and confidence intervals as unavailable (`N/A`), never as zero variance.

Total completed research runs included: **16**

## Individual Run Results (Experimental Units)

| Stage | Run ID | Dataset | IR | Model | Method | Ret | Epochs | LR | Seed | Overall (%) | Head (%) | Tail (%) | Bal (%) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | `pilot_cifar10_ir10_resnet20_dense_r1_s42` | cifar10 | 10 | resnet20 | dense | 1 | 20 | 0.1 | 42 | 78.34 | 89.73 | 73.63 | 78.34 |
| pilot | `pilot_cifar10_ir10_resnet20_msgc_r0.01_s42` | cifar10 | 10 | resnet20 | msgc | 0.01 | 20 | 0.1 | 42 | 75.02 | 87.60 | 68.67 | 75.02 |
| pilot | `pilot_cifar10_ir10_resnet20_msgc_r0.1_s42` | cifar10 | 10 | resnet20 | msgc | 0.1 | 20 | 0.1 | 42 | 78.63 | 89.33 | 75.17 | 78.63 |
| pilot | `pilot_cifar10_ir10_resnet20_randomk_r0.1_s42` | cifar10 | 10 | resnet20 | randomk | 0.1 | 20 | 0.1 | 42 | 9.99 | 33.27 | 0.03 | 9.99 |
| pilot | `pilot_cifar10_ir10_resnet20_topk_r0.01_s42` | cifar10 | 10 | resnet20 | topk | 0.01 | 20 | 0.1 | 42 | 52.32 | 75.97 | 31.13 | 52.32 |
| pilot | `pilot_cifar10_ir10_resnet20_topk_r0.1_s42` | cifar10 | 10 | resnet20 | topk | 0.1 | 20 | 0.1 | 42 | 75.73 | 87.67 | 72.23 | 75.73 |
| pilot | `pilot_cifar10_ir10_resnet20_topk_ef_r0.01_s42` | cifar10 | 10 | resnet20 | topk_ef | 0.01 | 20 | 0.1 | 42 | 73.64 | 86.50 | 69.73 | 73.64 |
| pilot | `pilot_cifar10_ir10_resnet20_topk_ef_r0.1_s42` | cifar10 | 10 | resnet20 | topk_ef | 0.1 | 20 | 0.1 | 42 | 76.16 | 88.77 | 71.37 | 76.16 |
| pilot | `pilot_cifar10_ir100_resnet20_dense_r1_s42` | cifar10 | 100 | resnet20 | dense | 1 | 20 | 0.1 | 42 | 47.02 | 86.00 | 8.43 | 47.02 |
| pilot | `pilot_cifar10_ir100_resnet20_msgc_r0.01_s42` | cifar10 | 100 | resnet20 | msgc | 0.01 | 20 | 0.1 | 42 | 39.96 | 83.90 | 0.00 | 39.96 |
| pilot | `pilot_cifar10_ir100_resnet20_msgc_r0.1_s42` | cifar10 | 100 | resnet20 | msgc | 0.1 | 20 | 0.1 | 42 | 47.64 | 85.87 | 8.80 | 47.64 |
| pilot | `pilot_cifar10_ir100_resnet20_randomk_r0.1_s42` | cifar10 | 100 | resnet20 | randomk | 0.1 | 20 | 0.1 | 42 | 11.97 | 39.90 | 0.00 | 11.97 |
| pilot | `pilot_cifar10_ir100_resnet20_topk_r0.01_s42` | cifar10 | 100 | resnet20 | topk | 0.01 | 20 | 0.1 | 42 | 32.65 | 80.70 | 0.00 | 32.65 |
| pilot | `pilot_cifar10_ir100_resnet20_topk_r0.1_s42` | cifar10 | 100 | resnet20 | topk | 0.1 | 20 | 0.1 | 42 | 45.18 | 84.90 | 9.43 | 45.18 |
| pilot | `pilot_cifar10_ir100_resnet20_topk_ef_r0.01_s42` | cifar10 | 100 | resnet20 | topk_ef | 0.01 | 20 | 0.1 | 42 | 40.21 | 83.17 | 2.13 | 40.21 |
| pilot | `pilot_cifar10_ir100_resnet20_topk_ef_r0.1_s42` | cifar10 | 100 | resnet20 | topk_ef | 0.1 | 20 | 0.1 | 42 | 45.60 | 85.47 | 6.60 | 45.60 |

## Paired Comparisons vs. Matched Dense Baseline (Percentage Points)

| Stage | Dataset | IR | Model | Epochs | Method | Ret | n | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Seeds |
|---|---|---:|---|---:|---|---:|---:|---|---|---|---:|
| pilot | cifar10 | 10 | resnet20 | 20 | msgc | 0.01 | 1 | 4.97 (n=1, std N/A) | 2.13 (n=1, std N/A) | 2.83 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | msgc | 0.1 | 1 | -1.53 (n=1, std N/A) | 0.40 (n=1, std N/A) | -1.93 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | randomk | 0.1 | 1 | 73.60 (n=1, std N/A) | 56.47 (n=1, std N/A) | 17.13 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | topk | 0.01 | 1 | 42.50 (n=1, std N/A) | 13.77 (n=1, std N/A) | 28.73 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | topk | 0.1 | 1 | 1.40 (n=1, std N/A) | 2.07 (n=1, std N/A) | -0.67 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | topk_ef | 0.01 | 1 | 3.90 (n=1, std N/A) | 3.23 (n=1, std N/A) | 0.67 (n=1, std N/A) | 42 |
| pilot | cifar10 | 10 | resnet20 | 20 | topk_ef | 0.1 | 1 | 2.27 (n=1, std N/A) | 0.97 (n=1, std N/A) | 1.30 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | msgc | 0.01 | 1 | 8.43 (n=1, std N/A) | 2.10 (n=1, std N/A) | 6.33 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | msgc | 0.1 | 1 | -0.37 (n=1, std N/A) | 0.13 (n=1, std N/A) | -0.50 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | randomk | 0.1 | 1 | 8.43 (n=1, std N/A) | 46.10 (n=1, std N/A) | -37.67 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | topk | 0.01 | 1 | 8.43 (n=1, std N/A) | 5.30 (n=1, std N/A) | 3.13 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | topk | 0.1 | 1 | -1.00 (n=1, std N/A) | 1.10 (n=1, std N/A) | -2.10 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | topk_ef | 0.01 | 1 | 6.30 (n=1, std N/A) | 2.83 (n=1, std N/A) | 3.47 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | topk_ef | 0.1 | 1 | 1.83 (n=1, std N/A) | 0.53 (n=1, std N/A) | 1.30 (n=1, std N/A) | 42 |

## Paired Comparison: MSGC vs. Top-K + Error Feedback (Matched Stage & Config)

| Stage | Dataset | IR | Model | Epochs | Alpha | Ret | n | Delta Tail Acc (pp) | Delta Overall Acc (pp) | Paired t p-val (Tail) | Cohen's dz (Tail) |
|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| pilot | cifar10 | 10 | resnet20 | 20 | 0.25 | 0.01 | 1 | -1.07 (n=1, std N/A) | +1.38 (n=1, std N/A) | N/A (n=1) | N/A (n=1) |
| pilot | cifar10 | 10 | resnet20 | 20 | 0.25 | 0.1 | 1 | +3.80 (n=1, std N/A) | +2.47 (n=1, std N/A) | N/A (n=1) | N/A (n=1) |
| pilot | cifar10 | 100 | resnet20 | 20 | 0.25 | 0.01 | 1 | -2.13 (n=1, std N/A) | -0.25 (n=1, std N/A) | N/A (n=1) | N/A (n=1) |
| pilot | cifar10 | 100 | resnet20 | 20 | 0.25 | 0.1 | 1 | +2.20 (n=1, std N/A) | +2.04 (n=1, std N/A) | N/A (n=1) | N/A (n=1) |
