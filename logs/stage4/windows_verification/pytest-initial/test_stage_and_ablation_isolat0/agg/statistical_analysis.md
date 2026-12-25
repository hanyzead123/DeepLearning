# Statistical Analysis

> **Methodological Note:** Each training run (unique random seed) is treated as the experimental unit. Comparisons are strictly stratified by `stage`, `epochs`, `manifest_id`, `model`, `norm_type`, `loss_type`, and `num_virtual_workers` (or explicit `reference_baseline_id`). Single-seed runs (`n=1`) report sample standard deviation and confidence intervals as unavailable (`N/A`), never as zero variance.

Total completed research runs included: **8**

## Individual Run Results (Experimental Units)

| Stage | Run ID | Dataset | IR | Model | Method | Ret | Epochs | LR | Seed | Overall (%) | Head (%) | Tail (%) | Bal (%) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation | `abl_freq5` | cifar10 | 100 | resnet20 | msgc | 0.01 | 100 | 0.1 | 42 | 58.00 | 85.00 | 31.00 | 58.00 |
| ablation | `abl_l1` | cifar10 | 100 | resnet20 | msgc | 0.01 | 100 | 0.1 | 42 | 59.50 | 85.00 | 34.00 | 59.50 |
| ablation | `abl_l2` | cifar10 | 100 | resnet20 | msgc | 0.01 | 100 | 0.1 | 42 | 58.50 | 85.00 | 32.00 | 58.50 |
| core | `core_dense` | cifar10 | 100 | resnet20 | dense | 1 | 100 | 0.1 | 42 | 65.00 | 90.00 | 40.00 | 65.00 |
| core | `core_topk` | cifar10 | 100 | resnet20 | topk | 0.01 | 100 | 0.1 | 42 | 57.50 | 85.00 | 30.00 | 57.50 |
| core | `core_topk_perm` | cifar10 | 100 | resnet20 | topk | 0.01 | 100 | 0.1 | 42 | 56.00 | 84.00 | 28.00 | 56.00 |
| pilot | `pilot_dense` | cifar10 | 100 | resnet20 | dense | 1 | 20 | 0.1 | 42 | 45.00 | 80.00 | 10.00 | 45.00 |
| pilot | `pilot_topk` | cifar10 | 100 | resnet20 | topk | 0.01 | 20 | 0.1 | 42 | 36.00 | 70.00 | 2.00 | 36.00 |

## Paired Comparisons vs. Matched Dense Baseline (Percentage Points)

| Stage | Dataset | IR | Model | Epochs | Method | Ret | n | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Seeds |
|---|---|---:|---|---:|---|---:|---:|---|---|---|---:|
| core | cifar10 | 100 | resnet20 | 100 | topk | 0.01 | 1 | 10.00 (n=1, std N/A) | 5.00 (n=1, std N/A) | 5.00 (n=1, std N/A) | 42 |
| pilot | cifar10 | 100 | resnet20 | 20 | topk | 0.01 | 1 | 8.00 (n=1, std N/A) | 10.00 (n=1, std N/A) | -2.00 (n=1, std N/A) | 42 |
