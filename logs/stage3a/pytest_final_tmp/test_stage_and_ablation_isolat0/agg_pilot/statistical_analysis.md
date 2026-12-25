# Statistical Analysis

> **Methodological Note:** Each training run (unique random seed) is treated as the experimental unit. Comparisons are strictly stratified by `stage`, `epochs`, `manifest_id`, `model`, `norm_type`, `loss_type`, and `num_virtual_workers` (or explicit `reference_baseline_id`). Single-seed runs (`n=1`) report sample standard deviation and confidence intervals as unavailable (`N/A`), never as zero variance.

Total completed research runs included: **2**

## Individual Run Results (Experimental Units)

| Stage | Run ID | Dataset | IR | Model | Method | Ret | Epochs | LR | Seed | Overall (%) | Head (%) | Tail (%) | Bal (%) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | `pilot_dense` | cifar10 | 100 | resnet20 | dense | 1 | 20 | 0.1 | 42 | 45.00 | 80.00 | 10.00 | 45.00 |
| pilot | `pilot_topk` | cifar10 | 100 | resnet20 | topk | 0.01 | 20 | 0.1 | 42 | 36.00 | 70.00 | 2.00 | 36.00 |

## Paired Comparisons vs. Matched Dense Baseline (Percentage Points)

| Stage | Dataset | IR | Model | Epochs | Method | Ret | n | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Seeds |
|---|---|---:|---|---:|---|---:|---:|---|---|---|---:|
| pilot | cifar10 | 100 | resnet20 | 20 | topk | 0.01 | 1 | 8.00 (n=1, std N/A) | 10.00 (n=1, std N/A) | -2.00 (n=1, std N/A) | 42 |
