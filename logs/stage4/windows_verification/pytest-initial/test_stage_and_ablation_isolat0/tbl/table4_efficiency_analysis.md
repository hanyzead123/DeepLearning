| stage | dataset | imbalance_ratio | epochs | method | model | retention_ratio | n_runs | estimated_transmitted_bytes_mean | estimated_compression_factor_mean | total_wall_clock_sec_mean | max_gpu_memory_allocated_mb_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ablation | cifar10 | 100.0000 | 100 | msgc | resnet20 | 0.0100 | 1 | 21592.0000 | 49.9700 | 100.0000 | 250.0000 |
| core | cifar10 | 100.0000 | 100 | dense | resnet20 | 1.0000 | 1 | 1078888.0000 | 1.0000 | 100.0000 | 250.0000 |
| core | cifar10 | 100.0000 | 100 | topk | resnet20 | 0.0100 | 1 | 21592.0000 | 49.9700 | 100.0000 | 250.0000 |
| pilot | cifar10 | 100.0000 | 20 | dense | resnet20 | 1.0000 | 1 | 1078888.0000 | 1.0000 | 100.0000 | 250.0000 |
| pilot | cifar10 | 100.0000 | 20 | topk | resnet20 | 0.0100 | 1 | 21592.0000 | 49.9700 | 100.0000 | 250.0000 |
