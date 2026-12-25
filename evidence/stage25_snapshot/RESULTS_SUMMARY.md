# Results Summary

> **Status:** Stage 0 (verification), Stage 1 (smoke tests), and Stage 2 (20-epoch pilot study, 16 completed + 2 failed runs) are complete and verified. Stages 3–6 (`core.yaml`, `generalization.yaml`, `ablation.yaml`, `distributed.yaml` at 100 epochs across 3 seeds) are pending execution.

---

## 1. Pilot Study Summary (`configs/pilot.yaml` — CIFAR-10-LT, ResNet-20, 20 epochs, Seed 42)

*Note: 20 epochs is a pilot budget intended to profile GPU resource consumption and detect preliminary trends. Definitive hypothesis testing requires the 100-epoch, 3-seed suites.*

### 1.1 CIFAR-10-LT (`IR = 10`, Train = 18,388, Val = 5,000, Test = 10,000)

| Method | Retention | Overall Acc (%) | Head Acc (%) | Tail Acc (%) | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Wall-Clock (s) | Peak GPU Mem (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 100% | 78.34 | 89.73 | 73.63 | 0.00 | 0.00 | 0.00 | 137.59 | 228.71 |
| `topk` | 10% | 75.73 | 87.67 | 72.23 | +1.40 | +2.07 | -0.67 | 141.16 | 223.01 |
| `topk` | 1% | 52.32 | 75.97 | 31.13 | +42.50 | +13.77 | **+28.73** | 162.17 | 222.64 |
| `randomk` (unbiased) | 10% | 9.99 | 33.27 | 0.03 | +73.60 | +56.47 | +17.13 | 158.95 | 222.95 |
| `randomk` (unbiased) | 1% | **FAILED** (NaN/Inf divergence at Epoch 2) | — | — | — | — | — | — | — |
| `topk_ef` | 10% | 76.16 | 88.77 | 71.37 | +2.27 | +0.97 | +1.30 | 144.25 | 223.98 |
| `topk_ef` | 1% | 73.64 | 86.50 | 69.73 | +3.90 | +3.23 | +0.67 | 143.93 | 223.61 |
| `msgc` ($\alpha=0.25$) | 10% | **78.63** | 89.33 | **75.17** | -1.53 | +0.40 | -1.93 | 175.95 | 254.45 |
| `msgc` ($\alpha=0.25$) | 1% | **75.02** | 87.60 | 68.67 | +4.97 | +2.13 | +2.83 | 178.47 | 254.08 |

### 1.2 CIFAR-10-LT (`IR = 100`, Train = 11,165, Val = 5,000, Test = 10,000)

| Method | Retention | Overall Acc (%) | Head Acc (%) | Tail Acc (%) | TailDrop (pp) | HeadDrop (pp) | CompressionDisparity (pp) | Wall-Clock (s) | Peak GPU Mem (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 100% | 47.02 | 86.00 | 8.43 | 0.00 | 0.00 | 0.00 | 89.07 | 227.44 |
| `topk` | 10% | 45.18 | 84.90 | 9.43 | -1.00 | +1.10 | -2.10 | 91.22 | 221.98 |
| `topk` | 1% | 32.65 | 80.70 | 0.00 | +8.43 | +5.30 | +3.13 | 89.87 | 221.61 |
| `randomk` (unbiased) | 10% | 11.97 | 39.90 | 0.00 | +8.43 | +46.10 | -37.67 | 91.97 | 222.95 |
| `randomk` (unbiased) | 1% | **FAILED** (NaN/Inf divergence at Epoch 2) | — | — | — | — | — | — | — |
| `topk_ef` | 10% | 45.60 | 85.47 | 6.60 | +1.83 | +0.53 | +1.30 | 93.12 | 223.98 |
| `topk_ef` | 1% | 40.21 | 83.17 | 2.13 | +6.30 | +2.83 | +3.47 | 120.25 | 223.61 |
| `msgc` ($\alpha=0.25$) | 10% | **47.64** | 85.87 | **8.80** | -0.37 | +0.13 | -0.50 | 111.29 | 255.48 |
| `msgc` ($\alpha=0.25$) | 1% | 39.96 | 83.90 | 0.00 | +8.43 | +2.10 | +6.33 | 112.10 | 255.11 |

---

## 2. Preliminary Observations & Budget Estimate
1. **Evidence of Disproportionate Tail Collapse (H1):** Without error feedback, 1% `topk` on `IR=10` caused `+42.50 pp` tail drop vs. `+13.77 pp` head drop (`CompressionDisparity = +28.73 pp`).
2. **Error Feedback Effect (H3):** `topk_ef` substantially restored tail accuracy (`69.73%` at `IR=10`, 1% retention) with `CompressionDisparity = +0.67 pp` (`IR=10`) and `+3.47 pp` (`IR=100`).
3. **Unbiased Random-K Instability:** With standard $d/K$ scaling and `lr=0.1`, `randomk` collapsed at 10% retention (`~10–12%` accuracy) and diverged to non-finite gradients at 1% retention (`100x` variance amplification).
4. **MSGC Pilot Performance (Mixed / Retention-Dependent):** At 10% retention, MSGC ($\alpha=0.25$) outperformed `topk_ef` on both overall and tail accuracy (`+3.80 pp` tail at `IR=10`; `+2.20 pp` tail at `IR=100`). At 1% retention over 20 epochs, MSGC improved overall accuracy at `IR=10` (`+1.38 pp`) but trailed `topk_ef` on tail accuracy (`-1.07 pp` at `IR=10`; `-2.13 pp` at `IR=100`, where tail samples are rare in a 20-epoch schedule). Longer 100-epoch training and $\alpha$ ablations are required to evaluate MSGC at 1% retention.
5. **Resource Budget for Core Suite (`configs/core.yaml`):**
   - Peak VRAM allocated: `222–255 MiB` (out of `8,188 MiB`).
   - MSGC wall-clock overhead (`update_freq=1`): ~20–24% over `topk_ef` (~176s vs. ~144s at `IR=10`, 20 epochs).
   - Full `core.yaml` (108 runs × 100 epochs) will require roughly **15–20 hours** sequentially on the RTX 4060 Laptop GPU.

---

## 3. Stage 2.5 Audit Note (2026-12-04)
- Stage 2 pilot test numbers above are **exploratory** (20 epochs, single seed `42`; sample standard deviations and CIs are unavailable / `N/A`, not zero).
- Pilot-only re-analysis under code version `0.2.0` (`scripts.analyze_results --stage pilot`) confirmed all 16 completed and 2 failed runs remain preserved unmodified, with stage-isolated tables (`results/tables/`) and 164 stratified figure files (`results/figures/`).
- Next recommended validation gate: Stage 3A (`configs/core_validation.yaml`, 14 runs, 100 epochs, seed 42, ~2.1 hours) and `configs/randomk_lr_tuning.yaml` (32 runs, 20 epochs, ~1.1 hours).
