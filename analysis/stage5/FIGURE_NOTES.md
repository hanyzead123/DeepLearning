# Stage 5I — Validation figure set
All plots are validation-only, with five seeds per configuration. Core setting: CIFAR-10-LT, ResNet20, IR100, 1% retention unless otherwise indicated.

1. Primary contrasts: paired means and marginal 95% t intervals, best and final validation endpoints.
2. Group accuracy: best-validation checkpoint means, no uncertainty bars.
3. Probe energy: mean over diagnostic epochs within seed, then across seeds; dense omitted (100% coverage).
4. Generalization: best-validation mean CD; missing methods omitted, not zero.
5. Payload: approximate theoretical reductions (0, 80, 98%), not measured network traffic; best-validation tail accuracy.
6. Timing: observed ResNet18 training time, mean ± sample SD; not a controlled benchmark.
7. Training curves: mean ± sample SD across five seeds, no smoothing. Shading is not a confidence interval.

PDFs are vector graphics; PNGs are 300 dpi. Tables are copies of existing analysis outputs, not independent recalculations. Merge into analysis/stage5; retain existing verified_metrics.csv and other tables. Reproduce from project root with:

```powershell
& .\.venv\Scripts\python.exe analysis/stage5/scripts/stage5_figures.py --tables analysis/stage5/tables --archive stage4_analysis_20261215_184150.zip --output analysis/stage5/figures
```
Requires pandas, numpy, matplotlib. No training or test evaluation. Final paper figures must be updated after authorized test evaluation where applicable.
