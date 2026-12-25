<div align="center">

# Does Gradient Compression Forget Minority Classes?
### A Controlled Study of Long-Tailed Image Classification

**Minority-Sensitive Gradient Compression (MSGC)**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white) ![Research](https://img.shields.io/badge/Research-Experimental%20Study-2457A7)

[Overview](#overview) · [Method](#proposed-method-msgc) · [Results](#main-results) · [Figures](#research-figures) · [Reproducibility](#reproducibility) · [Citation](#citation)

| Training runs | Configurations | Evaluated checkpoints | Test predictions |
| :---: | :---: | :---: | :---: |
| **145** | **29** | **290** | **2,900,000** |

</div>

## Overview

Gradient compression reduces the amount of information exchanged during distributed optimization. Long-tailed classification, meanwhile, requires learning from classes with dramatically different numbers of training examples. This study investigates what happens when these two challenges interact: **does gradient sparsification disproportionately harm underrepresented classes?**

We conduct controlled experiments using CIFAR-10 and CIFAR-100, ResNet-20 and ResNet-18, matched compression budgets, five training seeds, and both validation-selected and final-epoch checkpoints. We also implement Minority-Sensitive Gradient Compression (MSGC), which incorporates an estimate of tail-class gradient importance into error-feedback sparsification.

In the primary CIFAR-10-LT setting, 1% Top-K retention reduces tail accuracy from 54.98% to 24.89%, while head accuracy changes only modestly. Error feedback recovers much of this loss, and MSGC reaches 51.00% tail accuracy. However, MSGC does not establish consistent superiority over error feedback, and the disparity is not universal across architectures.

> **Research status:** Confirmatory training and final test evaluation are recorded as completed. This repository contains source code, configurations, split manifests, saved results, figures and verification evidence. The manuscript PDF and presentation are not currently included.

## Research motivation

| Challenge | Existing approach | Remaining question |
| --- | --- | --- |
| Communication overhead | Gradient sparsification and error feedback | Which learning signals are discarded? |
| Long-tailed training data | Reweighting and class-aware learning | Are rare classes particularly vulnerable to compression? |
| Combined setting | Class-agnostic compression on imbalanced data | Can minority-sensitive coordinate selection help at the same payload budget? |

![CIFAR-10 class distribution](results/figures/fig01_class_distribution_cifar10.png)

### Contributions

- A controlled investigation of compression-induced head–tail accuracy disparity, including a size-matched balanced control.
- An implementation and evaluation of MSGC, with shuffled-importance and periodic-update controls.
- A multi-seed experimental matrix covering imbalance severity, retention, class weighting, class-rank permutation, dataset and architecture changes.
- An auditable separation of exploratory experiments, confirmatory validation analysis and final test evaluation.
- An empirical account of where compression-related minority degradation appears, where it weakens, and where MSGC does not clearly improve on simpler methods.

These are empirical contributions; the study does not claim to be the first class-aware compressor or to establish universal superiority.

## Research hypotheses

Let $A_T(m)$ and $A_H(m)$ denote tail and head accuracy as fractions for method $m$. Define compression disparity relative to its matched dense reference:

$$
CD(m)=100\left[(A_T(D)-A_T(m))-(A_H(D)-A_H(m))\right].
$$

Positive disparity means compression harms tail accuracy more than head accuracy, measured in percentage points (pp).

| Hypothesis | Primary contrast |
| --- | --- |
| H1 | Top-K disparity is positive under IR 100. |
| H2 | Top-K disparity is greater under IR 100 than under a size-matched balanced distribution. |
| H3 | Error feedback reduces Top-K disparity under IR 100. |

See the [research protocol](RESEARCH_PROTOCOL.md) and [experiment matrix](STAGE4_EXPERIMENT_MATRIX.md).

## Proposed method: MSGC

MSGC modifies **coordinate selection**, not the transmitted values. It uses a running estimate of tail-class gradient importance alongside the magnitude of the error-corrected gradient.

```mermaid
flowchart TD
    A[Training batch] --> B[Model forward pass]
    B --> C[Full-batch loss and gradient]
    B --> D[Tail-only loss and gradient when available]
    D --> E[Normalized tail-gradient EMA]
    C --> F[Add previous error residual]
    E --> G[Combined importance score]
    F --> G
    G --> H[Select top K coordinates]
    F --> I[Gather original corrected values]
    H --> I
    I --> J[Sparse gradient update]
    I --> K[Update error residual]
    F --> K
```

For full gradient $g_t$, tail gradient $h_t$, and previous residual $e_t$:

$$u_t=g_t+e_t$$

$$m_t=\beta m_{t-1}+(1-\beta)\operatorname{normalize}(|h_t|)$$

$$s_i=(1-\alpha)\operatorname{normalize}(|u_t|)_i+\alpha\operatorname{normalize}(m_t)_i$$

Normalization is L2 normalization. The first valid tail estimate initializes the EMA; batches without a valid tail estimate retain the previous state. Before initialization, selection falls back to magnitude-based Top-K with error feedback.

Select the $K=\max(1,\lfloor rd\rfloor)$ highest-scoring coordinates for a selection vector of dimension $d$. Preserve the original corrected values at those coordinates, set other entries to zero, and update the residual:

$$e_{t+1}=u_t-q_t$$

The standard configuration uses $\alpha=0.25$, $\beta=0.95$ and $r=0.01$. Setting alpha to zero recovers Top-K with error feedback; full retention recovers dense updates. Tail gradients reuse the forward logits, but require additional backward computation.

Implementation: [`src/compression/msgc.py`](src/compression/msgc.py).

### Compared methods

| Method | Coordinate selection |
| --- | --- |
| Dense | Full gradient |
| Top-K | Largest absolute gradient coordinates |
| Random-K | Uniform random coordinates; unscaled baseline |
| Top-K + EF | Largest error-corrected coordinates |
| MSGC | Magnitude and tail-importance score |
| Shuffled MSGC | Fixed within-parameter permutation of tail importance |
| Periodic MSGC | Tail-importance update every five steps |

## Experimental design

### Datasets and models

| Dataset / condition | Training examples | Imbalance ratio (target) |
| --- | ---: | ---: |
| CIFAR-10-LT | 11,165 | 100 |
| CIFAR-10-LT | 18,388 | 10 |
| CIFAR-10 size-matched balanced | 11,165 | Approximately 1 |
| CIFAR-100-LT | 9,754 | 100 |

Each dataset has a fixed balanced validation split of 5,000 examples and an official test set of 10,000 examples. Long-tailed training counts follow an exponential schedule, with integer rounding. CIFAR-100 IR 100 has a realized ratio of 112.5. Head, medium and tail groups contain 30%, 40% and 30% of classes, respectively. Balanced-control groups are reference groups rather than genuine minority groups.

ResNet-20 is the primary architecture; CIFAR-adapted ResNet-18 provides an architecture transfer check. Simple CNN is used in preliminary smoke testing, not as a confirmatory architecture.

![CIFAR-100 class distribution](results/figures/fig01_class_distribution_cifar100.png)

### Training protocol

| Parameter | Confirmatory setting |
| --- | --- |
| Epochs | 100 |
| Training / evaluation batch size | 128 / 256 |
| Optimizer | SGD, momentum 0.9 |
| Learning rate | 0.1, cosine schedule |
| Weight decay | 0.0005 |
| Precision | FP32; AMP and TF32 disabled |
| Loss | Cross-entropy; effective-number weighted CE in class-balanced control |
| Data split seed | 42 |
| Training seeds | 141421, 161803, 173205, 271828, 314159 |
| Checkpoint selection | Best validation balanced accuracy (earliest tie); final epoch separately |

### Confirmatory matrix

| Group | Purpose | Runs |
| --- | --- | ---: |
| A | Core compression comparison | 30 |
| B | MSGC mechanism controls | 20 |
| C | Class-balanced loss | 10 |
| D | Reduced imbalance (IR 10) | 15 |
| E | Increased retention (10%) | 10 |
| F | Class-rank permutation | 20 |
| G | CIFAR-100 transfer | 20 |
| H | ResNet-18 transfer | 20 |
| **Total** | **29 configurations × 5 seeds** | **145** |

The standard MSGC method appears in 20 confirmatory runs; shuffled and periodic variants contribute another 10 runs combined. Exploratory runs are separate from these counts.

## Research pipeline

```mermaid
flowchart LR
    A[1 Environment and foundations] --> B[2 Data and compute validation]
    B --> C[3 Compression and exploratory studies]
    C --> D[4 Confirmatory training]
    D --> E[5 Validation and statistical analysis]
    E --> F[6 Final test evaluation]
```

| Stage | Work performed |
| --- | --- |
| 1 | Environment, model infrastructure and gradient aggregation checks |
| 2 | Reproducible data splits, balanced controls and compute benchmarking |
| 3 | Compression implementations, error feedback, tuning, diagnostics, MSGC controls, execution-path verification and protocol freeze |
| 4 | Controlled 100-epoch training across groups A–H |
| 5 | Validation contrasts, mechanism probes, cost analysis and publication figures |
| 6 | Manifest-aware official test evaluation of 290 saved checkpoints; no additional training |

Historical development decisions and intermediate failures remain in the [project log](PROJECT_LOG.md), [audit report](AUDIT_REPORT.md) and stage-specific reports. They should not be confused with final experiment status.

## Main results

### Primary test results

CIFAR-10-LT, IR 100, ResNet-20, 1% retention for compressed methods. Mean accuracy (%) across five seeds, using validation-selected checkpoints.

| Method | Overall | Head | Tail |
| --- | ---: | ---: | ---: |
| Dense | 69.48 | 88.73 | 54.98 |
| Top-K | 57.14 | 87.90 | 24.89 |
| Top-K + EF | 67.98 | 91.17 | 49.04 |
| MSGC | 68.62 | 90.59 | 51.00 |
| Shuffled MSGC | 68.57 | — | 50.72 |
| Periodic MSGC | 69.08 | — | 51.29 |
| Random-K (unscaled) | 31.16 | — | 0.00 |

Dashes indicate values not reproduced in this summary, not missing experimental measurements. Dense is the uncompressed reference.

Top-K loses 30.09 pp of tail accuracy relative to Dense, versus 0.83 pp of head accuracy. Error feedback recovers 24.15 pp of tail accuracy relative to Top-K. Standard MSGC improves descriptively on Top-K + EF by 1.96 pp, but the similar control results prevent a strong claim about the unique benefit of correctly aligned minority importance.

### Statistical evidence

Primary test contrasts use paired training seeds and Holm correction across H1–H3.

| Hypothesis | Effect (pp) | 95% CI (pp) | Holm-adjusted p | Exact sign-flip p |
| --- | ---: | --- | ---: | ---: |
| H1 | 29.27 | [17.01, 41.53] | 0.00538 | 0.0625 |
| H2 | 31.60 | [21.52, 41.68] | 0.00288 | 0.0625 |
| H3 | 20.88 | [10.94, 30.82] | 0.00538 | 0.0625 |

All three parametric contrasts pass the 0.05 Holm-adjusted threshold. None of the exact two-sided sign-flip tests does; with five pairs, 0.0625 is the smallest attainable two-sided p-value. The evidence is therefore supportive but sensitive to statistical assumptions.

Final-epoch sensitivity effects are 17.21, 18.99 and 15.12 pp for H1–H3, respectively. Final-epoch tail accuracy is 45.41% for Dense, 24.62% for Top-K, 43.09% for Top-K + EF and 43.17% for MSGC.

### Generalization and boundary conditions

Mean test tail accuracy (%) at validation-selected checkpoints:

| Setting | Dense | Top-K | Top-K + EF | MSGC |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 IR100, ResNet-20 | 54.98 | 24.89 | 49.04 | 51.00 |
| CIFAR-100 IR100, ResNet-20 | 6.16 | 0.05 | 4.75 | 5.23 |
| CIFAR-10 IR100, ResNet-18 | 50.85 | 51.98 | 50.47 | 51.67 |
| CIFAR-10 rank permutation | 32.53 | 17.75 | 30.50 | 31.22 |

At IR 10, tail accuracy is 81.75% for Dense, 73.01% for Top-K and 81.33% for Top-K + EF. At 10% retention under the primary IR 100 setting, Top-K reaches 54.30% and Top-K + EF reaches 54.07%. The ResNet-18 result demonstrates that the severe primary disparity does not generalize uniformly.

**Result files:** [test configuration summary](analysis/stage6/tables/test_configuration_summary.csv) · [primary test contrasts](analysis/stage6/tables/primary_test_contrasts.json) · [test metrics](analysis/stage6/tables/test_metrics.csv) · [evaluation verification](analysis/stage6/verification/final_evaluation.json).

## Research figures

The following seven figures are the existing Stage 5 **validation analysis**, not official test plots. Test results are reported separately above.

### 1. Primary hypothesis contrasts
![Primary validation contrasts](analysis/stage5/figures/01_primary_contrasts.png)

### 2. Head, medium and tail accuracy
![Validation group accuracy](analysis/stage5/figures/02_group_accuracy.png)

### 3. Gradient mechanism probes
![Probe energy retention](analysis/stage5/figures/03_probe_energy.png)

Fixed balanced training probes in evaluation mode measure retained gradient energy and alignment; they do not exactly decompose the original training-batch gradient.

### 4. Generalization
![Generalization](analysis/stage5/figures/04_generalization.png)

### 5. Payload versus accuracy
![Payload tradeoff](analysis/stage5/figures/05_payload_tradeoff.png)

### 6. Recorded training time
![Recorded training time](analysis/stage5/figures/06_recorded_training_time.png)

### 7. Tail learning curves
![Tail training curves](analysis/stage5/figures/07_tail_training_curves.png)

[All Stage 5 figures (PNG and PDF)](analysis/stage5/figures/) · [Figure notes](analysis/stage5/FIGURE_NOTES.md) · [Validation tables](analysis/stage5/tables/).

## Communication and computational cost

With FP32 values and 32-bit indices, the idealized sparse payload is approximately $8K$ bytes compared with $4d$ bytes for a dense vector. Ignoring metadata and rounding, 1% coordinate retention corresponds to roughly 98% payload reduction (50× smaller); 10% retention corresponds to roughly 80% reduction (5× smaller).

These are estimated representation costs, not measured multi-node throughput or end-to-end speedups. MSGC requires extra gradient computation. Recorded training times are observational and may reflect heterogeneous execution conditions.

## Repository structure

```text
DeepLearning/
├── src/                    # Models, datasets, compressors, training, analysis
├── configs/                # Experiment configurations
├── scripts/                # CLI entry points and diagnostics
├── tests/                  # Regression and unit tests
├── data/manifests/         # Immutable dataset split identities
├── deployment/stage4/      # Windows and Linux deployment tools
├── results/                # Training metrics and historical experiment outputs
├── analysis/stage5/        # Validation statistics, figures and mechanism analysis
├── analysis/stage6/        # Test registry, predictions, metrics and verification
├── evidence/               # Retained source and audit evidence
├── logs/                   # Execution and verification logs
├── RESEARCH_PROTOCOL.md
├── STAGE4_EXPERIMENT_MATRIX.md
├── REPRODUCIBILITY.md
├── PROJECT_LOG.md
└── REFERENCES.bib
```

## Reproducibility

### 1. Clone and configure

```powershell
git clone https://github.com/hanyzead123/DeepLearning.git
cd DeepLearning
py -3.13 -m venv .venv
$PY = '.\.venv\Scripts\python.exe'
& $PY -m pip install --upgrade pip
```

The recorded environment uses Python 3.13.5 and PyTorch 2.14.1+cu126. Install a compatible CUDA-enabled PyTorch build for your platform. For exact Windows reproduction, obtain the original wheel separately and supply its actual path:

```powershell
$TorchWheel = Read-Host 'Path to compatible PyTorch wheel'
& $PY -m pip install $TorchWheel
& $PY -m pip install -r requirements.txt
& $PY -m pip check
& $PY -m scripts.check_environment
& $PY -m pytest tests -v
```

The original wheel is not distributed here. See [requirements-lock.txt](requirements-lock.txt) for recorded versions; its local wheel reference is environment-specific. Linux users should create a Python 3.13 virtual environment, install the appropriate PyTorch build and follow the [server deployment guide](SERVER_DEPLOYMENT.md). Exact installation on a new machine has not been verified by this README update.

### 2. Inspect the existing evidence (no GPU required)

Start with the saved [Stage 6 test tables](analysis/stage6/tables/), [evaluation registry](analysis/stage6/registry/evaluation_registry.json), [verification reports](analysis/stage6/verification/) and [Stage 5 figures](analysis/stage5/figures/). These artifacts can be inspected without retraining.

### 3. Reproduce training

Follow the [Stage 4 manual](MANUAL_RUN_STAGE4.md), [Windows quick start](WINDOWS_QUICK_START.md) or [server quick start](SERVER_QUICK_START.md). Use the approval-gated deployment workflow with the frozen protocol and manifests. Download and verify raw CIFAR data without replacing the existing confirmatory manifests. Do not use the historical exploratory suite as a substitute for the 145-run matrix.

### 4. Reproduce analysis and evaluation

Stage 5 scripts are in [`analysis/stage5/scripts/`](analysis/stage5/scripts/); Stage 6 uses [`stage6_evaluate.py`](analysis/stage6/scripts/stage6_evaluate.py). Consult the registry and verification reports before running evaluation. Generic evaluation commands are not a substitute for the manifest-aware confirmatory evaluator.

The public export excludes raw datasets, model checkpoints, virtual environments, large profiling traces and some archives. Consequently, fresh checkpoint evaluation requires recovering or retraining the original checkpoints. Full Stage 5 figure regeneration also requires the original `stage4_analysis_20261215_184150.zip` archive, which is not included. The rendered figures and summary tables are already provided. This is an evidence and source release, not a self-contained checkpoint reproduction bundle.

## Limitations

- Five paired seeds limit statistical power; exact sign-flip tests cannot reach the conventional 0.05 threshold here.
- MSGC's advantage over standard error feedback is small and not conclusively established; shuffled and periodic controls perform similarly.
- Results depend on architecture, dataset, imbalance and retention. CIFAR-scale experiments do not establish large-scale generalization.
- The confirmatory runs use single-GPU execution per run; communication savings are estimated rather than measured on a physical distributed network.
- Official test data had been accessed in earlier exploratory work, so the final test set should not be described as historically untouched.
- The saved evaluation registry points to the local confirmatory result namespace. Separate server-run provenance is not established by this public export.

## Related work

The study builds on gradient sparsification (Lin et al., Deep Gradient Compression), sparsified SGD with memory (Stich et al.), error feedback (Karimireddy et al.), quantized SGD (Alistarh et al.), total-error minimization (Sahu et al.), long-tailed classification (Cao et al., LDAM), and research on compression-related performance disparities (Hooker et al.). See [RELATED_WORK.md](RELATED_WORK.md) and [REFERENCES.bib](REFERENCES.bib) for the project bibliography. The combination of these research directions motivates the controlled study; it does not by itself establish novelty priority.

## Citation

If referencing this project, use the manuscript title and repository URL. The following is a provisional repository citation, not a claim of peer-reviewed publication:

```bibtex
@misc{gradientCompressionLongTail2026,
  title = {Does Gradient Compression Forget Minority Classes? A Controlled Study of Long-Tailed Image Classification},
  year = {2026},
  howpublished = {Research project repository},
  url = {https://github.com/hanyzead123/DeepLearning}
}
```

The final author list, affiliations, manuscript link and individual contributions should be added from the approved manuscript. No DOI or publication venue is asserted.

## License

Consult the project maintainers regarding reuse. A standalone license and team-approved licensing terms have not been confirmed in this export.

---

<div align="center">

**Minority-Sensitive Gradient Compression · Long-Tailed Learning · Controlled Empirical Research**

</div>
