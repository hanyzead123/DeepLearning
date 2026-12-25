# Research Plan: Minority-Sensitive Gradient Compression (MSGC)

## Working Title (Provisional)
**Does Gradient Compression Forget Minority Classes? An Empirical Study and Minority-Aware Sparsification Approach**

## 1. Research Problem & Motivation
Distributed deep learning relies on gradient synchronization across workers, creating communication bottlenecks at scale. Gradient sparsification (e.g., Top-$K$, Random-$K$) and error feedback (EF) substantially reduce transmitted coordinate counts while often preserving top-line accuracy on balanced benchmarks. However, real-world datasets frequently exhibit severe class imbalance (long-tailed distributions). Most standard gradient compression operators are class-agnostic: they retain coordinates solely by global gradient magnitude or uniform random sampling without accounting for class frequencies.

This project rigorously investigates whether gradient compression induces **additional minority-class degradation** beyond the baseline degradation caused by class imbalance itself, and evaluates a provisional minority-aware gradient sparsification method (**MSGC**) under strictly matched communication budgets.

## 2. Research Questions
- **RQ1:** Does gradient compression disproportionately reduce minority-class accuracy compared with majority-class accuracy?
- **RQ2:** How does the degree of class imbalance affect the consequences of gradient compression?
- **RQ3:** How does the gradient retention ratio affect minority-class performance?
- **RQ4:** Does standard error feedback sufficiently mitigate minority-class degradation?
- **RQ5:** Are minority-class gradient signals retained less effectively by magnitude-based sparsification?
- **RQ6:** Can a minority-aware gradient selection mechanism improve minority-class performance without increasing the transmitted gradient budget?
- **RQ7:** What trade-offs exist between classification performance, minority-class performance, estimated communication cost, computation time, and memory consumption?

## 3. Hypotheses (Unverified — Subject to Empirical Testing)
- **H1:** Aggressive gradient sparsification may disproportionately degrade minority-class performance.
- **H2:** The degradation may increase as class imbalance becomes more severe.
- **H3:** Conventional error feedback may reduce but not necessarily eliminate the degradation.
- **H4:** Minority-aware coordinate selection may preserve more minority-class gradient information at the same sparsity budget.
- **H5:** The proposed approach may introduce additional computational overhead.

All hypotheses will be accepted, rejected, or partially supported solely on the basis of observed, reproducible experimental results. Negative results will be preserved and reported.

## 4. Methodology Overview
1. **Datasets:** Balanced and exponentially long-tailed CIFAR-10 and CIFAR-100 ($\text{IR} \in \{1, 10, 50, 100\}$) with balanced held-out validation and test splits. Classes are partitioned into Head (top 30%), Medium (middle 40%), and Tail (bottom 30%) based on training frequencies prior to training.
2. **Architectures:** Simple CNN (smoke tests & diagnostics), CIFAR ResNet-20 (primary study), and CIFAR-adapted ResNet-18 (confirmation/generalization). All trained from scratch.
3. **Baselines:**
   - B0: Dense SGD (uncompressed reference)
   - B1: Top-$K$
   - B2: Random-$K$ (unbiased $d/K$ scaling; optional unscaled control)
   - B3: Top-$K$ + Error Feedback
   - B4: Random-$K$ + Error Feedback
   - B5: Weighted Cross-Entropy (dense)
   - B6: Weighted Cross-Entropy + Top-$K$ + Error Feedback
4. **Proposed Method (MSGC):** Scores gradient coordinates via $(1-\alpha)\,\text{norm}(|u_t|) + \alpha\,m_t$, where $u_t = g_t + e_t$ and $m_t$ is an EMA of normalized absolute tail-class gradients computed without modifying optimizer/BatchNorm state. Selects exactly $K$ coordinates from $u_t$ and updates residual $e_{t+1} = u_t - q_t$.
5. **Primary Metrics:** Overall top-1 accuracy, balanced accuracy, macro F1, Head/Medium/Tail group accuracies (arithmetic mean of per-class accuracies), $\text{Gap} = \text{HeadAcc} - \text{TailAcc}$, and $\text{CompressionDisparity} = (\text{DenseTail} - \text{CompTail}) - (\text{DenseHead} - \text{CompHead})$ in percentage points, plus gradient energy retention, reconstruction error, estimated payload, runtime, and peak GPU memory.
6. **Staged Execution:**
   - Stage 0: Environment & CUDA verification, dataset integrity, unit tests
   - Stage 1: Smoke tests (Simple CNN, small subset)
   - Stage 2: Pilot study (CIFAR-10-LT, ResNet-20, 1 seed, runtime/VRAM profiling)
   - Stage 3: Core study (CIFAR-10-LT, ResNet-20, $\text{IR} \in \{10, 100\}$, retention $\in \{10\%, 1\%\}$, 3 seeds + balanced & weighted controls)
   - Stage 4: Generalization (CIFAR-100-LT, ResNet-18)
   - Stage 5: Ablations ($\alpha$, EF, $\beta$, update frequency, normalization, random-importance control)
   - Stage 6: Virtual multi-worker simulation (2 and 4 workers)
   - Stage 7: Statistical aggregation, publication figures/tables, and research export
