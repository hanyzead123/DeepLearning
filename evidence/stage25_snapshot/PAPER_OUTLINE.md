# Paper Outline (Provisional)

**Working Title:** *Does Gradient Compression Forget Minority Classes? An Empirical Study and Minority-Aware Sparsification Approach*

> **Note:** Claims, empirical conclusions, and novelty framing below are provisional and will be updated strictly to reflect observed experimental outcomes (including negative or null results).

## 1. Introduction
- Communication bottlenecks in distributed deep learning and standard gradient compression (Top-$K$, Random-$K$, Error Feedback).
- Ubiquity of long-tailed / class-imbalanced training data in real-world applications.
- Gap in evaluation: reliance on top-line accuracy vs. class-group disparities; hypothesis that class-agnostic magnitude sparsification may disproportionately drop or delay minority-class gradient signals.
- Summary of empirical investigation and MSGC formulation (framed according to observed outcomes).

## 2. Related Work
- Gradient sparsification, quantization, and error feedback (DGC, Stich et al., Karimireddy et al., Sahu et al., QSGD).
- Long-tailed visual recognition and class rebalancing (LDAM-DRW, class-weighted losses).
- Compression bias and fairness (Hooker et al. on model pruning/quantization; federated learning under non-IID/class imbalance).
- Distinction between training-time gradient compression and inference-time weight pruning/quantization.

## 3. Problem Formulation & Metrics
- Exponential long-tailed CIFAR-10/100 construction and Head/Medium/Tail partitioning.
- Compression disparity metric: $\text{CompressionDisparity} = \text{TailDrop} - \text{HeadDrop}$ relative to matched dense baselines.
- Gradient-level diagnostics: Head/Tail gradient energy retention, relative reconstruction error, cosine similarity, and residual norm.
- Realistic estimated sparse communication payload accounting.

## 4. Minority-Sensitive Gradient Compression (MSGC)
- Formulation: full-batch objective gradient + EMA of normalized absolute tail-class gradients ($m_t$) + error feedback ($u_t = g_t + e_t$) + convex score combination $(1-\alpha)\,\text{norm}(|u_t|) + \alpha\,m_t$.
- Budget parity guarantee ($K$ coordinates from $u_t$ only; no importance vector transmission).
- Computational complexity and memory overhead analysis.

## 5. Experimental Setup
- Datasets (CIFAR-10/100 balanced & $\text{IR} \in \{10, 50, 100\}$), architectures (ResNet-20, ResNet-18, Simple CNN), training schedule, seeds, deterministic controls, and virtual multi-worker simulation.

## 6. Empirical Results
- RQ1–RQ3: Effect of compression method, imbalance ratio, and retention ratio on Head/Tail accuracies and Compression Disparity.
- RQ4: Efficacy and limitations of standard Error Feedback.
- RQ5: Gradient energy retention and residual dynamics for Head vs. Tail classes.
- RQ6: MSGC vs. Top-$K$+EF and weighted cross-entropy controls (B5/B6).
- RQ7: Trade-offs (accuracy, tail performance, estimated payload, runtime, peak GPU memory).

## 7. Ablation & Generalization Studies
- Sensitivity to $\alpha$, $\beta$, update frequency, normalization, error feedback interaction, and random-importance negative control.
- Generalization to CIFAR-100-LT, ResNet-18, and multi-worker virtual simulation.

## 8. Limitations & Conclusion
- Single-GPU simulation vs. physical multi-node network measurements; small-scale vision benchmarks; seed count statistical power; honest assessment of negative/mixed findings.
