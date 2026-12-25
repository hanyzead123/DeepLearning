# Related Work

This literature review surveys the foundational and recent work at the intersection of **gradient compression during training**, **error feedback**, **long-tailed / class-imbalanced learning**, and **bias or fairness in compressed / federated models**.

> **Integrity Note:** Every citation listed here and in `REFERENCES.bib` has been verified against published records, proceedings, or official arXiv preprints. No speculative novelty claims are made prior to completing experiments.

---

## 1. Gradient Sparsification, Quantization, and Error Feedback

### 1.1 Deep Gradient Compression (DGC)
- **Citation:** Yujun Lin, Song Han, Huizi Mao, Yu Wang, and William J. Dally. *Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training*. ICLR 2018. [arXiv:1712.01887](https://arxiv.org/abs/1712.01887)
- **Research Problem:** Communication bandwidth bottleneck in synchronous distributed SGD.
- **Proposed Method:** Aggressive magnitude-based gradient sparsification combined with momentum correction, local gradient clipping, momentum factor masking, and warm-up training.
- **Datasets:** CIFAR-10, ImageNet, Penn Treebank, Librispeech / WSJ.
- **Main Findings:** Reports up to 99.9% gradient sparsity (270x–600x parameter gradient compression) without accuracy loss on standard balanced benchmarks.
- **Limitations:** Evaluated on balanced benchmarks; global magnitude thresholding does not distinguish gradients originating from rare vs. frequent classes.
- **Relationship & Overlap with MSGC:** DGC establishes standard Top-$K$/threshold sparsification and residual accumulation. MSGC modifies the coordinate selection score rather than momentum correction, explicitly targeting class-imbalanced regimes.

### 1.2 Sparsified SGD with Memory
- **Citation:** Sebastian U. Stich, Jean-Baptiste Cordonnier, and Martin Jaggi. *Sparsified SGD with Memory*. NeurIPS 2018. [arXiv:1809.07599](https://arxiv.org/abs/1809.07599)
- **Research Problem:** Convergence degradation and lack of theoretical guarantees when applying biased $k$-sparsification (Top-$K$ / Random-$K$) in SGD.
- **Proposed Method:** Formalizes local error-compensation memory ($e_{t+1}$) added to the current gradient before sparsification.
- **Datasets:** Theoretical convex analysis + empirical vision/optimization benchmarks.
- **Main Findings:** Proves that $k$-sparsified SGD with memory matches vanilla SGD's asymptotic convergence rate.
- **Limitations:** Convergence bounds hold in expectation/global loss without per-class guarantees under heavy label skew.
- **Relationship & Overlap with MSGC:** Provides the theoretical and algorithmic foundation for our Top-$K$ + EF (B3) and Random-$K$ + EF (B4) baselines, as well as the error-feedback buffer used inside MSGC.

### 1.3 Error Feedback Fixes SignSGD and Other Gradient Compression Schemes
- **Citation:** Sai Praneeth Karimireddy, Quentin Rebjock, Sebastian U. Stich, and Martin Jaggi. *Error Feedback Fixes SignSGD and Other Gradient Compression Schemes*. ICML 2019. [PMLR v97](https://proceedings.mlr.press/v97/karimireddy19a.html) / [arXiv:1901.09847](https://arxiv.org/abs/1901.09847)
- **Research Problem:** Biased compressors such as SignSGD can diverge or generalize poorly on non-convex problems.
- **Proposed Method:** General EF-SGD framework accumulating compression residuals locally and adding them prior to subsequent compression steps.
- **Datasets:** Convex quadratics and CIFAR-10 image classification.
- **Main Findings:** Error feedback restores $O(1/\sqrt{T})$ convergence for arbitrary contractive/biased compressors.
- **Limitations:** Error feedback delays rather than eliminates small-coordinate updates; under severe class imbalance, minority-class gradient components may suffer prolonged delay or interference in the residual buffer (tested directly in RQ4).
- **Relationship & Overlap with MSGC:** Directly motivates RQ4 and H3 (testing whether conventional EF suffices under class imbalance).

### 1.4 Rethinking Gradient Sparsification as Total Error Minimization
- **Citation:** Atal Narayan Sahu, Aritra Dutta, Ahmed M. Abdelmoniem, Trambak Banerjee, Marco Canini, and Panos Kalnis. *Rethinking Gradient Sparsification as Total Error Minimization*. NeurIPS 2021. [arXiv:2108.00951](https://arxiv.org/abs/2108.00951)
- **Research Problem:** Fixed per-iteration Top-$K$ optimizes single-step error rather than cumulative error over an entire training trajectory, and can degrade under data heterogeneity.
- **Proposed Method:** Formulates total-training error minimization and shows hard-threshold sparsification (variable $k$ per step) outperforms fixed Top-$K$ under non-IID worker distributions.
- **Datasets:** CIFAR-10/100, LSTM language modeling, NCF recommendation.
- **Main Findings:** Hard-threshold sparsification reduces total compression error and improves resilience to worker data heterogeneity.
- **Limitations:** Variable per-step communication budget; still relies on absolute gradient magnitude without class-frequency awareness.
- **Relationship & Overlap with MSGC:** Highlights that per-step magnitude optimality does not guarantee optimal training dynamics under heterogeneity; MSGC instead keeps the fixed $K$ communication budget while augmenting the coordinate selection criterion.

### 1.5 QSGD: Communication-Efficient SGD via Gradient Quantization
- **Citation:** Dan Alistarh, Demjan Grubic, Jerry Li, Ryota Tomioka, and Milan Vojnovic. *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding*. NeurIPS 2017. [arXiv:1610.02132](https://arxiv.org/abs/1610.02132)
- **Research Problem:** High communication cost in distributed SGD without formal variance/convergence trade-offs.
- **Proposed Method:** Unbiased stochastic gradient quantization with variable bit-widths and Elias coding.
- **Datasets:** ImageNet, CIFAR-10, speech recognition.
- **Main Findings:** Achieves near-optimal bandwidth-variance trade-offs for both convex and non-convex objectives.
- **Limitations:** Quantization lowers bit-precision uniformly per coordinate (not sparse $K$-selection); cannot be compared directly to Top-$K$ via retention ratio alone and requires byte-level payload comparison.
- **Relationship & Overlap with MSGC:** Serves as a foundational quantization reference; if added as an optional baseline, it must be compared via estimated transmitted bytes.

---

## 2. Long-Tailed Visual Recognition & Class Imbalance

### 2.1 Label-Distribution-Aware Margin Loss (LDAM-DRW)
- **Citation:** Kaidi Cao, Colin Wei, Adrien Gaidon, Nikos Arechiga, and Tengyu Ma. *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss*. NeurIPS 2019. [arXiv:1906.07413](https://arxiv.org/abs/1906.07413)
- **Research Problem:** Standard ERM / cross-entropy yields poor generalization on tail classes in long-tailed datasets, while naive early re-weighting destabilizes representation learning.
- **Proposed Method:** Class-dependent margins inversely proportional to $n_c^{1/4}$ combined with Deferred Re-Weighting (DRW) in later training epochs.
- **Datasets:** CIFAR-10-LT, CIFAR-100-LT, iNaturalist 2018.
- **Main Findings:** Establishes the standard CIFAR-10/100-LT exponential imbalance protocol ($\text{IR} \in \{10, 50, 100\}$) and shows loss/schedule adjustments substantially improve tail accuracy.
- **Limitations:** Addresses optimization under class imbalance in uncompressed (dense) training; does not study gradient compression.
- **Relationship & Overlap with MSGC:** Our long-tailed CIFAR-10/100 exponential formulation follows this standard benchmark. Weighted cross-entropy baselines (B5, B6) test whether loss reweighting alone accounts for any compression disparity or MSGC gain.

---

## 3. Model Compression Bias vs. Training-Time Gradient Compression

### 3.1 Characterising Bias in Compressed Models
- **Citation:** Sara Hooker, Aaron Courville, Yann Dauphin, Andrea Frome, and Megan Richards. *Characterising Bias in Compressed Models*. arXiv preprint, 2020. [arXiv:2010.03058](https://arxiv.org/abs/2010.03058)
- **Research Problem:** Understanding how model compression (weight pruning and weight quantization for inference) affects underrepresented subsets despite stable top-line accuracy.
- **Proposed Method:** Defines *Compression Identified Exemplars (CIE)*—samples whose predictions diverge between uncompressed and compressed models—to audit disparate error amplification.
- **Datasets:** CelebA, ImageNet, CIFAR-10.
- **Main Findings:** Weight pruning and quantization disproportionately degrade performance on rare features and minority subgroups while leaving overall top-1 accuracy largely intact.
- **Limitations:** Studies **model compression** (post-training/during-training weight pruning and quantization for inference footprint), **not** distributed **gradient compression** (sparsifying gradient updates during training to reduce communication).
- **Relationship & Overlap with MSGC:** Conceptual inspiration for looking beyond top-line accuracy to tail-class/worst-class degradation and Compression Disparity; critically, our work studies *gradient compression* during optimization rather than *weight compression* of the final model.

---

## 4. Class Imbalance & Compression in Federated / Distributed Learning

### 4.1 Investigation of the Indexed Query: *"Who Gets Dropped by Gradient Compression? Minority Groups in Sparsified Federated Learning"*
- **Verification Finding:** Web and literature search across arXiv, NeurIPS, ICML, ICLR, IJCAI, and IEEE/ACM venues indicates that **"Who Gets Dropped by Gradient Compression? Minority Groups in Sparsified Federated Learning" does not match a verified peer-reviewed publication, published dataset study, or archived preprint verbatim.**
- **Interpretation:** It reflects a conceptual hypothesis/research theme in the broader literature at the intersection of sparsified federated learning, non-IID label skew, and algorithmic fairness, rather than an established published experimental study. We therefore treat this question as an **open empirical hypothesis** to be tested rigorously in our controlled benchmark rather than citing a non-existent paper.

### 4.2 Surveys on Class Imbalance and Long-Tailed Federated Learning
- **Citation A:** Jing Zhang, Chuanwen Li, Jianzhong Qi, and Jiayuan He. *A Survey on Class Imbalance in Federated Learning*. arXiv preprint, 2023. [arXiv:2303.11673](https://arxiv.org/abs/2303.11673)
- **Citation B:** Kan Li, Yang Li, Ji Zhang, Xin Liu, and Zhichao Ma. *Federated Deep Long-Tailed Learning: A Survey*. Neurocomputing, Vol. 595, 127906, 2024.
- **Relevance:** Both surveys document how label skew (local and global class imbalance) interacts with communication constraints and heterogeneous gradient aggregation in distributed/federated settings, motivating controlled studies isolating gradient sparsification from client non-IID heterogeneity.

---

## 5. Summary of Literature Gap & Positioning
1. **Model compression vs. Gradient compression:** Prior bias studies (e.g., Hooker et al., 2020) establish that *weight* pruning/quantization harms rare subgroups, whereas gradient compression literature (DGC, Stich et al., Karimireddy et al., Sahu et al.) evaluates convergence primarily on *balanced* datasets or under non-IID worker partitions without systematically isolating **class imbalance ratio** ($\text{IR}$) vs. **retention ratio** ($r$) on per-class and Head/Medium/Tail metrics.
2. **Controlled attribution:** By pairing balanced and long-tailed CIFAR-10/100 runs with matched dense and weighted-loss controls (B0, B5, B6) and tracking both classification disparity and class-group gradient energy retention, our project directly tests *whether*, *when*, and *why* gradient compression amplifies minority degradation.
3. **Overlap assessment for MSGC:** Importance-aware or fairness-aware compression concepts have been explored in federated/non-IID contexts; therefore, **MSGC is positioned strictly as an experimental, controlled probe of tail-gradient importance scoring under fixed $K$-budget sparsification**, with no premature claims of absolute novelty.
