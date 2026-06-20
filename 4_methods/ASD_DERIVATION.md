# Algorithmic Sophistication Divergence (ASD) Derivation

## Objective
To derive a zero-parameter UQ metric that detects factuality by measuring the "harmonic-minimum semantic consistency" of an ensemble of model responses.

## Theoretical Framework
We model the ensemble of $n$ responses $\{r_1, \dots, r_n\}$ as realizations of the model's belief distribution. For Sparse MoE architectures, which are prone to expert-induced mode collapse, we need a metric that is extremely sensitive to any deviation from consensus.

### Harmonic Semantic Consistency
We construct a set of pairwise Jaccard similarities $S = \{s_{ij} : i < j\}$ where $s_{ij} = \text{Jaccard}(r_i, r_j)$. We define the **Harmonic Mean Consistency** $\mu_H$:
$$\mu_H = \left( \frac{1}{|S|} \sum_{s \in S} \frac{1}{s + \epsilon} \right)^{-1}$$
where $\epsilon$ is a universal small constant ($10^{-4}$). The harmonic mean is heavily influenced by the smallest values in the set, making it a "pessimistic" measure of consistency.

### Worst-Case Semantic Divergence
To further sharpen the signal, we incorporate the **Ensemble Minimum Similarity**:
$$s_{min} = \min_{i < j} s_{ij}$$

## The ASD Formula
The **Algorithmic Sophistication Divergence (ASD)** (now generalized to harmonic-minimum consistency) is defined as:
$$P = (\mu_H \cdot s_{min})^{\frac{\ln 2}{\ln n}}$$

### Properties
- **Zero-Parameter**: Uses $n$ (ensemble size) and $\ln 2$ as a universal calibration constant.
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - Sparse MoE models (like Llama-4-Scout) can produce varied outputs if the expert routing is unstable for a particular query.
  - $\mu_H \cdot s_{min}$ acts as a "unanimity detector". If even one response pair is significantly different, both $\mu_H$ and $s_{min}$ will drop, causing $P$ to decrease sharply.
  - The factor $\frac{\ln 2}{\ln n}$ ensures the metric is well-calibrated across different ensemble sizes.

## Target Architecture: Sparse MoE (llama-4-scout-17b-16e-instruct)
Llama-4-Scout-17B-16E, as a Sparse MoE model, can be susceptible to "hallucination modes" where certain experts are incorrectly activated. ASD's pessimistic weighting of inconsistencies makes it an ideal monitor for the expert switching noise that often accompanies incorrect factual generation.
