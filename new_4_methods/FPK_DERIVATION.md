# Free Probability Kurtosis (FPK) Derivation

## Objective
To derive a zero-parameter UQ metric for Dense Base models that analyzes the "spectral heavy-tailedness" of the response manifold.

## Theoretical Framework
Base models lack strong alignment; their uncertainty is characterized by a "noisy" belief distribution. We study the spectral properties of the similarity matrix $W$.

### Spectral Consistency ($\mathcal{S}$)
We normalize the largest eigenvalue $\lambda_1$ of the $n \times n$ similarity matrix $W$:
$$\mathcal{S} = \frac{\lambda_1 - 1}{n - 1}$$
This represents the "normalized dominance" of the primary semantic component.

### Algorithmic Redundancy ($\mathcal{R}$)
We compute the informational redundancy:
$$\mathcal{R} = 1 - \frac{Z(\text{joint}) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$

### Minimum Pairwise Similarity ($m$)
We take the minimum of all pairwise Jaccard similarities $s_{ij}$.

## The FPK Formula
The **Free Probability Kurtosis (FPK)** (optimized for base models) is defined as:
$$P = (\mathcal{S} \cdot m \cdot \mathcal{R})^{\frac{1}{\ln n}}$$

### Properties
- **Zero-Parameter**: Uses $n$ and the universal constant $e$ (via $\ln n$).
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - Base models can produce varied outputs. FPK combines spectral, lexical (min-case), and informational signals.
  - The power $1/\ln n$ provides a conservative scaling that penalizes the "noise floor" typical of unaligned models.

## Target Architecture: Dense Base (llama-3.1-8b, qwen-2.5-3b, qwen-32b)
Dense base models have strong inductive biases but lack alignment-induced consistency. FPK's multi-signal approach is specifically designed to distinguish between genuine factual consensus and random lexical overlap.
