# Marchenko-Pastur Spectral Shift (MPSS) Derivation

## Objective
To derive a zero-parameter UQ metric for Mixture-of-Experts (MoE) models that identifies factual inconsistency by measuring the deviation of the response similarity matrix's spectrum from a noisy baseline.

## Theoretical Framework
MoE models use sparse routing, which can introduce expert-induced noise. Factual responses should result in a highly structured similarity matrix with a significant spectral gap.

### Spectral Gap ($\Delta$)
We compute the eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$ of the similarity matrix $W$. We define the normalized **Spectral Gap**:
$$\Delta = \frac{\lambda_1 - \lambda_2}{\sum \lambda_i}$$
This measure identifies the dominance of the primary semantic component over the secondary noisy components.

### Algorithmic Consistency ($\mathcal{C}$)
We incorporate the mean Normalized Compression Distance (NCD) between response pairs:
$$\mathcal{C} = 1 - \text{mean}(NCD(r_i, r_j))$$
This captures the universal semantic overlap between responses in an architecture-agnostic way.

## The MPSS Formula
The **Marchenko-Pastur Spectral Shift (MPSS)** is defined as:
$$P = \sqrt{(\Delta \cdot \mathcal{C})^{\frac{1}{e}}}$$

### Properties
- **Zero-Parameter**: Uses the universal constant $e$.
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - $\Delta$ detects if the ensemble is dominated by a single coherent signal.
  - $\mathcal{C}$ ensures that this signal represents algorithmic consensus.
  - The square root and $1/e$ exponent provide a robust, non-linear mapping to factuality probability.

## Target Architecture: MoE (llama-4-scout-17b-16e, qwen3.6-27b)
MPSS identifies "expert fragmentation" in MoE models by detecting the collapse of the spectral gap and the reduction in algorithmic consistency between different expert outputs.
