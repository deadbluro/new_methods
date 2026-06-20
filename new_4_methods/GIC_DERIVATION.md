# Geometric Information Consensus (GIC) Derivation

## Objective
To derive a zero-parameter UQ metric for Dense RLHF-aligned models that captures the "attractor stability" of the model's belief state using the Information Geometry of the response manifold.

## Theoretical Framework
Dense RLHF models are trained to align with human preferences, which often results in the formation of "preference attractors" in their latent space. When a model is factual, these attractors should be sharp and singular.

### Spectral Concentration (Gini of Eigenvalues)
We represent the ensemble of $n$ responses as a semantic graph. The adjacency matrix $W$ is defined by the pairwise Jaccard similarity $s_{ij} \in [0, 1]$. We analyze the eigenvalues $\lambda_1 \ge \dots \ge \lambda_n$ of $W$. We define the **Spectral Gini Coefficient** ($G_S$) as a measure of eigenvalue concentration:
$$G_S = \frac{\sum_{i,j} |\lambda_i - \lambda_j|}{2n \sum \lambda_i}$$
Higher $G_S$ indicates that a few eigenvalues dominate the spectrum, signifying a singular, stable semantic attractor.

### Algorithmic Redundancy ($\mathcal{R}$)
Using Algorithmic Information Theory (AIT), we measure the redundancy of the ensemble:
$$\mathcal{R} = 1 - \frac{Z(\text{joint}) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$
where $Z(\cdot)$ is the zlib-compressed length. $\mathcal{R}$ captures the shared informational content.

## The GIC Formula
The **Geometric Information Consensus (GIC)** is defined as:
$$P = (G_S \cdot \mathcal{R})^{\frac{\ln 2}{\ln n}}$$

### Properties
- **Zero-Parameter**: Uses $n$ and the universal constant $\ln 2$.
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - $G_S$ captures the manifold's geometric concentration.
  - $\mathcal{R}$ ensures the consensus is informational rather than coincidental.
  - The exponent $\frac{\ln 2}{\ln n}$ provides a scale-invariant calibration.

## Target Architecture: Dense RLHF (llama-3.3-70b, mistral-7b-instruct)
GIC's focus on spectral concentration and algorithmic redundancy allows it to detect when the model's "alignment attractors" are failing to converge on a single factual truth, even when the responses appear superficially similar.
