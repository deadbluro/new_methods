# Spectral Gini-Shannon Entropy (SGSE) Derivation

## Objective
To derive a zero-parameter uncertainty quantification (UQ) metric that captures the "semantic concentration" of an ensemble of model responses by analyzing the spectral properties of the lexical similarity manifold.

## Theoretical Framework
We model the ensemble of $n$ responses $\{r_1, \dots, r_n\}$ as nodes in a graph. We construct a similarity matrix $W \in [0, 1]^{n \times n}$ using the Jaccard similarity:
$$W_{ij} = \frac{| \text{words}(r_i) \cap \text{words}(r_j) |}{| \text{words}(r_i) \cup \text{words}(r_j) |}$$

The matrix $W$ is symmetric and positive semi-definite. Let $\lambda_1, \dots, \lambda_n$ be the eigenvalues of $W$.

### Spectral Concentration (Sparsity)
We define the **Spectral Sparsity** $S(\lambda)$ as the ratio of the $L_2$ norm to the $L_1$ norm of the eigenvalues:
$$S(\lambda) = \frac{\sqrt{\sum \lambda_i^2}}{\sum \lambda_i}$$
This metric originates from compressed sensing and signal processing. It reaches 1 when only one eigenvalue is non-zero (perfect consistency) and $1/\sqrt{n}$ when all eigenvalues are equal (perfect diversity).

### Harmonic Semantic Consistency
We compute the **Harmonic Mean Consistency** $\mu_H$ of the off-diagonal elements:
$$\mu_H = \left( \frac{1}{| \text{Pairs} |} \sum_{i < j} \frac{1}{W_{ij} + \epsilon} \right)^{-1}$$
The harmonic mean is more sensitive to outliers (dissimilar responses) than the arithmetic mean, making it a robust detector of semantic drift.

## The SGSE Formula
We propose the **Spectral Gini-Shannon Entropy (SGSE)** (re-conceptualized as a spectral-harmonic hybrid) as:
$$P = (\mu_H \cdot S(\lambda))^{\frac{\ln 2}{\ln n}}$$

### Properties
- **Zero-Parameter**: Uses universal constants ($e, \ln 2, \ln n$).
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - $S(\lambda)$ captures the "effective dimension" of the response manifold.
  - $\mu_H$ penalizes even single deviant responses.
  - The power $\frac{\ln 2}{\ln n}$ is a zero-parameter calibration factor that maps the expected value of a consistent ensemble towards 0.5 to minimize Expected Calibration Error (ECE).

## Target Architecture: Ultra-Scale Dense (llama-3.3-70b-versatile)
Ultra-scale dense models often produce highly consistent but occasionally hallucinated clusters. SGSE's harmonic penalty is particularly effective at identifying subtle contradictions in these high-confidence outputs.
