# Algorithmic Complexity Resonance (ACR) Derivation

## Objective
To derive a zero-parameter UQ metric for High-Diversity models (like Phi-3.5) that measures the "algorithmic resonance" of the ensemble's informational content.

## Theoretical Framework
High-diversity models use expanded vocabularies. Factuality is characterized by "algorithmic resonance" — where diverse phrasing covers the same underlying information.

### Lexical Consistency ($\mu, m$)
We compute the mean ($\mu$) and minimum ($m$) pairwise Jaccard similarities. This captures both the average consensus and the "weakest link" in the ensemble.

### Compression Redundancy ($\mathcal{R}$)
We define the redundancy of the joint ensemble:
$$\mathcal{R} = 1 - \frac{Z(\text{joint}) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$
where $Z(\cdot)$ is the zlib-compressed size.

## The ACR Formula
The **Algorithmic Complexity Resonance (ACR)** is defined as:
$$P = (\mu \cdot m \cdot \mathcal{R})^{\frac{1}{3}}$$

### Properties
- **Zero-Parameter**: No tunable constants.
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - The product $\mu \cdot m$ is extremely sensitive to single deviant responses (hallucinations).
  - $\mathcal{R}$ captures the aggregate informational redundancy.
  - The cube root provides a principled way to combine three orthogonal zero-parameter signals while maintaining a well-calibrated output range for diverse models.

## Target Architecture: High-Diversity (phi-3.5)
Phi-3.5-Mini uses a highly efficient vocabulary. ACR focuses on underlying algorithmic redundancy and the "weakest link" in consistency, making it ideal for detecting factual drift in models with broad manifolds.
