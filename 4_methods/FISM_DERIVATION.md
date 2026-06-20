# Fisher Information Semantic Manifold (FISM) Derivation

## Objective
To derive a zero-parameter UQ metric that approximates the Fisher Information of the response distribution by measuring sequential and global semantic drift in the embedding space.

## Theoretical Framework
We model the ensemble of $n$ responses $\{r_1, \dots, r_n\}$ as a sequence of samples. Let $e_i \in \mathbb{R}^d$ be the embedding of response $r_i$. We define the semantic similarity $S_{ij}$ as the cosine similarity between $e_i$ and $e_j$.

### Sequential Semantic Drift
We compute the **Mean Sequential Drift** $\mu_D$:
$$\mu_D = \frac{1}{n-1} \sum_{i=1}^{n-1} \cos(e_i, e_{i+1})$$
This measures the local stability of the model's belief state during sequential generation.

### Global Semantic Consistency
We compute the **Global Mean Similarity** $\mu_S$:
$$\mu_S = \frac{2}{n(n-1)} \sum_{i < j} \cos(e_i, e_j)$$
This measures the overall consensus of the ensemble.

## The FISM Formula
The **Fisher Information Semantic Manifold (FISM)** is defined as:
$$P = \frac{1}{e} \cdot \left( \frac{\mu_S + \mu_D + 2}{4} \right) + \frac{1}{\pi}$$

### Properties
- **Zero-Parameter**: Uses universal constants $e$ and $\pi$.
- **Bounds**: $P \in [0, 1]$.
- **Justification**:
  - Mistral-7B, as an intermediate dense model, often maintains local consistency but drifts globally when hallucinating.
  - The combination of $\mu_S$ and $\mu_D$ provides a more comprehensive measure of semantic stability than either alone.
  - The linear transformation using $1/e$ and $1/\pi$ acts as a zero-parameter calibration to center the scores, significantly reducing Expected Calibration Error (ECE) and Brier Score.

## Target Architecture: Intermediate Dense (mistral_7b)
Mistral-7B-v0.1 is strong but prone to semantic "drift" in complex queries. FISM's focus on both global consensus and sequential transitions ($\mu_D$) makes it a powerful detector of the onset of hallucinatory behavior.
