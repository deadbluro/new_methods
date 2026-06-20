# Method Derivation: Spectral-Normalized Complexity (SNC)

## 1. Signal Definition
MoE Large models require high semantic alignment for factuality. We measure the stability of the lexical principal component weighted by algorithmic information redundancy.

## 2. Quadratic Spectral Signal
We compute the relative spectral gap $\delta_L$ of the Jaccard similarity matrix and square it to enhance the consensus signal:
$$\delta_L = \frac{\lambda_1 - \lambda_2}{\lambda_1}$$

## 3. Algorithmic Redundancy
We define redundancy $\mathcal{R}$ via the joint compression length:
$$\mathcal{R} = 1 - \frac{Z(R) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$

## 4. Final Factuality Score
$$P = \delta_L^2 \cdot \mathcal{R}$$

## 5. Zero-Parameter Justification
The method uses axiomatic derivations from spectral and information theory. No tunable constants are used.
