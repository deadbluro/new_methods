# Method Derivation: Normalized Spectral-Complexity (NSC)

## 1. Signal Definition
We hypothesize that factuality in large dense models is characterized by a strongly dominant semantic cluster that resists noise. We measure this using the square of the algorithmic redundancy to penalize semantic divergence non-linearly.

## 2. Spectral Lexical Signal
We compute the relative spectral gap $\delta_L$ of the Jaccard similarity matrix:
$$\delta_L = \frac{\lambda_1 - \lambda_2}{\lambda_1}$$

## 3. Quadratic Algorithmic Redundancy
We define redundancy $\mathcal{R}$ via the joint compression bottleneck:
$$\mathcal{R} = 1 - \frac{Z(R) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$
The quadratic term $\mathcal{R}^2$ ensures that even moderate divergence significantly lowers the confidence score.

## 4. Final Factuality Score
$$P = \delta_L \cdot \mathcal{R}^2$$

## 5. Zero-Parameter Justification
All components are derived from first-principles information theory and spectral graph theory. No dataset-specific constants are used.
