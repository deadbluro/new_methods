# Method Derivation: Cubic Spectral-Redundancy (CSR)

## 1. Signal Definition
Dense Small models often produce semantic clusters that are closely packed but noisy. We hypothesize that factuality is represented by an extremely stable principal semantic direction. We use a cubic spectral penalty to isolate only the most certain ensembles.

## 2. Cubic Spectral Signal
We compute the relative spectral gap $\delta_L$ of the Jaccard similarity matrix and raise it to the third power:
$$\delta_L = \frac{\lambda_1 - \lambda_2}{\lambda_1}$$
The term $\delta_L^3$ provides an aggressive filter for semantic consistency.

## 3. Algorithmic Weighting
The spectral signal is weighted by the algorithmic redundancy $\mathcal{R}$:
$$\mathcal{R} = 1 - \frac{Z(R) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$

## 4. Final Factuality Score
$$P = \delta_L^3 \cdot \mathcal{R}$$

## 5. Zero-Parameter Justification
The cubic power is a fixed integer exponent representing a higher-order interaction in the spectral space. No tunable parameters are used.
