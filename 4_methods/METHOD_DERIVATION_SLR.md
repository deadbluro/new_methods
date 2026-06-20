# Method Derivation: Spectral-Lexical Redundancy (SLR)

## 1. Signal Definition
MoE Small models exhibit semantic jitter due to diverse routing. We hypothesize that factuality is reflected by the product of the lexical consensus (spectral gap) and the algorithmic redundancy.

## 2. Spectral Lexical Signal
We compute the relative spectral gap $\delta_L$ of the Jaccard similarity matrix:
$$\delta_L = \frac{\lambda_1 - \lambda_2}{\lambda_1}$$

## 3. Algorithmic Redundancy
We define redundancy $\mathcal{R}$ via the joint compression bottleneck:
$$\mathcal{R} = 1 - \frac{Z(R) - \min Z(r_i)}{\sum Z(r_i) - \min Z(r_i)}$$

## 4. Final Factuality Score
$$P = \delta_L \cdot \mathcal{R}$$

## 5. Zero-Parameter Justification
All components are derived from first-principles without tunable constants.
