# Spectral Routing Gap (SRG) - Derivation

## Target Architecture Category
MoE (e.g., llama-4-scout-17b-16e, qwen3.6-27b)

## Mathematical Framework
Spectral Graph Theory & Random Matrix Theory.

## Signal Definition
In MoE models, hallucinations often occur when the routing logic fails to achieve consensus, leading to "fragmented" outputs. We measure this fragmentation using the **Spectral Gap** of the Overlap Similarity Matrix. A large gap between the first and second eigenvalues indicates a single, strongly connected routing manifold (factual consensus), while a small gap indicates multiple conflicting components (hallucination).

1. **Overlap Similarity $W$**: $W_{ij} = \frac{|words(r_i) \cap words(r_j)|}{\max(|words(r_i)|, |words(r_j)|)}$.
2. **Eigenvalues**: Let $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$ be the eigenvalues of $W$.

## Transformation
$$P = \frac{\lambda_1 - \lambda_2}{n}$$

## Proof of Bounds and Monotonicity
- **Bounds**: For a positive semi-definite matrix with entries in $[0, 1]$, $\lambda_1 \le n$ and $\lambda_2 \ge 0$. Thus $P \in [0, 1]$.
- **Monotonicity**: Perfect consensus ($W$ is all ones) gives $\lambda_1 = n, \lambda_2 = 0 \implies P = 1$. Total fragmentation ($W = I$) gives $\lambda_1 = 1, \lambda_2 = 1 \implies P = 0$.

## Zero-Parameter Justification
Depends only on the intrinsic spectrum of the data-derived similarity matrix.
