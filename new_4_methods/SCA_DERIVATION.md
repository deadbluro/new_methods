# Inductive Bias Dominance (IBD) - Derivation

## Target Architecture Category
Dense Base (e.g., llama-3.1-8b, qwen-2.5-3b, qwen-32b)

## Mathematical Framework
Random Matrix Theory.

## Signal Definition
Base models rely on pre-trained inductive biases. Factuality is the degree to which a single "bias" dominates the generated ensemble. We measure this using the **Spectral Contrast** of the overlap matrix.

1. **Overlap Similarity $W$**: $W_{ij} = \frac{|words(r_i) \cap words(r_j)|}{\max(|words(r_i)|, |words(r_j)|)}$.
2. **Eigenvalues**: $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$.

## Transformation
$$P = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \epsilon}$$

## Proof of Bounds and Monotonicity
- **Bounds**: $0 \le \lambda_2 \le \lambda_1 \implies P \in [0, 1]$.
- **Monotonicity**: One dominant eigenvalue $\implies$ high $P$.

## Zero-Parameter Justification
Strictly spectral.
