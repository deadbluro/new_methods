# Quantum Overlap Entropy (QOE) - Derivation

## Target Architecture Category
High-Diversity (e.g., phi-3.5)

## Mathematical Framework
Quantum Information Theory & Information Geometry.

## Signal Definition
High-diversity models produce linguistically varied but semantically dense outputs when factual. We use the **Von Neumann Entropy** of the "Overlap Density Matrix" to measure the purity of the semantic state.

1. **Overlap Similarity $W$**: $W_{ij} = \frac{|words(r_i) \cap words(r_j)|}{\max(|words(r_i)|, |words(r_j)|)}$.
2. **Density Matrix $\rho$**: $\rho = \frac{W}{Tr(W)}$.
3. **Von Neumann Entropy**: $S(\rho) = -Tr(\rho \ln \rho)$.

## Transformation
$$P = 1 - \frac{S(\rho)}{\ln n}$$

## Proof of Bounds and Monotonicity
- **Bounds**: $0 \le S(\rho) \le \ln n \implies P \in [0, 1]$.
- **Monotonicity**: High factuality $\implies$ low entropy (high purity) $\implies$ high $P$.

## Zero-Parameter Justification
Universal normalization via $\ln n$.
