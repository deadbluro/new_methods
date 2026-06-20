# Spectral von Neumann Entropy (SVNE)

## Mathematical Framework
We utilize the framework of **Quantum Information Theory** and **Spectral Graph Theory**.

## Signal Definition & Matrix Construction
Given $n$ response embeddings $\{e_1, \dots, e_n\}$, we construct the pairwise cosine similarity matrix $S \in \mathbb{R}^{n \times n}$:
$$S_{ij} = \frac{e_i \cdot e_j}{\|e_i\| \|e_j\|}$$
We define the **Density Matrix** $\rho$ as the trace-normalized similarity matrix:
$$\rho = \frac{S}{n}$$
Since $S$ is a Gram matrix of unit vectors, it is positive semi-definite (PSD) and $Tr(S) = n$, thus $Tr(\rho) = 1$.

## Spectral Transformation
The von Neumann entropy $H(\rho)$ is defined as:
$$H(\rho) = -Tr(\rho \ln \rho) = -\sum_{i=1}^n \lambda_i \ln \lambda_i$$
where $\{\lambda_i\}$ are the eigenvalues of $\rho$.

## Factuality Probability Mapping
We map the entropy to a confidence score $P \in [0, 1]$ using the exponential of the negative entropy:
$$P = \exp(-H(\rho))$$

## Proof of Bounds and Monotonicity
1. **Bounds:** $0 \le H(\rho) \le \ln n$. Thus, $\exp(-\ln n) \le P \le \exp(0) \implies \frac{1}{n} \le P \le 1$.
2. **Monotonicity:** $H(\rho)$ is a measure of the diversity (uncertainty) of the state. As the ensemble becomes more factual (convergent), $H(\rho) \to 0$ and $P \to 1$. As it becomes more uncertain (orthogonal), $H(\rho) \to \ln n$ and $P \to 1/n$.

## Zero-Parameter Justification
The density matrix construction and entropy calculation are fundamental in quantum mechanics and information theory. No parameters are tuned.
