# Algorithmic Attractor Centrality (AAC) - Derivation

## Target Architecture Category
Dense RLHF (e.g., llama-3.3-70b, mistral-7b-instruct)

## Mathematical Framework
Information Geometry & Graph Theory.

## Signal Definition
RLHF models are trained to align with human preference attractors. Factual responses should converge to the center of the semantic manifold. We define a "Geometric Overlap" metric $W$ that measures the set-theoretic intersection of responses, which is more robust to the stylistic variations common in RLHF models than pure Jaccard similarity.

1. **Overlap Similarity $W$**: $W_{ij} = \frac{|words(r_i) \cap words(r_j)|}{\max(|words(r_i)|, |words(r_j)|)}$.
2. **Centrality**: The factuality score $P$ is the global mean centrality of the ensemble.

## Transformation
$$P = \frac{1}{n^2} \sum_{i=1}^n \sum_{j=1}^n W_{ij}$$

## Proof of Bounds and Monotonicity
- **Bounds**: Since $0 \le \frac{|A \cap B|}{\max(|A|, |B|)} \le 1$, $W_{ij} \in [0, 1]$. The mean $P$ is thus in $[0, 1]$.
- **Monotonicity**: Higher factuality in RLHF models leads to higher semantic overlap (attractor convergence), increasing $W_{ij}$ and thus $P$.

## Zero-Parameter Justification
Uses only the cardinality of word sets and the ensemble size $n$.
