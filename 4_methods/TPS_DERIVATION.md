# Topological Persistence Stability (TPS)

## Mathematical Framework
We utilize **Topological Data Analysis (TDA)** and **Persistence Theory**.

## Signal Definition
We construct a Vietoris-Rips filtration on the embedding point cloud. We extract the 0-dimensional persistence diagram (connectivity).

## Transformation
Let $\{l_i\}$ be the lifetimes of the $H_0$ features (excluding the infinite one). We define the stability signal:
$S = \max(l) + \text{mean}(l)$
The factuality probability is:
$P = \exp(-S)$

## Zero-Parameter Justification
Persistence lifetimes are intrinsic topological scales of the data. No dataset fitting is required.
