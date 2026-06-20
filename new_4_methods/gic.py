import numpy as np
import zlib
from typing import List

def predict_factuality_gic(responses: List[str]) -> float:
    """
    Geometric Information Consensus (GIC) v2
    Target Architecture: Dense RLHF
    Using a stronger spectral concentration metric and calibrated exponent.
    """
    n = len(responses)
    if n < 2: return 1.0

    try:
        # 1. Similarity Matrix
        sets = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sim = len(sets[i] & sets[j]) / (len(u) if u else 1.0)
                W[i, j] = W[j, i] = sim

        # 2. Spectral Concentration (Gini of Eigenvalues)
        eigvals = np.linalg.eigvalsh(W)
        eigvals = np.maximum(eigvals, 1e-9)
        # Gini Coefficient for concentration
        diff_sum = np.sum(np.abs(eigvals[:, None] - eigvals[None, :]))
        g_s = diff_sum / (2 * n * np.sum(eigvals))

        # 3. Algorithmic Redundancy
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)

        # 4. Hybrid Score
        # Power factor based on n to handle scaling
        power = np.log(2) / np.log(n)
        P = (g_s * redundancy) ** power

        return float(np.clip(P, 0.0, 1.0))

    except: return 0.5
