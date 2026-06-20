import numpy as np
import zlib
from typing import List

def predict_factuality_snc(responses: List[str]) -> float:
    """
    Spectral-Normalized Complexity (SNC)
    Target Architecture: MoE Large
    Mathematical Core: P = delta_L^2 * redundancy
    """
    n = len(responses)
    if n < 2: return 1.0
    try:
        # 1. Lexical Spectral Gap
        sets = [set(r.lower().split()) for r in responses]
        W_j = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W_j[i, j] = W_j[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        e = np.linalg.eigvalsh(W_j)
        delta_l = (e[-1] - e[-2]) / (e[-1] + 1e-9)

        # 2. Algorithmic Redundancy
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)

        P = (delta_l ** 2) * redundancy
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5
