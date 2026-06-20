import numpy as np
import zlib
from typing import List

def predict_factuality_acr(responses: List[str]) -> float:
    """
    Algorithmic Complexity Resonance (ACR) v2
    Target Architecture: High-Diversity
    Focuses on the redundancy ratio and min-max similarity.
    """
    n = len(responses)
    if n < 2: return 1.0

    try:
        # 1. Lexical Consistency
        sets = [set(r.lower().split()) for r in responses]
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sims.append(len(sets[i] & sets[j]) / (len(u) if u else 1.0))

        mean_sim = np.mean(sims)
        min_sim = np.min(sims)

        # 2. Compression Redundancy
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)

        # 3. Final Score
        # Using a cube root to pull up lower values (common in diverse models)
        P = (mean_sim * min_sim * redundancy) ** (1.0/3.0)

        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5
