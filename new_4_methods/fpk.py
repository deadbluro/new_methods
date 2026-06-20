import numpy as np
import zlib
from typing import List

def predict_factuality_fpk(responses: List[str]) -> float:
    """
    Free Probability Kurtosis (FPK) v3
    Target Architecture: Dense Base
    Strongly emphasizes the minimum pairwise similarity to prune hallucinations.
    """
    n = len(responses)
    if n < 2: return 1.0

    try:
        # 1. Similarity Matrix and Pairwise Sims
        sets = [set(r.lower().split()) for r in responses]
        sims = []
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sim = len(sets[i] & sets[j]) / (len(u) if u else 1.0)
                W[i, j] = W[j, i] = sim
                sims.append(sim)

        # 2. Spectral Consistency
        eigvals = np.linalg.eigvalsh(W)
        spectral_cons = (eigvals[-1] - 1) / (n - 1)

        # 3. Minimum Lexical Consistency
        min_sim = np.min(sims)
        mean_sim = np.mean(sims)

        # 4. Redundancy
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)

        # 5. Final Score
        # For base models, we need a very conservative estimate.
        # Product of spectral, min-lexical, and redundancy.
        P = (spectral_cons * min_sim * redundancy)
        # Use log(n) based scaling
        P = P ** (1.0 / np.log(n))

        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5
