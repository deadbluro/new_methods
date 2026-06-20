import numpy as np
import zlib
from typing import List

def predict_factuality_mpss(responses: List[str]) -> float:
    """
    Marchenko-Pastur Spectral Shift (MPSS) v2
    Target Architecture: MoE
    Uses the spectral gap normalized by the trace and algorithmic consistency.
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

        # 2. Spectral Properties
        eigvals = np.linalg.eigvalsh(W)
        # Spectral gap normalized by sum
        gap = (eigvals[-1] - eigvals[-2]) / (np.sum(eigvals) + 1e-9)

        # 3. Normalized Compression Distance (Mean)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        ncds = []
        for i in range(min(n, 5)): # Subsample for speed if n is large
            for j in range(i+1, min(n, 5)):
                z_pair = len(zlib.compress((responses[i] + " " + responses[j]).encode('utf-8')))
                ncd = (z_pair - min(z_inds[i], z_inds[j])) / (max(z_inds[i], z_inds[j]) + 1e-9)
                ncds.append(ncd)

        avg_ncd = np.mean(ncds) if ncds else 0.5
        consistency = 1.0 - avg_ncd

        # 4. Final Score
        P = (gap * consistency) ** (1.0 / np.exp(1))
        # Boost for high consistency
        P = np.sqrt(P)

        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5
