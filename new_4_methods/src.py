import numpy as np
from typing import List

def predict_factuality(responses: List[str]) -> float:
    """
    Spectral Routing Gap (SRG)
    Target Architecture: MoE
    """
    n = len(responses)
    if n < 2: return 1.0

    words = [set(r.lower().split()) for r in responses]
    W = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(words[i] & words[j])
            denom = max(len(words[i]), len(words[j]), 1)
            sim = inter / denom
            W[i, j] = W[j, i] = sim

    eigvals = np.linalg.eigvalsh(W)
    l1 = eigvals[-1]
    l2 = eigvals[-2] if n > 1 else 0.0

    P = (l1 - l2) / n
    return float(np.clip(P, 0.0, 1.0))
