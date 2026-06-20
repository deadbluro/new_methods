import numpy as np
from typing import List

def predict_factuality(responses: List[str]) -> float:
    """
    Quantum Overlap Entropy (QOE)
    Target Architecture: High-Diversity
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

    trace = np.trace(W)
    if trace == 0: return 0.0
    rho = W / trace

    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-12]
    entropy = -np.sum(ev * np.log(ev))

    P = 1.0 - (entropy / np.log(n))
    return float(np.clip(P, 0.0, 1.0))
