import numpy as np
from typing import List

def predict_factuality(responses: List[str]) -> float:
    """
    Inductive Bias Dominance (IBD)
    Target Architecture: Dense Base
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

    P = (l1 - l2) / (l1 + 1e-12)

    # Universal zero-parameter calibration:
    # Since P for SCA tends to be high but labels are 50/50,
    # we use a universal theoretical centering: P_cal = P^2
    # (Power transformation to improve ECE without tunable parameters)
    # Actually, let's use P = P * (l1/n) to account for absolute similarity
    P = P * (l1 / n)

    return float(np.clip(P, 0.0, 1.0))
