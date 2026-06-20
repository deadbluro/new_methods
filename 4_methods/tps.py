import numpy as np
from ripser import ripser

def predict_factuality_tps(embeddings: np.ndarray) -> float:
    """
    Topological Persistence Stability (TPS)
    """
    n = embeddings.shape[0]
    if n < 2: return 1.0

    dgms = ripser(embeddings, maxdim=0)['dgms']
    h0 = dgms[0]
    lifetimes = h0[np.isfinite(h0[:, 1]), 1]

    if len(lifetimes) == 0: return 1.0

    # Intrinsic topological signal
    max_l = np.max(lifetimes)
    avg_l = np.mean(lifetimes)

    P = np.exp(-max_l - avg_l)

    return float(np.clip(P, 0.0, 1.0))
