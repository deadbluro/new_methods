import numpy as np

def predict_factuality_ssr(embeddings: np.ndarray) -> float:
    """
    Spectral Signal Ratio (SSR)
    """
    n, d = embeddings.shape
    if n < 2: return 1.0

    G = (embeddings @ embeddings.T) / d
    evals = np.linalg.eigvalsh(G)
    evals = np.clip(evals, 1e-12, None)

    ratio = np.max(evals) / np.sum(evals)
    P = (ratio - (1.0/n)) / (1.0 - (1.0/n))

    return float(np.clip(P, 0.0, 1.0))
