import numpy as np

def predict_factuality_svne(embeddings: np.ndarray) -> float:
    """
    Spectral von Neumann Entropy (SVNE)
    """
    n = embeddings.shape[0]
    if n < 2: return 1.0

    # 1. Similarity Matrix S
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    E = embeddings / np.where(norms > 1e-12, norms, 1.0)
    S = np.clip(E @ E.T, -1.0, 1.0)

    # 2. Density Matrix rho
    rho = S / n

    # 3. Eigenvalues
    evals = np.linalg.eigvalsh(rho)
    evals = np.clip(evals, 1e-12, None)
    evals = evals / np.sum(evals) # Ensure Tr(rho) = 1

    # 4. von Neumann Entropy
    vn_entropy = -np.sum(evals * np.log(evals))

    # 5. Mapping
    P = np.exp(-vn_entropy)

    return float(np.clip(P, 0.0, 1.0))
