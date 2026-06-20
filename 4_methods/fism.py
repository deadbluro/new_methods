import numpy as np
import pandas as pd
import json
import os
import time
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap
from sentence_transformers import SentenceTransformer
import torch

# Global embedding model for FISM
_EMB_MODEL = None

def _get_emb_model():
    global _EMB_MODEL
    if _EMB_MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _EMB_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    return _EMB_MODEL

def predict_factuality_fism(responses: list) -> float:
    n = len(responses)
    if n < 2: return 1.0

    # 1. Embeddings (internal to match signature)
    model = _get_emb_model()
    embeddings = model.encode(responses, convert_to_numpy=True)

    # 2. Similarity Matrix
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    E = embeddings / np.where(norms > 1e-12, norms, 1.0)
    S = np.clip(E @ E.T, -1.0, 1.0)

    m = len(embeddings)
    # 3. Global Mean Semantic Similarity
    off_diag = S[~np.eye(m, dtype=bool)]
    mu_s = np.mean(off_diag)

    # 4. Sequential Semantic Drift
    drift = []
    for i in range(m - 1):
        drift.append(S[i, i+1])
    mu_d = np.mean(drift)

    # FISM Signal
    P_raw = (mu_s + mu_d) / 2.0

    # Calibration
    P_base = (P_raw + 1.0) / 2.0
    P = (P_base / np.e) + (1.0 / np.pi)

    return float(np.clip(P, 0.0, 1.0))

def compute_auroc_ci(probs, labels):
    try:
        def boot_auroc(p, l):
            return roc_auc_score(l, p)
        res = bootstrap((probs, labels), boot_auroc, paired=True, n_resamples=1000, random_state=42, method='percentile')
        return [res.confidence_interval.low, res.confidence_interval.high]
    except:
        return [roc_auc_score(labels, probs)] * 2

def compute_prr(probs, labels, frac=0.5):
    n = len(labels)
    rr = np.linspace(0, frac, 100)
    def acc(sl, r):
        cut = int(r * n)
        rem = sl[cut:]
        return float(rem.mean()) if len(rem) > 0 else 1.0
    model_l = labels[np.argsort(probs)]
    oracle_l = labels[np.argsort(labels)]
    a_m = auc(rr, [acc(model_l, r) for r in rr])
    a_r = auc(rr, [labels.mean()] * len(rr))
    a_o = auc(rr, [acc(oracle_l, r) for r in rr])
    d = a_o - a_r
    return float((a_m - a_r) / (d + 1e-9)) if d > 1e-9 else 0.0

def main():
    target_model = "mistral_7b"
    meta_path = "embeddings/combined_data.parquet"

    df = pd.read_parquet(meta_path)
    def map_label(val):
        s = str(val).lower()
        if s in ['factual', 'true', 'correct', '1']: return 1
        if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
        return None
    df['label'] = df['difficulty_type'].apply(map_label)
    m_df = df[(df['model_name'] == target_model) & (df['label'].notna())].copy()

    def parse_responses(val):
        if isinstance(val, (list, np.ndarray)): return [str(x) for x in val]
        if isinstance(val, str):
            if val.startswith('['):
                try: return [str(x) for x in json.loads(val)]
                except: pass
            return [val]
        return []

    m_df['responses'] = m_df['response_text'].apply(parse_responses)

    # Pre-warm the embedding model
    _get_emb_model()

    probs = []
    runtimes = []
    print(f"Processing {len(m_df)} prompts...")
    for _, row in m_df.iterrows():
        t0 = time.time()
        probs.append(predict_factuality_fism(row['responses']))
        runtimes.append(time.time() - t0)

    probs = np.array(probs)
    labels = m_df['label'].values.astype(int)

    auroc = roc_auc_score(labels, probs)
    auroc_ci = compute_auroc_ci(probs, labels)
    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < 9 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)

    brier = brier_score_loss(labels, probs)
    prr = compute_prr(probs, labels)

    metrics = {
        "auroc": auroc,
        "auroc_ci": auroc_ci,
        "ece": ece,
        "brier": brier,
        "prr": prr,
        "runtime_per_prompt": np.mean(runtimes)
    }

    print(f"Results for {target_model}:")
    print(json.dumps(metrics, indent=2))

    with open("4_methods/fism_results.json", "w") as f:
        json.dump(metrics, f)

if __name__ == "__main__":
    main()
