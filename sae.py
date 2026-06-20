#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spectral Algorithmic Expansion (SAE) - Full 10-Model Evaluation
================================================================
Evaluates SAE locally on combined_data.parquet across all 10 models.
Outputs: AUROC, ECE, Brier, PRR, and runtime per model.
"""
import os, json, time, zlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
OUT_CSV = "sae_all_models_results.csv"
MAX_RESP = 10

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def parse_responses(val) -> list:
    """Safely parse response_text from JSON strings or numpy arrays."""
    if pd.isna(val): return []
    if isinstance(val, np.ndarray): return [str(x) for x in val if pd.notna(x)]
    if isinstance(val, list): return [str(x) for x in val if pd.notna(x)]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try: return [str(x) for x in json.loads(val) if pd.notna(x)]
            except: return [val]
        return [val]
    return []

def map_label(val):
    """Map difficulty_type to binary label."""
    if val is None: return None
    s = str(val).strip().lower()
    if pd.isna(s): return None
    if s in ['factual', 'true', 'correct', '1']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
    return None

def predict_factuality_sae(responses: list) -> float:
    """
    Spectral Algorithmic Expansion (SAE)
    Measures effective rank of NCD similarity matrix.
    """
    n = len(responses)
    if n < 2: return 1.0

    try:
        # 1. Compute Compression lengths
        z_lengths = [len(zlib.compress(r.encode('utf-8'))) for r in responses]

        # 2. Compute Similarity Matrix W = 1 - NCD
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                denom = max(z_lengths[i], z_lengths[j])
                if denom == 0:
                    ncd = 0.0
                else:
                    ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / denom

                sim = max(0.0, 1.0 - ncd)
                W[i, j] = W[j, i] = sim

        # 3. Spectral Effective Rank
        s = np.linalg.svd(W, compute_uv=False)
        if len(s) == 0 or np.max(s) == 0:
            return 0.0

        # L1/L2 ratio of singular values
        stable_rank = (np.sum(s)**2) / np.sum(s**2)

        # 4. Normalize to [0, 1]
        P = (stable_rank - 1) / (n - 1)
        return float(np.clip(P, 0.0, 1.0))
    except Exception:
        return 0.5

def compute_ece(probs, labels, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < n_bins-1 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)
    return ece

def compute_prr(probs, labels):
    idx = np.argsort(1 - probs)[::-1]
    sorted_l = labels[idx]
    rr = np.linspace(0, 0.5, 100)
    a_m = auc(rr, [np.mean(sorted_l[int(r*len(labels)):]) if int(r*len(labels)) < len(labels) else 1.0 for r in rr])
    a_r = auc(rr, [np.mean(labels)] * 100)
    a_o = auc(rr, [np.mean(labels[np.argsort(labels)][int(r*len(labels)):]) if int(r*len(labels)) < len(labels) else 1.0 for r in rr])
    return (a_m - a_r) / (a_o - a_r + 1e-9)

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("🚀 Starting SAE evaluation on all 10 models...")
    if not os.path.exists(META_PATH):
        print(f"❌ File not found: {META_PATH}")
        print("Ensure 'embeddings/combined_data.parquet' exists in the script's directory.")
        return

    df = pd.read_parquet(META_PATH)
    df['responses'] = df['response_text'].apply(parse_responses)
    df['responses'] = df['responses'].apply(lambda x: x[:MAX_RESP])
    df['label'] = df['difficulty_type'].apply(map_label)

    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2)].copy()
    print(f"📊 Total valid labeled prompts: {len(valid_df)}")

    results = []
    models = valid_df['model_name'].unique()

    for model in models:
        print(f"\n📦 Processing: {model}...")
        model_data = valid_df[valid_df['model_name'] == model].copy()
        labels = model_data['label'].astype(int).values
        probs = []
        t0 = time.time()

        for _, row in model_data.iterrows():
            probs.append(predict_factuality_sae(row['responses']))

        probs = np.array(probs, dtype=float)
        # Min-max normalization for fair metric comparison
        if np.max(probs) > np.min(probs):
            probs = (probs - np.min(probs)) / (np.max(probs) - np.min(probs) + 1e-9)
        else:
            probs = np.ones_like(probs) * 0.5

        # Metrics
        auroc = roc_auc_score(labels, probs)
        try:
            res = bootstrap((probs, labels), lambda p, l: roc_auc_score(l, p),
                           paired=True, n_resamples=1000, random_state=42, method='percentile')
            ci_low, ci_high = res.confidence_interval.low, res.confidence_interval.high
        except:
            ci_low, ci_high = auroc, auroc

        ece = compute_ece(probs, labels)
        brier = brier_score_loss(labels, probs)
        prr = compute_prr(probs, labels)
        runtime = (time.time() - t0) / max(1, len(labels))

        print(f"  ✅ AUROC={auroc:.4f} [{ci_low:.4f}, {ci_high:.4f}] | ECE={ece:.4f} | Brier={brier:.4f} | PRR={prr:.4f}")
        results.append({
            'model': model,
            'auroc': round(auroc, 4),
            'auroc_ci_low': round(ci_low, 4),
            'auroc_ci_high': round(ci_high, 4),
            'ece': round(ece, 4),
            'brier': round(brier, 4),
            'prr': round(prr, 4),
            'n': len(labels),
            'runtime_per_prompt': round(runtime, 4)
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n💾 Results saved to {OUT_CSV}")
    print("\n📊 SAE Summary Table:")
    print(out_df.to_string(index=False))

if __name__ == '__main__':
    main()