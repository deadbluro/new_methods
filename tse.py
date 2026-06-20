#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Topological Spectral Entropy (TSE) - Full 10-Model Evaluator
============================================================
Evaluates TSE locally on embeddings/combined_data.parquet across all 10 models.
Outputs: AUROC, ECE, Brier, PRR, and runtime per model.
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
EMB_PATH = os.path.join('embeddings', 'response_embeddings.npy')
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
OUT_CSV = "tse_results_per_model.csv"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def map_label(val):
    if val is None: return None
    s = str(val).strip().lower()
    if s in ['factual', 'true', 'correct', '1']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
    return None

def compute_tse_raw(emb_slice):
    """Compute TSE signal S = ln(Z(t)) * (1 - median(W_off)) for a single prompt."""
    n = len(emb_slice)
    if n < 2: return 0.0
    try:
        # Step 1: Geometric Similarity Graph W = exp(-||e_i - e_j||^2)
        dists_sq = np.sum((emb_slice[:, np.newaxis, :] - emb_slice[np.newaxis, :, :])**2, axis=-1)
        W = np.exp(-dists_sq)
        np.fill_diagonal(W, 1.0)

        # Step 2: Normalized Laplacian L = I - D^{-1/2} W D^{-1/2}
        D = W.sum(axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-9))
        L = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt

        # Step 3: Partition Function Z(t) with t = n (ensemble size)
        t = n
        eigs = np.linalg.eigvalsh(L)  # Spectrum in [0, 2]
        Z = np.sum(np.exp(-t * eigs))

        # Step 4: Topological Spectral Entropy Signal
        off_diag = W[~np.eye(n, dtype=bool)]
        median_sim = np.median(off_diag) if len(off_diag) > 0 else 0.0
        S = np.log(Z + 1e-9) * (1.0 - median_sim)
        return S
    except Exception:
        return 0.0

def compute_metrics(probs, labels):
    probs = np.array(probs, dtype=float)
    labels = np.array(labels, dtype=int)
    if len(labels) == 0: return {'auroc': 0.5, 'ece': 0.5, 'brier': 0.25, 'prr': 0.0}

    # Min-max normalization
    if np.max(probs) > np.min(probs):
        probs = (probs - np.min(probs)) / (np.max(probs) - np.min(probs) + 1e-9)
    else:
        probs = np.ones_like(probs) * 0.5

    if len(np.unique(labels)) < 2:
        return {'auroc': 0.5, 'ece': 0.5, 'brier': 0.25, 'prr': 0.0}

    auroc = roc_auc_score(labels, probs)

    # ECE (10 bins)
    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < 9 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)

    brier = brier_score_loss(labels, probs)

    # PRR (up to 50% rejection)
    idx = np.argsort(1 - probs)[::-1]
    sorted_l = labels[idx]
    rr = np.linspace(0, 0.5, 100)
    a_m = auc(rr, [np.mean(sorted_l[int(r*len(labels)):]) if int(r*len(labels)) < len(labels) else 1.0 for r in rr])
    a_r = auc(rr, [np.mean(labels)] * 100)
    a_o = auc(rr, [np.mean(labels[np.argsort(labels)][int(r*len(labels)):]) if int(r*len(labels)) < len(labels) else 1.0 for r in rr])
    prr = (a_m - a_r) / (a_o - a_r + 1e-9)

    return {'auroc': round(auroc, 4), 'ece': round(ece, 4), 'brier': round(brier, 4), 'prr': round(prr, 4)}

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("🚀 Starting TSE evaluation on all 10 models...")
    if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
        print(f"❌ Missing files. Expected:\n   {EMB_PATH}\n   {META_PATH}")
        return

    emb_all = np.load(EMB_PATH, mmap_mode='r')  # (3320, 10, 384)
    meta = pd.read_parquet(META_PATH)
    meta['label'] = meta['difficulty_type'].apply(map_label)
    valid_mask = meta['label'].notna()
    eval_meta = meta[valid_mask].reset_index(drop=True)

    print(f"📊 Loaded embeddings: {emb_all.shape}. Labeled prompts for eval: {len(eval_meta)}")

    results = []
    for model_name in eval_meta['model_name'].unique():
        print(f"\n📦 Processing: {model_name}...")
        model_mask = eval_meta['model_name'] == model_name
        model_data = eval_meta[model_mask].reset_index(drop=True)
        orig_indices = eval_meta[model_mask].index.tolist()

        raw_scores = []
        labels = []
        t0 = time.time()

        for idx in range(len(model_data)):
            orig_idx = orig_indices[idx]
            emb_slice = np.asarray(emb_all[orig_idx], dtype=float)
            if len(emb_slice) < 2:
                raw_scores.append(0.0)
            else:
                raw_scores.append(compute_tse_raw(emb_slice))
            labels.append(int(model_data.loc[idx, 'label']))

        # Normalize to [0, 1] per model
        raw_scores = np.array(raw_scores)
        if np.max(raw_scores) > np.min(raw_scores):
            probs = (raw_scores - np.min(raw_scores)) / (np.max(raw_scores) - np.min(raw_scores) + 1e-9)
        else:
            probs = np.ones_like(raw_scores) * 0.5

        metrics = compute_metrics(probs, labels)
        runtime = (time.time() - t0) / max(1, len(labels))
        metrics['runtime'] = round(runtime, 4)
        metrics['model'] = model_name
        metrics['n'] = len(labels)
        results.append(metrics)
        print(f"  ✅ {model_name}: AUROC={metrics['auroc']:.4f}, ECE={metrics['ece']:.4f}, PRR={metrics['prr']:.4f}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n💾 Results saved to {OUT_CSV}")
    print("\n📊 TSE Summary Table:")
    print(out_df.to_string(index=False))

if __name__ == '__main__':
    main()