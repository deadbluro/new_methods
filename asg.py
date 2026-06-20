#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Algorithmic Spectral Gap (ASG) - Full 10-Model Evaluation
=========================================================
Evaluates ASG locally on combined_data.parquet across all 10 models.
Outputs: AUROC, ECE, Brier, PRR, and runtime per model.
"""
import os, json, time
import numpy as np
import pandas as pd
import zlib
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
OUT_CSV = "asg_all_models_results.csv"
MAX_RESP = 10

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def parse_responses(val) -> list:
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
    if val is None: return None
    s = str(val).strip().lower()
    if pd.isna(s): return None
    if s in ['factual', 'true', 'correct', '1']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
    return None

def predict_factuality_asg(responses: list) -> float:
    """Algorithmic Spectral Gap (ASG) - Target: Dense RLHF / MoE"""
    n = len(responses)
    if n <= 1: return 1.0
    try:
        # 1. Pairwise Algorithmic Distance (NCD)
        dists = np.zeros((n, n))
        for i in range(n):
            b1 = responses[i].encode('utf-8')
            c1 = len(zlib.compress(b1))
            dists[i, i] = 0.0
            for j in range(i + 1, n):
                b2 = responses[j].encode('utf-8')
                c2 = len(zlib.compress(b2))
                c12 = len(zlib.compress(b1 + b2))
                ncd = (c12 - min(c1, c2)) / max(c1, c2)
                dists[i, j] = dists[j, i] = ncd

        avg_d = np.mean(dists[np.triu_indices(n, 1)]) if n > 1 else 1.0

        # 2. Self-scaling heat kernel
        W = np.exp(-dists / (avg_d + 1e-9))
        np.fill_diagonal(W, 1.0)

        # 3. Spectral Gap Analysis
        eigs = np.linalg.eigvalsh(W)
        eigs = np.sort(eigs)[::-1]
        gap = (eigs[0] - eigs[1]) / n
        return float(np.clip(gap, 0.0, 1.0))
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
    print("🚀 Starting ASG evaluation on all 10 models...")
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
            probs.append(predict_factuality_asg(row['responses']))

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
    print("\n📊 ASG Summary Table:")
    print(out_df.to_string(index=False))

if __name__ == '__main__':
    main()