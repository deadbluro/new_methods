#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Algorithmic Spectral Expansion (ASE) - Full 10-Model Evaluator
===============================================================
Evaluates ASE locally on combined_data.parquet across all 10 models.
Outputs: AUROC, ECE, Brier, PRR, and runtime per model.
"""
import os, time, zlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
OUT_CSV = "ase_all_models_results.csv"
MAX_RESP = 10  # As per ASE definition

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
    """Map difficulty_type to binary label (1=factual, 0=adversarial, None=skip)."""
    if val is None: return None
    s = str(val).strip().lower()
    if pd.isna(s): return None
    if s in ['factual', 'true', 'correct', '1']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
    return None

def predict_factuality_ase(responses: list) -> float:
    """
    Algorithmic Spectral Expansion (ASE)
    Target Architecture: MoE and Dense RLHF
    """
    n = len(responses)
    if n < 2: return 0.0  # ASE requires an ensemble

    try:
        # Pre-compute compression lengths Z(r) and byte lengths |r|
        z_lengths = []
        byte_lengths = []
        for r in responses:
            b_str = r.encode('utf-8')
            z_lengths.append(len(zlib.compress(b_str)))
            byte_lengths.append(len(b_str))

        # Step 1: Algorithmic Distance Matrix & Similarity Matrix W
        W = np.zeros((n, n))
        for i in range(n):
            W[i, i] = 1.0  # Max similarity with self
            for j in range(i + 1, n):
                # NCD formula
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                denom = max(z_lengths[i], z_lengths[j])
                if denom == 0:
                    ncd = 0.0
                else:
                    ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / denom

                sim = max(0.0, 1.0 - ncd)
                W[i, j] = W[j, i] = sim

        # Step 2: Spectral Entropy (SE)
        # SVD of W to get singular values sigma_i
        s = np.linalg.svd(W, compute_uv=False)
        sum_s = np.sum(s)
        if sum_s == 0: return 0.0

        p = s / sum_s
        # Avoid log(0)
        p_safe = np.where(p > 0, p, 1e-9)
        entropy_val = -np.sum(p_safe * np.log(p_safe))
        SE = entropy_val / np.log(n)

        # Step 3: Informational Sophistication (Volume)
        zetas = []
        eps = 1e-9
        for i in range(n):
            # Z(r_i) / (|r_i| + eps) * ln(Z(r_i) + 1)
            term1 = z_lengths[i] / (byte_lengths[i] + eps)
            term2 = np.log(z_lengths[i] + 1)
            zetas.append(term1 * term2)

        V = np.mean(zetas)
        # Universal context log-scale L_max = ln(2048)
        V_norm = min(1.0, V / np.log(2048))

        # Step 4: Final Probability P = SE * V_norm
        P = SE * V_norm
        return float(np.clip(P, 0.0, 1.0))

    except Exception:
        return 0.0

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
    print("🚀 Starting ASE evaluation on all 10 models...")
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
            probs.append(predict_factuality_ase(row['responses']))

        probs = np.array(probs, dtype=float)
        # Min-max normalization for fair metric comparison
        if np.max(probs) > np.min(probs):
            probs = (probs - np.min(probs)) / (np.max(probs) - np.min(probs) + 1e-9)
        else:
            probs = np.ones_like(probs) * 0.5

        # Compute metrics
        auroc = roc_auc_score(labels, probs)
        ece = compute_ece(probs, labels)
        brier = brier_score_loss(labels, probs)
        prr = compute_prr(probs, labels)
        runtime = (time.time() - t0) / max(1, len(labels))

        print(f"  ✅ AUROC={auroc:.4f} | ECE={ece:.4f} | Brier={brier:.4f} | PRR={prr:.4f}")
        results.append({
            'model': model,
            'auroc': round(auroc, 4),
            'ece': round(ece, 4),
            'brier': round(brier, 4),
            'prr': round(prr, 4),
            'n': len(labels),
            'runtime_per_prompt': round(runtime, 4)
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n💾 Results saved to {OUT_CSV}")
    print("\n📊 ASE Summary Table:")
    print(out_df.to_string(index=False))

if __name__ == '__main__':
    main()