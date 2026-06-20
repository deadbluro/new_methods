import os
import time
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from typing import List

# Import our new methods
from aae import predict_factuality as predict_aae
from src import predict_factuality as predict_src
from arv import predict_factuality as predict_arv
from sca import predict_factuality as predict_sca

# ============================================================================
# CONFIGURATION
# ============================================================================
META_PATH = os.path.join('..', '3_methods_repo', 'embeddings', 'combined_data.parquet')
MAX_RESP = 10
ECE_BINS = 10
PRR_FRAC = 0.50

# ARCHITECTURE MAPPING
ARCH_MAP = {
    'Dense RLHF': {
        'models': ['llama-3.3-70b-versatile', 'mistral_7b'],
        'method': predict_aae,
        'name': 'AAE'
    },
    'MoE': {
        'models': ['llama-4-scout-17b-16e-instruct', 'qwen3.6_27b'],
        'method': predict_src,
        'name': 'SRC'
    },
    'High-Diversity': {
        'models': ['phi-3.5-mini-instruct'],
        'method': predict_arv,
        'name': 'ARV'
    },
    'Dense Base': {
        'models': ['llama-3.1-8b-instant', 'qwen2.5_3b_instruct', 'qwen3_32b'],
        'method': predict_sca,
        'name': 'SCA'
    }
}

# ============================================================================
# UTILS
# ============================================================================
def parse_responses(val) -> list:
    if pd.isna(val): return []
    if isinstance(val, (list, np.ndarray)): return [str(x) for x in val if pd.notna(x)]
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
    if s in ['factual', 'true', 'correct', '1', '1.0']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0', '0.0']: return 0
    return None

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    bins, ece = np.linspace(0, 1, n_bins + 1), 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            ece += np.abs(labels[mask].mean() - probs[mask].mean()) * mask.sum() / len(probs)
    return float(ece)

def compute_prr(probs: np.ndarray, labels: np.ndarray, frac: float = PRR_FRAC) -> float:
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

# ============================================================================
# EVALUATION
# ============================================================================
def main():
    if not os.path.exists(META_PATH):
        print(f"ERROR: {META_PATH} not found.")
        return

    df = pd.read_parquet(META_PATH)
    df['responses'] = df['response_text'].apply(parse_responses).apply(lambda x: x[:MAX_RESP])
    df['label'] = df['difficulty_type'].apply(map_label)

    # Filter for valid data
    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2)].copy()

    all_results = []

    for arch, config in ARCH_MAP.items():
        print(f"\n--- Evaluating Category: {arch} (Method: {config['name']}) ---")
        arch_models = config['models']
        method_func = config['method']

        category_probs = []
        category_labels = []
        category_runtimes = []

        model_metrics = []

        for model in arch_models:
            m_df = valid_df[valid_df['model_name'] == model].copy()
            if m_df.empty:
                print(f"  Warning: No data for model {model}")
                continue

            probs = []
            runtimes = []

            for _, row in m_df.iterrows():
                t0 = time.perf_counter()
                p = method_func(row['responses'])
                runtimes.append(time.perf_counter() - t0)
                probs.append(p)

            probs = np.array(probs)
            labels = m_df['label'].astype(int).values

            # Metrics for this model
            auroc = roc_auc_score(labels, probs)
            ece = compute_ece(probs, labels)
            brier = brier_score_loss(labels, probs)
            prr = compute_prr(probs, labels)
            avg_rt = np.mean(runtimes)

            print(f"  Model: {model:<30} AUROC: {auroc:.4f} | ECE: {ece:.4f} | RT: {avg_rt:.4f}s")

            model_metrics.append({
                'model': model,
                'auroc': auroc,
                'ece': ece,
                'brier': brier,
                'prr': prr,
                'runtime': avg_rt
            })

            category_probs.extend(probs)
            category_labels.extend(labels)
            category_runtimes.extend(runtimes)

        if category_labels:
            # Aggregate Category Metrics
            cat_probs = np.array(category_probs)
            cat_labels = np.array(category_labels)
            cat_auroc = roc_auc_score(cat_labels, cat_probs)
            cat_ece = compute_ece(cat_probs, cat_labels)
            cat_brier = brier_score_loss(cat_labels, cat_probs)
            cat_prr = compute_prr(cat_probs, cat_labels)
            cat_rt = np.mean(category_runtimes)

            print(f"  >> CATEGORY AGGREGATE: AUROC: {cat_auroc:.4f} | ECE: {cat_ece:.4f} | RT: {cat_rt:.4f}s")

            res = {
                "architecture": arch,
                "method": config['name'],
                "models": arch_models,
                "auroc": round(cat_auroc, 4),
                "ece": round(cat_ece, 4),
                "brier": round(cat_brier, 4),
                "prr": round(cat_prr, 4),
                "runtime_per_prompt": round(cat_rt, 4)
            }
            all_results.append(res)

            # Save individual result file
            with open(f"{config['name'].lower()}_results.json", 'w') as f:
                json.dump(res, f, indent=4)

    print("\n" + "="*50)
    print("FINAL SUMMARY")
    print("="*50)
    for res in all_results:
        print(f"{res['architecture']:<15} | {res['method']}: AUROC={res['auroc']:.4f}, ECE={res['ece']:.4f}, RT={res['runtime_per_prompt']:.4f}s")

if __name__ == "__main__":
    main()
