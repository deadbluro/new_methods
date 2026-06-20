import os, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from gic import predict_factuality_gic
from mpss import predict_factuality_mpss
from acr import predict_factuality_acr
from fpk import predict_factuality_fpk

warnings.filterwarnings("ignore")

# Using the paths relative to the repo root
META_PATH = os.path.join('..', 'embeddings', 'combined_data.parquet')
MAX_RESP = 10

def parse_responses(val) -> list:
    if val is None or (isinstance(val, float) and np.isnan(val)): return []
    if isinstance(val, (list, np.ndarray)): return [str(x).strip() for x in val if pd.notna(x) and str(x).strip()]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try: return [str(x).strip() for x in json.loads(val) if pd.notna(x) and str(x).strip()]
            except: pass
        return [val] if val else []
    return []

def map_label(val):
    if val is None: return None
    s = str(val).strip().lower()
    if s in ['factual', 'true', 'correct', '1', '1.0']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0', '0.0']: return 0
    return None

def compute_ece(probs, labels, n_bins=10):
    probs = np.clip(probs, 0.0, 1.0)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < n_bins-1 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)
    return ece

def compute_prr(probs, labels):
    probs = np.clip(probs, 0.0, 1.0)
    idx = np.argsort(probs) # Smallest confidence first (to be rejected)
    sorted_l = labels[idx]
    rr = np.linspace(0, 0.5, 100)
    n = len(labels)

    def acc(sl, r):
        cut = int(r * n)
        rem = sl[cut:]
        return np.mean(rem) if len(rem) > 0 else 1.0

    a_m = auc(rr, [acc(sorted_l, r) for r in rr])
    a_r = auc(rr, [np.mean(labels)] * len(rr))

    oracle_l = labels[np.argsort(labels)] # 0s first
    a_o = auc(rr, [acc(oracle_l, r) for r in rr])

    d = a_o - a_r
    return (a_m - a_r) / (d + 1e-9) if d > 1e-9 else 0.0

ARCH_CATEGORIES = {
    "Dense RLHF": {
        "models": ["llama-3.3-70b-versatile", "mistral_7b"],
        "method_name": "GIC",
        "method_func": predict_factuality_gic,
        "baseline_auroc": 0.6697
    },
    "MoE": {
        "models": ["llama-4-scout-17b-16e-instruct", "qwen3.6_27b"],
        "method_name": "MPSS",
        "method_func": predict_factuality_mpss,
        "baseline_auroc": 0.6419
    },
    "High-Diversity": {
        "models": ["phi-3.5-mini-instruct"],
        "method_name": "ACR",
        "method_func": predict_factuality_acr,
        "baseline_auroc": 0.6036
    },
    "Dense Base": {
        "models": ["llama-3.1-8b-instant", "qwen2.5_3b_instruct", "qwen3_32b"],
        "method_name": "FPK",
        "method_func": predict_factuality_fpk,
        "baseline_auroc": 0.6036
    }
}

def main():
    print("🚀 Starting Empirical Validation of 4 New Methods...")
    if not os.path.exists(META_PATH):
        print(f"Error: {META_PATH} not found.")
        return

    df = pd.read_parquet(META_PATH)
    df['responses'] = df['response_text'].apply(parse_responses).apply(lambda x: x[:MAX_RESP])
    df['label'] = df['difficulty_type'].apply(map_label)

    # Filter for labeled and sufficient responses
    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2)].copy()

    final_results = []

    for cat_name, cat_info in ARCH_CATEGORIES.items():
        print(f"\n📂 Category: {cat_name}")
        models = cat_info['models']
        method_func = cat_info['method_func']
        method_name = cat_info['method_name']
        target_auroc = cat_info['baseline_auroc']

        cat_df = valid_df[valid_df['model_name'].isin(models)]
        if cat_df.empty:
            print(f"  ⚠️ No data for models {models}")
            continue

        all_probs = []
        all_labels = []
        model_metrics = []

        for model in models:
            m_df = cat_df[cat_df['model_name'] == model]
            if m_df.empty: continue

            labels = m_df['label'].astype(int).values
            t0 = time.time()
            probs = np.array([method_func(r) for r in m_df['responses']])
            probs = np.clip(probs, 0.0, 1.0)
            runtime = (time.time() - t0) / len(labels)

            auroc = roc_auc_score(labels, probs)
            ece = compute_ece(probs, labels)
            brier = brier_score_loss(labels, probs)
            prr = compute_prr(probs, labels)

            print(f"  Model: {model:30} | AUROC: {auroc:.4f} | ECE: {ece:.4f} | RT: {runtime:.4f}s")

            model_metrics.append({
                "model": model,
                "auroc": auroc,
                "ece": ece,
                "brier": brier,
                "prr": prr,
                "runtime": runtime
            })

            all_probs.extend(probs)
            all_labels.extend(labels)

        # Aggregate category results
        agg_auroc = roc_auc_score(all_labels, all_probs)
        agg_ece = compute_ece(np.array(all_probs), np.array(all_labels))
        agg_brier = brier_score_loss(all_labels, all_probs)
        agg_prr = compute_prr(np.array(all_probs), np.array(all_labels))
        avg_runtime = np.mean([m['runtime'] for m in model_metrics])

        status = "✅ PASS" if agg_auroc > target_auroc else "❌ FAIL"
        print(f"  -------------------------------------------------------------")
        print(f"  AGGREGATE {method_name:4}: AUROC={agg_auroc:.4f} (Target > {target_auroc:.4f}) | {status}")
        print(f"  ECE={agg_ece:.4f} | PRR={agg_prr:.4f} | Runtime={avg_runtime:.4f}s")

        res_json = {
            "architecture": cat_name,
            "models": models,
            "method": method_name,
            "auroc": round(float(agg_auroc), 4),
            "baseline_target": target_auroc,
            "ece": round(float(agg_ece), 4),
            "brier": round(float(agg_brier), 4),
            "prr": round(float(agg_prr), 4),
            "runtime_per_prompt": round(float(avg_runtime), 4),
            "per_model": model_metrics,
            "status": status
        }
        final_results.append(res_json)

        # Save individual result file as requested
        with open(f"{method_name.lower()}_results.json", "w") as f:
            json.dump(res_json, f, indent=2)

    with open("results.json", "w") as f:
        json.dump(final_results, f, indent=2)
    print("\n✅ All validations complete. Summary saved to results.json")

if __name__ == "__main__":
    main()
