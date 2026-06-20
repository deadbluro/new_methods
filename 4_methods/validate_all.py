import os, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from csr import predict_factuality_csr
from nsc import predict_factuality_nsc
from snc import predict_factuality_snc
from slr import predict_factuality_slr

warnings.filterwarnings("ignore")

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
    if s in ['factual', 'true', 'correct', '1']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0']: return 0
    return None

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

METHODS = {
    "CSR": predict_factuality_csr,
    "NSC": predict_factuality_nsc,
    "SNC": predict_factuality_snc,
    "SLR": predict_factuality_slr
}

ARCH_MAP = {
    "llama-3.1-8b-instant": "Dense Small",
    "llama-3.3-70b-versatile": "Dense Large",
    "llama-4-scout-17b-16e-instruct": "MoE Small",
    "qwen3.6_27b": "MoE Large"
}

TARGET_MAP = {
    "Dense Small": "CSR",
    "Dense Large": "NSC",
    "MoE Small": "SLR",
    "MoE Large": "SNC"
}

def main():
    print("🚀 Final Empirical Validation for 4 Novel Zero-Parameter Methods...")
    df = pd.read_parquet(META_PATH)
    df['responses'] = df['response_text'].apply(parse_responses).apply(lambda x: x[:MAX_RESP])
    df['label'] = df['difficulty_type'].apply(map_label)
    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2)].copy()

    results = []
    for model_id, arch_name in ARCH_MAP.items():
        print(f"\n📦 Architecture: {arch_name} (Model: {model_id})")
        m_df = valid_df[valid_df['model_name'] == model_id]
        labels = m_df['label'].astype(int).values
        target_meth = TARGET_MAP[arch_name]

        for name, func in METHODS.items():
            t0 = time.time()
            probs = np.array([func(r) for r in m_df['responses']])
            auroc = roc_auc_score(labels, probs)
            ece = compute_ece(probs, labels)
            brier = brier_score_loss(labels, probs)
            prr = compute_prr(probs, labels)
            runtime = (time.time() - t0) / len(labels)

            status = " [TARGET]" if name == target_meth else ""
            print(f"  🔹 {name:6}: AUROC={auroc:.4f} | ECE={ece:.4f} | PRR={prr:.4f}{status}")
            results.append({
                "model": model_id,
                "architecture": arch_name,
                "method": name,
                "auroc": round(auroc, 4),
                "ece": round(ece, 4),
                "brier": round(brier, 4),
                "prr": round(prr, 4),
                "runtime_per_prompt": round(runtime, 4)
            })

    with open("new_method_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✅ Results saved to 4_methods/new_method_results.json")

if __name__ == "__main__":
    main()
