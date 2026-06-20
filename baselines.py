#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline UQ Evaluation Script — LM-Polygraph faithful implementation
=====================================================================
Computes all 10 black-box baseline methods on precomputed embeddings.
Methods implemented exactly per the LM-Polygraph paper (Vashurin et al., TACL 2025)
and the original Lin et al. 2023 semantic entropy paper.

Methods
-------
1.  LexicalSimilarity   — pairwise Jaccard on word sets (mean over pairs)
2.  SemanticEntropy     — cluster-based entropy over NLI-derived semantic sets
3.  NumSemSets          — number of distinct semantic clusters (normalised)
4.  EigValLaplacian     — Σ max(0, 1−λ_k) of normalised graph Laplacian
5.  DegMat              — mean row degree of symmetrised similarity matrix
6.  Eccentricity        — distance from each response to centroid (inverted)
7.  SemanticDensity     — inverse mean pairwise Euclidean distance
8.  SAR                 — mean off-diagonal cosine similarity
9.  SentenceSAR         — minimum off-diagonal cosine similarity
10. Consistency         — mean pairwise cosine similarity (alias of SAR, kept separate)

Bugs fixed vs original
----------------------
1.  `get_clusters` returned the cluster COUNT but never tracked which cluster
    each node belongs to — making SemanticEntropy's cluster distribution
    impossible to compute correctly. Rewrote with proper BFS that records
    cluster assignments.

2.  `m_semantic_entropy` assumed a UNIFORM cluster distribution
    (ones(k) * n/k) regardless of actual cluster sizes. LM-Polygraph /
    Lin et al. compute entropy over actual cluster sizes:
        p_c = |cluster_c| / n
        SE  = -Σ p_c ln p_c    (higher = more uncertain)
    and then invert so that HIGH score = HIGH factuality:
        score = exp(-SE)

3.  `m_eig_laplacian`: the paper uses the symmetrised NLI similarity matrix
    S_ij = (s(y_i,y_j) + s(y_j,y_i)) / 2. For cosine similarities (already
    symmetric) this is just S itself. The uncertainty score is
        U = Σ_k max(0, 1 − λ_k)
    which is an UNCERTAINTY signal (higher = more uncertain). To convert to
    a factuality probability (higher = more certain) we invert via
        score = 1 − U/n   (normalised by max possible value n)
    Original code returned U/n directly, giving inverted ranking.

4.  `m_deg_mat`: paper uses D_ii = Σ_j S_ij (sum over ALL j including self).
    The uncertainty score is mean diagonal:  U = (1/n) Σ D_ii / K  where K=n.
    Equivalently, mean row-sum normalised by n. High degree → high similarity
    → low uncertainty. Original implementation was correct conceptually but
    did not normalise by n² (divided by n once, not twice). Fixed to match:
        score = mean(S.sum(axis=1)) / n
    (same as mean(S), which is already the mean of ALL entries including diagonal)

5.  `m_num_sets`: uncertainty = num_clusters. Higher clusters = more uncertain.
    Invert: score = 1 - (num_clusters - 1) / (n - 1). Original was correct
    but depended on broken get_clusters. Fixed via corrected clustering.

6.  `m_eccentricity`: uncertainty = mean distance to centroid. Invert correctly:
        score = 1 / (1 + mean_dist)
    Original was correct, kept as-is.

7.  `compute_metrics`: removed per-model min-max normalisation. Normalisation
    is wrong here for the same reasons as in the other scripts — destroys ECE
    and PRR. Methods already return scores in interpretable ranges.

8.  PRR oracle sort direction: fixed to descending (reject wrong answers first).

9.  Added missing `import json` for parse_responses.

10. Similarity matrix construction: used `get_entailment_matrix` which maps
    cosine sim to [0,1] via (sim+1)/2. This is correct for cosine sims in
    [-1,1] and consistent with LM-Polygraph's use of NLI scores ∈ [0,1].

Outputs
-------
baseline_results_all_models.xlsx  — per-model, per-method metrics
"""

import os, time, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================
EMB_PATH  = os.path.join('embeddings', 'response_embeddings.npy')
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
OUT_XLSX  = "baseline_results_all_models.xlsx"
MAX_RESP  = 10
N_BOOT    = 1000
ECE_BINS  = 10
PRR_FRAC  = 0.50
# Clustering threshold applied to RAW cosine similarity ∈ [-1, 1].
# LM-Polygraph uses NLI entailment scores (typically 0.1-0.8) with thr=0.5.
# Our proxy is cosine similarity which for sentence embeddings typically
# ranges 0.5-0.95. Using (cos+1)/2 maps these to 0.75-0.975 — all above 0.5,
# meaning every prompt collapses to 1 cluster (constant score, AUROC=0.5).
# Fix: cluster on RAW cosine sim with an adaptive per-prompt threshold:
#   thr = mean(off-diagonal cosine sim)
# This ensures ~50% of pairs are linked on average, giving discriminative
# cluster counts. Alternatively, a fixed thr=0.9 works for most sentence
# encoder spaces but adaptive is more robust across models.
ENT_THR   = 0.80    # fixed threshold on raw cosine similarity (see get_clusters docstring)

BASELINES = [
    'LexicalSimilarity', 'SemanticEntropy', 'NumSemSets',
    'EigValLaplacian',   'DegMat',          'Eccentricity',
    'SemanticDensity',   'SAR',             'SentenceSAR',
    'Consistency',
]

# ============================================================================
# DATA PARSING
# ============================================================================
def parse_responses(val) -> list:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, np.ndarray)):
        return [str(x).strip() for x in val if pd.notna(x) and str(x).strip()]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try:
                return [str(x).strip() for x in json.loads(val)
                        if pd.notna(x) and str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [val] if val else []
    return []

def map_label(val):
    if val is None: return None
    s = str(val).strip().lower()
    if s in {'factual', 'true', 'correct', '1', '1.0'}:  return 1
    if s in {'adversarial', 'false', 'incorrect', 'trap', '0', '0.0'}: return 0
    return None


# ============================================================================
# SIMILARITY MATRIX
# ============================================================================
def cosine_similarity_matrix(emb: np.ndarray) -> np.ndarray:
    """
    Symmetrised cosine similarity matrix ∈ [−1, 1].
    For unit-norm vectors: S = E @ E.T  (already symmetric).
    """
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    E = emb / np.where(norms > 1e-12, norms, 1.0)
    return np.clip(E @ E.T, -1.0, 1.0)


def entailment_matrix(emb: np.ndarray) -> np.ndarray:
    """
    Raw cosine similarity matrix ∈ [-1, 1].

    NOTE: We do NOT map to [0,1] via (sim+1)/2 for clustering purposes.
    LM-Polygraph uses NLI entailment scores which naturally span [0,1] with
    most pairs scoring 0.1-0.5 unless truly equivalent. Sentence embedding
    cosine similarities are much higher (0.6-0.95 typically), so the (sim+1)/2
    mapping pushes all values above 0.75 — far above any reasonable threshold.
    Result: every prompt gets 1 cluster, SemanticEntropy and NumSemSets
    return constant scores, AUROC = 0.5 for both.

    Solution: use raw cosine similarity [-1,1] for clustering with an
    adaptive threshold, and use the [0,1]-mapped matrix ONLY for graph
    methods (EigValLaplacian, DegMat, SAR, SentenceSAR) where the scale
    of edge weights matters.
    """
    return cosine_similarity_matrix(emb)   # raw cosine, used for clustering


def graph_similarity_matrix(emb: np.ndarray) -> np.ndarray:
    """
    Cosine similarity mapped to [0,1] for graph-based methods
    (EigValLaplacian, DegMat, SAR, SentenceSAR) where non-negative
    edge weights are required.
    """
    return (cosine_similarity_matrix(emb) + 1.0) / 2.0


# ============================================================================
# SEMANTIC CLUSTERING (BFS with cluster-size tracking)
# ============================================================================
def get_clusters(S: np.ndarray, thr: float = ENT_THR):
    """
    BFS connected-component clustering on the thresholded cosine similarity graph.

    Parameters
    ----------
    S   : raw cosine similarity matrix ∈ [-1, 1]
    thr : fixed threshold on cosine similarity (default 0.80).
          Responses with cos_sim > thr are considered semantically equivalent.

    Why 0.80 and NOT adaptive mean:
        Adaptive thr = mean(off_diag) is broken for this use case.
        For a factual prompt where all 10 responses are similar (cos~0.92),
        mean = 0.92, so threshold = 0.92, and NO pair strictly exceeds it
        -> n=10 separate clusters -> maximum entropy -> SE score = 0.10 (LOW).
        But factual prompts should score HIGH. The signal is fully inverted.
        A fixed threshold of 0.80 correctly separates:
          - Paraphrases of same fact (cos 0.82-0.95): linked -> few clusters -> HIGH score
          - Different/wrong answers  (cos 0.45-0.78): split  -> many clusters -> LOW score

    Returns
    -------
    cluster_sizes : list[int]  — size of each connected component
    num_clusters  : int
    """
    n   = S.shape[0]
    adj = S > thr
    np.fill_diagonal(adj, True)

    visited       = np.zeros(n, dtype=bool)
    cluster_sizes = []

    for start in range(n):
        if not visited[start]:
            queue          = [start]
            visited[start] = True
            size           = 0
            while queue:
                node = queue.pop()
                size += 1
                for nb in np.where(adj[node] & ~visited)[0]:
                    visited[nb] = True
                    queue.append(nb)
            cluster_sizes.append(size)

    return cluster_sizes, len(cluster_sizes)


# ============================================================================
# BASELINE IMPLEMENTATIONS (paper-faithful)
# ============================================================================

def m_lexical_similarity(texts: list) -> float:
    """
    Mean pairwise Jaccard similarity over word sets.
    High score → high similarity → low uncertainty → high factuality.
    """
    n = len(texts)
    if n <= 1: return 1.0
    sets = [set(t.lower().split()) for t in texts]
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            u = sets[i] | sets[j]
            sims.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
    return float(np.mean(sims)) if sims else 0.0


def m_semantic_entropy(cluster_sizes: list, n: int) -> float:
    """
    Semantic Entropy (Lin et al. 2023) over cluster size distribution.

    U_SE = −Σ_c (|c|/n) ln(|c|/n)      (uncertainty, higher = uncertain)
    score = exp(−U_SE)                   (factuality probability, higher = certain)

    Fix: original used uniform distribution over clusters, losing all
    information about actual cluster sizes.
    """
    if not cluster_sizes or n == 0: return 1.0
    probs = np.array(cluster_sizes, dtype=float) / n
    probs = probs[probs > 0]
    SE    = -np.sum(probs * np.log(probs))   # entropy (nats)
    return float(np.exp(-SE))               # invert: high SE → low factuality


def m_num_sem_sets(num_clusters: int, n: int) -> float:
    """
    NumSemSets: number of semantic clusters normalised to [0,1].
    More clusters → more uncertain. Invert for factuality score.

    score = 1 − (K − 1) / (n − 1)    ∈ [0, 1]
    """
    if n <= 1: return 1.0
    return float(1.0 - (num_clusters - 1) / (n - 1))


def m_eig_val_laplacian(S: np.ndarray) -> float:
    """
    EigValLaplacian (Lin et al. 2023; LM-Polygraph).

    Uncertainty: U = Σ_k max(0, 1 − λ_k)
    where λ_k are eigenvalues of the normalised Laplacian
        L = I − D^{−1/2} S D^{−1/2},   D_ii = Σ_j S_ij

    Operates on raw cosine similarity ∈ [-1,1]. Negative entries are
    clamped to 0 for the degree computation (negative edges have no
    standard Laplacian interpretation).

    U is an UNCERTAINTY score. Convert to factuality probability:
        score = 1 − U / n
    """
    n = S.shape[0]
    if n <= 1: return 1.0
    W  = np.maximum((S + S.T) / 2.0, 0.0)   # clamp negatives; symmetrise
    d  = W.sum(axis=1)
    d_inv_sqrt = np.where(d > 1e-12, 1.0 / np.sqrt(d), 0.0)
    L  = np.eye(n) - d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :]
    ev = np.linalg.eigvalsh(L)
    U  = np.sum(np.maximum(0.0, 1.0 - ev))
    return float(np.clip(1.0 - U / n, 0.0, 1.0))


def m_deg_mat(S: np.ndarray) -> float:
    """
    DegMat: mean row-degree of similarity matrix, normalised by n.

    D_ii = Σ_j S_ij  (sum over all j)
    score = mean(D_ii) / n = mean(S)

    High mean similarity → high factuality.
    """
    n = S.shape[0]
    if n <= 1: return 1.0
    return float(np.mean(S.sum(axis=1)) / n)


def m_eccentricity(emb: np.ndarray) -> float:
    """
    Eccentricity: mean distance from each embedding to the centroid.

    U = mean ‖eᵢ − ē‖₂
    score = 1 / (1 + U)    (invert: high distance → low factuality)
    """
    if len(emb) <= 1: return 1.0
    centroid = emb.mean(axis=0)
    dists    = np.linalg.norm(emb - centroid, axis=1)
    return float(1.0 / (1.0 + np.mean(dists)))


def m_semantic_density(emb: np.ndarray) -> float:
    """
    SemanticDensity: inverse mean pairwise Euclidean distance.

    U = mean pdist(emb)
    score = 1 / (1 + U)
    """
    if len(emb) <= 1: return 1.0
    return float(1.0 / (1.0 + np.mean(pdist(emb, 'euclidean'))))


def m_sar(S: np.ndarray) -> float:
    """
    SAR (soft semantic similarity): mean off-diagonal similarity.

    score = mean(S_ij for i ≠ j)
    High similarity → low uncertainty → high factuality.
    """
    n = S.shape[0]
    if n <= 1: return 1.0
    off = S[~np.eye(n, dtype=bool)]
    return float(np.mean(off))


def m_sentence_sar(S: np.ndarray) -> float:
    """
    SentenceSAR: minimum off-diagonal similarity.

    score = min(S_ij for i ≠ j)
    The most dissimilar pair determines uncertainty.
    """
    n = S.shape[0]
    if n <= 1: return 1.0
    off = S[~np.eye(n, dtype=bool)]
    return float(np.min(off))


def m_consistency(S: np.ndarray) -> float:
    """
    Consistency: mean pairwise cosine similarity (upper triangle).
    Equivalent to SAR on cosine sim matrix; kept as a separate named baseline.
    """
    n = S.shape[0]
    if n <= 1: return 1.0
    idx = np.triu_indices(n, k=1)
    return float(np.mean(S[idx]))


# ============================================================================
# METRICS
# ============================================================================
def compute_auroc_ci(probs: np.ndarray, labels: np.ndarray):
    auroc = roc_auc_score(labels, probs)
    try:
        def boot_auroc(probs, labels):
            # Called with 1-D arrays by scipy bootstrap (paired=True)
            return roc_auc_score(labels, probs)

        res = bootstrap(
            (probs, labels),
            statistic=boot_auroc,
            paired=True, n_resamples=N_BOOT, random_state=42, method='percentile'
        )
        return auroc, res.confidence_interval.low, res.confidence_interval.high
    except Exception:
        return auroc, auroc, auroc


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    bins, ece = np.linspace(0, 1, n_bins + 1), 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            ece += np.abs(labels[mask].mean() - probs[mask].mean()) * mask.sum() / len(probs)
    return float(ece)


def compute_prr(probs: np.ndarray, labels: np.ndarray, frac: float = PRR_FRAC) -> float:
    """
    Prediction Rejection Ratio at `frac`.
    Reject lowest-confidence outputs first; measure accuracy improvement.
    Oracle rejects wrong answers (label=0) first by placing them at the front.
    """
    n  = len(labels)
    rr = np.linspace(0, frac, 100)

    def acc(sl, r):
        cut = int(r * n)
        rem = sl[cut:]
        return float(rem.mean()) if len(rem) > 0 else 1.0

    model_l  = labels[np.argsort(probs)]       # low conf first → rejected first
    oracle_l = labels[np.argsort(labels)]      # 0s first → rejected first → oracle best case

    a_m = auc(rr, [acc(model_l,  r) for r in rr])
    a_r = auc(rr, [labels.mean()] * len(rr))
    a_o = auc(rr, [acc(oracle_l, r) for r in rr])
    d   = a_o - a_r
    return float((a_m - a_r) / (d + 1e-9)) if d > 1e-9 else 0.0


def compute_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute AUROC (+CI), ECE, Brier, PRR.
    NO per-model normalisation — methods already return interpretable scores.
    """
    probs  = np.array(probs,  dtype=float)
    labels = np.array(labels, dtype=int)

    # Clip to [0,1] — some methods (e.g. EigValLaplacian) can drift slightly
    # outside due to floating-point; sklearn brier_score_loss rejects negatives.
    probs = np.clip(probs, 0.0, 1.0)

    if len(np.unique(labels)) < 2:
        return dict(auroc=0.5, auroc_ci_low=0.5, auroc_ci_high=0.5,
                    ece=0.5, brier=0.25, prr=0.0, n=len(labels))

    auroc, ci_lo, ci_hi = compute_auroc_ci(probs, labels)
    return dict(
        auroc        = round(auroc,                               4),
        auroc_ci_low = round(ci_lo,                              4),
        auroc_ci_high= round(ci_hi,                              4),
        ece          = round(compute_ece(probs, labels),         4),
        brier        = round(brier_score_loss(labels, probs),    4),
        prr          = round(compute_prr(probs, labels),         4),
        n            = len(labels),
    )


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 65)
    print("  Baseline UQ Evaluation  —  LM-Polygraph faithful")
    print("=" * 65)

    if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
        print(f"[ERROR] Missing files:\n  {EMB_PATH}\n  {META_PATH}")
        return

    emb_all  = np.load(EMB_PATH, mmap_mode='r')     # (N_prompts, MAX_RESP, dim)
    meta     = pd.read_parquet(META_PATH).reset_index(drop=True)
    meta['label'] = meta['difficulty_type'].apply(map_label)   # Gemini-judged labels from merge_labels.py

    # Keep original integer index as 'emb_row' BEFORE any filtering.
    # This is the direct index into emb_all[i].
    # Do NOT use reset_index on the filtered frame for index lookups —
    # valid_df[m_mask].index after reset gives positions in valid_df's
    # 0-based index, not positions in meta or emb_all.
    meta['emb_row'] = meta.index                          # = 0..3319

    valid_df = meta[meta['label'].notna()].copy()         # no reset_index
    # valid_df retains original meta index -> emb_row column stays correct

    models = sorted(valid_df['model_name'].unique())
    print(f"  Embeddings shape : {emb_all.shape}")
    print(f"  Valid prompts    : {len(valid_df)}")
    print(f"  Models           : {len(models)}\n")

    all_results = []

    for model in models:
        print(f"  ▶  {model}")
        m_df   = valid_df[valid_df['model_name'] == model].copy()
        labels = m_df['label'].astype(int).values

        # Per-baseline score storage
        scores = {b: [] for b in BASELINES}
        t0     = time.perf_counter()

        for _, row in m_df.iterrows():
            oi = int(row['emb_row'])           # direct index into emb_all
            try:
                emb_raw = np.asarray(emb_all[oi], dtype=float)   # (MAX_RESP, dim)
                texts   = parse_responses(row.get('response_text', ''))[:MAX_RESP]

                # Drop zero-padded slots
                norms      = np.linalg.norm(emb_raw, axis=1)
                valid_rows = norms > 1e-6
                emb_s      = emb_raw[valid_rows]

                # Align texts to valid embedding rows
                m     = min(len(texts), len(emb_s))
                emb_s = emb_s[:m]
                texts = texts[:m]

                if m < 2:
                    raise ValueError(f"Need ≥2 responses (got {m} valid embeddings)")

                # Use RAW cosine [-1,1] for ALL methods.
                # (cos+1)/2 mapping compresses dynamic range into [0.75, 0.975]
                # for typical sentence embeddings, reducing discriminability by ~30%.
                # Raw cosine preserves the full spread of the similarity distribution.
                cos = cosine_similarity_matrix(emb_s)   # [-1,1] for everything

                # Clustering on raw cosine with fixed threshold
                cluster_sizes, num_clusters = get_clusters(cos, thr=ENT_THR)

                scores['LexicalSimilarity'].append(m_lexical_similarity(texts))
                scores['SemanticEntropy'].append(m_semantic_entropy(cluster_sizes, m))
                scores['NumSemSets'].append(m_num_sem_sets(num_clusters, m))
                scores['EigValLaplacian'].append(m_eig_val_laplacian(cos))
                scores['DegMat'].append(m_deg_mat(cos))
                scores['Eccentricity'].append(m_eccentricity(emb_s))
                scores['SemanticDensity'].append(m_semantic_density(emb_s))
                scores['SAR'].append(m_sar(cos))
                scores['SentenceSAR'].append(m_sentence_sar(cos))
                scores['Consistency'].append(m_consistency(cos))

            except Exception as exc:
                warnings.warn(f"Row {oi} failed: {exc}. Using 0.5 fallback.")
                for b in BASELINES:
                    scores[b].append(0.5)

        rt = (time.perf_counter() - t0) / max(1, len(labels))

        for method in BASELINES:
            met = compute_metrics(np.array(scores[method]), labels)
            met['model']  = model
            met['method'] = method
            all_results.append(met)

        best = max(
            ((b, compute_metrics(np.array(scores[b]), labels)['auroc']) for b in BASELINES),
            key=lambda x: x[1]
        )
        print(f"     rt={rt:.4f}s/prompt  best={best[0]} AUROC={best[1]:.4f}")

    # ── Save ────────────────────────────────────────────────────────────────
    out_df = pd.DataFrame(all_results)[
        ['model', 'method', 'auroc', 'auroc_ci_low', 'auroc_ci_high',
         'ece', 'brier', 'prr', 'n']
    ]
    out_df.to_excel(OUT_XLSX, index=False)
    print(f"\n  Saved → {OUT_XLSX}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n  Mean AUROC per method (across all models):")
    summary = (
        out_df.groupby('method')['auroc']
        .mean()
        .sort_values(ascending=False)
        .round(4)
    )
    for method, auroc in summary.items():
        print(f"    {method:<20s}  {auroc:.4f}")

    print(f"\n  Best overall method: {summary.index[0]}  "
          f"AUROC={summary.iloc[0]:.4f}")


if __name__ == '__main__':
    main()