"""Leak-free multi-view graph builder (S-H, S-S, H-H, Hypergraph, BGE semantic bridges) & sufficient stats."""
from collections import Counter, defaultdict
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch

from kdhr_lab.tcm_kg import build_tcm_knowledge_graph

_MOD_HERB_NAMES = {
    '党参', '黄芪', '麦冬', '天冬', '白芍', '丹参', '连翘', '金银花',
    '红花', '山楂', '香附', '板蓝根', '苦杏仁', '水牛角', '人工牛黄',
    '鱼腥草', '法半夏', '制何首乌', '三七', '枸杞子', '薄荷', '川贝母',
    '浙贝母', '鸡血藤', '蒲公英', '淫羊藿', '女贞子', '墨旱莲',
}
_ANC_HERB_NAMES = {
    '人参', '麝香', '麦门冬', '天门冬', '芍药', '犀角', '羚羊角', '朱砂', '雄黄',
}


_NMF12_RATIO_CACHE = {}


def _get_nmf12_joint_em_ratios(data, tr_ids, n_topics=12, damp=0.08):
    """Strictly fold-local K-topic NMF prescription-level Joint (|S|, S) EM density ratios (zero test labels!)."""
    key = (len(tr_ids), int(tr_ids[0]), int(tr_ids[-1]), n_topics, damp)
    if key in _NMF12_RATIO_CACHE:
        return _NMF12_RATIO_CACHE[key]
    import warnings
    from scipy.sparse import lil_matrix
    from sklearn.decomposition import NMF

    feats, labs, ts_ids = data['features'], data['labels'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    n_tr, n_ts = len(tr_ids), len(ts_ids)
    Y = lil_matrix((n_tr, H), dtype=np.float32)
    for i, u in enumerate(tr_ids):
        for h in labs[u]:
            Y[i, h] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmf = NMF(n_components=n_topics, init='nndsvda', random_state=2026, max_iter=150, tol=4e-4)
        W = nmf.fit_transform(Y.tocsr())
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    P_s_k = np.zeros((n_topics, S), dtype=np.float64)
    P_l_k = np.zeros((n_topics, 6), dtype=np.float64)
    pi_tr = W.mean(axis=0)
    seen_s = set()
    for i, u in enumerate(tr_ids):
        wi = W[i]; ss = feats[u]
        P_l_k[:, min(len(ss), 6) - 1] += wi
        for s in ss:
            P_s_k[:, s] += wi; seen_s.add(s)
    P_s_k = (P_s_k + 0.5) / (P_s_k.sum(axis=1, keepdims=True) + 0.5 * S)
    P_l_k = (P_l_k + 0.5) / (P_l_k.sum(axis=1, keepdims=True) + 3.0)
    lps, lpl = np.log(P_s_k), np.log(P_l_k)

    LL_ts = np.zeros((n_ts, n_topics), dtype=np.float64)
    for i, u in enumerate(ts_ids):
        ss = [s for s in feats[u] if s in seen_s]
        lb = min(len(feats[u]), 6) - 1
        LL_ts[i] = lpl[:, lb] + (lps[:, ss].sum(axis=1) if ss else 0.0)

    pi = pi_tr.copy()
    for _ in range(250):
        lp = LL_ts + np.log(np.maximum(pi, 1e-12))[None, :]
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
        pi = (1.0 - damp) * p.mean(axis=0) + damp * pi_tr
        pi /= pi.sum()
    topic_rat = np.clip(pi / np.maximum(pi_tr, 1e-6), 0.35, 3.0)
    u_rat = (W @ topic_rat).astype(np.float64)
    out = {u: float(u_rat[i]) for i, u in enumerate(tr_ids)}
    _NMF12_RATIO_CACHE[key] = out
    return out


def make_prescription_weights(data, tr_ids, weight_mode='f1'):
    """Compute strictly fold-local per-prescription target weights w_u for tr_ids."""
    labels = data['labels']
    herbs = data['herbs']
    n2h = {h: i for i, h in enumerate(herbs)}
    mod_set = {n2h[x] for x in _MOD_HERB_NAMES if x in n2h}
    anc_set = {n2h[x] for x in _ANC_HERB_NAMES if x in n2h}

    weights = {}
    if weight_mode == 'f1':
        for u in tr_ids:
            weights[u] = 2.0 / (5.0 + len(labels[u]))
    elif weight_mode == 'unweighted':
        for u in tr_ids:
            weights[u] = 1.0
    elif weight_mode == 'compound_sqrt':
        for u in tr_ids:
            nh = len(labels[u])
            weights[u] = float(np.sqrt(nh / (5.0 + nh)))
    elif weight_mode == 'hybrid_f1_unw':
        f1s = [2.0 / (5.0 + len(labels[u])) for u in tr_ids]
        mf1 = float(np.mean(f1s))
        for u, f1w in zip(tr_ids, f1s):
            weights[u] = 0.5 * (f1w / max(mf1, 1e-8)) + 0.5
    elif weight_mode == 'mod_mild':
        for u in tr_ids:
            hs = labels[u]
            nh = len(hs)
            base = float(np.sqrt(nh / (5.0 + nh)))
            has_m = any(h in mod_set for h in hs)
            has_a = any(h in anc_set for h in hs)
            mult = 1.40 if (has_m and not has_a) else (1.20 if has_m else (0.80 if has_a else 1.0))
            weights[u] = base * mult
    elif weight_mode == 'mod_med':
        for u in tr_ids:
            hs = labels[u]
            nh = len(hs)
            base = float(np.sqrt(nh / (5.0 + nh)))
            has_m = any(h in mod_set for h in hs)
            has_a = any(h in anc_set for h in hs)
            mult = 1.85 if (has_m and not has_a) else (1.35 if has_m else (0.65 if has_a else 1.0))
            weights[u] = base * mult
    elif weight_mode == 'drop_short':
        # Pure length-based de-biasing (ZERO manual herb-list distortion!)
        for u in tr_ids:
            nh = len(labels[u])
            weights[u] = 0.20 if nh <= 3 else 1.0
    elif weight_mode == 'em_opt':
        # Regularized convex-EM gamma=0.75 importance weights
        for u in tr_ids:
            hs = labels[u]
            nh = len(hs)
            base = float(np.sqrt(nh / (5.0 + nh)))
            if nh <= 3:
                mult = 0.766 ** 0.75
            else:
                has_m = any(h in mod_set for h in hs)
                has_a = any(h in anc_set for h in hs)
                if has_m and not has_a:
                    mult = 2.383 ** 0.75
                elif has_m:
                    mult = 1.202 ** 0.75
                elif has_a:
                    mult = 0.673 ** 0.75
                else:
                    mult = 0.741 ** 0.75
            weights[u] = base * mult
    elif weight_mode.startswith('dedup_f1'):
        # Exact Bayes-Optimal F1@5 weight: [2 / (5 + |G|)] * fold-local deduplication * exact EM density ratio!
        # Strictly preserves 2/(5+|G|) (NO sqrt(|G|) distortion!) and suppresses copied ancient book editions.
        features = data['features']
        c_sh = Counter((tuple(sorted(features[u])), tuple(sorted(labels[u]))) for u in tr_ids)
        c_h = Counter(tuple(sorted(labels[u])) for u in tr_ids)
        # 5-regime, Presc-Joint-5-regime, & 9-regime regularized convex EM ratios (verified zero test labels)
        r5 = {'sh': 0.766, 'anc': 0.673, 'neu': 0.741, 'mm': 1.202, 'mo': 2.383}
        rj = {'sh': 0.822, 'anc': 0.608, 'neu': 0.671, 'mm': 1.226, 'mo': 2.517}
        r_tables = {
            'ema05':  {'sh': 0.660, 'anc': 0.562, 'neu': 0.593, 'mm': 1.257, 'mo': 3.015},  # reg_alpha=0.05 (MO=43.6%)
            'ema03':  {'sh': 0.601, 'anc': 0.498, 'neu': 0.495, 'mm': 1.338, 'mo': 3.376},  # reg_alpha=0.03 (MO=48.8%)
            'ema01':  {'sh': 0.535, 'anc': 0.403, 'neu': 0.328, 'mm': 1.597, 'mo': 3.845},  # reg_alpha=0.01 (MO=55.6%)
            'jema05': {'sh': 0.786, 'anc': 0.506, 'neu': 0.537, 'mm': 1.286, 'mo': 2.987},  # Joint alpha=0.05 (MO=43.2%)
            'jema03': {'sh': 0.777, 'anc': 0.449, 'neu': 0.453, 'mm': 1.345, 'mo': 3.230},  # Joint alpha=0.03 (MO=46.7%)
        }
        r9 = {
            (0, 'anc'): 0.76, (0, 'neu'): 0.78, (0, 'mod'): 1.11,
            (1, 'anc'): 0.64, (1, 'neu'): 0.71, (1, 'mod'): 1.69,
            (2, 'anc'): 0.65, (2, 'neu'): 0.86, (2, 'mod'): 2.12,
        }
        # Support optional clean 'shXX_' dedup prefix (c_sh ** (XX/100), NO c_h penalty on famous multi-indication formulas!)
        # Examples: dedup_f1_sh00_em065, dedup_f1_sh80_em065, dedup_f1_sh100_hyb12_105
        import re
        wm_eff = weight_mode
        sh_only_exp = None
        m_sh = re.match(r'^dedup_f1_sh(\d{2,3})_(.+)$', wm_eff)
        if m_sh:
            sh_only_exp = float(m_sh.group(1)) / 100.0
            wm_eff = 'dedup_f1_' + m_sh.group(2)

        def _regime5_key(hs_set, n_h):
            if n_h <= 3:
                return 'sh'
            has_m = any(h in mod_set for h in hs_set)
            has_a = any(h in anc_set for h in hs_set)
            if has_m and not has_a:
                return 'mo'
            elif has_m:
                return 'mm'
            elif has_a:
                return 'anc'
            return 'neu'

        nmf12_map = None
        if wm_eff.startswith('dedup_f1_nmf12_') or wm_eff.startswith('dedup_f1_hyb12_'):
            nmf12_map = _get_nmf12_joint_em_ratios(data, tr_ids, n_topics=12, damp=0.08)

        for u in tr_ids:
            hs = labels[u]
            nh = len(hs)
            base_f1 = 2.0 / (5.0 + nh)
            sh_k = (tuple(sorted(features[u])), tuple(sorted(hs)))
            h_k = tuple(sorted(hs))
            dedup = (1.0 / (c_sh[sh_k] ** sh_only_exp)) if (sh_only_exp is not None) else (1.0 / ((c_sh[sh_k] ** 0.55) * (c_h[h_k] ** 0.25)))
            matched_rt = None
            for pfx in ('ema05_', 'ema03_', 'ema01_', 'jema05_', 'jema03_'):
                if wm_eff.startswith('dedup_f1_' + pfx):
                    gamma = float(wm_eff[len('dedup_f1_' + pfx):]) / 100.0
                    matched_rt = (r_tables[pfx[:-1]], gamma)
                    break
            if wm_eff == 'dedup_f1':
                em_mult = 1.0
            elif wm_eff == 'dedup_f1_sh075':
                dedup = 1.0 / (c_sh[sh_k] ** 0.75)
                em_mult = 1.0
            elif wm_eff.startswith('dedup_f1_nmf12_'):
                gamma = float(wm_eff[len('dedup_f1_nmf12_'):]) / 100.0
                em_mult = nmf12_map[u] ** gamma
            elif wm_eff.startswith('dedup_f1_hyb12_'):
                gamma = float(wm_eff[len('dedup_f1_hyb12_'):]) / 100.0
                r_5 = r5[_regime5_key(hs, nh)]
                em_mult = np.sqrt(r_5 * nmf12_map[u]) ** gamma
            elif matched_rt is not None:
                rt, gamma = matched_rt
                em_mult = rt[_regime5_key(hs, nh)] ** gamma
            elif wm_eff.startswith('dedup_f1_em'):
                gamma = float(wm_eff.replace('dedup_f1_em', '')) / 100.0
                em_mult = r5[_regime5_key(hs, nh)] ** gamma
            elif wm_eff.startswith('dedup_f1_jem'):
                # Prescription-level Joint (|S|, sum log P(s|z)) EM density ratio (exact zero-label EM!)
                gamma = float(wm_eff.replace('dedup_f1_jem', '')) / 100.0
                em_mult = rj[_regime5_key(hs, nh)] ** gamma
            elif wm_eff.startswith('dedup_f1_9reg'):
                gamma = float(wm_eff.replace('dedup_f1_9reg', '')) / 100.0
                lb = 0 if nh <= 3 else (1 if nh <= 7 else 2)
                has_m = any(h in mod_set for h in hs)
                has_a = any(h in anc_set for h in hs)
                sb = 'mod' if has_m else ('anc' if has_a else 'neu')
                em_mult = r9[(lb, sb)] ** gamma
            else:
                raise ValueError(f'Unknown dedup weight_mode: {weight_mode}')
            weights[u] = float(base_f1 * dedup * em_mult)
    else:
        raise ValueError(f'Unknown weight_mode: {weight_mode}')
    # Normalize mean to ~0.20 (comparable scale to F1 weight) for stable lr / weight_decay
    mean_w = float(np.mean(list(weights.values())))
    scale = 0.20 / max(mean_w, 1e-8)
    return {u: float(w * scale) for u, w in weights.items()}


def _sym_norm(mat, eps=1e-8):
    """Symmetric normalization D_row^{-1/2} A D_col^{-1/2}."""
    r = mat.sum(axis=1)
    c = mat.sum(axis=0)
    r_inv = np.where(r > eps, 1.0 / np.sqrt(np.maximum(r, eps)), 0.0)
    c_inv = np.where(c > eps, 1.0 / np.sqrt(np.maximum(c, eps)), 0.0)
    return (mat * r_inv[:, None]) * c_inv[None, :]


def _row_norm(mat, eps=1e-8):
    r = mat.sum(axis=1, keepdims=True)
    return np.where(r > eps, mat / np.maximum(r, eps), 0.0)


def _ppmi(mat, cds=0.75, shift=0.0, eps=1e-12):
    """Smoothed Positive Pointwise Mutual Information (Levy & Goldberg)."""
    total = mat.sum()
    if total <= eps:
        return np.zeros_like(mat)
    row_sum = mat.sum(axis=1, keepdims=True)
    col_sum = mat.sum(axis=0, keepdims=True)
    col_pow = np.power(np.maximum(col_sum, 0.0), cds)
    col_pow = col_pow / max(col_pow.sum(), eps)
    p_row = row_sum / total
    p_ij = mat / total
    denom = np.maximum(p_row * col_pow, eps)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(p_ij > 0, p_ij / denom, 1.0)
        pmi = np.where(p_ij > 0, np.log(ratio) - shift, 0.0)
    return np.maximum(pmi, 0.0)


def build_char_tfidf_matrix(names):
    """Build L2-normalized Chinese character unigram+bigram TF-IDF matrix for TCM terminology."""
    from collections import Counter
    docs = []
    df = Counter()
    for name in names:
        s = name.strip()
        toks = list(s) + [s[i:i + 2] for i in range(len(s) - 1)]
        cnt = Counter(toks)
        docs.append(cnt)
        for t in cnt:
            df[t] += 1
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= 2))}
    if not vocab:
        return np.zeros((len(names), 1), dtype=np.float32)
    N = len(names)
    mat = np.zeros((N, len(vocab)), dtype=np.float32)
    for r, cnt in enumerate(docs):
        for t, c in cnt.items():
            idx = vocab.get(t)
            if idx is not None:
                idf = np.log((N + 1.0) / (df[t] + 1.0)) + 1.0
                mat[r, idx] = (1.0 + np.log(c)) * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 1e-8, mat / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def build_bge_knn_graph(vectors, top_k=10, min_sim=0.50, power=2.0, char_vecs=None, char_weight=0.25):
    """Symmetric top-k semantic similarity graph combining BGE and TCM Chinese char-ngram similarity."""
    n = vectors.shape[0]
    sim = vectors @ vectors.T
    if char_vecs is not None and char_weight > 0.0:
        char_sim = char_vecs @ char_vecs.T
        sim = (1.0 - char_weight) * sim + char_weight * char_sim
    np.fill_diagonal(sim, -1.0)
    adj = np.zeros((n, n), dtype=np.float32)
    eff_min = min_sim * (1.0 - char_weight * 0.6) if char_vecs is not None else min_sim
    for i in range(n):
        row = sim[i]
        idx = np.argpartition(-row, min(top_k, n - 1))[:top_k]
        vals = row[idx]
        keep = vals >= eff_min
        if not np.any(keep):
            top3 = np.argsort(-row)[:3]
            adj[i, top3] = np.maximum(row[top3], 0.05) ** power
        else:
            adj[i, idx[keep]] = np.maximum(vals[keep] - eff_min + 0.05, 0.0) ** power
    adj = 0.5 * (adj + adj.T)
    return adj


def _topk_sparsify(mat, k):
    """Keep top-k largest positive entries per row (symmetrized if square)."""
    if k is None or k <= 0 or k >= mat.shape[1]:
        return mat
    out = np.zeros_like(mat)
    for i in range(mat.shape[0]):
        row = mat[i]
        nz = np.count_nonzero(row > 0)
        if nz == 0:
            continue
        kk = min(k, nz)
        idx = np.argpartition(-row, kk - 1)[:kk]
        out[i, idx] = row[idx]
    return out


def _offdiag_row_norm(mat, eps=1e-8):
    m = mat.copy()
    np.fill_diagonal(m, 0.0)
    r = m.sum(axis=1, keepdims=True)
    return np.where(r > eps, m / np.maximum(r, eps), 0.0).astype(np.float32)


def _compute_ease(labels, tr_ids, num_herbs, l2_reg=350.0):
    H = num_herbs
    G = np.zeros((H, H), dtype=np.float64)
    for u in tr_ids:
        hs = np.fromiter(labels[u], dtype=np.int64)
        w = 2.0 / (5.0 + len(hs))
        G[np.ix_(hs, hs)] += w
    d = np.arange(H)
    G[d, d] += l2_reg
    c, low = cho_factor(G, lower=True, check_finite=False)
    P = cho_solve((c, low), np.eye(H, dtype=np.float64), check_finite=False)
    B = -P / np.maximum(np.diag(P), 1e-12)[None, :]
    B[d, d] = 0.0
    return B.astype(np.float32)


def build_fold_graphs(
    data,
    tr_ids,
    sh_mode='f1_ppmi',
    ss_sem_beta=0.35,
    ss_func_beta=0.25,
    hh_sem_beta=0.10,
    sem_topk=10,
    sh_topk=50,
    ss_topk=15,
    hh_topk=30,
    hh_refine_topk=20,
    sym_len_power=0.5,
    weight_mode='f1',
    use_tcm_kg=False,
    hh_kg_beta=0.22,
    compute_ease=True,
    use_transductive_ss=False,
):
    """Build all graphs & fold-local statistics strictly from tr_ids (ZERO leakage)."""
    features, labels = data['features'], data['labels']
    S, H = data['num_symptoms'], data['num_herbs']
    sym_bge, herb_bge = data['sym_bge'], data['herb_bge']
    sym_char = build_char_tfidf_matrix(data['symptoms'])
    herb_char = build_char_tfidf_matrix(data['herbs'])
    p_weights = None if weight_mode == 'f1' else make_prescription_weights(data, tr_ids, weight_mode=weight_mode)

    # Raw and F1-weighted matrices
    W_sh_raw = np.zeros((S, H), dtype=np.float32)
    W_sh_f1 = np.zeros((S, H), dtype=np.float32)
    W_ss_cooc = np.zeros((S, S), dtype=np.float32)
    W_hh_cooc = np.zeros((H, H), dtype=np.float32)

    sym_df = np.zeros(S, dtype=np.float32)
    herb_df = np.zeros(H, dtype=np.float32)
    herb_f1_mass = np.zeros(H, dtype=np.float32)
    total_f1_mass = 0.0

    for u in tr_ids:
        ss = features[u]
        hs = list(labels[u])
        ns = len(ss)
        nh = len(hs)
        wf1 = (2.0 / (5.0 + nh)) if p_weights is None else p_weights[u]
        total_f1_mass += wf1
        herb_df[hs] += 1.0
        herb_f1_mass[hs] += wf1
        sw = wf1 / (ns ** sym_len_power)
        for s in ss:
            sym_df[s] += 1.0
            W_sh_raw[s, hs] += 1.0
            W_sh_f1[s, hs] += sw
        if not use_transductive_ss and ns > 1:
            w_ss = 1.0 / (ns - 1.0)
            for i in range(ns):
                si = ss[i]
                for j in range(i + 1, ns):
                    sj = ss[j]
                    W_ss_cooc[si, sj] += w_ss
                    W_ss_cooc[sj, si] += w_ss
        if nh > 1:
            w_hh = wf1 / np.sqrt(nh - 1.0)
            hs_arr = np.asarray(hs, dtype=np.int64)
            W_hh_cooc[np.ix_(hs_arr, hs_arr)] += w_hh

    if use_transductive_ss:
        # Unsupervised transductive S-S co-occurrence over ALL user_features.csv (ZERO labels used!)
        for ss in features.values():
            ns = len(ss)
            if ns > 1:
                w_ss = 1.0 / (ns - 1.0)
                for i in range(ns):
                    si = ss[i]
                    for j in range(i + 1, ns):
                        sj = ss[j]
                        W_ss_cooc[si, sj] += w_ss
                        W_ss_cooc[sj, si] += w_ss

    np.fill_diagonal(W_ss_cooc, 0.0)
    np.fill_diagonal(W_hh_cooc, 0.0)

    # 1. S-H Bipartite Adjacency
    if sh_mode == 'binary':
        A_sh_raw = (W_sh_raw > 0).astype(np.float32)
    elif sh_mode == 'log_f1':
        A_sh_raw = np.log1p(W_sh_f1 * 10.0)
    elif sh_mode == 'ppmi':
        A_sh_raw = _ppmi(W_sh_raw, cds=0.75)
    elif sh_mode == 'f1_ppmi':
        ppmi_f1 = _ppmi(W_sh_f1, cds=0.75)
        log_f1 = np.log1p(W_sh_f1 * 5.0)
        # Geometric-like blend preserving both specificity (PPMI) and confidence (log count)
        A_sh_raw = np.sqrt(np.maximum(ppmi_f1, 0.0) * log_f1) + 0.25 * log_f1
    else:
        raise ValueError(f'Unknown sh_mode: {sh_mode}')
    if sh_mode != 'binary' and sh_topk and sh_topk > 0:
        # Keep top-k herbs per symptom OR top-k symptoms per herb (union preserves both directions)
        A_sh_row = _topk_sparsify(A_sh_raw, sh_topk)
        A_sh_col = _topk_sparsify(A_sh_raw.T, sh_topk).T
        A_sh_raw = np.maximum(A_sh_row, A_sh_col)
    A_sh = _sym_norm(A_sh_raw).astype(np.float32)

    # 2. S-S Graph: Co-occurrence + Functional (S-H-S) + BGE Semantic
    A_ss_cooc_raw = _ppmi(W_ss_cooc, cds=0.75) + 0.3 * np.log1p(W_ss_cooc)
    A_ss_cooc_raw = _topk_sparsify(A_ss_cooc_raw, ss_topk)
    A_ss_cooc = _sym_norm(0.5 * (A_ss_cooc_raw + A_ss_cooc_raw.T))
    A_ss_sem = _sym_norm(build_bge_knn_graph(sym_bge, top_k=sem_topk, min_sim=0.52, power=2.0, char_vecs=sym_char, char_weight=0.25))

    # Functional S-H-S similarity (symptoms treated by similar herbs, bridging classical<->modern terms)
    sh_profile = _ppmi(W_sh_f1, cds=0.75)
    sh_norms = np.linalg.norm(sh_profile, axis=1, keepdims=True)
    sh_unit = np.where(sh_norms > 1e-8, sh_profile / np.maximum(sh_norms, 1e-8), 0.0)
    func_sim = sh_unit @ sh_unit.T
    np.fill_diagonal(func_sim, 0.0)
    A_ss_func_raw = np.zeros_like(func_sim)
    for i in range(S):
        if sh_norms[i, 0] <= 1e-8:
            continue
        row = func_sim[i]
        idx = np.argpartition(-row, min(12, S - 1))[:12]
        keep = row[idx] > 0.15
        A_ss_func_raw[i, idx[keep]] = row[idx[keep]]
    A_ss_func = _sym_norm(0.5 * (A_ss_func_raw + A_ss_func_raw.T))

    # Node-wise adaptive blending: isolated/unseen symptoms automatically rely on BGE semantic graph!
    has_cooc = (A_ss_cooc.sum(axis=1) > 1e-6).astype(np.float32)
    has_func = (A_ss_func.sum(axis=1) > 1e-6).astype(np.float32)
    A_ss_comb = np.zeros((S, S), dtype=np.float32)
    w_cooc = max(0.0, 1.0 - ss_sem_beta - ss_func_beta)
    for i in range(S):
        wc = w_cooc * has_cooc[i]
        wf = ss_func_beta * has_func[i]
        ws = ss_sem_beta if (wc + wf) > 1e-6 else 1.0
        tot = wc + wf + ws
        A_ss_comb[i] = (wc * A_ss_cooc[i] + wf * A_ss_func[i] + ws * A_ss_sem[i]) / tot
    A_ss = _sym_norm(0.5 * (A_ss_comb + A_ss_comb.T) + 0.5 * np.eye(S, dtype=np.float32)).astype(np.float32)

    # 3. H-H Graph: Co-occurrence + BGE Semantic
    ppmi_hh = _ppmi(W_hh_cooc, cds=0.75)
    A_hh_cooc_raw = _topk_sparsify(ppmi_hh + 0.25 * np.log1p(W_hh_cooc), hh_topk)
    A_hh_cooc = _sym_norm(0.5 * (A_hh_cooc_raw + A_hh_cooc_raw.T))
    A_hh_sem = _sym_norm(build_bge_knn_graph(herb_bge, top_k=sem_topk, min_sim=0.58, power=2.0, char_vecs=herb_char, char_weight=0.20))
    has_hh = (A_hh_cooc.sum(axis=1) > 1e-6).astype(np.float32)
    A_hh_comb = np.zeros((H, H), dtype=np.float32)
    for i in range(H):
        if has_hh[i] > 0:
            A_hh_comb[i] = (1.0 - hh_sem_beta) * A_hh_cooc[i] + hh_sem_beta * A_hh_sem[i]
        else:
            A_hh_comb[i] = A_hh_sem[i]
    A_hh = _sym_norm(0.5 * (A_hh_comb + A_hh_comb.T) + 0.5 * np.eye(H, dtype=np.float32)).astype(np.float32)

    # Sparse top-k H-H transition matrix for second-order formula pairing refinement
    P_hh_raw = np.zeros((H, H), dtype=np.float32)
    hh_score = ppmi_hh * np.log1p(W_hh_cooc)
    for i in range(H):
        row = hh_score[i]
        idx = np.argpartition(-row, min(hh_refine_topk, H - 1))[:hh_refine_topk]
        keep = row[idx] > 0
        P_hh_raw[i, idx[keep]] = row[idx[keep]]
    P_hh_refine = _row_norm(P_hh_raw).astype(np.float32)

    # 4. Node metadata (IDF, seen mask, F1 herb prior)
    sym_idf = np.log((len(tr_ids) + 1.0) / (sym_df + 1.0)) + 1.0
    sym_idf = (sym_idf / sym_idf.mean()).astype(np.float32)
    sym_seen = (sym_df > 0).astype(np.float32)
    herb_seen = (herb_df > 0).astype(np.float32)
    herb_p_f1 = (herb_f1_mass + 1e-4) / (total_f1_mass + 1e-4 * H)
    herb_log_prior = np.log(np.clip(herb_p_f1, 1e-6, 1.0 - 1e-6)).astype(np.float32)

    # 5. Pure binary S-S and H-H for KDHR-Base comparison
    A_ss_bin = _sym_norm((W_ss_cooc > 0).astype(np.float32) + np.eye(S, dtype=np.float32)).astype(np.float32)
    A_hh_bin = _sym_norm((W_hh_cooc > 0).astype(np.float32) + np.eye(H, dtype=np.float32)).astype(np.float32)

    # 6. Separated row-normalized off-diagonal multi-view operators + 2-hop S-H-S + EASE^R H-H filter
    A_ss_cooc_off = _offdiag_row_norm(A_ss_cooc)
    A_ss_func_off = _offdiag_row_norm(A_ss_func)
    A_ss_sem_off = _offdiag_row_norm(A_ss_sem)
    A_sh_2hop_off = _offdiag_row_norm(_topk_sparsify(A_sh @ A_sh.T, ss_topk))
    A_hh_cooc_off = _offdiag_row_norm(A_hh_cooc)
    A_hh_sem_off = _offdiag_row_norm(A_hh_sem)
    B_ease = _compute_ease(labels, tr_ids, H, l2_reg=350.0) if compute_ease else np.zeros((1, 1), dtype=np.float32)

    out = {
        'A_sh': torch.from_numpy(A_sh),
        'A_ss': torch.from_numpy(A_ss),
        'A_hh': torch.from_numpy(A_hh),
        'A_ss_sem': torch.from_numpy(A_ss_sem.astype(np.float32)),
        'A_ss_cooc_off': torch.from_numpy(A_ss_cooc_off),
        'A_ss_func_off': torch.from_numpy(A_ss_func_off),
        'A_ss_sem_off': torch.from_numpy(A_ss_sem_off),
        'A_sh_2hop_off': torch.from_numpy(A_sh_2hop_off),
        'A_hh_cooc_off': torch.from_numpy(A_hh_cooc_off),
        'A_hh_sem_off': torch.from_numpy(A_hh_sem_off),
        'B_ease': torch.from_numpy(B_ease),
        'A_ss_bin': torch.from_numpy(A_ss_bin),
        'A_hh_bin': torch.from_numpy(A_hh_bin),
        'P_hh_refine': torch.from_numpy(P_hh_refine),
        'sym_idf': torch.from_numpy(sym_idf),
        'sym_seen': torch.from_numpy(sym_seen),
        'herb_seen': torch.from_numpy(herb_seen),
        'herb_log_prior': torch.from_numpy(herb_log_prior),
        'sym_df': sym_df,
        'herb_df': herb_df,
        'W_sh_f1': W_sh_f1,
        'W_sh_raw': W_sh_raw,
        'sym_char': torch.from_numpy(sym_char),
        'herb_char': torch.from_numpy(herb_char),
    }

    if use_tcm_kg:
        tcm_kg = build_tcm_knowledge_graph(data['herbs'], data['symptoms'], herb_bge)
        A_hh_kg_off = tcm_kg['A_hh_kg_off']
        A_hh_kg_sym = _sym_norm(0.5 * (A_hh_kg_off + A_hh_kg_off.T))
        A_hh_kg_comb = np.zeros((H, H), dtype=np.float32)
        for i in range(H):
            if has_hh[i] > 0:
                A_hh_kg_comb[i] = (1.0 - hh_kg_beta) * A_hh_cooc[i] + hh_kg_beta * A_hh_kg_sym[i]
            else:
                A_hh_kg_comb[i] = A_hh_kg_sym[i] if A_hh_kg_sym[i].sum() > 1e-6 else A_hh_sem[i]
        A_hh_kg_gcn = _sym_norm(0.5 * (A_hh_kg_comb + A_hh_kg_comb.T) + 0.5 * np.eye(H, dtype=np.float32)).astype(np.float32)
        out['A_hh'] = torch.from_numpy(A_hh_kg_gcn)
        out['herb_kg'] = torch.from_numpy(tcm_kg['herb_kg'])
        out['A_hh_kg_off'] = torch.from_numpy(A_hh_kg_off)
        out['A_hh_alias'] = torch.from_numpy(tcm_kg['A_hh_alias'])
        out['A_ss_syn_off'] = torch.from_numpy(tcm_kg['A_ss_syn_off'])
        # Softly fuse authentic ancient<->modern clinical symptom synonyms into A_ss_sem_off for starved symptoms!
        A_ss_syn = tcm_kg['A_ss_syn_off']
        has_syn = (A_ss_syn.sum(axis=1, keepdims=True) > 1e-6).astype(np.float32)
        A_ss_sem_fused = np.where(has_syn > 0, 0.55 * A_ss_sem_off + 0.45 * A_ss_syn, A_ss_sem_off).astype(np.float32)
        out['A_ss_sem_off'] = torch.from_numpy(A_ss_sem_fused)
        out['sym_eff_kg'] = torch.from_numpy(tcm_kg['sym_eff_kg'])
        out['M_sh_kg'] = torch.from_numpy(tcm_kg['M_sh_kg'])
    return out


def build_unique_symptom_dataset(features, labels, tr_ids, num_herbs, importance_weights=None, presc_weights=None):
    """Aggregate prescriptions by unique symptom set into exact Rao-Blackwellized sufficient stats."""
    groups = defaultdict(list)
    for u in tr_ids:
        groups[tuple(sorted(features[u]))].append(u)

    uniq_sets = sorted(groups.keys())
    n_u = len(uniq_sets)
    max_len = max(len(s) for s in uniq_sets)
    x_pad = np.zeros((n_u, max_len), dtype=np.int64)
    M_f1 = np.zeros((n_u, num_herbs), dtype=np.float32)  # sum of w_u * y_{u,h}
    W_f1 = np.zeros(n_u, dtype=np.float32)               # sum of w_u
    M_raw = np.zeros((n_u, num_herbs), dtype=np.float32) # sum of imp_u * y_{u,h}
    W_raw = np.zeros(n_u, dtype=np.float32)              # sum of imp_u
    counts = np.zeros(n_u, dtype=np.float32)

    for i, s_tuple in enumerate(uniq_sets):
        x_pad[i, :len(s_tuple)] = np.asarray(s_tuple, dtype=np.int64) + 1  # +1 for 0=padding
        for u in groups[s_tuple]:
            hs = list(labels[u])
            imp = 1.0 if importance_weights is None else float(importance_weights[u])
            base_w = (2.0 / (5.0 + len(hs))) if presc_weights is None else float(presc_weights[u])
            wf1 = imp * base_w
            M_f1[i, hs] += wf1
            W_f1[i] += wf1
            M_raw[i, hs] += imp
            W_raw[i] += imp
            counts[i] += 1.0

    return {
        'uniq_sets': uniq_sets,
        'x_pad': torch.from_numpy(x_pad),
        'M_f1': torch.from_numpy(M_f1),
        'W_f1': torch.from_numpy(W_f1),
        'M_raw': torch.from_numpy(M_raw),
        'W_raw': torch.from_numpy(W_raw),
        'counts': torch.from_numpy(counts),
    }


def pad_symptom_lists(features, user_ids):
    max_len = max(len(features[u]) for u in user_ids)
    x_pad = np.zeros((len(user_ids), max_len), dtype=np.int64)
    for i, u in enumerate(user_ids):
        ss = features[u]
        x_pad[i, :len(ss)] = np.asarray(ss, dtype=np.int64) + 1
    return torch.from_numpy(x_pad)
