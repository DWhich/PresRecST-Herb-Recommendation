"""Authentic 4-Layer SDTKG Builder (Symptom - Syndrome - TreatmentMethod - Herb) &
Leak-Free Cached Dual Inner-OOF Priors (GraphBayes++ R5 + HypergraphKRR P100) for PresRecST++.

Strictly uses ONLY competition `data/`, `features/`, and public Chinese Pharmacopoeia
knowledge from `kdhr_lab/tcm_kg.py`. NEVER touches `KDHR-main/data/` or `PresRecST-master/data/`.
"""
from collections import defaultdict
from pathlib import Path
import warnings
import numpy as np
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
import torch

from kdhr_lab.graph_builder import (
    _offdiag_row_norm,
    _ppmi,
    _row_norm,
    _sym_norm,
    make_prescription_weights,
)
from kdhr_lab.hypergraph_krr import HypergraphKRRModel
from kdhr_lab.kdhr_kg_ultimate import _gb_multiplier_weights
from kdhr_lab.kdhr_ultimate import DEFAULT_GB_KWARGS
from kdhr_lab.tcm_kg import (
    EFFICACIES,
    FLAVORS,
    HERB_KG_DB,
    MERIDIANS,
    NATURES,
    build_tcm_knowledge_graph,
)
from kdhr_lab.tune_graph_bayes import GraphBayesPP


_PRIOR_CACHE_DIR = Path(__file__).resolve().parent / 'prior_cache'
_RAW_HERB_ATTR_CACHE = {}


def get_raw_herb_attributes(herbs):
    """Return unnormalized binary pharmacopoeia indicator matrices for exact multi-task targets:
      - herb_zf: [H, 26] (7 Natures + 7 Flavors + 12 Meridians -> Eight-Principle & Zang-Fu)
      - herb_tm: [H, 28] (28 Official TCM Treatment Methods / Efficacies)
      - herb_ann: [H] bool (whether herb is explicitly annotated in HERB_KG_DB)
    """
    key = (len(herbs), herbs[0], herbs[-1])
    if key in _RAW_HERB_ATTR_CACHE:
        return _RAW_HERB_ATTR_CACHE[key]
    H = len(herbs)
    d_nat, d_flv, d_mer, d_eff = len(NATURES), len(FLAVORS), len(MERIDIANS), len(EFFICACIES)
    nat_m = {k: i for i, k in enumerate(NATURES)}
    flv_m = {k: i for i, k in enumerate(FLAVORS)}
    mer_m = {k: i for i, k in enumerate(MERIDIANS)}
    eff_m = {k: i for i, k in enumerate(EFFICACIES)}
    name2h = {nm: i for i, nm in enumerate(herbs)}

    herb_zf = np.zeros((H, d_nat + d_flv + d_mer), dtype=np.float32)
    herb_tm = np.zeros((H, d_eff), dtype=np.float32)
    herb_ann = np.zeros(H, dtype=bool)
    for nm, (nat, flv_str, mers, effs) in HERB_KG_DB.items():
        hid = name2h.get(nm)
        if hid is None:
            continue
        herb_ann[hid] = True
        if nat in nat_m:
            herb_zf[hid, nat_m[nat]] = 1.0
        for ch in flv_str:
            if ch in flv_m:
                herb_zf[hid, d_nat + flv_m[ch]] = 1.0
        for m in mers:
            if m in mer_m:
                herb_zf[hid, d_nat + d_flv + mer_m[m]] = 1.0
        for e in effs:
            if e in eff_m:
                herb_tm[hid, eff_m[e]] = 1.0

    res = (herb_zf, herb_tm, herb_ann)
    _RAW_HERB_ATTR_CACHE[key] = res
    return res


def build_sdtkg_fold(data, tr_ids, p_weights=None, n_latent_sd=36, seed=2026):
    """Build strictly fold-local 4-layer SDTKG tensors & per-prescription multi-task targets:
      - Syndromes (K_SD = 26 + n_latent_sd = 62):
          * 26 authentic Eight-Principle / Zang-Fu (Nature + Flavor + Meridian)
          * 36 fold-local NMF latent syndrome archetypes discovered from tr_ids herb profiles
      - Treatment Methods (K_TM = 28):
          * 28 authentic TCM Pharmacopoeia efficacies (治法)
      - Heterogeneous graph operators:
          * A_s_sd [S, K_SD], A_sd_s [K_SD, S]
          * A_sd_tm [K_SD, 28], A_tm_sd [28, K_SD]
          * A_tm_h [28, H], A_h_tm [H, 28]
          * A_sd_h [K_SD, H], A_h_sd [H, K_SD]
      - Per-unique-set target maps keyed by uid:
          * y_sd_map[u]: [K_SD] soft multi-label target in [0, 1]
          * y_tm_map[u]: [28] soft multi-label target in [0, 1]
          * ann_ok_map[u]: float in {0.0, 1.0} (whether prescription has >=1 annotated herb)
    """
    features, labels, herbs = data['features'], data['labels'], data['herbs']
    S, H = data['num_symptoms'], data['num_herbs']
    herb_zf, herb_tm, herb_ann = get_raw_herb_attributes(herbs)
    n_zf, n_tm = herb_zf.shape[1], herb_tm.shape[1]

    # 1. Discover n_latent_sd fold-local latent syndrome archetypes via NMF on S-H PPMI (fast, ~0.4s!)
    W_sh = np.zeros((S, H), dtype=np.float64)
    W_h_pop = np.zeros(H, dtype=np.float64)
    for u in tr_ids:
        ss = features[u]
        hs = list(labels[u])
        wu = (2.0 / (5.0 + len(hs))) if p_weights is None else float(p_weights[u])
        sw = wu / np.sqrt(len(ss))
        for s in ss:
            W_sh[s, hs] += sw
        W_h_pop[hs] += wu

    # Fit NMF on [H, S] PPMI so each herb gets a crisp non-negative membership in n_latent_sd syndromes!
    # Also concatenate damped herb pharmacopoeia attributes so even rare/modern herbs align cleanly!
    sh_ppmi = _ppmi(W_sh, cds=0.75).astype(np.float32)  # [S, H]
    hs_feat = np.hstack([sh_ppmi.T, 1.2 * herb_tm, 0.8 * herb_zf]).astype(np.float32)  # [H, S+54]
    nmf = NMF(n_components=n_latent_sd, init='nndsvda', random_state=seed, max_iter=100, tol=5e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        H_lat = nmf.fit_transform(hs_feat).astype(np.float32)  # [H, n_latent_sd]
    H_lat_max = np.maximum(H_lat.max(axis=1, keepdims=True), 1e-6)
    herb_lat = H_lat / H_lat_max  # [H, n_latent_sd] in [0, 1]

    # 2. Construct exact prescription-level soft syndrome & treatment targets for tr_ids
    y_sd_map = {}
    y_tm_map = {}
    ann_ok_map = {}
    K_sd = n_zf + n_latent_sd
    W_s_sd = np.zeros((S, K_sd), dtype=np.float64)
    W_sd_tm = np.zeros((K_sd, n_tm), dtype=np.float64)
    W_sd_h = np.zeros((K_sd, H), dtype=np.float64)

    for u in tr_ids:
        hs = list(labels[u])
        ss = features[u]
        wu = (2.0 / (5.0 + len(hs))) if p_weights is None else float(p_weights[u])
        ann_hs = [h for h in hs if herb_ann[h]]
        if ann_hs:
            # Soft presence in [0, 1]: 0.5*mean + 0.5*max captures both core & salient efficacy/meridian!
            zf_sub = herb_zf[ann_hs]
            tm_sub = herb_tm[ann_hs]
            y_zf = 0.60 * zf_sub.mean(axis=0) + 0.40 * zf_sub.max(axis=0)
            y_tm = 0.60 * tm_sub.mean(axis=0) + 0.40 * tm_sub.max(axis=0)
            ok = 1.0
        else:
            y_zf = np.zeros(n_zf, dtype=np.float32)
            y_tm = np.zeros(n_tm, dtype=np.float32)
            ok = 0.0
        lat_sub = herb_lat[hs]
        y_lat = lat_sub.mean(axis=0)
        y_lat = y_lat / max(float(y_lat.max()), 1e-6)
        y_sd = np.concatenate([y_zf, y_lat]).astype(np.float32)

        y_sd_map[u] = y_sd
        y_tm_map[u] = y_tm.astype(np.float32)
        ann_ok_map[u] = ok

        sw = wu / np.sqrt(len(ss))
        for s in ss:
            W_s_sd[s] += sw * y_sd
        if ok > 0:
            W_sd_tm += wu * np.outer(y_sd, y_tm)
        W_sd_h[:, hs] += wu * y_sd[:, None] / np.sqrt(len(hs))

    # 3. Build row-normalized / symmetrically normalized 4-layer SDTKG propagation matrices
    # Explicit symbolic routing matrices (use column/row normalized PPMI for crisp specificity!)
    A_tm_h_raw = herb_tm.T.astype(np.float64)  # [28, H]
    A_tm_h_sym = _sym_norm(A_tm_h_raw).astype(np.float32)
    A_tm_h_col = _row_norm(A_tm_h_raw.T).T.astype(np.float32)  # herb-normalized: sums to 1 per herb

    A_sd_h_ppmi = _ppmi(W_sd_h, cds=0.75) + 0.25 * np.log1p(W_sd_h * 5.0)
    A_sd_h_sym = _sym_norm(A_sd_h_ppmi).astype(np.float32)
    A_sd_h_col = _row_norm(A_sd_h_ppmi.T).T.astype(np.float32)

    A_s_sd_ppmi = _ppmi(W_s_sd, cds=0.75) + 0.25 * np.log1p(W_s_sd * 5.0)
    A_s_sd_sym = _sym_norm(A_s_sd_ppmi).astype(np.float32)
    A_s_sd_row = _row_norm(A_s_sd_ppmi).astype(np.float32)

    A_sd_tm_ppmi = _ppmi(W_sd_tm, cds=0.75) + 0.25 * np.log1p(W_sd_tm * 5.0)
    A_sd_tm_sym = _sym_norm(A_sd_tm_ppmi).astype(np.float32)
    A_sd_tm_row = _row_norm(A_sd_tm_ppmi).astype(np.float32)

    # Also build authentic TCM-KG symptom->treatment prior [S, 28] and herb->treatment [H, 28]
    kg = build_tcm_knowledge_graph(herbs, data['symptoms'], data['herb_bge'])
    # Init feature projections for SD and TM nodes so embeddings start semantically anchored!
    # SD profile in [26+28=54] space; TM profile in [28] one-hot + SD co-occ
    sd_init_feat = np.hstack([
        np.vstack([np.eye(n_zf, dtype=np.float32), np.zeros((n_latent_sd, n_zf), dtype=np.float32)]),
        A_sd_tm_row.astype(np.float32),
    ]).astype(np.float32)  # [K_SD, 54]

    return {
        'K_sd': K_sd,
        'n_zf': n_zf,
        'n_tm': n_tm,
        'A_s_sd_sym': torch.from_numpy(A_s_sd_sym),     # [S, K_SD]
        'A_s_sd_row': torch.from_numpy(A_s_sd_row),     # [S, K_SD]
        'A_sd_tm_sym': torch.from_numpy(A_sd_tm_sym),   # [K_SD, 28]
        'A_sd_tm_row': torch.from_numpy(A_sd_tm_row),   # [K_SD, 28]
        'A_tm_h_sym': torch.from_numpy(A_tm_h_sym),     # [28, H]
        'A_tm_h_col': torch.from_numpy(A_tm_h_col),     # [28, H]
        'A_sd_h_sym': torch.from_numpy(A_sd_h_sym),     # [K_SD, H]
        'A_sd_h_col': torch.from_numpy(A_sd_h_col),     # [K_SD, H]
        'sd_init_feat': torch.from_numpy(sd_init_feat), # [K_SD, 54]
        'herb_tm_bin': torch.from_numpy(herb_tm),       # [H, 28]
        'sym_eff_kg': torch.from_numpy(kg['sym_eff_kg']),
        'y_sd_map': y_sd_map,
        'y_tm_map': y_tm_map,
        'ann_ok_map': ann_ok_map,
    }


def _prob_to_logit(p, lo=1e-4, hi=0.999):
    pc = np.clip(p.astype(np.float64), lo, hi)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def get_or_build_dual_priors(data, tr_ids, weight_mode, fold_tag, va_ids=None, test_ids=None, n_inner=4, use_krr=True):
    """Return strictly leak-free cached inner-block OOF priors:
      - gb_tr_mat [N_tr_fold, H], gb_va [N_va, H], gb_ts [N_ts, H]
      - krr_tr_mat [N_tr_fold, H], krr_va [N_va, H], krr_ts [N_ts, H] (in smooth log-odds space!)
    Cached to `presrecst_lab/prior_cache/{fold_tag}__{weight_mode}.npz` so all PresRecST++ models share them!
    """
    _PRIOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exact1_a = 0.25 if weight_mode in ('dedup_f1', 'dedup_f1_sh075') else 0.55
    tag_krr = 'dual' if use_krr else 'gb'
    cpath = _PRIOR_CACHE_DIR / f'{fold_tag}__{weight_mode}__{tag_krr}.npz'
    sorted_tr = np.array(sorted(tr_ids), dtype=np.int64)
    H = data['num_herbs']

    if cpath.exists():
        z = np.load(cpath)
        return {
            'tr_ids': z['tr_ids'],
            'gb_tr': z['gb_tr'],
            'gb_va': z['gb_va'] if 'gb_va' in z and z['gb_va'].ndim == 2 else None,
            'gb_ts': z['gb_ts'] if 'gb_ts' in z and z['gb_ts'].ndim == 2 else None,
            'krr_tr': z['krr_tr'] if use_krr else None,
            'krr_va': z['krr_va'] if (use_krr and 'krr_va' in z and z['krr_va'].ndim == 2) else None,
            'krr_ts': z['krr_ts'] if (use_krr and 'krr_ts' in z and z['krr_ts'].ndim == 2) else None,
        }

    gb_kw = dict(DEFAULT_GB_KWARGS)
    gb_kw['imp_weight_power'] = 0.0 if weight_mode == 'f1' else 1.0
    gb_kw['use_transductive_ss'] = True
    gb_kw['use_tcm_sym_syn'] = True
    gb_kw['syn_beta'] = 0.45
    gb_kw['exact1_alpha'] = exact1_a
    gb_kw['exact1_m'] = 5.0
    gb_kw['spike_debias'] = 0.40

    krr_kw = dict(
        l2_reg=2.5, target_power=1.00, weight_mode=weight_mode,
        use_transductive_ss=True, use_tcm_sym_syn=True,
    )

    uid2local = {int(u): i for i, u in enumerate(sorted_tr)}
    gb_tr = np.empty((len(sorted_tr), H), dtype=np.float32)
    krr_tr = np.empty((len(sorted_tr), H), dtype=np.float32) if use_krr else None

    blocks = np.array_split(sorted_tr, n_inner)
    for k in range(n_inner):
        in_va = blocks[k].tolist()
        in_tr = np.concatenate([blocks[j] for j in range(n_inner) if j != k]).tolist()
        idx_va = [uid2local[u] for u in in_va]

        sw = _gb_multiplier_weights(data, in_tr, weight_mode)
        if sw is not None:
            mw = float(np.mean(list(sw.values())))
            sw = {u: v / max(mw, 1e-8) for u, v in sw.items()}
        gb = GraphBayesPP(**gb_kw).fit(data, in_tr, sample_weights=sw)
        gb_tr[idx_va] = gb.predict(data, in_va).astype(np.float32)

        if use_krr:
            km = HypergraphKRRModel(**krr_kw).fit(data, in_tr)
            krr_tr[idx_va] = _prob_to_logit(km.predict(data, in_va))

    sw_full = _gb_multiplier_weights(data, sorted_tr.tolist(), weight_mode)
    if sw_full is not None:
        mw = float(np.mean(list(sw_full.values())))
        sw_full = {u: v / max(mw, 1e-8) for u, v in sw_full.items()}
    gb_full = GraphBayesPP(**gb_kw).fit(data, sorted_tr.tolist(), sample_weights=sw_full)
    gb_va = gb_full.predict(data, va_ids).astype(np.float32) if va_ids is not None else np.array([], dtype=np.float32)
    gb_ts = gb_full.predict(data, test_ids).astype(np.float32) if test_ids is not None else np.array([], dtype=np.float32)

    save_dict = dict(tr_ids=sorted_tr, gb_tr=gb_tr, gb_va=gb_va, gb_ts=gb_ts)
    if use_krr:
        km_full = HypergraphKRRModel(**krr_kw).fit(data, sorted_tr.tolist())
        krr_va = _prob_to_logit(km_full.predict(data, va_ids)) if va_ids is not None else np.array([], dtype=np.float32)
        krr_ts = _prob_to_logit(km_full.predict(data, test_ids)) if test_ids is not None else np.array([], dtype=np.float32)
        save_dict.update(krr_tr=krr_tr, krr_va=krr_va, krr_ts=krr_ts)

    # Atomic save via temp file to stay safe across parallel workers
    tmp = cpath.with_suffix('.tmp.npz')
    np.savez(tmp, **save_dict)
    try:
        tmp.replace(cpath)
    except OSError:
        if tmp.exists():
            tmp.unlink()
    return {
        'tr_ids': sorted_tr,
        'gb_tr': gb_tr,
        'gb_va': gb_va if gb_va.ndim == 2 else None,
        'gb_ts': gb_ts if gb_ts.ndim == 2 else None,
        'krr_tr': krr_tr if use_krr else None,
        'krr_va': save_dict['krr_va'] if (use_krr and save_dict['krr_va'].ndim == 2) else None,
        'krr_ts': save_dict['krr_ts'] if (use_krr and save_dict['krr_ts'].ndim == 2) else None,
    }


def compute_sdtkg_treatment_em_herb_shift(data, damp=0.10):
    """Interpretable 28-Treatment-Method EM herb log-prior shift (ZERO test labels, ZERO collapsed topics!).
    Uses authentic Chinese Pharmacopoeia 28 therapeutic efficacies (治法) as the latent mixture topics.
    """
    feats, labs, herbs = data['features'], data['labels'], data['herbs']
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    _, herb_tm, herb_ann = get_raw_herb_attributes(herbs)
    K = herb_tm.shape[1]

    # Fold-free prescription-level soft membership in 28 official treatment methods (F1-weighted!)
    P_s_k = np.zeros((K, S), dtype=np.float64)
    P_l_k = np.zeros((K, 6), dtype=np.float64)
    P_h_k = np.zeros((K, H), dtype=np.float64)
    pi_w = np.zeros(K, dtype=np.float64)
    seen_s = set()

    for u in tr_ids:
        hs = list(labels[u]) if 'labels' in locals() else list(labs[u])
        ann_hs = [h for h in hs if herb_ann[h]]
        if not ann_hs:
            continue
        wf1 = 2.0 / (5.0 + len(hs))
        wk = herb_tm[ann_hs].mean(axis=0).astype(np.float64)
        ws = wk.sum()
        if ws <= 1e-8:
            continue
        wk = (wk / ws) * wf1
        pi_w += wk
        ss = feats[u]
        P_l_k[:, min(len(ss), 6) - 1] += wk
        for s in ss:
            P_s_k[:, s] += wk
            seen_s.add(s)
        P_h_k[:, hs] += wk[:, None]

    pi_tr = pi_w / pi_w.sum()
    P_s_k = (P_s_k + 0.5) / (P_s_k.sum(axis=1, keepdims=True) + 0.5 * S)
    P_l_k = (P_l_k + 0.5) / (P_l_k.sum(axis=1, keepdims=True) + 3.0)
    P_h_k = (P_h_k + 0.5) / (pi_w[:, None] + 0.5)

    log_ps, log_pl = np.log(P_s_k), np.log(P_l_k)
    LL = np.zeros((len(ts_ids), K), dtype=np.float64)
    for i, u in enumerate(ts_ids):
        ss = [s for s in feats[u] if s in seen_s]
        lb = min(len(feats[u]), 6) - 1
        LL[i] = log_pl[:, lb] + (log_ps[:, ss].sum(axis=1) if ss else 0.0)

    pi = pi_tr.copy()
    for _ in range(300):
        lp = LL + np.log(np.maximum(pi, 1e-12))[None, :]
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
        pi = (1.0 - damp) * p.mean(axis=0) + damp * pi_tr
        pi /= pi.sum()

    h_tr = np.maximum(pi_tr @ P_h_k, 1e-6)
    h_em = np.maximum(pi @ P_h_k, 1e-6)
    log_ratio = np.clip(np.log(h_em / h_tr), -0.35, 0.45).astype(np.float32)
    return log_ratio, pi_tr, pi
