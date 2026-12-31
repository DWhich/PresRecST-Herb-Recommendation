"""Round-2 Unsupervised Domain-Shift Calibration & Pharmacopoeia Alias Transfer (Zero Test Labels).
Provides:
  1. Convex 5-Regime EM Domain Mixture Estimator + Per-Query P(modern | S) Router
  2. Regularized 24-Topic NMF-EM Herb Prior Shift Calibration
  3. Posterior-Gated Chinese Pharmacopoeia Alias & Starved-Herb Transfer (Tier-1 Safe vs Tier-2 Modern)
"""
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.decomposition import NMF

from kdhr_lab.domain_eval import build_domain_slices, compute_oof_test_prob


# Tier-1 Safe: Exact botanical synonyms where modern name already has strong train support (100-2173)
ALIAS_TIER1_SAFE = [
    ('麦门冬', '麦冬', 0.65),
    ('天门冬', '天冬', 0.65),
    ('芍药', '白芍', 0.50),
    ('芍药', '赤芍', 0.18),
    ('茵陈蒿', '茵陈', 0.60),
    ('竹叶', '淡竹叶', 0.50),
    ('茴香', '小茴香', 0.50),
    ('牵牛', '牵牛子', 0.55),
    ('益智', '益智仁', 0.55),
    ('牛蒡', '牛蒡子', 0.55),
    ('牡丹', '牡丹皮', 0.55),
    ('车前', '车前子', 0.55),
    ('沙参', '北沙参', 0.35),
]

# Tier-2 Starved: Official Chinese Pharmacopoeia mandatory/modern replacements starved in ancient train
ALIAS_TIER2_STARVED = [
    ('杏仁', '苦杏仁', 0.55),
    ('犀角', '水牛角', 0.70),
    ('牛黄', '人工牛黄', 0.45),
    ('何首乌', '制何首乌', 0.35),
    ('人参', '党参', 0.30),
    ('人参', '黄芪', 0.28),
]


def compute_em_regime_posteriors(data, reg_alpha=0.10):
    """Fit convex 5-regime EM purely on train regimes & unlabeled test symptom distribution."""
    sinfo = build_domain_slices(data)
    tp = compute_oof_test_prob(data)
    feats, tr_ids, ts_ids, S = data['features'], data['train_ids'], data['test_ids'], data['num_symptoms']
    m = sinfo['masks']

    regimes = [
        ('ShortFolk',   m['short']),
        ('LongAncOnly', (~m['short']) & m['anc_only']),
        ('LongNeutral', (~m['short']) & (~m['anc_only']) & (~m['mod_any'])),
        ('LongModMix',  (~m['short']) & m['mod_any'] & (~m['mod_only'])),
        ('LongModOnly', (~m['short']) & m['mod_only']),
    ]
    K = len(regimes)
    P_s_z = np.zeros((K, S), dtype=np.float64)
    pi_tr = np.zeros(K, dtype=np.float64)
    for k, (_, mask) in enumerate(regimes):
        pi_tr[k] = float(mask.mean())
        for i, u in enumerate(tr_ids):
            if mask[i]:
                for s in feats[u]:
                    P_s_z[k, s] += 1.0
    P_s_z = (P_s_z + 0.5) / (P_s_z.sum(axis=1, keepdims=True) + 0.5 * S)

    ts_cnt = np.bincount([s for u in ts_ids for s in feats[u]], minlength=S).astype(np.float64)
    ts_p = ts_cnt / ts_cnt.sum()
    pi = pi_tr.copy()
    for _ in range(250):
        denom = np.maximum(pi @ P_s_z, 1e-12)
        post = (pi[:, None] * P_s_z) / denom[None, :]
        pi_new = post @ ts_p
        pi = (1.0 - reg_alpha) * pi_new + reg_alpha * pi_tr
    pi = pi / pi.sum()

    def _query_p_mod(uids, ratios):
        log_p = np.log(np.maximum(P_s_z, 1e-12))
        log_pi = np.log(np.maximum(pi, 1e-12))
        out = np.zeros(len(uids), dtype=np.float32)
        for i, u in enumerate(uids):
            ss = feats[u]
            # Average log-likelihood across symptoms to avoid over-confidence on long symptom sets
            ll = log_pi + log_p[:, ss].mean(axis=1)
            ll -= ll.max()
            p = np.exp(ll)
            p /= p.sum()
            p_em_mod = float(p[3] + p[4])  # LongModMix + LongModOnly
            # Smoothly blend with covariate-shift ratio probability
            p_cov = float(1.0 / (1.0 + np.exp(-np.log(max(float(ratios[i]), 1e-4)) / 0.75)))
            out[i] = 0.50 * p_em_mod + 0.50 * p_cov
        return out

    return {
        'regime_names': [r[0] for r in regimes],
        'pi_tr': pi_tr,
        'pi_em': pi,
        'p_mod_tr': _query_p_mod(tr_ids, tp['ratio_tr']),
        'p_mod_ts': _query_p_mod(ts_ids, tp['ratio_ts']),
        'ratio_tr': tp['ratio_tr'],
        'ratio_ts': tp['ratio_ts'],
    }


def compute_presc_joint_em_posteriors(data, reg_alpha=0.10):
    """Exact prescription-level Joint (|S_u|, sum log P(s|z)) 5-regime EM (zero test labels)."""
    sinfo = build_domain_slices(data)
    tp = compute_oof_test_prob(data)
    feats, tr_ids, ts_ids, S = data['features'], data['train_ids'], data['test_ids'], data['num_symptoms']
    m = sinfo['masks']

    regimes = [
        ('ShortFolk',   m['short']),
        ('LongAncOnly', (~m['short']) & m['anc_only']),
        ('LongNeutral', (~m['short']) & (~m['anc_only']) & (~m['mod_any']),),
        ('LongModMix',  (~m['short']) & m['mod_any'] & (~m['mod_only'])),
        ('LongModOnly', (~m['short']) & m['mod_only']),
    ]
    K = len(regimes)
    P_s_z = np.zeros((K, S), dtype=np.float64)
    P_l_z = np.zeros((K, 6), dtype=np.float64)
    pi_tr = np.zeros(K, dtype=np.float64)
    seen_s = set()
    for k, r in enumerate(regimes):
        mask = r[1]
        pi_tr[k] = float(mask.mean())
        for i, u in enumerate(tr_ids):
            if mask[i]:
                ss = feats[u]
                P_l_z[k, min(len(ss), 6) - 1] += 1.0
                for s in ss:
                    P_s_z[k, s] += 1.0
                    seen_s.add(s)
    P_s_z = (P_s_z + 0.5) / (P_s_z.sum(axis=1, keepdims=True) + 0.5 * S)
    P_l_z = (P_l_z + 0.5) / (P_l_z.sum(axis=1, keepdims=True) + 3.0)
    log_ps, log_pl = np.log(P_s_z), np.log(P_l_z)

    def _ll(uids):
        LL = np.zeros((len(uids), K), dtype=np.float64)
        for i, u in enumerate(uids):
            ss = [s for s in feats[u] if s in seen_s]
            lb = min(len(feats[u]), 6) - 1
            LL[i] = log_pl[:, lb] + (log_ps[:, ss].sum(axis=1) if ss else 0.0)
        return LL

    LL_ts = _ll(ts_ids)
    pi = pi_tr.copy()
    for _ in range(300):
        lp = LL_ts + np.log(np.maximum(pi, 1e-12))[None, :]
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
        pi = (1.0 - reg_alpha) * p.mean(axis=0) + reg_alpha * pi_tr
        pi /= pi.sum()

    def _query_post(uids, ratios, cov_w=0.45):
        LL = _ll(uids)
        lp = LL + np.log(np.maximum(pi, 1e-12))[None, :]
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
        p_em_mod = p[:, 3] + p[:, 4]
        p_cov = 1.0 / (1.0 + np.exp(-np.log(np.maximum(ratios, 1e-4)) / 0.75))
        return ((1.0 - cov_w) * p_em_mod + cov_w * p_cov).astype(np.float32), p.astype(np.float32)

    pm_tr, post_tr = _query_post(tr_ids, tp['ratio_tr'])
    pm_ts, post_ts = _query_post(ts_ids, tp['ratio_ts'])
    return {
        'regime_names': [r[0] for r in regimes],
        'pi_tr': pi_tr, 'pi_em': pi,
        'p_mod_tr': pm_tr, 'p_mod_ts': pm_ts,
        'post_tr': post_tr, 'post_ts': post_ts,
        'ratio_tr': tp['ratio_tr'], 'ratio_ts': tp['ratio_ts'],
    }


def compute_regularized_nmf_herb_shift(data, n_topics=24, damp=0.08):
    """Regularized NMF-EM herb log-prior shift delta_log_h (strictly zero test labels)."""
    feats, labs = data['features'], data['labels']
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']

    Y = lil_matrix((len(tr_ids), H), dtype=np.float32)
    for i, u in enumerate(tr_ids):
        for h in labs[u]:
            Y[i, h] = 1.0
    nmf = NMF(n_components=n_topics, init='nndsvda', random_state=2026, max_iter=150)
    W = nmf.fit_transform(Y.tocsr())
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    P_s_k = np.zeros((n_topics, S), dtype=np.float64)
    P_h_k = np.zeros((n_topics, H), dtype=np.float64)
    for i, u in enumerate(tr_ids):
        wi = W[i]
        for s in feats[u]:
            P_s_k[:, s] += wi
        for h in labs[u]:
            P_h_k[:, h] += wi
    pi_tr = W.mean(axis=0)
    P_s_k = (P_s_k + 0.5) / (P_s_k.sum(axis=1, keepdims=True) + 0.5 * S)
    P_h_k = (P_h_k + 0.5) / (W.sum(axis=0)[:, None] + 0.5)

    ts_cnt = np.bincount([s for u in ts_ids for s in feats[u]], minlength=S).astype(np.float64)
    ts_p = ts_cnt / ts_cnt.sum()
    pi = pi_tr.copy()
    for _ in range(250):
        denom = np.maximum(pi @ P_s_k, 1e-12)
        post = (pi[:, None] * P_s_k) / denom[None, :]
        pi = (1.0 - damp) * (post @ ts_p) + damp * pi_tr
    pi = pi / pi.sum()

    h_tr = np.maximum(pi_tr @ P_h_k, 1e-6)
    h_em = np.maximum(pi @ P_h_k, 1e-6)
    log_ratio = np.clip(np.log(h_em / h_tr), -0.35, 0.45).astype(np.float32)
    return log_ratio


def apply_alias_transfer_on_probs(probs, herbs, p_mod, strength_safe=0.0, strength_starved=0.0, conserve_source=0.75):
    """Transfer probability mass from ancient herb names to exact modern Chinese Pharmacopoeia names,
    gated smoothly by per-query P(modern | S).
    probs: non-negative [N, H] probability matrix.
    """
    out = probs.astype(np.float64).copy()
    n2h = {h: i for i, h in enumerate(herbs)}
    g = np.asarray(p_mod, dtype=np.float64)

    def _apply_pairs(pairs, strength):
        if strength <= 0.0:
            return
        # Accumulate outgoing fractions per source so total outflow never exceeds 0.85
        src_map = {}
        for a, b, frac in pairs:
            if a in n2h and b in n2h:
                src_map.setdefault(n2h[a], []).append((n2h[b], frac * strength))
        for ia, targets in src_map.items():
            tot_f = sum(f for _, f in targets)
            scale = min(1.0, 0.85 / max(tot_f, 1e-8))
            src_mass = out[:, ia].copy()
            moved = np.zeros_like(src_mass)
            for ib, f in targets:
                dm = src_mass * np.clip(g * f * scale, 0.0, 0.85)
                out[:, ib] += dm
                moved += dm
            out[:, ia] = np.maximum(0.0, out[:, ia] - conserve_source * moved)

    _apply_pairs(ALIAS_TIER1_SAFE, strength_safe)
    _apply_pairs(ALIAS_TIER2_STARVED, strength_starved)
    return out.astype(np.float32)
