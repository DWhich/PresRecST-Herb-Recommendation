"""Round-5 Native Stage-2 Meta-Ranker (Strictly Exact-F1 Dedup-EM, Fold-Local Leak-Free):
1. HistGradientBoostingClassifier (LightGBM-equivalent histogram GBDT)
2. Pairwise-Graph-Biased Cross-Candidate Set-Transformer (2-layer Pre-LN Self-Attention across Top-30
   candidate herbs with learnable 君臣佐使 H-H attention bias from P_hh_refine, B_ease, A_hh_kg_off!)
Uses compact family-regime aggregated signals (avoids 40-column collinearity/overfitting) +
chief-complaint P(h|s_0) lift + exact-set fold-local support + herb 1s/Ms rate + Presc-Joint-EM context!
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['LOKY_MAX_CPU_COUNT'] = '8'
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import load_competition_data, make_block_kfold_splits, per_user_f1_at_5, scores_to_top5
from kdhr_lab.domain_calibration import compute_em_regime_posteriors, compute_presc_joint_em_posteriors
from kdhr_lab.domain_eval import build_domain_slices
from kdhr_lab.ensemble_optimizer import calibrate_scores
from kdhr_lab.graph_builder import build_fold_graphs, make_prescription_weights


def scatter_cand_scores(cand_idx, vals, H):
    N = cand_idx.shape[0]
    out = np.full((N, H), -1000.0, dtype=np.float32)
    out[np.arange(N)[:, None], cand_idx] = vals.astype(np.float32)
    return out


# All authentic Exact-F1 Dedup-EM models (Round-4 + Round-5 + top Round-1 classical anchors)
# Format: (name, rnd, calib_mode, regime_bucket, family_tag)
R5_POOL_SPECS = [
    # --- Round-5 Closed-Form (Transductive + 150-pair SynKG + Exact1S + SpikeDebias) ---
    ('R5_GB_TransSyn_SH075',               'r5', 'norm_sigmoid', 'f1',  'gb'),
    ('R5_GB_TransSyn_EM050',               'r5', 'norm_sigmoid', 'mid', 'gb'),
    ('R5_GB_TransSyn_Sp_EM050',            'r5', 'norm_sigmoid', 'mid', 'gb'),
    ('R5_GB_TransSyn_EM065',               'r5', 'norm_sigmoid', 'mid', 'gb'),
    ('R5_GB_TransSyn_Sp_EM065',            'r5', 'norm_sigmoid', 'mid', 'gb'),
    ('R5_GB_TransSyn_JEM065',              'r5', 'norm_sigmoid', 'mid', 'gb'),
    ('R5_GB_TransSyn_EM075',               'r5', 'norm_sigmoid', 'hi',  'gb'),
    ('R5_GB_TransSyn_Sp_EM075',            'r5', 'norm_sigmoid', 'hi',  'gb'),
    ('R5_GB_TransSyn_EM090',               'r5', 'norm_sigmoid', 'hi',  'gb'),

    ('R5_HyperKRR_TransSyn_SH075_P100',    'r5', 'norm_pos',     'f1',  'krr'),
    ('R5_HyperKRR_TransSyn_SH075_H065',    'r5', 'norm_pos',     'f1',  'krr'),
    ('R5_HyperKRR_TransSyn_EM050_P100',    'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_EM055_H065',    'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_EM065_P100',    'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_EM065_P100_L4', 'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_JEM065_P100',   'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_JEM065_L4',     'r5', 'norm_pos',     'mid', 'krr'),
    ('R5_HyperKRR_TransSyn_EM075_P100',    'r5', 'norm_pos',     'hi',  'krr'),
    ('R5_HyperKRR_TransSyn_EM075_H065',    'r5', 'norm_pos',     'hi',  'krr'),
    ('R5_HyperKRR_TransSyn_EM090_P100',    'r5', 'norm_pos',     'hi',  'krr'),

    ('R5_GraphRidge_TransSyn_SH075',       'r5', 'norm_pos',     'f1',  'ridge'),
    ('R5_GraphRidge_TransSyn_EM065',       'r5', 'norm_pos',     'mid', 'ridge'),

    # --- Round-5 Deep Neural (R5 Inner-OOF Prior + 150-pair SynKG + SWA-EMA) ---
    ('R5_KGUlt_HyperDCN_R5P_SH075',        'r5', 'norm_sigmoid', 'f1',  'ult'),
    ('R5_KGUlt_HyperDCN_R5P_EM050',        'r5', 'norm_sigmoid', 'mid', 'ult'),
    ('R5_KGUlt_HyperDCN_R5P_EM065',        'r5', 'norm_sigmoid', 'mid', 'ult'),
    ('R5_KGUlt_HyperDCN_R5P_EM065_s2',     'r5', 'norm_sigmoid', 'mid', 'ult'),
    ('R5_KGUlt_HyperDCN_R5P_JEM065',       'r5', 'norm_sigmoid', 'mid', 'ult'),
    ('R5_KGUlt_HyperDCN_R5P_EM065_HYB',    'r5', 'softmax',      'mid', 'ult'),
    ('R5_KGUlt_HyperDCN_R5P_EM075_s2',     'r5', 'norm_sigmoid', 'hi',  'ult'),

    ('R5_KGUlt_GNN_R5P_SH075',             'r5', 'norm_sigmoid', 'f1',  'gnn'),
    ('R5_KGUlt_GNN_R5P_EM065',             'r5', 'norm_sigmoid', 'mid', 'gnn'),

    ('R5_KGApex_SWA_EM050',                'r5', 'norm_sigmoid', 'mid', 'apex'),
    ('R5_KGApex_SWA_EM065',                'r5', 'norm_sigmoid', 'mid', 'apex'),
    ('R5_KGApex_SWA_EM065_CE',             'r5', 'softmax',      'mid', 'apex'),

    ('R5_SynAttn_SWA_SH075',               'r5', 'norm_sigmoid', 'f1',  'syn'),
    ('R5_SynAttn_SWA_EM060',               'r5', 'norm_sigmoid', 'mid', 'syn'),

    ('R5_KDHRMax_CosF1CE_EM065',           'r5', 'softmax',      'mid', 'max'),

    # --- Round-4 Exact-F1 Dedup-EM Champions ---
    ('R4_GB_DedupF1_SH075',                'r4', 'norm_sigmoid', 'f1',  'gb'),
    ('R4_KGApex_DedupF1_SH075',            'r4', 'norm_sigmoid', 'f1',  'apex'),
    ('R4_KGUlt_HyperDCN_DedupF1_SH075',    'r4', 'norm_sigmoid', 'f1',  'ult'),
    ('R4_GB_DedupF1_EM060',                'r4', 'norm_sigmoid', 'mid', 'gb'),
    ('R4_KGApex_DedupF1_EM075',            'r4', 'norm_sigmoid', 'hi',  'apex'),
    ('R4_KGUlt_HyperDCN_DedupF1_EM075',    'r4', 'norm_sigmoid', 'hi',  'ult'),
    ('R4_SynAttn_DedupF1_EM075',           'r4', 'norm_sigmoid', 'hi',  'syn'),
    ('R4_GB_DedupF1_EM090',                'r4', 'norm_sigmoid', 'hi',  'gb'),
    ('R4_GB_DedupF1_9Reg090',              'r4', 'norm_sigmoid', 'hi',  'gb'),
    ('R4_KGApex_DedupF1_EM100',            'r4', 'norm_sigmoid', 'hi',  'apex'),
    ('R4_KGUlt_HyperDCN_DedupF1_EM100',    'r4', 'norm_sigmoid', 'hi',  'ult'),
    ('R4_KGUlt_HyperDCN_DedupF1_9Reg100',  'r4', 'softmax',      'hi',  'ult'),

    # --- Top Round-1 Classical Exact-F1 Anchors (diversity) ---
    ('U3_KDHR_Ult_HyperDCN_F1BCE',         'r1', 'norm_sigmoid', 'f1',  'ult'),
    ('U4_KDHR_Ult_HyperDCN_F1ASL',         'r1', 'softmax',      'f1',  'ult'),
    ('U1_KDHR_Ult_GNN_F1BCE',              'r1', 'norm_sigmoid', 'f1',  'gnn'),
    ('A1_KDHR_Apex_CosF1BCE',              'r1', 'norm_sigmoid', 'f1',  'apex'),
    ('M8_Full_KDHRMax_CosF1CE',            'r1', 'softmax',      'f1',  'max'),
    ('K6_HyperKRR_L2_2.5_H0.65',           'r1', 'norm_pos',     'f1',  'krr'),
    ('R2_KGApex_F1_BCE',                   'r2', 'norm_sigmoid', 'f1',  'apex'),
]


def load_r5_pool(power=0.88, f100_weight=0.45):
    base = Path(__file__).resolve().parent
    dir_map = {
        'r1': (base / 'cache_block',    base / 'cache_test_block', base / 'cache_test_full100'),
        'r2': (base / 'cache_block_r2', base / 'cache_test_r2',    base / 'cache_test_r2_full100'),
        'r4': (base / 'cache_block_r4', base / 'cache_test_r4',    base / 'cache_test_r4_full100'),
        'r5': (base / 'cache_block_r5', base / 'cache_test_r5',    base / 'cache_test_r5_full100'),
    }
    oof_p, ts_p, meta = {}, {}, {}
    for name, rnd, mode, reg, fam in R5_POOL_SPECS:
        d_oof, d_ts, d_f100 = dir_map[rnd]
        p_oof, p_ts, p_f100 = d_oof / f'{name}.npy', d_ts / f'{name}.npy', d_f100 / f'{name}.npy'
        if not (p_oof.exists() and p_ts.exists()):
            continue
        oof_p[name] = calibrate_scores(np.load(p_oof), mode=mode, temp=1.0, power=power)
        c1 = calibrate_scores(np.load(p_ts), mode=mode, temp=1.0, power=power)
        if p_f100.exists():
            c2 = calibrate_scores(np.load(p_f100), mode=mode, temp=1.0, power=power)
            ts_p[name] = ((1.0 - f100_weight) * c1 + f100_weight * c2).astype(np.float32)
        else:
            ts_p[name] = c1
        meta[name] = (rnd, mode, reg, fam)
    return oof_p, ts_p, meta


def _mean_keys(d, ks, shape):
    ks = [k for k in ks if k in d]
    if not ks:
        return np.zeros(shape, dtype=np.float32)
    out = np.zeros(shape, dtype=np.float64)
    for k in ks:
        out += d[k]
    return (out / len(ks)).astype(np.float32)


def _geom_keys(d, ks, shape):
    ks = [k for k in ks if k in d]
    if not ks:
        return np.zeros(shape, dtype=np.float32)
    out = np.zeros(shape, dtype=np.float64)
    for k in ks:
        out += np.log(np.maximum(d[k], 1e-7))
    g = np.exp(out / len(ks))
    g /= np.maximum(g.sum(axis=1, keepdims=True), 1e-12)
    return g.astype(np.float32)


def build_fold_aux(data, tr_ids):
    g = build_fold_graphs(data, tr_ids, weight_mode='dedup_f1_sh075', use_tcm_kg=True, compute_ease=True, use_transductive_ss=True)
    feats, labs = data['features'], data['labels']
    S, H = data['num_symptoms'], data['num_herbs']
    h_len_sum = np.zeros(H, dtype=np.float64)
    h_cnt = np.zeros(H, dtype=np.float64)
    h_1s = np.zeros(H, dtype=np.float64)
    sym_h = np.zeros((S, H), dtype=np.float64)
    sym_w = np.zeros(S, dtype=np.float64)
    set_cnt = Counter()
    for u in tr_ids:
        ss = feats[u]; hs = list(labs[u]); nh = len(hs); ns = len(ss)
        w = 2.0 / (5.0 + nh)
        set_cnt[tuple(sorted(ss))] += 1
        h_len_sum[hs] += nh; h_cnt[hs] += 1.0
        if ns == 1: h_1s[hs] += 1.0
        for s in ss:
            sym_h[s, hs] += w; sym_w[s] += w
    h_mean_len = (h_len_sum + 6.5) / (h_cnt + 1.0)
    h_1s_rate = (h_1s + 0.7) / (h_cnt + 1.0)
    p_pop = (h_cnt + 0.1) / (len(tr_ids) + 0.1 * H)
    p_sh = (sym_h + 1.5 * p_pop[None, :]) / (sym_w[:, None] + 1.5)
    return {
        'P_hh_refine': g['P_hh_refine'].numpy().astype(np.float32),
        'B_ease': g['B_ease'].numpy().astype(np.float32),
        'A_hh_kg_off': g['A_hh_kg_off'].numpy().astype(np.float32),
        'M_sh_kg': g['M_sh_kg'].numpy().astype(np.float32),
        'sym_log_df': np.log1p(g['sym_df']).astype(np.float32),
        'herb_log_df': np.log1p(g['herb_df']).astype(np.float32),
        'h_mean_len': h_mean_len.astype(np.float32),
        'h_1s_rate': h_1s_rate.astype(np.float32),
        'p_sh': p_sh.astype(np.float32),
        'set_cnt': set_cnt,
    }


def extract_features(grp_mats, raw_list, user_ids, row_indices, cand_idx, aux, feats_dict, em_pm, jem_pm, em_rat):
    N, K = cand_idx.shape
    H = raw_list[0].shape[1]
    ar = np.arange(N)[:, None]
    g_names = sorted(grp_mats.keys())
    g_feats = np.stack([grp_mats[k][row_indices][ar, cand_idx] for k in g_names], axis=2).astype(np.float32)

    # Disagreement across all raw models
    M = len(raw_list)
    m_vals = np.empty((N, K, M), dtype=np.float32)
    votes = np.zeros((N, K), dtype=np.float32)
    for j, arr in enumerate(raw_list):
        sub = arr[row_indices][ar, cand_idx]
        m_vals[:, :, j] = sub
        rk = np.argsort(np.argsort(-sub, axis=1), axis=1)
        votes += (rk < 5).astype(np.float32)
    votes /= max(M, 1)
    m_std = m_vals.std(axis=2)
    m_max = m_vals.max(axis=2)
    m_min = m_vals.min(axis=2)
    m_med = np.median(m_vals, axis=2)

    gi = {k: i for i, k in enumerate(g_names)}
    c_f1 = g_feats[:, :, gi['reg_f1']]
    c_mid = g_feats[:, :, gi['reg_mid']]
    c_hi = g_feats[:, :, gi['reg_hi']]
    c_uni = g_feats[:, :, gi['uni_arith']]
    c_geo = g_feats[:, :, gi['uni_geom']]
    log_uni = np.log(np.maximum(c_uni, 1e-6))

    # Margins & ranks
    top1_v = c_uni[:, :1]
    top5_v = c_uni[:, 4:5]
    top6_v = c_uni[:, 5:6]
    ratio_top1 = c_uni / np.maximum(top1_v, 1e-6)
    gap_top5 = c_uni - top5_v
    gap_top6 = c_uni - top6_v
    z_in_q = (c_uni - c_uni.mean(axis=1, keepdims=True)) / (c_uni.std(axis=1, keepdims=True) + 1e-6)
    rk_f1 = np.argsort(np.argsort(-c_f1, axis=1), axis=1).astype(np.float32) / K
    rk_mid = np.argsort(np.argsort(-c_mid, axis=1), axis=1).astype(np.float32) / K
    rk_hi = np.argsort(np.argsort(-c_hi, axis=1), axis=1).astype(np.float32) / K
    rk_geo = np.argsort(np.argsort(-c_geo, axis=1), axis=1).astype(np.float32) / K

    # 2nd-order TCM 君臣佐使 coherence
    P5 = np.zeros((N, H), dtype=np.float32)
    P10 = np.zeros((N, H), dtype=np.float32)
    w5 = c_uni[:, :5] / np.maximum(c_uni[:, :5].sum(axis=1, keepdims=True), 1e-6)
    w10 = c_uni[:, :10] / np.maximum(c_uni[:, :10].sum(axis=1, keepdims=True), 1e-6)
    P5[ar, cand_idx[:, :5]] = w5
    P10[ar, cand_idx[:, :10]] = w10
    hh_ref5 = (P5 @ aux['P_hh_refine'])[ar, cand_idx]
    hh_ref10 = (P10 @ aux['P_hh_refine'])[ar, cand_idx]
    hh_ease10 = (P10 @ aux['B_ease'])[ar, cand_idx]
    hh_kg5 = (P5 @ aux['A_hh_kg_off'])[ar, cand_idx]
    hh_ref5_z = (hh_ref5 - hh_ref5.mean(axis=1, keepdims=True)) / (hh_ref5.std(axis=1, keepdims=True) + 1e-6)

    # Pairwise 君臣佐使 graph attention bias [N, 3, K, K] for CrossCandidateTransformer
    pair_edge = np.empty((N, 3, K, K), dtype=np.float32)
    P_ref, B_ea, A_kg = aux['P_hh_refine'], aux['B_ease'], aux['A_hh_kg_off']
    for i in range(N):
        ci = cand_idx[i]
        pair_edge[i, 0] = P_ref[np.ix_(ci, ci)]
        pair_edge[i, 1] = np.clip(B_ea[np.ix_(ci, ci)], -0.5, 0.5)
        pair_edge[i, 2] = A_kg[np.ix_(ci, ci)]

    M_sh = aux['M_sh_kg']
    p_sh = aux['p_sh']
    sdf = aux['sym_log_df']
    scnt = aux['set_cnt']
    msh_mean = np.empty((N, K), dtype=np.float32)
    msh_chief = np.empty((N, K), dtype=np.float32)
    chief_lift = np.empty((N, K), dtype=np.float32)
    q_len = np.empty((N, K), dtype=np.float32)
    q_is1 = np.empty((N, K), dtype=np.float32)
    q_cdf = np.empty((N, K), dtype=np.float32)
    q_mdf = np.empty((N, K), dtype=np.float32)
    q_excnt = np.empty((N, K), dtype=np.float32)

    for i, u in enumerate(user_ids):
        ss = feats_dict[u]; ci = cand_idx[i]
        sub = M_sh[ss][:, ci]
        msh_mean[i] = sub.mean(axis=0)
        msh_chief[i] = sub[0]
        ps = p_sh[ss][:, ci]
        chief_lift[i] = np.log((ps[0] + 1e-4) / (ps.mean(axis=0) + 1e-4))
        q_len[i] = math.log1p(len(ss))
        q_is1[i] = 1.0 if len(ss) == 1 else 0.0
        q_cdf[i] = sdf[ss[0]]
        q_mdf[i] = float(sdf[ss].min())
        q_excnt[i] = math.log1p(scnt.get(tuple(sorted(ss)), 0))

    h_ldf = aux['herb_log_df'][cand_idx]
    h_mlen = aux['h_mean_len'][cand_idx]
    h_1sr = aux['h_1s_rate'][cand_idx]
    q_pm = np.broadcast_to(em_pm[row_indices, None], (N, K)).astype(np.float32)
    q_jpm = np.broadcast_to(jem_pm[row_indices, None], (N, K)).astype(np.float32)
    q_lrat = np.broadcast_to(np.log(np.clip(em_rat[row_indices, None], 0.1, 20.0)), (N, K)).astype(np.float32)

    extra = np.stack([
        log_uni, c_hi - c_f1, c_mid - c_f1, c_uni - c_geo,
        m_std, m_max, m_min, m_med, votes,
        ratio_top1, gap_top5, gap_top6, z_in_q,
        rk_f1, rk_mid, rk_hi, rk_geo,
        hh_ref5, hh_ref10, hh_ease10, hh_kg5, hh_ref5_z,
        msh_mean, msh_chief, chief_lift,
        h_ldf, h_mlen, h_1sr,
        q_len, q_is1, q_cdf, q_mdf, q_excnt, q_pm, q_jpm, q_lrat,
    ], axis=2).astype(np.float32)
    X = np.concatenate([g_feats, extra], axis=2)
    return X, pair_edge, c_uni


class GraphBiasedCandTransformer(nn.Module):
    """2-Layer Pre-LN Self-Attention across Top-30 candidates with pairwise 君臣佐使 H-H attention bias."""
    def __init__(self, in_dim, d=96, n_heads=4, dropout=0.22):
        super().__init__()
        self.n_heads = n_heads
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.edge_proj1 = nn.Conv2d(3, n_heads, kernel_size=1)
        self.edge_proj2 = nn.Conv2d(3, n_heads, kernel_size=1)
        nn.init.zeros_(self.edge_proj1.weight); nn.init.zeros_(self.edge_proj1.bias)
        nn.init.zeros_(self.edge_proj2.weight); nn.init.zeros_(self.edge_proj2.bias)
        self.ln1 = nn.LayerNorm(d)
        self.attn1 = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn1 = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.ln3 = nn.LayerNorm(d)
        self.attn2 = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ln4 = nn.LayerNorm(d)
        self.ffn2 = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.base_scale = nn.Parameter(torch.tensor(1.0))
        self.base_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, edge, base_logit):
        B, K, _ = x.shape
        h = self.in_proj(x)
        h1 = self.ln1(h)
        m1 = self.edge_proj1(edge).reshape(B * self.n_heads, K, K)
        h = h + self.attn1(h1, h1, h1, attn_mask=m1, need_weights=False)[0]
        h = h + self.ffn1(self.ln2(h))
        h2 = self.ln3(h)
        m2 = self.edge_proj2(edge).reshape(B * self.n_heads, K, K)
        h = h + self.attn2(h2, h2, h2, attn_mask=m2, need_weights=False)[0]
        h = h + self.ffn2(self.ln4(h))
        return self.base_scale * base_logit + self.base_bias + self.head(h).squeeze(-1)


def train_attn_fold(X_tr, E_tr, Y_tr, W_tr, B_tr, tr_uids, feats, X_va, E_va, B_va, X_ts, E_ts, B_ts, seed=2026, epochs=18):
    torch.set_num_threads(8)
    torch.manual_seed(seed); np.random.seed(seed)
    # Rao-Blackwellize over identical (sorted_set, first_sym) so chief_lift is preserved exactly!
    grp = defaultdict(list)
    for i, u in enumerate(tr_uids):
        ss = feats[u]
        grp[(tuple(sorted(ss)), ss[0], round(float(B_tr[i, 0]), 4))].append(i)
    nu = len(grp); K, Fdim = X_tr.shape[1], X_tr.shape[2]
    Xu = np.empty((nu, K, Fdim), dtype=np.float32)
    Eu = np.empty((nu, 3, K, K), dtype=np.float32)
    Bu = np.empty((nu, K), dtype=np.float32)
    Mu = np.zeros((nu, K), dtype=np.float32)
    Wu = np.zeros(nu, dtype=np.float32)
    for gi, idxs in enumerate(grp.values()):
        Xu[gi] = X_tr[idxs[0]]; Eu[gi] = E_tr[idxs[0]]; Bu[gi] = B_tr[idxs[0]]
        for idx in idxs:
            wu = float(W_tr[idx]); Mu[gi] += wu * Y_tr[idx]; Wu[gi] += wu

    mu = Xu.mean(axis=(0, 1), keepdims=True)
    sd = Xu.std(axis=(0, 1), keepdims=True) + 1e-5
    Xn_tr = torch.from_numpy(((Xu - mu) / sd).astype(np.float32))
    Xn_va = torch.from_numpy(((X_va - mu) / sd).astype(np.float32))
    Xn_ts = torch.from_numpy(((X_ts - mu) / sd).astype(np.float32))
    Et_tr, Et_va, Et_ts = torch.from_numpy(Eu), torch.from_numpy(E_va), torch.from_numpy(E_ts)
    Mt, Wt = torch.from_numpy(Mu), torch.from_numpy(Wu)
    Bt_tr, Bt_va, Bt_ts = torch.from_numpy(Bu), torch.from_numpy(B_va), torch.from_numpy(B_ts)

    model = GraphBiasedCandTransformer(Fdim, d=96, n_heads=4, dropout=0.22)
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bs = 256; total_w = float(Wu.sum()); rng = np.random.default_rng(seed)
    va_acc = np.zeros((len(X_va), K), dtype=np.float64)
    ts_acc = np.zeros((len(X_ts), K), dtype=np.float64)
    n_snap = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(nu)
        for st in range(0, nu, bs):
            b = torch.as_tensor(perm[st:st + bs], dtype=torch.long)
            logits = model(Xn_tr[b], Et_tr[b], Bt_tr[b])
            w_sum = Wt[b].sum().clamp_min(1e-6)
            w_ratio = w_sum.item() / max(total_w * (len(b) / nu), 1e-6)
            loss = -(Mt[b] * F.logsigmoid(logits) + (Wt[b].unsqueeze(-1) - Mt[b]) * F.logsigmoid(-logits)).sum() / (w_sum * K)
            (loss * w_ratio).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        sched.step()
        if ep in (epochs - 4, epochs - 2, epochs):
            model.eval()
            with torch.inference_mode():
                for st in range(0, len(X_va), 512):
                    va_acc[st:st+512] += torch.sigmoid(model(Xn_va[st:st+512], Et_va[st:st+512], Bt_va[st:st+512])).numpy()
                for st in range(0, len(X_ts), 512):
                    ts_acc[st:st+512] += torch.sigmoid(model(Xn_ts[st:st+512], Et_ts[st:st+512], Bt_ts[st:st+512])).numpy()
            n_snap += 1
    return (va_acc / n_snap).astype(np.float32), (ts_acc / n_snap).astype(np.float32)


def main():
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent / 'cache_stage2_r5'
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_competition_data()
    feats, labs, tr_ids, ts_ids = data['features'], data['labels'], data['train_ids'], data['test_ids']
    H = data['num_herbs']
    n_tr, n_ts = len(tr_ids), len(ts_ids)
    uid2pos = {u: i for i, u in enumerate(tr_ids)}
    splits = make_block_kfold_splits(tr_ids, 5)
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    jem10 = compute_presc_joint_em_posteriors(data, reg_alpha=0.10)

    oof_p, ts_p, meta = load_r5_pool(power=0.88, f100_weight=0.45)
    names = sorted(oof_p.keys())
    print(f'Loaded {len(names)} Exact-F1 Stage-1 models (R5={sum(1 for k in names if meta[k][0]=="r5")}, R4={sum(1 for k in names if meta[k][0]=="r4")})', flush=True)

    # Compact family-regime group aggregates
    def build_groups(d, n_rows):
        sh = (n_rows, H)
        g = {}
        for fam in ['gb', 'krr', 'ult', 'gnn', 'apex', 'syn', 'max', 'ridge']:
            g[f'fam_{fam}'] = _mean_keys(d, [k for k in names if meta[k][3] == fam], sh)
        for reg in ['f1', 'mid', 'hi']:
            g[f'reg_{reg}'] = _mean_keys(d, [k for k in names if meta[k][2] == reg], sh)
        # Prefer R5+R4 for family x regime
        for fam in ['gb', 'krr', 'ult', 'apex']:
            for reg in ['f1', 'mid', 'hi']:
                g[f'fr_{fam}_{reg}'] = _mean_keys(d, [k for k in names if meta[k][3] == fam and meta[k][2] == reg and meta[k][0] in ('r4', 'r5')], sh)
        g['r5_all'] = _mean_keys(d, [k for k in names if meta[k][0] == 'r5'], sh)
        g['r4_all'] = _mean_keys(d, [k for k in names if meta[k][0] == 'r4'], sh)
        g['uni_arith'] = (0.25 * g['reg_f1'] + 0.50 * g['reg_mid'] + 0.25 * g['reg_hi']).astype(np.float32)
        g['uni_geom'] = _geom_keys(d, [k for k in names if meta[k][0] in ('r4', 'r5')], sh)
        return g

    g_oof = build_groups(oof_p, n_tr)
    g_ts = build_groups(ts_p, n_ts)
    raw_oof = [oof_p[k] for k in names]
    raw_ts = [ts_p[k] for k in names]

    # Top-K candidate pool sorted descending by uni_arith
    K = 30
    def topk_sorted(sc):
        idx = np.argpartition(-sc, K, axis=1)[:, :K]
        vals = sc[np.arange(sc.shape[0])[:, None], idx]
        ord_i = np.argsort(-vals, axis=1)
        return idx[np.arange(sc.shape[0])[:, None], ord_i]

    cand_oof = topk_sorted(g_oof['uni_arith'])
    cand_ts = topk_sorted(g_ts['uni_arith'])

    # Labels over Top-30 candidates
    Y_oof = np.zeros((n_tr, K), dtype=np.float32)
    for i, u in enumerate(tr_ids):
        ls = labs[u]
        for j in range(K):
            if cand_oof[i, j] in ls:
                Y_oof[i, j] = 1.0
    print(f'Candidate Top-{K} recall on train = {Y_oof.sum() / sum(len(labs[u]) for u in tr_ids):.4f}', flush=True)

    # Strictly fold-local auxiliary graph features for OOF, full-train aux for Test!
    X_oof = None; E_oof = None; B_oof = np.zeros((n_tr, K), dtype=np.float32)
    for f, (tr_f, va_f) in enumerate(splits):
        va_pos = np.array([uid2pos[u] for u in va_f], dtype=np.int64)
        aux_f = build_fold_aux(data, tr_f)
        Xf, Ef, cf = extract_features(g_oof, raw_oof, va_f, va_pos, cand_oof[va_pos], aux_f, feats, em10['p_mod_tr'], jem10['p_mod_tr'], em10['ratio_tr'])
        if X_oof is None:
            X_oof = np.empty((n_tr, K, Xf.shape[2]), dtype=np.float32)
            E_oof = np.empty((n_tr, 3, K, K), dtype=np.float32)
        X_oof[va_pos] = Xf; E_oof[va_pos] = Ef
        cp = np.clip(cf, 1e-5, 1.0 - 1e-5)
        B_oof[va_pos] = np.log(cp / (1.0 - cp))

    aux_full = build_fold_aux(data, tr_ids)
    X_ts, E_ts, c_ts = extract_features(g_ts, raw_ts, ts_ids, np.arange(n_ts, dtype=np.int64), cand_ts, aux_full, feats, em10['p_mod_ts'], jem10['p_mod_ts'], em10['ratio_ts'])
    cp_ts = np.clip(c_ts, 1e-5, 1.0 - 1e-5)
    B_ts = np.log(cp_ts / (1.0 - cp_ts)).astype(np.float32)
    print(f'[{time.time()-t0:5.1f}s] Built Stage-2 features: X_oof={X_oof.shape}, E_oof={E_oof.shape}', flush=True)

    np.save(out_dir / 'cand_oof.npy', cand_oof)
    np.save(out_dir / 'cand_ts.npy', cand_ts)

    m = sinfo['masks']
    reg_masks = [
        m['short'], (~m['short']) & m['anc_only'], (~m['short']) & (~m['anc_only']) & (~m['mod_any']),
        (~m['short']) & m['mod_any'] & (~m['mod_only']), (~m['short']) & m['mod_only'],
    ]
    def show(nm, sc):
        f1s = per_user_f1_at_5(scores_to_top5(sc, tr_ids), labs, tr_ids)
        e10 = float(np.dot(em10['pi_em'], [f1s[rm].mean() for rm in reg_masks]))
        print(f'  {nm:30s} | All={f1s.mean():.5f} | 1s={f1s[m["single_sym"]].mean():.4f} Ms={f1s[m["multi_sym"]].mean():.4f} | '
              f'UnC={f1s[m["unseen_c"]].mean():.4f} Cold={f1s[m["cold_sym"]].mean():.4f} | EMR10={e10:.5f}', flush=True)

    show('S1_uni_arith (ref)', g_oof['uni_arith'])

    regimes = ['dedup_f1_sh075', 'dedup_f1_em065', 'dedup_f1_jem065', 'dedup_f1_em090']
    for r_i, wmode in enumerate(regimes):
        tr0 = time.time()
        oof_g = np.zeros((n_tr, K), dtype=np.float32); ts_g = np.zeros((n_ts, K), dtype=np.float64)
        oof_a = np.zeros((n_tr, K), dtype=np.float32); ts_a = np.zeros((n_ts, K), dtype=np.float64)
        for f, (tr_f, va_f) in enumerate(splits):
            tr_pos = np.array([uid2pos[u] for u in tr_f], dtype=np.int64)
            va_pos = np.array([uid2pos[u] for u in va_f], dtype=np.int64)
            # Strictly fold-local prescription weights!
            pw = make_prescription_weights(data, tr_f, weight_mode=wmode)
            wf = np.array([pw[u] for u in tr_f], dtype=np.float32)
            wf /= wf.mean()

            clf = HistGradientBoostingClassifier(
                max_iter=220, max_depth=6, max_leaf_nodes=31,
                learning_rate=0.04, min_samples_leaf=120, l2_regularization=4.0,
                random_state=5026 + 23 * r_i + f,
            )
            clf.fit(X_oof[tr_pos].reshape(-1, X_oof.shape[2]), Y_oof[tr_pos].reshape(-1), sample_weight=np.repeat(wf, K))
            oof_g[va_pos] = clf.predict_proba(X_oof[va_pos].reshape(-1, X_oof.shape[2]))[:, 1].reshape(-1, K)
            ts_g += clf.predict_proba(X_ts.reshape(-1, X_ts.shape[2]))[:, 1].reshape(-1, K)

            va_a, t_a = train_attn_fold(
                X_oof[tr_pos], E_oof[tr_pos], Y_oof[tr_pos], wf, B_oof[tr_pos], tr_f, feats,
                X_oof[va_pos], E_oof[va_pos], B_oof[va_pos], X_ts, E_ts, B_ts,
                seed=6026 + 29 * r_i + f, epochs=18,
            )
            oof_a[va_pos] = va_a; ts_a += t_a

        # Normalize probabilities over Top-30 candidates & save compact [N, K] float32
        oof_gn = oof_g / np.maximum(oof_g.sum(axis=1, keepdims=True), 1e-8)
        ts_gn = (ts_g / 5.0) / np.maximum((ts_g / 5.0).sum(axis=1, keepdims=True), 1e-8)
        oof_an = oof_a / np.maximum(oof_a.sum(axis=1, keepdims=True), 1e-8)
        ts_an = (ts_a / 5.0) / np.maximum((ts_a / 5.0).sum(axis=1, keepdims=True), 1e-8)
        np.save(out_dir / f'gbdt_{wmode}_oof.npy', oof_gn.astype(np.float32))
        np.save(out_dir / f'gbdt_{wmode}_ts.npy', ts_gn.astype(np.float32))
        np.save(out_dir / f'attn_{wmode}_oof.npy', oof_an.astype(np.float32))
        np.save(out_dir / f'attn_{wmode}_ts.npy', ts_an.astype(np.float32))
        show(f'S2_GBDT_{wmode} ({time.time()-tr0:.0f}s)', scatter_cand_scores(cand_oof, oof_gn, H))
        show(f'S2_Attn_{wmode}', scatter_cand_scores(cand_oof, oof_an, H))


if __name__ == '__main__':
    main()
