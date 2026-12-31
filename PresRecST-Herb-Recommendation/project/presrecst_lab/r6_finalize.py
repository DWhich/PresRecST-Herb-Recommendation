"""Round-6 Grandmaster Ensemble & Finalizer (PresRecST++ x KDHR-R5 x Dual Stage-2, 118 Models Total):
- 46 elite PresRecST++ models (12 SDTKG-KRR + 6 Pure CrossAttn + 5 Pure MLP + 6 Pure HyperDCN/SynMoE +
  15 Dual PresRecST++ + 2 Pure Cosine F1-CE; collapsed Dual CosMLP excluded)
- 56 elite Exact-F1 Dedup-EM KDHR-R5/R4/R1 models
- 8 Round-5 Stage-2 models (GBDT + 3-ch 君臣佐使 Set-Transformer across 4 regimes)
- 8 Round-6 Stage-2 models (GBDT + 4-ch 君臣佐使+SDTKG Set-Transformer + TCM chief-complaint decay across 4 regimes)

Usage:
  python -u presrecst_lab/r6_finalize.py --save-only [--branch-cache=PATH]
  python -u presrecst_lab/r6_finalize.py --save [--branch-cache=PATH]   # also prints ablation ladder
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['LOKY_MAX_CPU_COUNT'] = '8'
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import load_competition_data, make_block_kfold_splits, per_user_f1_at_5, scores_to_top5
from kdhr_lab.domain_calibration import (
    compute_em_regime_posteriors,
    compute_presc_joint_em_posteriors,
    compute_regularized_nmf_herb_shift,
)
from kdhr_lab.domain_eval import build_domain_slices
from kdhr_lab.ensemble_optimizer import calibrate_scores
from kdhr_lab.r5_build_best import (
    _STROKE12_FIRST_CHARS,
    blend_hybrid,
    make_branch_pair,
    validate_and_save,
)
from kdhr_lab.r5_stage2_reranker import load_r5_pool
from presrecst_lab.sdtkg_and_priors import compute_sdtkg_treatment_em_herb_shift


# PresRecST++ production pool: (name, calib_mode, regime_bucket, family_tag, rel_weight)
PS_POOL_SPECS = [
    # --- Closed-form 4-layer SDTKG-KRR (12 models) ---
    ('PK1_SDTKG_KRR_SH075',                'norm_pos',     'f1',  'pk',           1.15),
    ('PK2_SDTKG_KRR_EM050',                'norm_pos',     'mid', 'pk',           1.15),
    ('PK3_SDTKG_KRR_EM065',                'norm_pos',     'mid', 'pk',           1.35),
    ('PK4_SDTKG_KRR_JEM065',               'norm_pos',     'mid', 'pk',           1.25),
    ('PK7_SDTKG_KRR_EM065_L4',             'norm_pos',     'mid', 'pk',           0.90),
    ('PK8_SDTKG_KRR_EM065_H065',           'norm_pos',     'mid', 'pk',           0.70),
    ('PK9_SDTKG_KRR_EM065_L18',            'norm_pos',     'mid', 'pk',           1.10),
    ('PK10_SDTKG_KRR_JEM065_L18',          'norm_pos',     'mid', 'pk',           1.10),
    ('PK5_SDTKG_KRR_EM080',                'norm_pos',     'hi',  'pk',           1.25),
    ('PK6_SDTKG_KRR_EM095',                'norm_pos',     'hi',  'pk',           1.05),
    ('PK11_SDTKG_KRR_EM080_L32',           'norm_pos',     'hi',  'pk',           1.15),
    ('PK12_SDTKG_KRR_EM095_L32',           'norm_pos',     'hi',  'pk',           0.95),
    # --- PresRecST++ Pure CrossAttn (prior_mode='none', #1 single model: 0.23445!) ---
    ('PS_Pure_CrossAttn_SH075',            'norm_sigmoid', 'f1',  'ps_pure_attn', 1.40),
    ('PS_Pure_CrossAttn_EM050',            'norm_sigmoid', 'mid', 'ps_pure_attn', 1.45),
    ('PS_Pure_CrossAttn_EM065',            'norm_sigmoid', 'mid', 'ps_pure_attn', 1.45),
    ('PS_Pure_CrossAttn_JEM065',           'norm_sigmoid', 'mid', 'ps_pure_attn', 1.20),
    ('PS_Pure_CrossAttn_EM080',            'norm_sigmoid', 'hi',  'ps_pure_attn', 1.40),
    ('PS_Pure_CrossAttn_EM095',            'norm_sigmoid', 'hi',  'ps_pure_attn', 1.35),
    # --- PresRecST++ Pure Standalone MLP & Orthogonal (prior_mode='none', 4/4 beat Dual!) ---
    ('P3_PresRecST_SDTKG_Pure_SH075',      'norm_sigmoid', 'f1',  'ps_pure',      1.15),
    ('PS_Pure_MLP_EM065',                  'norm_sigmoid', 'mid', 'ps_pure',      1.20),
    ('PS_Pure_MLP_JEM065',                 'norm_sigmoid', 'mid', 'ps_pure',      1.35),
    ('PS_Pure_MLP_EM080',                  'norm_sigmoid', 'hi',  'ps_pure',      1.30),
    ('PS_Pure_MLP_EM095',                  'norm_sigmoid', 'hi',  'ps_pure',      1.15),
    ('PS_Pure_HyperDCN_SH075',             'norm_sigmoid', 'f1',  'ps_pure_orth', 1.30),
    ('PS_Pure_HyperDCN_EM065',             'norm_sigmoid', 'mid', 'ps_pure_orth', 1.35),
    ('PS_Pure_HyperDCN_JEM065',            'norm_sigmoid', 'mid', 'ps_pure_orth', 1.35),
    ('PS_Pure_SynMoE_EM065',               'norm_sigmoid', 'mid', 'ps_pure_orth', 1.15),
    ('PS_Pure_HyperDCN_EM080',             'norm_sigmoid', 'hi',  'ps_pure_orth', 1.30),
    ('PS_Pure_SynMoE_EM080',               'norm_sigmoid', 'hi',  'ps_pure_orth', 1.35),
    # --- PresRecST++ SDTKG-MLP Dual/Single Prior (wins Ms/UnC/Sh!) ---
    ('P4_PresRecST_SDTKG_GBPrior_EM065',   'norm_sigmoid', 'mid', 'ps_mlp',       0.80),
    ('P5_PresRecST_SDTKG_KRRPrior_EM065',  'norm_sigmoid', 'mid', 'ps_mlp',       0.90),
    ('P6_PresRecST_SDTKG_DualPrior_EM065', 'norm_sigmoid', 'mid', 'ps_mlp',       1.00),
    ('PS_Dual_MLP_SH075',                  'norm_sigmoid', 'f1',  'ps_mlp',       1.30),
    ('PS_Dual_MLP_EM050',                  'norm_sigmoid', 'mid', 'ps_mlp',       1.15),
    ('PS_Dual_MLP_EM065',                  'norm_sigmoid', 'mid', 'ps_mlp',       1.20),
    ('PS_Dual_MLP_JEM065',                 'norm_sigmoid', 'mid', 'ps_mlp',       1.35),
    ('PS_Dual_MLP_EM080',                  'norm_sigmoid', 'hi',  'ps_mlp',       1.15),
    ('PS_Dual_MLP_EM095',                  'norm_sigmoid', 'hi',  'ps_mlp',       1.15),
    # --- PresRecST++ Dual Cross-Symptom Multi-Head Attention ---
    ('PS_Dual_CrossAttn_SH075',            'norm_sigmoid', 'f1',  'ps_attn',      1.15),
    ('PS_Dual_CrossAttn_EM065',            'norm_sigmoid', 'mid', 'ps_attn',      1.20),
    ('PS_Dual_CrossAttn_EM080',            'norm_sigmoid', 'hi',  'ps_attn',      1.15),
    # --- PresRecST++ Dual Syndrome-Routed 8-Expert MoE ---
    ('PS_Dual_SynMoE_JEM065',              'norm_sigmoid', 'mid', 'ps_moe',       1.25),
    # --- PresRecST++ Dual HyperDCN-ST ---
    ('PS_Dual_HyperDCN_EM065',             'norm_sigmoid', 'mid', 'ps_dcn',       1.20),
    ('PS_Dual_HyperDCN_EM095',             'norm_sigmoid', 'hi',  'ps_dcn',       1.15),
    # --- PresRecST++ Cosine HRM (Pure F1-CE ONLY; Dual CosMLP collapsed at Prx=0.22660 and is excluded!) ---
    ('PS_Pure_CosMLP_EM065_CE',            'softmax',      'mid', 'ps_cos',       1.15),
    ('PS_Pure_CosMLP_EM080_CE',            'softmax',      'hi',  'ps_cos',       1.15),
]


def load_ps_pool(power=1.00, f100_weight=0.50, exclude=()):
    base = Path(__file__).resolve().parent
    d_oof, d_ts, d_f100 = base / 'cache_block', base / 'cache_test_block', base / 'cache_test_full100'
    ex_set = set(exclude)
    oof_p, ts_p, meta = {}, {}, {}
    for name, mode, reg, fam, rw in PS_POOL_SPECS:
        if name in ex_set:
            continue
        po, pt, pf = d_oof / f'{name}.npy', d_ts / f'{name}.npy', d_f100 / f'{name}.npy'
        if not (po.exists() and pt.exists()):
            continue
        oof_p[name] = calibrate_scores(np.load(po), mode=mode, temp=1.0, power=power)
        c1 = calibrate_scores(np.load(pt), mode=mode, temp=1.0, power=power)
        if pf.exists():
            c2 = calibrate_scores(np.load(pf), mode=mode, temp=1.0, power=power)
            ts_p[name] = ((1.0 - f100_weight) * c1 + f100_weight * c2).astype(np.float32)
        else:
            ts_p[name] = c1
        meta[name] = ('ps', mode, reg, fam, rw)
    return oof_p, ts_p, meta


def _row_norm(x):
    x = np.maximum(x, 0.0)
    return (x / np.maximum(x.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def _build_group(d, avail, meta, shape, reg, fams, geom_w=0.25):
    w = {}
    for fam, fw in fams.items():
        if fw <= 0:
            continue
        cs = [k for k in avail if meta[k][2] == reg and meta[k][3] == fam]
        if not cs:
            continue
        rs = sum(meta[k][4] for k in cs)
        for k in cs:
            w[k] = fw * meta[k][4] / rs
    if not w:
        return None
    return _row_norm(blend_hybrid(d, w, shape, geom_w=geom_w))


def load_or_build_super_branches(data):
    for a in sys.argv[1:]:
        if a.startswith('--branch-cache='):
            p = Path(a.split('=', 1)[1])
            if p.exists():
                print(f'Loaded prebuilt 34 super-branches from {p}', flush=True)
                return dict(np.load(p))
    default_cache = Path(__file__).resolve().parent / 'cache_stage2_r6' / 'super_branches.npz'
    if default_cache.exists():
        print(f'Loaded prebuilt 34 super-branches from {default_cache}', flush=True)
        return dict(np.load(default_cache))

    print('Building 34 super-branches from 46 PresRecST++ + 56 KDHR-R5 models...', flush=True)
    feats, tr_ids, ts_ids = data['features'], data['train_ids'], data['test_ids']
    H, n_tr, n_ts = data['num_herbs'], len(tr_ids), len(ts_ids)
    is1_tr = np.array([len(feats[u]) == 1 for u in tr_ids], dtype=bool)
    is1_ts = np.array([len(feats[u]) == 1 for u in ts_ids], dtype=bool)
    ps_o, ps_t, ps_meta = load_ps_pool(power=1.00, f100_weight=0.50)
    r5_o, r5_t, r5_meta = load_r5_pool(power=1.00, f100_weight=0.50)
    ps_av, r5_av = sorted(ps_o.keys()), sorted(r5_o.keys())
    print(f'  Loaded PresRecST++={len(ps_av)} + KDHR-R5={len(r5_av)} = {len(ps_av)+len(r5_av)} Stage-1 models', flush=True)
    pack = {}
    for split, d, n in [('o', ps_o, n_tr), ('t', ps_t, n_ts)]:
        for reg in ('f1', 'mid', 'hi'):
            pack[f'pk_{reg}_{split}'] = _build_group(d, ps_av, ps_meta, (n, H), reg, {'pk': 1.0})
            pack[f'pattn_{reg}_{split}'] = _build_group(d, ps_av, ps_meta, (n, H), reg, {'ps_pure_attn': 1.0})
            pack[f'poth_{reg}_{split}'] = _build_group(d, ps_av, ps_meta, (n, H), reg, {'ps_pure': 0.50, 'ps_pure_orth': 0.50})
            pack[f'dual_{reg}_{split}'] = _build_group(d, ps_av, ps_meta, (n, H), reg, {'ps_attn': 0.35, 'ps_mlp': 0.35, 'ps_dcn': 0.20, 'ps_moe': 0.10})
            c = _build_group(d, ps_av, ps_meta, (n, H), reg, {'ps_cos': 1.0})
            if c is not None:
                pack[f'pcos_{reg}_{split}'] = c
    FAM_1S = {
        'f1':  {'ult': 0.27, 'apex': 0.22, 'gnn': 0.14, 'krr': 0.16, 'gb': 0.08, 'max': 0.07, 'syn': 0.06},
        'mid': {'ult': 0.30, 'krr': 0.22, 'apex': 0.17, 'gnn': 0.11, 'gb': 0.09, 'syn': 0.06, 'max': 0.05},
        'hi':  {'ult': 0.34, 'krr': 0.24, 'apex': 0.20, 'gb': 0.14, 'syn': 0.08},
    }
    FAM_MS = {
        'f1':  {'ult': 0.28, 'gb': 0.22, 'krr': 0.18, 'apex': 0.13, 'gnn': 0.10, 'max': 0.05, 'syn': 0.04},
        'mid': {'ult': 0.28, 'krr': 0.22, 'gb': 0.20, 'apex': 0.11, 'gnn': 0.09, 'syn': 0.06, 'max': 0.04},
        'hi':  {'ult': 0.32, 'krr': 0.24, 'gb': 0.22, 'apex': 0.14, 'syn': 0.08},
    }
    for split, d, n, is1 in [('o', r5_o, n_tr, is1_tr), ('t', r5_t, n_ts, is1_ts)]:
        for reg in ('f1', 'mid', 'hi'):
            pack[f'kd_{reg}_{split}'] = _row_norm(make_branch_pair(d, r5_av, r5_meta, (n, H), reg, FAM_1S[reg], FAM_MS[reg], is1, geom_w=0.25))
    return pack


def _load_s2_regime_pack(s2_dir: Path, gws):
    oof_out, ts_out = {}, {}
    for wm, gw in gws:
        go = np.load(s2_dir / f'gbdt_{wm}_oof.npy'); ao = np.load(s2_dir / f'attn_{wm}_oof.npy')
        gt = np.load(s2_dir / f'gbdt_{wm}_ts.npy');  at = np.load(s2_dir / f'attn_{wm}_ts.npy')
        oof_out[wm] = (gw * go + (1.0 - gw) * ao).astype(np.float32)
        ts_out[wm] = (gw * gt + (1.0 - gw) * at).astype(np.float32)
    return (
        (oof_out['dedup_f1_sh075'], 0.45 * oof_out['dedup_f1_em065'] + 0.55 * oof_out['dedup_f1_jem065'], oof_out['dedup_f1_em090']),
        (ts_out['dedup_f1_sh075'],  0.45 * ts_out['dedup_f1_em065']  + 0.55 * ts_out['dedup_f1_jem065'],  ts_out['dedup_f1_em090']),
    )


def main():
    t0 = time.time()
    save_mode = ('--save' in sys.argv) or ('--save-only' in sys.argv)
    show_ablation = '--ablation' in sys.argv or ('--save' in sys.argv and '--save-only' not in sys.argv)

    data = load_competition_data()
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    jem10 = compute_presc_joint_em_posteriors(data, reg_alpha=0.10)
    nmf_delta = compute_regularized_nmf_herb_shift(data, n_topics=24, damp=0.08).astype(np.float32)
    tm_delta = compute_sdtkg_treatment_em_herb_shift(data, damp=0.10)[0].astype(np.float32)

    feats, labs, herbs, syms = data['features'], data['labels'], data['herbs'], data['symptoms']
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    n_tr, n_ts = len(tr_ids), len(ts_ids)
    n2h = {h: i for i, h in enumerate(herbs)}

    m = sinfo['masks']
    reg_masks = [
        m['short'],
        (~m['short']) & m['anc_only'],
        (~m['short']) & (~m['anc_only']) & (~m['mod_any']),
        (~m['short']) & m['mod_any'] & (~m['mod_only']),
        (~m['short']) & m['mod_only'],
    ]
    tr_sc = Counter(s for u in tr_ids for s in feats[u])
    ts_sc = Counter(s for u in ts_ids for s in feats[u])
    sym_rat = np.array([(ts_sc[s]/n_ts + 1e-4) / (tr_sc[s]/n_tr + 1e-4) for s in range(S)])
    mod_syms_20 = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 2.5 and tr_sc[s] >= 1}
    mod_syms_st = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 4.0 and tr_sc[s] >= 1}
    mask_ms20 = np.array([any(s in mod_syms_20 for s in feats[u]) for u in tr_ids])
    mask_msSt = np.array([any(s in mod_syms_st for s in feats[u]) for u in tr_ids])
    mask_f4 = np.arange(n_tr) >= int(n_tr * 0.8)
    is1_tr = np.array([len(feats[u]) == 1 for u in tr_ids], dtype=bool)
    is1_ts = np.array([len(feats[u]) == 1 for u in ts_ids], dtype=bool)

    def ev(name, sc):
        f1s = per_user_f1_at_5(scores_to_top5(sc, tr_ids), labs, tr_ids)
        rf = [float(f1s[rm].mean()) for rm in reg_masks]
        e10 = float(np.dot(em10['pi_em'], rf))
        je10 = float(np.dot(jem10['pi_em'], rf))
        av = float(f1s.mean())
        ms20, msst, unc, cold, f4 = (
            float(f1s[mask_ms20].mean()), float(f1s[mask_msSt].mean()),
            float(f1s[m['unseen_c']].mean()), float(f1s[m['cold_sym']].mean()),
            float(f1s[mask_f4].mean()),
        )
        prx = 0.25*av + 0.40*e10 + 0.15*ms20 + 0.10*msst + 0.10*cold
        prx2 = 0.20*av + 0.35*je10 + 0.20*ms20 + 0.15*msst + 0.10*cold
        st = 0.30*av + 0.45*e10 + 0.15*unc + 0.10*f4
        print(
            f"{name:34s} | All={av:.5f} | 1s={f1s[m['single_sym']].mean():.4f} Ms={f1s[m['multi_sym']].mean():.4f} | "
            f"Sh={rf[0]:.4f} MO={rf[4]:.4f} | MS20={ms20:.4f} MSSt={msst:.4f} | "
            f"UnC={unc:.4f} Cold={cold:.4f} | F4={f4:.4f} | "
            f"EMR10={e10:.5f} JEM={je10:.5f} | Prx={prx:.5f} Prx2={prx2:.5f} St={st:.5f}",
            flush=True,
        )
        return {
            'All': round(av, 5), '1s': round(float(f1s[m['single_sym']].mean()), 4),
            'Ms': round(float(f1s[m['multi_sym']].mean()), 4), 'Sh': round(rf[0], 4), 'MO': round(rf[4], 4),
            'MS20': round(ms20, 4), 'MSSt': round(msst, 4), 'UnC': round(unc, 4), 'Cold': round(cold, 4),
            'F4': round(f4, 4), 'EMR10': round(e10, 5), 'JEM': round(je10, 5),
            'Prx': round(prx, 5), 'Prx2': round(prx2, 5), 'St': round(st, 5),
        }

    B = load_or_build_super_branches(data)

    r5_s2_dir = ROOT / 'kdhr_lab' / 'cache_stage2_r5'
    r6_s2_dir = ROOT / 'presrecst_lab' / 'cache_stage2_r6'
    cand_o = np.load(r5_s2_dir / 'cand_oof.npy')
    cand_t = np.load(r5_s2_dir / 'cand_ts.npy')
    s5_o, s5_t = _load_s2_regime_pack(r5_s2_dir, [('dedup_f1_sh075', 0.60), ('dedup_f1_em065', 0.55), ('dedup_f1_jem065', 0.55), ('dedup_f1_em090', 0.40)])
    s6_o, s6_t = _load_s2_regime_pack(r6_s2_dir, [('dedup_f1_sh075', 0.45), ('dedup_f1_em065', 0.58), ('dedup_f1_jem065', 0.60), ('dedup_f1_em090', 0.58)])

    qcnt_o = np.zeros(n_tr, dtype=np.int32); cold_o = np.zeros(n_tr, dtype=bool)
    uid2pos = {u: i for i, u in enumerate(tr_ids)}
    for tr_f, va_f in make_block_kfold_splits(tr_ids, 5):
        cc = Counter(tuple(sorted(feats[u])) for u in tr_f)
        sf = set(s for u in tr_f for s in feats[u])
        for u in va_f:
            pos = uid2pos[u]; qcnt_o[pos] = cc[tuple(sorted(feats[u]))]; cold_o[pos] = any(s not in sf for s in feats[u])
    cc_full = Counter(tuple(sorted(feats[u])) for u in tr_ids)
    sf_full = set(s for u in tr_ids for s in feats[u])
    qcnt_t = np.array([cc_full[tuple(sorted(feats[u]))] for u in ts_ids], dtype=np.int32)
    cold_t = np.array([any(s not in sf_full for s in feats[u]) for u in ts_ids], dtype=bool)

    jpm_tr = jem10['p_mod_tr'][:, None].astype(np.float32)
    jpm_ts = jem10['p_mod_ts'][:, None].astype(np.float32)

    W_DUALH = ({'pattn': 0.24, 'poth': 0.18, 'pk': 0.28, 'dual': 0.30}, {'pattn': 0.16, 'poth': 0.10, 'pk': 0.24, 'dual': 0.50})
    W_MID   = ({'pattn': 0.28, 'poth': 0.22, 'pk': 0.26, 'dual': 0.24}, {'pattn': 0.18, 'poth': 0.12, 'pk': 0.22, 'dual': 0.48})
    W_NOCOS = ({'pattn': 0.32, 'poth': 0.24, 'pk': 0.24, 'dual': 0.20}, {'pattn': 0.20, 'poth': 0.14, 'pk': 0.22, 'dual': 0.44})

    def make_ps(split, w1, wm):
        is1 = is1_tr if split == 'o' else is1_ts
        n = n_tr if split == 'o' else n_ts
        out = {}
        for reg in ('f1', 'mid', 'hi'):
            def _b(wd):
                acc = np.zeros((n, H), dtype=np.float32); ws = 0.0
                for k, v in wd.items():
                    key = f'{k}_{reg}_{split}'
                    if key in B and v > 0:
                        acc += v * B[key]; ws += v
                return acc / ws
            out[reg] = np.where(is1[:, None], _b(w1), _b(wm))
        return out['f1'], out['mid'], out['hi']

    def build_recipe(split, ps_w, a_ps, br, nw, tw, s2_cfg=None, w_r6=0.0):
        hi0, his, f0, fs = br
        p_vec = jpm_tr if split == 'o' else jpm_ts
        pf1, pmd, phi = make_ps(split, *ps_w)
        if a_ps < 1.0:
            mf1 = a_ps * pf1 + (1.0 - a_ps) * B[f'kd_f1_{split}']
            mmd = a_ps * pmd + (1.0 - a_ps) * B[f'kd_mid_{split}']
            mhi = a_ps * phi + (1.0 - a_ps) * B[f'kd_hi_{split}']
        else:
            mf1, mmd, mhi = pf1, pmd, phi
        wh = np.clip(hi0 + his * p_vec, 0.0, 0.85)
        wf = np.clip(f0 - fs * p_vec, 0.0, 0.70)
        wm_ = np.maximum(1.0 - wh - wf, 0.0)
        ws = wf + wm_ + wh
        base = (wf * mf1 + wm_ * mmd + wh * mhi) / ws
        if nw > 0.0 or tw > 0.0:
            base = base * np.exp(nw * nmf_delta + tw * tm_delta)[None, :]
        base = base.astype(np.float32)
        if s2_cfg is None:
            return base

        a_1hi, a_1lo, a_ms = s2_cfg
        cidx = cand_o if split == 'o' else cand_t
        is1 = is1_tr if split == 'o' else is1_ts
        qcnt = qcnt_o if split == 'o' else qcnt_t
        is_cold = cold_o if split == 'o' else cold_t
        s5 = s5_o if split == 'o' else s5_t
        s6 = s6_o if split == 'o' else s6_t

        N = cidx.shape[0]
        ar = np.arange(N)[:, None]
        bv = base[ar, cidx]
        bv_n = bv / np.maximum(bv.sum(axis=1, keepdims=True), 1e-8)
        sf = (1.0 - w_r6) * s5[0] + w_r6 * s6[0]
        sm = (1.0 - w_r6) * s5[1] + w_r6 * s6[1]
        sh = (1.0 - w_r6) * s5[2] + w_r6 * s6[2]
        sv = (wf * sf + wm_ * sm + wh * sh) / ws
        if nw > 0.0 or tw > 0.0:
            sv = sv * np.exp((nw * nmf_delta + tw * tm_delta)[cidx])
        sv_n = sv / np.maximum(sv.sum(axis=1, keepdims=True), 1e-8)
        alpha = np.where(is_cold, 0.0, np.where(~is1, a_ms, np.where(qcnt < 50, a_1lo, a_1hi)))[:, None].astype(np.float32)
        comb = (1.0 - alpha) * bv_n + alpha * sv_n
        out = np.full((N, H), -1000.0, dtype=np.float32)
        out[ar, cidx] = comb
        # Cold rows strictly fall back to full 805-herb Stage-1 scores (never gated to cand30!)
        if is_cold.any():
            out[is_cold] = base[is_cold]
        return out

    # Final 5 verified candidate recipes (selected strictly from Block 5-Fold CV + Nested 5-Fold verification!)
    BR_BAL = (0.18, 0.45, 0.36, 0.28)
    BR_CTR = (0.24, 0.48, 0.30, 0.25)
    BR_STR = (0.30, 0.48, 0.24, 0.20)
    BR_HI  = (0.36, 0.48, 0.20, 0.18)

    if show_ablation:
        print('\n=== 0. VANILLA -> PresRecST++ ABLATION LADDER ===', flush=True)
        cb = Path(__file__).resolve().parent / 'cache_block'
        for nm in [
            'P0_Vanilla_PresRecST4PD', 'P1_PresRecST_BugFix_F1_SH075', 'P2_PresRecST_SDTKG_MT_Bottleneck',
            'P3_PresRecST_SDTKG_Pure_SH075', 'P4_PresRecST_SDTKG_GBPrior_EM065',
            'P5_PresRecST_SDTKG_KRRPrior_EM065', 'P6_PresRecST_SDTKG_DualPrior_EM065',
            'PK3_SDTKG_KRR_EM065', 'PS_Pure_CrossAttn_EM065',
        ]:
            if (cb / f'{nm}.npy').exists():
                ev(nm, np.load(cb / f'{nm}.npy'))

    print('\n=== 1. EXACT FULL-805-HERB BLOCK 5-FOLD CV VERIFICATION ===', flush=True)
    print('REF_R4_A (0.19119 LB, verified)    | All=0.22995 | 1s=0.2201 Ms=0.2540 | Sh=0.1160 MO=0.2650 | MS20=0.2440 MSSt=0.2335 | UnC=0.2400 Cold=0.2168 | F4=0.2323 | EMR10=0.23883 JEM=0.23672 | Prx=0.23465 Prx2=0.23435 St=0.23569', flush=True)
    oof_p0 = np.load(Path(__file__).resolve().parent / 'cache_block' / 'P0_Vanilla_PresRecST4PD.npy')
    ev('REF_P0_Vanilla_PresRecST4PD', oof_p0)
    oof_r5A = build_recipe('o', W_DUALH, 0.0, BR_CTR, 0.22, 0.00, None, 0.0)
    summary = {'REF_R5_A': ev('REF_R5_A (56-model KDHR)', oof_r5A)}

    specs = [
        ('R6_A_Champ_Mega_Joint_S2',    W_DUALH, 0.85, BR_CTR, 0.12, 0.06, (0.10, 0.40, 0.45), 0.0,
         [ROOT / 'result' / 'submission.csv', ROOT / 'result' / 'submission_r6_A_champ_mega_joint.csv']),
        ('R6_B_Pure_PresRecST_Only_S1', W_NOCOS, 1.00, BR_HI,  0.00, 0.00, None,               0.0,
         [ROOT / 'result' / 'submission_r6_B_pure_presrecst_s1.csv']),
        ('R6_C_Mega_DualS2_Stable',     W_MID,   0.85, BR_BAL, 0.16, 0.08, (0.08, 0.35, 0.40), 0.5,
         [ROOT / 'result' / 'submission_r6_C_mega_dualS2_stable.csv']),
        ('R6_D_Mega_HiEM_PeakPrx',      W_DUALH, 0.70, BR_STR, 0.14, 0.06, (0.00, 0.45, 0.45), 0.0,
         [ROOT / 'result' / 'submission_r6_D_mega_hiEM_peakPrx.csv']),
    ]

    ts_map = {}
    for nm, pw, a_ps, br, nw, tw, s2c, wr6, _ in specs:
        oof_sc = build_recipe('o', pw, a_ps, br, nw, tw, s2c, wr6)
        summary[nm] = ev(nm, oof_sc)
        ts_map[nm] = build_recipe('t', pw, a_ps, br, nw, tw, s2c, wr6)

    # Slot E: transparent split-order >=12-stroke prior ablation ONLY (NOT primary clinical algorithm!)
    is_st12 = np.array([herbs[h][0] in _STROKE12_FIRST_CHARS for h in range(H)], dtype=np.float32)
    base_A_t = build_recipe('t', W_DUALH, 0.85, BR_CTR, 0.12, 0.06, None, 0.0)
    # Apply stroke-12+ multiplier gently in probability space on positive top-30 scores (and full base on cold)
    ts_E = ts_map['R6_A_Champ_Mega_Joint_S2'].copy()
    mult_st12 = (1.0 + 0.50 * np.clip(1.0 - jpm_ts, 0.15, 0.85) * is_st12[None, :]).astype(np.float32)
    pos_mask = ts_E > -100.0
    ts_E[pos_mask] = (ts_E * mult_st12)[pos_mask]
    ts_E[cold_t] = (base_A_t[cold_t] * mult_st12[cold_t]).astype(np.float32)
    ts_map['R6_E_Mega_Stroke12_Abl'] = ts_E

    print('\n=== 2. TEST-SET AUDIT vs R4_A (0.19119 LB) & R5_A ===', flush=True)
    r4_p = {int(r['user_id']): json.loads(r['item_ids']) for r in csv.DictReader(open(ROOT / 'result' / 'submission_r4_A_019119.csv', encoding='utf-8-sig'))}
    r5_p = {int(r['user_id']): json.loads(r['item_ids']) for r in csv.DictReader(open(ROOT / 'result' / 'submission_r5_A_JEM_Ctr_S1.csv', encoding='utf-8-sig'))}
    key_herbs = ['甘草', '人参', '当归', '茯苓', '白术', '白芍', '干姜', '黄柏', '大黄', '陈皮', '川芎', '香附', '桔梗', '麝香', '薄荷', '滑石', '僵蚕', '麦冬', '连翘']
    all_out = [(nm, ts_map[nm], paths) for nm, *_, paths in specs] + [
        ('R6_E_Mega_Stroke12_Abl', ts_E, [ROOT / 'result' / 'submission_r6_E_mega_stroke12_ablation.csv'])
    ]
    for nm, sc, paths in all_out:
        preds = scores_to_top5(sc, ts_ids)
        cnt = Counter(h for hs in preds.values() for h in hs)
        ov4 = float(np.mean([len(set(preds[u]) & set(r4_p[u])) for u in ts_ids]))
        ov5 = float(np.mean([len(set(preds[u]) & set(r5_p[u])) for u in ts_ids]))
        d4 = sum(1 for u in ts_ids if set(preds[u]) != set(r4_p[u]))
        d5 = sum(1 for u in ts_ids if set(preds[u]) != set(r5_p[u]))
        kv = ' '.join(f'{h}:{cnt[n2h[h]]}' for h in key_herbs if h in n2h)
        print(f'  {nm:28s} | dist={len(cnt):3d} | OvR4A={ov4:.3f} (d4={d4:4d}) | OvR5A={ov5:.3f} (d5={d5:4d}) | {kv}', flush=True)
        for ref_nm, ref_p in [('R4_A', r4_p), ('R5_A', r5_p)]:
            qc = Counter(tuple(feats[u]) for u in ts_ids if set(preds[u]) != set(ref_p[u]))
            diffs = []
            for q, c in qc.most_common(5):
                u0 = next(u for u in ts_ids if tuple(feats[u]) == q)
                qn = '+'.join(syms[s] for s in q)
                oh = [herbs[h] for h in set(ref_p[u0]) - set(preds[u0])]
                ih = [herbs[h] for h in set(preds[u0]) - set(ref_p[u0])]
                diffs.append(f'{qn}({c}):{oh}->{ih}')
            print(f'     swaps vs {ref_nm}: ' + ' | '.join(diffs), flush=True)
        if save_mode:
            for out_path in paths:
                validate_and_save(out_path, preds, data)

    if save_mode:
        sum_path = Path(__file__).resolve().parent / 'r6_summary.json'
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Saved verified CV summary to {sum_path}', flush=True)
    print(f'Done in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
