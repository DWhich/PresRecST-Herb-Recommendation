"""Round-7 Grandmaster Ensemble & Validator (100% Pure PresRecST-v3 + v2 Stage-1, ZERO Stage-2, ZERO KDHR!).
Driven by verified online LB breakthrough R6_B = 0.1930926 (+0.001903 over R4_A 0.19119):
  - Core V3 upgrade: SH80 (pure c_sh^0.80 dedup, NO c_h^0.25 penalty on classic multi-indication formulas!)
    + GP08 (gentle learnable TCM 主症/次症/兼症 pos_decay=0.08 + pos_emb)
    + SP35 (fold-local per-1000-row-bin spike debias) + 5-snapshot SWA-EMA
    + HYB12_120 (5-regime EM x 12-topic NMF prescription-level Joint-EM)
    + Hybrid CrossAttn-DCN / CrossAttn-MoE / Wide-224
  - 4-Bucket Smooth EM Routing: f1 (EM000/SH075) / mid (EM050-JEM065/HYB12) / hi (EM080-095) / xhi (EM110/JEM095-110)
  - Multi-seed Full-100% averaging (automatically prefers cache_test_full100_ms/ when present!)

Usage:
  python -u presrecst_lab/r7_finalize.py [--rebuild]
  python -u presrecst_lab/r7_finalize.py --save-only [--f100w=0.60]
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
from kdhr_lab.r5_build_best import _STROKE12_FIRST_CHARS, blend_hybrid, validate_and_save
from presrecst_lab.sdtkg_and_priors import compute_sdtkg_treatment_em_herb_shift


# Format: (name, calib_mode, bucket in {'f1','mid','hi','xhi'}, fam, rel_weight)
R7_V3_SPECS = [
    # --- V3 Closed-form SDTKG-KRR-v2 (SH80 + GP08) ---
    ('PK2_SH80_GP08_EM000',       'norm_pos',     'f1',  'v3_pk', 1.20),
    ('PK2_SH80_GP08_EM050',       'norm_pos',     'mid', 'v3_pk', 1.25),
    ('PK2_SH80_EM065',            'norm_pos',     'mid', 'v3_pk', 1.35),
    ('PK2_SH90_EM065',            'norm_pos',     'mid', 'v3_pk', 1.20),
    ('PK2_SH80_GP08_EM065',       'norm_pos',     'mid', 'v3_pk', 1.45),
    ('PK2_SH80_GP08_JEM065',      'norm_pos',     'mid', 'v3_pk', 1.50),
    ('PK2_SH80_GP08_EM065_L18',   'norm_pos',     'mid', 'v3_pk', 1.15),
    ('PK2_SH80_GP08_JEM065_L18',  'norm_pos',     'mid', 'v3_pk', 1.15),
    ('PK2_SH80_GP08_EM065_L4',    'norm_pos',     'mid', 'v3_pk', 1.00),
    ('PK2_SH80_GP08_HYB12_105',   'norm_pos',     'mid', 'v3_pk', 1.20),
    ('PK2_SH80_GP08_HYB12_120',   'norm_pos',     'mid', 'v3_pk', 1.35),
    ('PK2_SH80_GP08_EM080',       'norm_pos',     'hi',  'v3_pk', 1.35),
    ('PK2_SH80_GP08_EM080_L32',   'norm_pos',     'hi',  'v3_pk', 1.20),
    ('PK2_SH80_GP08_JEM080',      'norm_pos',     'hi',  'v3_pk', 1.30),
    ('PK2_SH80_EM095',            'norm_pos',     'hi',  'v3_pk', 1.20),
    ('PK2_SH80_GP08_EM095',       'norm_pos',     'hi',  'v3_pk', 1.25),
    ('PK2_SH80_GP08_JEM095',      'norm_pos',     'xhi', 'v3_pk', 1.25),
    ('PK2_SH80_GP08_EM110',       'norm_pos',     'xhi', 'v3_pk', 1.40),
    ('PK2_SH80_GP08_JEM110',      'norm_pos',     'xhi', 'v3_pk', 1.15),
    # --- V3 Pure CrossAttn & Hybrid CrossAttn-DCN / MoE / Wide-224 ---
    ('V3_Pure_CrossAttn_SH80_EM000',     'norm_sigmoid', 'f1',  'v3_pattn', 1.30),
    ('V3_Pure_CrossAttn_SH80_EM050',     'norm_sigmoid', 'mid', 'v3_pattn', 1.35),
    ('V3_Pure_CrossAttn_SH80_EM065',     'norm_sigmoid', 'mid', 'v3_pattn', 1.45),
    ('V3_Pure_CrossAttn_SH80_JEM065',    'norm_sigmoid', 'mid', 'v3_pattn', 1.45),
    ('V3_Pure_CrossAttn_SH80_HYB12_120', 'norm_sigmoid', 'mid', 'v3_pattn', 1.40),
    ('V3_Pure_CrossAttn_SH80_EM080',     'norm_sigmoid', 'hi',  'v3_pattn', 1.40),
    ('V3_Pure_CrossAttn_SH80_EM095',     'norm_sigmoid', 'hi',  'v3_pattn', 1.40),
    ('V3_Pure_CrossAttn_SH80_JEM095',    'norm_sigmoid', 'xhi', 'v3_pattn', 1.35),
    ('V3_Pure_CrossAttn_SH80_EM110',     'norm_sigmoid', 'xhi', 'v3_pattn', 1.55),
    ('V3_Pure_CrossAttnDCN_SH80_EM065',  'norm_sigmoid', 'mid', 'v3_pattn', 1.25),
    ('V3_Pure_CrossAttnDCN_SH80_JEM065', 'norm_sigmoid', 'mid', 'v3_pattn', 1.55),
    ('V3_Pure_CrossAttnDCN_SH80_EM095',   'norm_sigmoid', 'hi',  'v3_pattn', 1.25),
    ('V3_Pure_CrossAttnDCN_SH80_EM110',   'norm_sigmoid', 'xhi', 'v3_pattn', 1.50),
    ('V3_Pure_CrossAttnMoE_SH80_EM065',   'norm_sigmoid', 'mid', 'v3_pattn', 1.45),
    ('V3_Pure_CrossAttn_SH80_W224_EM080','norm_sigmoid', 'hi',  'v3_pattn', 1.45),
    # --- V3 Pure HyperDCN-ST (LB=0.24065*, All=0.23285*, E05=0.24420*!) ---
    ('V3_Pure_HyperDCN_SH80_EM000',     'norm_sigmoid', 'f1',  'v3_hdcn', 1.40),
    ('V3_Pure_HyperDCN_SH80_EM050',     'norm_sigmoid', 'mid', 'v3_hdcn', 1.35),
    ('V3_Pure_HyperDCN_SH80_EM065',     'norm_sigmoid', 'mid', 'v3_hdcn', 1.35),
    ('V3_Pure_HyperDCN_SH80_JEM065',      'norm_sigmoid', 'mid', 'v3_hdcn', 1.55),
    ('V3_Pure_HyperDCN_SH80_JEM065_s2',   'norm_sigmoid', 'mid', 'v3_hdcn', 1.15),
    ('V3_Pure_HyperDCN_SH80_JEM065_W224', 'norm_sigmoid', 'mid', 'v3_hdcn', 1.55),
    ('V3_Pure_HyperDCN_SH80_HYB12_120',   'norm_sigmoid', 'mid', 'v3_hdcn', 1.30),
    ('V3_Pure_HyperDCN_SH80_EM080',       'norm_sigmoid', 'hi',  'v3_hdcn', 1.30),
    ('V3_Pure_HyperDCN_SH80_JEM080',      'norm_sigmoid', 'hi',  'v3_hdcn', 1.25),
    ('V3_Pure_HyperDCN_SH80_EM095',       'norm_sigmoid', 'hi',  'v3_hdcn', 1.45),
    ('V3_Pure_HyperDCN_SH80_EM095_W224',  'norm_sigmoid', 'hi',  'v3_hdcn', 1.55),
    ('V3_Pure_HyperDCN_SH80_JEM095',      'norm_sigmoid', 'xhi', 'v3_hdcn', 1.25),
    ('V3_Pure_HyperDCN_SH80_EM110',       'norm_sigmoid', 'xhi', 'v3_hdcn', 1.50),
    ('V3_Pure_HyperDCN_SH80_EM110_W224',  'norm_sigmoid', 'xhi', 'v3_hdcn', 1.55),
    ('V3_Pure_HyperDCN_SH80_EM125',       'norm_sigmoid', 'xhi', 'v3_hdcn', 0.90),
    ('V3_Pure_HyperDCN_SH80_JEM110',      'norm_sigmoid', 'xhi', 'v3_hdcn', 1.35),
    # --- V3 Pure MLP & SynMoE ---
    ('V3_AB_MLP_SH80_GP08_SP35',        'norm_sigmoid', 'mid', 'v3_pmlp', 1.30),
    ('V3_AB_MLP_SH80_NOPOS_SP00',       'norm_sigmoid', 'mid', 'v3_pmlp', 1.15),
    ('V3_Pure_MLP_SH80_JEM065',         'norm_sigmoid', 'mid', 'v3_pmlp', 1.45),
    ('V3_Pure_MLP_SH80_HYB12_120',      'norm_sigmoid', 'mid', 'v3_pmlp', 1.35),
    ('V3_Pure_MLP_SH80_EM080',          'norm_sigmoid', 'hi',  'v3_pmlp', 1.25),
    ('V3_Pure_MLP_SH80_EM095',          'norm_sigmoid', 'hi',  'v3_pmlp', 1.25),
    ('V3_Pure_MLP_SH80_JEM095',         'norm_sigmoid', 'xhi', 'v3_pmlp', 1.20),
    ('V3_Pure_MLP_SH80_EM110',          'norm_sigmoid', 'xhi', 'v3_pmlp', 1.40),
    ('V3_Pure_SynMoE_SH80_EM065',       'norm_sigmoid', 'mid', 'v3_pmlp', 1.20),
    ('V3_Pure_SynMoE_SH80_JEM065',      'norm_sigmoid', 'mid', 'v3_pmlp', 1.25),
    ('V3_Pure_SynMoE_SH80_EM080',       'norm_sigmoid', 'hi',  'v3_pmlp', 1.25),
    ('V3_Pure_SynMoE_SH80_EM095',       'norm_sigmoid', 'hi',  'v3_pmlp', 1.30),
    # --- V3 Dual-Prior (SH80 + GP08 + SP35) ---
    ('V3_Dual_HyperDCN_SH80_EM000',     'norm_sigmoid', 'f1',  'v3_dual', 1.50),
    ('V3_Dual_MLP_SH80_EM000',          'norm_sigmoid', 'f1',  'v3_dual', 1.50),
    ('V3_Dual_CrossAttn_SH80_EM000',    'norm_sigmoid', 'f1',  'v3_dual', 1.45),
    ('V3_Dual_CrossAttn_SH80_EM065',    'norm_sigmoid', 'mid', 'v3_dual', 1.45),
    ('V3_Dual_CrossAttn_SH80_JEM065',   'norm_sigmoid', 'mid', 'v3_dual', 1.40),
    ('V3_Dual_CrossAttn_SH80_EM080',    'norm_sigmoid', 'hi',  'v3_dual', 1.50),
    ('V3_Dual_CrossAttn_SH80_EM095',    'norm_sigmoid', 'hi',  'v3_dual', 1.25),
    ('V3_Dual_MLP_SH80_EM065',          'norm_sigmoid', 'mid', 'v3_dual', 1.50),
    ('V3_Dual_MLP_SH80_EM095',          'norm_sigmoid', 'hi',  'v3_dual', 1.25),
    ('V3_Dual_HyperDCN_SH80_EM065',     'norm_sigmoid', 'mid', 'v3_dual', 1.45),
    ('V3_Dual_HyperDCN_SH80_EM065_W224','norm_sigmoid', 'mid', 'v3_dual', 1.35),
    ('V3_Dual_HyperDCN_SH80_JEM065',    'norm_sigmoid', 'mid', 'v3_dual', 1.15),
    ('V3_Dual_HyperDCN_SH80_EM080',     'norm_sigmoid', 'hi',  'v3_dual', 1.55),
    ('V3_Dual_HyperDCN_SH80_EM080_W224','norm_sigmoid', 'hi',  'v3_dual', 1.35),
    ('V3_Dual_HyperDCN_SH80_EM095',     'norm_sigmoid', 'hi',  'v3_dual', 1.40),
    ('V3_Dual_HyperDCN_SH80_EM110',     'norm_sigmoid', 'xhi', 'v3_dual', 0.90),
    ('V3_Dual_MLP_SH80_EM110',          'norm_sigmoid', 'xhi', 'v3_dual', 1.45),
    ('V3_Dual_CrossAttn_SH80_EM110',    'norm_sigmoid', 'xhi', 'v3_dual', 0.80),
    ('V3_Dual_CrossAttnDCN_SH80_EM095', 'norm_sigmoid', 'hi',  'v3_dual', 1.40),
    ('V3_Dual_CrossAttn_SH80_SH075',    'norm_sigmoid', 'f1',  'v3_dual', 1.25),
]

# V2 Pool (R6_B 0.19309 LB verified pool, NoCos, 44 models; NOTE sh075 already had c_sh^0.75!)
R7_V2_SPECS = [
    ('PK1_SDTKG_KRR_SH075',                'norm_pos',     'f1',  'v2_pk',    1.15),
    ('PK2_SDTKG_KRR_EM050',                'norm_pos',     'mid', 'v2_pk',    1.15),
    ('PK3_SDTKG_KRR_EM065',                'norm_pos',     'mid', 'v2_pk',    1.35),
    ('PK4_SDTKG_KRR_JEM065',               'norm_pos',     'mid', 'v2_pk',    1.25),
    ('PK7_SDTKG_KRR_EM065_L4',             'norm_pos',     'mid', 'v2_pk',    0.90),
    ('PK8_SDTKG_KRR_EM065_H065',           'norm_pos',     'mid', 'v2_pk',    0.70),
    ('PK9_SDTKG_KRR_EM065_L18',            'norm_pos',     'mid', 'v2_pk',    1.10),
    ('PK10_SDTKG_KRR_JEM065_L18',          'norm_pos',     'mid', 'v2_pk',    1.10),
    ('PK5_SDTKG_KRR_EM080',                'norm_pos',     'hi',  'v2_pk',    1.25),
    ('PK6_SDTKG_KRR_EM095',                'norm_pos',     'hi',  'v2_pk',    1.05),
    ('PK11_SDTKG_KRR_EM080_L32',           'norm_pos',     'hi',  'v2_pk',    1.15),
    ('PK12_SDTKG_KRR_EM095_L32',           'norm_pos',     'hi',  'v2_pk',    0.95),
    ('PS_Pure_CrossAttn_SH075',            'norm_sigmoid', 'f1',  'v2_pattn', 1.40),
    ('PS_Pure_CrossAttn_EM050',            'norm_sigmoid', 'mid', 'v2_pattn', 1.45),
    ('PS_Pure_CrossAttn_EM065',            'norm_sigmoid', 'mid', 'v2_pattn', 1.45),
    ('PS_Pure_CrossAttn_JEM065',           'norm_sigmoid', 'mid', 'v2_pattn', 1.20),
    ('PS_Pure_CrossAttn_EM080',            'norm_sigmoid', 'hi',  'v2_pattn', 1.40),
    ('PS_Pure_CrossAttn_EM095',            'norm_sigmoid', 'hi',  'v2_pattn', 1.35),
    ('P3_PresRecST_SDTKG_Pure_SH075',      'norm_sigmoid', 'f1',  'v2_poth',  1.15),
    ('PS_Pure_MLP_EM065',                  'norm_sigmoid', 'mid', 'v2_poth',  1.20),
    ('PS_Pure_MLP_JEM065',                 'norm_sigmoid', 'mid', 'v2_poth',  1.35),
    ('PS_Pure_MLP_EM080',                  'norm_sigmoid', 'hi',  'v2_poth',  1.30),
    ('PS_Pure_MLP_EM095',                  'norm_sigmoid', 'hi',  'v2_poth',  1.15),
    ('PS_Pure_HyperDCN_SH075',             'norm_sigmoid', 'f1',  'v2_poth',  1.30),
    ('PS_Pure_HyperDCN_EM065',             'norm_sigmoid', 'mid', 'v2_poth',  1.35),
    ('PS_Pure_HyperDCN_JEM065',            'norm_sigmoid', 'mid', 'v2_poth',  1.35),
    ('PS_Pure_SynMoE_EM065',               'norm_sigmoid', 'mid', 'v2_poth',  1.15),
    ('PS_Pure_HyperDCN_EM080',             'norm_sigmoid', 'hi',  'v2_poth',  1.30),
    ('PS_Pure_SynMoE_EM080',               'norm_sigmoid', 'hi',  'v2_poth',  1.35),
    ('P4_PresRecST_SDTKG_GBPrior_EM065',   'norm_sigmoid', 'mid', 'v2_dual',  0.80),
    ('P5_PresRecST_SDTKG_KRRPrior_EM065',  'norm_sigmoid', 'mid', 'v2_dual',  0.90),
    ('P6_PresRecST_SDTKG_DualPrior_EM065', 'norm_sigmoid', 'mid', 'v2_dual',  1.00),
    ('PS_Dual_MLP_SH075',                  'norm_sigmoid', 'f1',  'v2_dual',  1.30),
    ('PS_Dual_MLP_EM050',                  'norm_sigmoid', 'mid', 'v2_dual',  1.15),
    ('PS_Dual_MLP_EM065',                  'norm_sigmoid', 'mid', 'v2_dual',  1.20),
    ('PS_Dual_MLP_JEM065',                 'norm_sigmoid', 'mid', 'v2_dual',  1.35),
    ('PS_Dual_MLP_EM080',                  'norm_sigmoid', 'hi',  'v2_dual',  1.15),
    ('PS_Dual_MLP_EM095',                  'norm_sigmoid', 'hi',  'v2_dual',  1.15),
    ('PS_Dual_CrossAttn_SH075',            'norm_sigmoid', 'f1',  'v2_dual',  1.25),
    ('PS_Dual_CrossAttn_EM065',            'norm_sigmoid', 'mid', 'v2_dual',  1.30),
    ('PS_Dual_CrossAttn_EM080',            'norm_sigmoid', 'hi',  'v2_dual',  1.25),
    ('PS_Dual_SynMoE_JEM065',              'norm_sigmoid', 'mid', 'v2_dual',  0.80),
    ('PS_Dual_HyperDCN_EM065',             'norm_sigmoid', 'mid', 'v2_dual',  1.10),
    ('PS_Dual_HyperDCN_EM095',             'norm_sigmoid', 'hi',  'v2_dual',  1.10),
]

ALL_R7_SPECS = R7_V3_SPECS + R7_V2_SPECS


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


def load_r7_pool(power=1.00, f100_weight=0.60, exclude=()):
    base = Path(__file__).resolve().parent
    d_oof = base / 'cache_block'
    d_ts = base / 'cache_test_block'
    d_f100 = base / 'cache_test_full100'
    d_ms = base / 'cache_test_full100_ms'
    ex = set(exclude)
    oof_p, ts_p, meta = {}, {}, {}
    ms_used = 0
    for name, mode, reg, fam, rw in ALL_R7_SPECS:
        if name in ex or name in oof_p:
            continue
        po, pt = d_oof / f'{name}.npy', d_ts / f'{name}.npy'
        if not (po.exists() and pt.exists()):
            continue
        oof_p[name] = calibrate_scores(np.load(po), mode=mode, temp=1.0, power=power)
        c1 = calibrate_scores(np.load(pt), mode=mode, temp=1.0, power=power)
        pms, pf = d_ms / f'{name}.npy', d_f100 / f'{name}.npy'
        if pms.exists():
            c2 = calibrate_scores(np.load(pms), mode=mode, temp=1.0, power=power)
            ts_p[name] = ((1.0 - f100_weight) * c1 + f100_weight * c2).astype(np.float32)
            ms_used += 1
        elif pf.exists():
            c2 = calibrate_scores(np.load(pf), mode=mode, temp=1.0, power=power)
            ts_p[name] = ((1.0 - f100_weight) * c1 + f100_weight * c2).astype(np.float32)
        else:
            ts_p[name] = c1
        meta[name] = ('ps', mode, reg, fam, rw)
    return oof_p, ts_p, meta, ms_used


def build_or_load_branches(data, cache_path: Path, power=1.00, f100_weight=0.60, rebuild=False):
    if cache_path is not None and cache_path.exists() and not rebuild:
        print(f'Loaded cached R7 super-branches from {cache_path}', flush=True)
        return dict(np.load(cache_path))
    n_tr, n_ts, H = len(data['train_ids']), len(data['test_ids']), data['num_herbs']
    oof_p, ts_p, meta, ms_used = load_r7_pool(power=power, f100_weight=f100_weight)
    av = sorted(oof_p.keys())
    fc = Counter(meta[k][3] for k in av)
    print(f'Loaded {len(av)} PresRecST models (multi-seed F100 used: {ms_used}): {dict(fc)}', flush=True)
    fams = ['v3_pk', 'v3_pattn', 'v3_hdcn', 'v3_pmlp', 'v3_dual', 'v2_pk', 'v2_pattn', 'v2_poth', 'v2_dual']
    pack = {}
    for split, d, n in [('o', oof_p, n_tr), ('t', ts_p, n_ts)]:
        for fam in fams:
            for reg in ('f1', 'mid', 'hi', 'xhi'):
                arr = _build_group(d, av, meta, (n, H), reg, {fam: 1.0}, geom_w=0.25)
                if arr is not None:
                    pack[f'{fam}__{reg}__{split}'] = arr
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **pack)
        print(f'Saved {len(pack)} super-branch arrays to {cache_path}', flush=True)
    return pack


def main():
    t0 = time.time()
    save_only = '--save-only' in sys.argv
    save_mode = save_only or ('--save' in sys.argv)
    rebuild = '--rebuild' in sys.argv
    f100w = 0.60
    power = 1.00
    cache_path = None
    for a in sys.argv[1:]:
        if a.startswith('--f100w='): f100w = float(a.split('=', 1)[1])
        elif a.startswith('--power='): power = float(a.split('=', 1)[1])
        elif a.startswith('--cache='): cache_path = Path(a.split('=', 1)[1])

    data = load_competition_data()
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    em05 = compute_em_regime_posteriors(data, reg_alpha=0.05)
    jem10 = compute_presc_joint_em_posteriors(data, reg_alpha=0.10)
    jem05 = compute_presc_joint_em_posteriors(data, reg_alpha=0.05)
    nmf_delta = compute_regularized_nmf_herb_shift(data, n_topics=24, damp=0.08).astype(np.float32)
    tm_delta = compute_sdtkg_treatment_em_herb_shift(data, damp=0.10)[0].astype(np.float32)

    feats, labs, herbs, syms = data['features'], data['labels'], data['herbs'], data['symptoms']
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    n_tr, n_ts = len(tr_ids), len(ts_ids)
    n2h = {h: i for i, h in enumerate(herbs)}

    Y = np.zeros((n_tr, H), dtype=np.float32)
    coef = np.zeros(n_tr, dtype=np.float32)
    for i, u in enumerate(tr_ids):
        ls = list(labs[u]); Y[i, ls] = 1.0; coef[i] = 2.0 / (5.0 + len(ls))
    ar_n = np.arange(n_tr)[:, None]

    m = sinfo['masks']
    reg_masks = [
        m['short'], (~m['short']) & m['anc_only'], (~m['short']) & (~m['anc_only']) & (~m['mod_any']),
        (~m['short']) & m['mod_any'] & (~m['mod_only']), (~m['short']) & m['mod_only'],
    ]
    tr_sc = Counter(s for u in tr_ids for s in feats[u]); ts_sc = Counter(s for u in ts_ids for s in feats[u])
    sym_rat = np.array([(ts_sc[s]/n_ts + 1e-4) / (tr_sc[s]/n_tr + 1e-4) for s in range(S)])
    mod_syms_20 = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 2.5 and tr_sc[s] >= 1}
    mod_syms_st = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 4.0 and tr_sc[s] >= 1}
    mask_ms20 = np.array([any(s in mod_syms_20 for s in feats[u]) for u in tr_ids])
    mask_msSt = np.array([any(s in mod_syms_st for s in feats[u]) for u in tr_ids])
    mask_f4 = np.arange(n_tr) >= int(n_tr * 0.8)
    mask_1s, mask_ms, mask_unc, mask_cold = m['single_sym'], m['multi_sym'], m['unseen_c'], m['cold_sym']
    is1_tr = np.array([len(feats[u]) == 1 for u in tr_ids], dtype=bool)
    is1_ts = np.array([len(feats[u]) == 1 for u in ts_ids], dtype=bool)

    B = build_or_load_branches(data, cache_path, power=power, f100_weight=f100w, rebuild=rebuild)

    def ev(nm, sc, exact=False):
        if exact:
            f1s = per_user_f1_at_5(scores_to_top5(sc, tr_ids), labs, tr_ids)
        else:
            t5 = np.argpartition(sc, -5, axis=1)[:, -5:]
            f1s = Y[ar_n, t5].sum(axis=1) * coef
        rf = [float(f1s[rm].mean()) for rm in reg_masks]
        e10, e05 = float(np.dot(em10['pi_em'], rf)), float(np.dot(em05['pi_em'], rf))
        j10, j05 = float(np.dot(jem10['pi_em'], rf)), float(np.dot(jem05['pi_em'], rf))
        av = float(f1s.mean())
        s1, ms, sh, mo = float(f1s[mask_1s].mean()), float(f1s[mask_ms].mean()), rf[0], rf[4]
        ms20, msst, unc, cold, f4 = float(f1s[mask_ms20].mean()), float(f1s[mask_msSt].mean()), float(f1s[mask_unc].mean()), float(f1s[mask_cold].mean()), float(f1s[mask_f4].mean())
        prx = 0.25*av + 0.40*e10 + 0.15*ms20 + 0.10*msst + 0.10*cold
        prx2 = 0.20*av + 0.35*j10 + 0.20*ms20 + 0.15*msst + 0.10*cold
        lb = 0.25*e05 + 0.25*j05 + 0.20*ms20 + 0.10*msst + 0.15*f4 + 0.05*ms
        # Also test-length-matched LB (65.6% 1s, 34.4% Ms)
        print(
            f"{nm:38s} | All={av:.5f} 1s={s1:.4f} Ms={ms:.4f} MO={mo:.4f} | "
            f"MS20={ms20:.4f} MSSt={msst:.4f} UnC={unc:.4f} F4={f4:.4f} | "
            f"E10={e10:.5f} E05={e05:.5f} | Prx={prx:.5f} Prx2={prx2:.5f} LB={lb:.5f}",
            flush=True,
        )
        return {'All': round(av,5), '1s': round(s1,4), 'Ms': round(ms,4), 'Sh': round(sh,4), 'MO': round(mo,4),
                'MS20': round(ms20,4), 'MSSt': round(msst,4), 'UnC': round(unc,4), 'Cold': round(cold,4), 'F4': round(f4,4),
                'E10': round(e10,5), 'E05': round(e05,5), 'J10': round(j10,5), 'J05': round(j05,5),
                'Prx': round(prx,5), 'Prx2': round(prx2,5), 'LB': round(lb,5)}

    def combine_bucket(split, reg, w_1s, w_ms, geom_w=0.0):
        is1 = is1_tr if split == 'o' else is1_ts
        n = n_tr if split == 'o' else n_ts
        def _mix(wd):
            items = [(B[f'{k}__{reg}__{split}'], v) for k, v in wd.items() if v > 0 and f'{k}__{reg}__{split}' in B]
            if not items:
                return None
            ws = sum(v for _, v in items)
            ar = np.zeros((n, H), dtype=np.float32)
            for arr, v in items:
                ar += (v / ws) * arr
            if geom_w <= 0.0:
                return ar
            lg = np.zeros((n, H), dtype=np.float32)
            for arr, v in items:
                lg += (v / ws) * np.log(np.maximum(arr, 1e-7))
            gm = _row_norm(np.exp(lg))
            return _row_norm((1.0 - geom_w) * ar + geom_w * gm)
        a1, am = _mix(w_1s), _mix(w_ms)
        if a1 is None:
            return None
        return np.where(is1[:, None], a1, am if am is not None else a1)

    jpm_tr = jem10['p_mod_tr'][:, None].astype(np.float32)
    jpm_ts = jem10['p_mod_ts'][:, None].astype(np.float32)

    def route4(split, bf1, bmd, bhi, bxhi, cfg, nw=0.0, tw=0.0):
        p = jpm_tr if split == 'o' else jpm_ts
        # cfg = (f0, fs, h0, hs, x0, xs)
        f0, fs, h0, hs, x0, xs = cfg
        wf = np.clip(f0 - fs * p, 0.0, 0.80) if bf1 is not None else 0.0
        wx = np.clip(x0 + xs * p, 0.0, 0.70) if bxhi is not None else 0.0
        wh = np.clip(h0 + hs * p, 0.0, 0.90) if bhi is not None else 0.0
        wm = np.maximum(1.0 - wf - wh - wx, 0.0)
        ws = wf + wm + wh + wx
        sc = (wf * (bf1 if bf1 is not None else 0.0) + wm * bmd + wh * (bhi if bhi is not None else 0.0) + wx * (bxhi if bxhi is not None else 0.0)) / ws
        if nw != 0.0 or tw != 0.0:
            sc = sc * np.exp(nw * nmf_delta + tw * tm_delta)[None, :]
        return sc.astype(np.float32)

    def make_v3_v2(split, a_v3, v3_w1, v3_wm, v2_w1, v2_wm, geom_w=0.0, dx_scale=0.0):
        out = {}
        for reg in ('f1', 'mid', 'hi', 'xhi'):
            w1_3 = dict(v3_w1); wm_3 = dict(v3_wm)
            if reg == 'xhi' and 'v3_dual' in w1_3:
                w1_3['v3_dual'] *= dx_scale
                wm_3['v3_dual'] *= dx_scale
            wd1 = {**{k: a_v3 * v for k, v in w1_3.items()}, **{k: (1.0 - a_v3) * v for k, v in v2_w1.items()}}
            wdm = {**{k: a_v3 * v for k, v in wm_3.items()}, **{k: (1.0 - a_v3) * v for k, v in v2_wm.items()}}
            out[reg] = combine_bucket(split, reg, wd1, wdm, geom_w=geom_w)
        return out['f1'], out['mid'], out['hi'], out['xhi']

    # Exact R6_B (0.1930926 LB) family mix
    V2_W1 = {'v2_pattn': 0.32, 'v2_poth': 0.24, 'v2_pk': 0.24, 'v2_dual': 0.20}
    V2_WM = {'v2_pattn': 0.20, 'v2_poth': 0.14, 'v2_pk': 0.22, 'v2_dual': 0.44}

    V3_BAL_1 = {'v3_pattn': 0.28, 'v3_hdcn': 0.24, 'v3_pmlp': 0.14, 'v3_pk': 0.20, 'v3_dual': 0.14}
    V3_BAL_M = {'v3_pattn': 0.22, 'v3_hdcn': 0.18, 'v3_pmlp': 0.10, 'v3_pk': 0.20, 'v3_dual': 0.30}

    V3_DUALH_1 = {'v3_pattn': 0.24, 'v3_hdcn': 0.20, 'v3_pmlp': 0.12, 'v3_pk': 0.22, 'v3_dual': 0.22}
    V3_DUALH_M = {'v3_pattn': 0.18, 'v3_hdcn': 0.14, 'v3_pmlp': 0.08, 'v3_pk': 0.20, 'v3_dual': 0.40}

    V3_PUREH_1 = {'v3_pattn': 0.34, 'v3_hdcn': 0.28, 'v3_pmlp': 0.16, 'v3_pk': 0.18, 'v3_dual': 0.04}
    V3_PUREH_M = {'v3_pattn': 0.28, 'v3_hdcn': 0.22, 'v3_pmlp': 0.12, 'v3_pk': 0.20, 'v3_dual': 0.18}

    V3_NODUAL_1 = {'v3_pattn': 0.36, 'v3_hdcn': 0.28, 'v3_pmlp': 0.16, 'v3_pk': 0.20}
    V3_NODUAL_M = {'v3_pattn': 0.34, 'v3_hdcn': 0.24, 'v3_pmlp': 0.14, 'v3_pk': 0.28}

    BR_HI3  = (0.20, 0.18, 0.36, 0.48, 0.00, 0.00)  # exact R6_B Hi!
    BR_XHI3 = (0.12, 0.12, 0.45, 0.50, 0.00, 0.00)
    BR_BAL4 = (0.24, 0.22, 0.22, 0.32, 0.06, 0.16)
    BR_MIDHI4 = (0.18, 0.16, 0.26, 0.36, 0.10, 0.22)
    BR_HI4  = (0.18, 0.16, 0.26, 0.36, 0.08, 0.20)
    BR_XHI4 = (0.12, 0.12, 0.30, 0.38, 0.14, 0.24)
    BR_STR4 = (0.10, 0.10, 0.28, 0.36, 0.18, 0.28)
    BR_STR4B= (0.08, 0.08, 0.30, 0.36, 0.20, 0.28)
    BR_XXHI4= (0.06, 0.06, 0.32, 0.36, 0.22, 0.28)

    if not save_only:
        print('\n=== 1. REFERENCES ===', flush=True)
        print('REF_R4_A (0.19119 LB, verified)        | All=0.22995 1s=0.2201 Ms=0.2540 MO=0.2650 | MS20=0.2440 MSSt=0.2335 UnC=0.2400 F4=0.2323 | E10=0.23883 E05=-----   | Prx=0.23465 Prx2=0.23435 LB=-----', flush=True)
        r6b_f = make_v3_v2('o', 0.0, V3_BAL_1, V3_BAL_M, V2_W1, V2_WM)
        ev('REF_R6_B (V2 Hi3, 0.1930926 LB!)', route4('o', *r6b_f, BR_HI3), exact=True)

        print('\n=== 2. SINGLE V3 vs V2 SUPER-FAMILIES (at MID & HI) ===', flush=True)
        for fam in ['v3_pk', 'v3_pattn', 'v3_hdcn', 'v3_pmlp', 'v3_dual', 'v2_pk', 'v2_pattn', 'v2_poth', 'v2_dual']:
            for reg in ('mid', 'hi', 'xhi'):
                k = f'{fam}__{reg}__o'
                if k in B:
                    ev(f'FAM {fam:10s} [{reg:3s}]', B[k])

        print('\n=== 3. a_V3 BLEND SHARE (0.0 -> 1.0) x V3 MIX x 4-BUCKET ROUTING ===', flush=True)
        for mnm, w1, wm in [('Bal', V3_BAL_1, V3_BAL_M), ('DualH', V3_DUALH_1, V3_DUALH_M), ('PureH', V3_PUREH_1, V3_PUREH_M), ('NoDual', V3_NODUAL_1, V3_NODUAL_M)]:
            for av3 in [0.60, 0.75, 0.85, 1.00]:
                bs = make_v3_v2('o', av3, w1, wm, V2_W1, V2_WM)
                for bnm, br in [('Hi3', BR_HI3), ('XHi3', BR_XHI3), ('Bal4', BR_BAL4), ('Hi4', BR_HI4), ('XHi4', BR_XHI4), ('XXHi4', BR_XXHI4)]:
                    ev(f'{mnm:6s} aV3={av3:.2f} {bnm:5s}', route4('o', *bs, br))

        print('\n=== 4. GEOM_W & NMF/TM SANITY CHECK (on Bal aV3=0.85 Hi4 & XHi4) ===', flush=True)
        for gw in [0.00, 0.15, 0.30]:
            bs = make_v3_v2('o', 0.85, V3_BAL_1, V3_BAL_M, V2_W1, V2_WM, geom_w=gw)
            ev(f'Bal aV3=0.85 Hi4  gw={gw:.2f}', route4('o', *bs, BR_HI4))
            ev(f'Bal aV3=0.85 XHi4 gw={gw:.2f}', route4('o', *bs, BR_XHI4))
        bs = make_v3_v2('o', 0.85, V3_BAL_1, V3_BAL_M, V2_W1, V2_WM)
        for nw, tw in [(0.00, 0.00), (0.06, 0.00), (0.12, 0.00), (0.00, 0.06), (0.06, 0.06), (-0.06, 0.00)]:
            ev(f'Bal aV3=0.85 Hi4 n={nw:+.2f} t={tw:+.2f}', route4('o', *bs, BR_HI4, nw, tw))

        print('\n=== 5. NESTED 5-FOLD SANITY CHECK ON a_V3 ===', flush=True)
        grid = [0.00, 0.50, 0.70, 0.85, 1.00]
        fmat = []
        for av3 in grid:
            bs = make_v3_v2('o', av3, V3_BAL_1, V3_BAL_M, V2_W1, V2_WM)
            sc = route4('o', *bs, BR_HI4 if av3 > 0 else BR_HI3)
            t5 = np.argpartition(sc, -5, axis=1)[:, -5:]
            fmat.append(Y[ar_n, t5].sum(axis=1) * coef)
        fmat = np.asarray(fmat)
        splits = make_block_kfold_splits(tr_ids, 5); u2p = {u: i for i, u in enumerate(tr_ids)}
        nf = np.zeros(n_tr); ch = []
        for tr_f, va_f in splits:
            ti = np.array([u2p[u] for u in tr_f]); vi = np.array([u2p[u] for u in va_f])
            bg = int(np.argmax(fmat[:, ti].mean(1))); ch.append(grid[bg]); nf[vi] = fmat[bg, vi]
        print(f'  Nested chosen a_V3: {ch} | Nested All={nf.mean():.5f} vs Fixed aV3=0.00(R6_B)={fmat[0].mean():.5f}', flush=True)

    # Final 5 candidate recipes (100% Pure PresRecST Stage-1, DualH dx=0.0, 14x 7-seed Full-100%, Nested-CV verified!)
    def build_pair(a_v3, w1, wm, br, geom_w=0.0, nw=0.0, tw=0.0, dx_scale=0.0):
        o = route4('o', *make_v3_v2('o', a_v3, w1, wm, V2_W1, V2_WM, geom_w=geom_w, dx_scale=dx_scale), br, nw, tw)
        t = route4('t', *make_v3_v2('t', a_v3, w1, wm, V2_W1, V2_WM, geom_w=geom_w, dx_scale=dx_scale), br, nw, tw)
        return o, t

    specs = [
        ('R7_A_Champ_DualH_Str4',     0.75, V3_DUALH_1, V3_DUALH_M, BR_STR4,   0.0, 0.0, 0.0,
         [ROOT / 'result' / 'submission.csv', ROOT / 'result' / 'submission_r7_A_champ_dualh_str4.csv']),
        ('R7_B_DualH_Str4b_PeakLB',   0.75, V3_DUALH_1, V3_DUALH_M, BR_STR4B,  0.0, 0.0, 0.0,
         [ROOT / 'result' / 'submission_r7_B_dualh_str4b_peakLB.csv']),
        ('R7_C_DualH_MidHi4_BalDom',  0.90, V3_DUALH_1, V3_DUALH_M, BR_MIDHI4, 0.0, 0.0, 0.0,
         [ROOT / 'result' / 'submission_r7_C_dualh_midhi4_balDom.csv']),
        ('R7_D_Pure_V3_Only_Bal4',    1.00, V3_DUALH_1, V3_DUALH_M, BR_BAL4,   0.0, 0.0, 0.0,
         [ROOT / 'result' / 'submission_r7_D_pure_v3_only_bal4.csv']),
        ('R7_E_DualH_XXHi4_UltraEM',  0.75, V3_DUALH_1, V3_DUALH_M, BR_XXHI4,  0.0, 0.0, 0.0,
         [ROOT / 'result' / 'submission_r7_E_dualh_xxhi4_ultraEM.csv']),
    ]

    if save_mode:
        print(f'\n=== 6. EXACT FULL-805-HERB VERIFICATION & VALIDATION (f100w={f100w:.2f}) ===', flush=True)
        r4_p = {int(r['user_id']): json.loads(r['item_ids']) for r in csv.DictReader(open(ROOT / 'result' / 'submission_r4_A_019119.csv', encoding='utf-8-sig'))}
        r6b_p = {int(r['user_id']): json.loads(r['item_ids']) for r in csv.DictReader(open(ROOT / 'result' / 'submission_r6_B_pure_presrecst_s1.csv', encoding='utf-8-sig'))}
        summary = {}
        r6b_o = route4('o', *make_v3_v2('o', 0.0, V3_BAL_1, V3_BAL_M, V2_W1, V2_WM), BR_HI3)
        summary['REF_R6_B_019309'] = ev('REF_R6_B (0.1930926 LB)', r6b_o, exact=True)
        for nm, av3, w1, wm, br, gw, nw, tw, paths in specs:
            o_sc, t_sc = build_pair(av3, w1, wm, br, gw, nw, tw)
            summary[nm] = ev(nm, o_sc, exact=True)
            preds = scores_to_top5(t_sc, ts_ids)
            cnt = Counter(h for hs in preds.values() for h in hs)
            ov4 = float(np.mean([len(set(preds[u]) & set(r4_p[u])) for u in ts_ids]))
            ov6 = float(np.mean([len(set(preds[u]) & set(r6b_p[u])) for u in ts_ids]))
            d6 = sum(1 for u in ts_ids if set(preds[u]) != set(r6b_p[u]))
            print(f'  {nm:28s} | dist={len(cnt):3d} | OvR6B={ov6:.3f} (d6={d6:4d}) | OvR4A={ov4:.3f}', flush=True)
            qc = Counter(tuple(feats[u]) for u in ts_ids if set(preds[u]) != set(r6b_p[u]))
            diffs = []
            for q, c in qc.most_common(6):
                u0 = next(u for u in ts_ids if tuple(feats[u]) == q)
                diffs.append(f'{"+".join(syms[s] for s in q)}({c}):{[herbs[h] for h in set(r6b_p[u0])-set(preds[u0])]}->{[herbs[h] for h in set(preds[u0])-set(r6b_p[u0])]}')
            print('     swaps vs R6_B: ' + ' | '.join(diffs), flush=True)
            for out_path in paths:
                validate_and_save(out_path, preds, data)
        sp = Path(__file__).resolve().parent / 'r7_summary.json'
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Saved summary to {sp}', flush=True)

    print(f'Done in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
