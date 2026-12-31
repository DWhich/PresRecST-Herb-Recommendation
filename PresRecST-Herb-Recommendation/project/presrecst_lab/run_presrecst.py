"""Parallel 6-Worker Runner for PresRecST++ (5-Fold Block CV + 100% Full-Train Refit).
Usage:
  python -u presrecst_lab/run_presrecst.py krr       # 8 closed-form SDTKG-KRR models (~4 min)
  python -u presrecst_lab/run_presrecst.py ablation  # 7 Vanilla -> PresRecST++ ablation models (~12 min)
  python -u presrecst_lab/run_presrecst.py prodA     # 6 core Dual-Prior & Pure PresRecST++ across 6 regimes (~11 min)
  python -u presrecst_lab/run_presrecst.py prodB1    # 8 orthogonal CrossAttn/SynMoE/HyperDCN/CosCE (Dual + Pure pairs)
  python -u presrecst_lab/run_presrecst.py prodB2    # 6 CrossAttn PresRecST++ models across all regimes (~43 min)
  python -u presrecst_lab/run_presrecst.py prodB3    # 7 fast complementary-regime Pure/Dual models (~23 min)
  python -u presrecst_lab/run_presrecst.py prodB     # All prodB1 + prodB2 + prodB3
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['NUMEXPR_NUM_THREADS'] = '2'
os.environ['LOKY_MAX_CPU_COUNT'] = '8'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import load_competition_data, make_block_kfold_splits, per_user_f1_at_5, scores_to_top5
from kdhr_lab.domain_calibration import compute_em_regime_posteriors
from kdhr_lab.domain_eval import build_domain_slices
from presrecst_lab.presrecst_models import PresRecSTPlusConfig, train_presrecst_plus_fold, train_vanilla_presrecst_fold
from presrecst_lab.sdtkg_krr import SDTKGHyperKRRModel


def _worker(args):
    family, cfg_dict, fold_idx, seed, threads = args
    data = load_competition_data()
    ts_ids = data['test_ids']
    if fold_idx == -1:
        tr_ids, va_ids, tag = data['train_ids'], None, 'full'
        fixed_ep = cfg_dict.get('_full_ep', 24)
    else:
        tr_ids, va_ids = make_block_kfold_splits(data['train_ids'], 5)[fold_idx]
        tag = f'f{fold_idx}'
        fixed_ep = None
    clean = {k: v for k, v in cfg_dict.items() if not k.startswith('_')}

    if family == 'vanilla':
        if fold_idx == -1:
            return fold_idx, None, None, None
        out = train_vanilla_presrecst_fold(data, tr_ids, va_ids, test_ids=ts_ids, seed=seed, threads=threads, **clean)
        return fold_idx, va_ids, out['va_scores'].astype(np.float32), out['ts_scores'].astype(np.float32)
    elif family == 'sdtkg_krr':
        m = SDTKGHyperKRRModel(**clean).fit(data, tr_ids, seed=seed)
        va_sc = m.predict(data, va_ids).astype(np.float32) if va_ids is not None else None
        ts_sc = m.predict(data, ts_ids).astype(np.float32)
        return fold_idx, va_ids, va_sc, ts_sc
    elif family == 'presrecst':
        cfg = PresRecSTPlusConfig(**clean)
        out = train_presrecst_plus_fold(data, tr_ids, va_ids, cfg, fold_tag=tag, test_ids=ts_ids, seed=seed, threads=threads, fixed_epoch=fixed_ep)
        va_sc = out['va_scores'].astype(np.float32) if out['va_scores'] is not None else None
        return fold_idx, va_ids, va_sc, out['ts_scores'].astype(np.float32)
    else:
        raise ValueError(family)


# 1. Closed-form SDTKG-KRR (PresRecST 4-layer SDTKG RKHS)
SPEC_KRR = [
    ('PK1_SDTKG_KRR_SH075',      'sdtkg_krr', dict(weight_mode='dedup_f1_sh075', l2_reg=2.5, target_power=1.00)),
    ('PK2_SDTKG_KRR_EM050',      'sdtkg_krr', dict(weight_mode='dedup_f1_em050', l2_reg=2.5, target_power=1.00)),
    ('PK3_SDTKG_KRR_EM065',      'sdtkg_krr', dict(weight_mode='dedup_f1_em065', l2_reg=2.5, target_power=1.00)),
    ('PK4_SDTKG_KRR_JEM065',     'sdtkg_krr', dict(weight_mode='dedup_f1_jem065', l2_reg=2.5, target_power=1.00)),
    ('PK5_SDTKG_KRR_EM080',      'sdtkg_krr', dict(weight_mode='dedup_f1_em080', l2_reg=2.5, target_power=1.00)),
    ('PK6_SDTKG_KRR_EM095',      'sdtkg_krr', dict(weight_mode='dedup_f1_em095', l2_reg=2.5, target_power=1.00)),
    ('PK7_SDTKG_KRR_EM065_L4',   'sdtkg_krr', dict(weight_mode='dedup_f1_em065', l2_reg=4.0, target_power=1.00, poly_weights=(0.30, 0.35, 0.20, 0.15), rbf_gamma=2.2)),
    ('PK8_SDTKG_KRR_EM065_H065', 'sdtkg_krr', dict(weight_mode='dedup_f1_em065', l2_reg=2.5, target_power=0.65)),
    # Bonus tuned SDTKG-KRR variants (40s each, proved +0.00083 over R5 HyperKRR!)
    ('PK9_SDTKG_KRR_EM065_L18',  'sdtkg_krr', dict(weight_mode='dedup_f1_em065', l2_reg=1.8, target_power=1.00, sd_weight=0.35, tm_weight=0.32, single_weight=0.20)),
    ('PK10_SDTKG_KRR_JEM065_L18','sdtkg_krr', dict(weight_mode='dedup_f1_jem065', l2_reg=1.8, target_power=1.00, sd_weight=0.35, tm_weight=0.32, single_weight=0.20)),
    ('PK11_SDTKG_KRR_EM080_L32', 'sdtkg_krr', dict(weight_mode='dedup_f1_em080', l2_reg=3.2, target_power=1.00, sd_weight=0.35, tm_weight=0.32, single_weight=0.18)),
    ('PK12_SDTKG_KRR_EM095_L32', 'sdtkg_krr', dict(weight_mode='dedup_f1_em095', l2_reg=3.2, target_power=1.00, sd_weight=0.35, tm_weight=0.32, single_weight=0.18)),
]

# 2. Honest Controlled Ablation Ladder: Vanilla PresRecST4PD -> Full PresRecST++ (DualPrior)
SPEC_ABL = [
    ('P0_Vanilla_PresRecST4PD',             'vanilla',   dict(epochs=30, batch_size=64, lr=1e-4, wd=7e-3, shuffle=False, _no_full=True)),
    ('P1_PresRecST_BugFix_F1_SH075',        'presrecst', dict(arch='sdtkg_mlp', dim=128, prior_mode='none', use_sdtkg_gnn=False, use_multitask=False, use_symbolic_st=False, use_bge_char=False, use_full_resid=False, use_pair_emb=False, use_exact_emb=False, use_hh_refine=False, use_decorr=False, lr_deep=8e-3, weight_mode='dedup_f1_sh075', epochs=24, _no_full=True)),
    ('P2_PresRecST_SDTKG_MT_Bottleneck',    'presrecst', dict(arch='sdtkg_mlp', dim=160, prior_mode='none', use_sdtkg_gnn=True, use_multitask=True, use_symbolic_st=True, use_bge_char=True, use_full_resid=False, use_pair_emb=False, use_exact_emb=False, use_hh_refine=True, weight_mode='dedup_f1_sh075', epochs=24, _no_full=True)),
    ('P3_PresRecST_SDTKG_Pure_SH075',       'presrecst', dict(arch='sdtkg_mlp', dim=160, prior_mode='none', use_sdtkg_gnn=True, use_multitask=True, use_symbolic_st=True, use_bge_char=True, use_full_resid=True, exact_drop_prob=0.18, weight_mode='dedup_f1_sh075', epochs=24, _full_ep=24)),
    ('P4_PresRecST_SDTKG_GBPrior_EM065',    'presrecst', dict(arch='sdtkg_mlp', dim=160, prior_mode='gb', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('P5_PresRecST_SDTKG_KRRPrior_EM065',   'presrecst', dict(arch='sdtkg_mlp', dim=160, prior_mode='krr', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('P6_PresRecST_SDTKG_DualPrior_EM065',  'presrecst', dict(arch='sdtkg_mlp', dim=160, prior_mode='dual', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
]

# 3. Production Suite A: Core Dual-Prior (tuned v2!) & Pure Standalone across all 6 EM regimes
SPEC_PRODA = [
    ('PS_Dual_MLP_SH075',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_sh075', exact_drop_prob=0.18, epochs=20, _full_ep=20)),
    ('PS_Dual_MLP_EM050',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_em050', exact_drop_prob=0.20, epochs=20, _full_ep=20)),
    ('PS_Dual_MLP_EM065',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Dual_MLP_JEM065',  'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_jem065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Dual_MLP_EM080',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=20, _full_ep=20)),
    ('PS_Dual_MLP_EM095',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='dual', weight_mode='dedup_f1_em095', exact_drop_prob=0.25, epochs=20, _full_ep=20)),
    ('PS_Pure_MLP_EM065',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='none', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Pure_MLP_EM080',   'presrecst', dict(arch='sdtkg_mlp', prior_mode='none', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=22, _full_ep=22)),
]

# 4a. Production Suite B1: Orthogonal Backbones (CrossAttn, SynMoE, HyperDCN-ST, CosCE) in BOTH Dual & Pure!
SPEC_PRODB1 = [
    ('PS_Dual_CrossAttn_EM065',  'presrecst', dict(arch='cross_attn', prior_mode='dual', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Pure_CrossAttn_EM065',  'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Dual_SynMoE_JEM065',    'presrecst', dict(arch='syndrome_moe', n_experts=8, prior_mode='dual', weight_mode='dedup_f1_jem065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Pure_SynMoE_EM065',     'presrecst', dict(arch='syndrome_moe', n_experts=8, prior_mode='none', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Dual_HyperDCN_EM065',   'presrecst', dict(arch='hyper_dcn_st', prior_mode='dual', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Pure_HyperDCN_EM065',   'presrecst', dict(arch='hyper_dcn_st', prior_mode='none', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Dual_CosMLP_EM065_CE',  'presrecst', dict(arch='sdtkg_mlp', use_cosine_hrm=True, loss_type='f1_ce', prior_mode='dual', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('PS_Pure_CosMLP_EM065_CE',  'presrecst', dict(arch='sdtkg_mlp', use_cosine_hrm=True, loss_type='f1_ce', prior_mode='none', weight_mode='dedup_f1_em065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
]

# 4b. Production Suite B2: Full CrossAttn Coverage (PS_Pure_CrossAttn_EM065 hit Prx=0.23445*, #1 single model!)
SPEC_PRODB2 = [
    ('PS_Pure_CrossAttn_SH075',  'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_sh075', exact_drop_prob=0.18, epochs=22, _full_ep=22)),
    ('PS_Pure_CrossAttn_JEM065', 'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_jem065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Pure_CrossAttn_EM080',  'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=22, _full_ep=22)),
    ('PS_Pure_CrossAttn_EM095',  'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_em095', exact_drop_prob=0.25, epochs=22, _full_ep=22)),
    ('PS_Dual_CrossAttn_SH075',  'presrecst', dict(arch='cross_attn', prior_mode='dual', weight_mode='dedup_f1_sh075', exact_drop_prob=0.18, epochs=20, _full_ep=20)),
    ('PS_Dual_CrossAttn_EM080',  'presrecst', dict(arch='cross_attn', prior_mode='dual', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=20, _full_ep=20)),
]

# 4c. Production Suite B3: Complementary-Regime Pure/Dual Orthogonal Models (~33 min)
SPEC_PRODB3 = [
    ('PS_Pure_CrossAttn_EM050',  'presrecst', dict(arch='cross_attn', prior_mode='none', weight_mode='dedup_f1_em050', exact_drop_prob=0.20, epochs=22, _full_ep=22)),
    ('PS_Pure_HyperDCN_SH075',   'presrecst', dict(arch='hyper_dcn_st', prior_mode='none', weight_mode='dedup_f1_sh075', exact_drop_prob=0.18, epochs=22, _full_ep=22)),
    ('PS_Pure_MLP_JEM065',       'presrecst', dict(arch='sdtkg_mlp', prior_mode='none', weight_mode='dedup_f1_jem065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Pure_MLP_EM095',        'presrecst', dict(arch='sdtkg_mlp', prior_mode='none', weight_mode='dedup_f1_em095', exact_drop_prob=0.25, epochs=22, _full_ep=22)),
    ('PS_Pure_HyperDCN_JEM065',  'presrecst', dict(arch='hyper_dcn_st', prior_mode='none', weight_mode='dedup_f1_jem065', exact_drop_prob=0.22, epochs=22, _full_ep=22)),
    ('PS_Pure_HyperDCN_EM080',   'presrecst', dict(arch='hyper_dcn_st', prior_mode='none', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=22, _full_ep=22)),
    ('PS_Dual_HyperDCN_EM095',   'presrecst', dict(arch='hyper_dcn_st', prior_mode='dual', weight_mode='dedup_f1_em095', exact_drop_prob=0.25, epochs=20, _full_ep=20)),
    ('PS_Pure_SynMoE_EM080',     'presrecst', dict(arch='syndrome_moe', n_experts=8, prior_mode='none', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=22, _full_ep=22)),
    ('PS_Pure_CosMLP_EM080_CE',  'presrecst', dict(arch='sdtkg_mlp', use_cosine_hrm=True, loss_type='f1_ce', prior_mode='none', weight_mode='dedup_f1_em080', exact_drop_prob=0.24, epochs=22, _full_ep=22)),
]

SPEC_PRODB = SPEC_PRODB1 + SPEC_PRODB2 + SPEC_PRODB3

ALL_SPECS = SPEC_KRR + SPEC_ABL + SPEC_PRODA + SPEC_PRODB


def main():
    base = Path(__file__).resolve().parent
    oof_dir = base / 'cache_block'
    ts_dir = base / 'cache_test_block'
    f100_dir = base / 'cache_test_full100'
    for p in (oof_dir, ts_dir, f100_dir):
        p.mkdir(parents=True, exist_ok=True)

    data = load_competition_data()
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    feats, labs, tr_ids, ts_ids = data['features'], data['labels'], data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    m = sinfo['masks']
    reg_masks = [
        m['short'], (~m['short']) & m['anc_only'], (~m['short']) & (~m['anc_only']) & (~m['mod_any']),
        (~m['short']) & m['mod_any'] & (~m['mod_only']), (~m['short']) & m['mod_only'],
    ]
    tr_sc = Counter(s for u in tr_ids for s in feats[u])
    ts_sc = Counter(s for u in ts_ids for s in feats[u])
    sym_rat = np.array([(ts_sc[s]/len(ts_ids) + 1e-4) / (tr_sc[s]/len(tr_ids) + 1e-4) for s in range(S)])
    mod_syms_20 = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 2.5 and tr_sc[s] >= 1}
    mod_syms_st = {s for s in range(S) if ts_sc[s] >= 15 and sym_rat[s] >= 4.0 and tr_sc[s] >= 1}
    mask_ms20 = np.array([any(s in mod_syms_20 for s in feats[u]) for u in tr_ids])
    mask_msSt = np.array([any(s in mod_syms_st for s in feats[u]) for u in tr_ids])
    mask_f4 = np.arange(len(tr_ids)) >= int(len(tr_ids) * 0.8)
    uid2pos = {u: i for i, u in enumerate(tr_ids)}

    def show(prefix, name, oof):
        f1s = per_user_f1_at_5(scores_to_top5(oof, tr_ids), labs, tr_ids)
        rf = [float(f1s[rm].mean()) for rm in reg_masks]
        e10 = float(np.dot(em10['pi_em'], rf))
        prx = 0.25*f1s.mean() + 0.40*e10 + 0.15*f1s[mask_ms20].mean() + 0.10*f1s[mask_msSt].mean() + 0.10*f1s[m['cold_sym']].mean()
        print(
            f"{prefix} {name:34s} | All={f1s.mean():.5f} | 1s={f1s[m['single_sym']].mean():.4f} Ms={f1s[m['multi_sym']].mean():.4f} | "
            f"Sh={rf[0]:.4f} | MS20={f1s[mask_ms20].mean():.4f} MSSt={f1s[mask_msSt].mean():.4f} | "
            f"UnC={f1s[m['unseen_c']].mean():.4f} Cold={f1s[m['cold_sym']].mean():.4f} | F4={f1s[mask_f4].mean():.4f} | EMR10={e10:.5f} | Prx={prx:.5f}",
            flush=True,
        )

    args = sys.argv[1:]
    if not args or args == ['all']:
        sel = [x[0] for x in ALL_SPECS]
    else:
        sel = []
        for a in args:
            if a == 'krr': sel.extend(x[0] for x in SPEC_KRR)
            elif a == 'ablation': sel.extend(x[0] for x in SPEC_ABL)
            elif a == 'prodA': sel.extend(x[0] for x in SPEC_PRODA)
            elif a == 'prodB1': sel.extend(x[0] for x in SPEC_PRODB1)
            elif a == 'prodB2': sel.extend(x[0] for x in SPEC_PRODB2)
            elif a == 'prodB3': sel.extend(x[0] for x in SPEC_PRODB3)
            elif a == 'prodB': sel.extend(x[0] for x in SPEC_PRODB)
            else: sel.append(a)
    sel_set = set(sel)
    print(f'Running {len(sel_set)} PresRecST++ models (6-worker wave)...', flush=True)

    for idx_m, (name, fam, cfg_d) in enumerate(ALL_SPECS):
        if name not in sel_set:
            continue
        no_full = bool(cfg_d.get('_no_full', False))
        po, pt, pf = oof_dir / f'{name}.npy', ts_dir / f'{name}.npy', f100_dir / f'{name}.npy'
        if po.exists() and pt.exists() and (no_full or pf.exists()):
            show('[CACHED]', name, np.load(po))
            continue

        t0 = time.time()
        soff = int(cfg_d.get('_seed_off', 0))
        tasks = [(fam, cfg_d, f, 11026 + soff + 59 * idx_m + 19 * f, 2) for f in range(5)]
        if not no_full:
            tasks.append((fam, cfg_d, -1, 12026 + soff + 59 * idx_m, 2))
        oof = np.zeros((len(tr_ids), H), dtype=np.float32)
        ts_acc = np.zeros((len(ts_ids), H), dtype=np.float64)
        f100_sc = None
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for fi, va_ids, va_sc, ts_sc in ex.map(_worker, tasks):
                if fi == -1:
                    f100_sc = ts_sc
                else:
                    oof[[uid2pos[u] for u in va_ids]] = va_sc
                    ts_acc += ts_sc
        np.save(po, oof)
        np.save(pt, (ts_acc / 5.0).astype(np.float32))
        if not no_full and f100_sc is not None:
            np.save(pf, f100_sc)
        show(f'[{time.time()-t0:5.1f}s]', name, oof)


if __name__ == '__main__':
    main()
