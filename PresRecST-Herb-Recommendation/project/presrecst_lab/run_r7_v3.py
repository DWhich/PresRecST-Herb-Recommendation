"""Round-7 PresRecST-v3 Parallel 6-Worker Runner (100% Pure Stage-1, Zero Stage-2, Zero KDHR!).
Driven by verified online LB breakthrough R6_B = 0.1930926 (+0.001903 over R4_A 0.19119):
  1. Authentic TCM 主症/次症/兼症 position ordering (pos_decay + pos_emb + chief_weight) directly in Stage-1!
  2. Unshrunk MLE EM density ratios (ema05 MO=43.6%, ema03 MO=48.8%, jema05 MO=43.2%, jema03 MO=46.7%, ema01 MO=55.6%)
  3. Fold-local spike_debias=0.35 inside PresRecSTPlus + 5-snapshot SWA-EMA
  4. Hybrid CrossAttn-DCN & CrossAttn-MoE architectures + wider dim=224/n_heads=8

Usage:
  python -u presrecst_lab/run_r7_v3.py krr_v2     # 14 SDTKG-KRR-v2 (pos_order + Ultra-EM, ~10 min)
  python -u presrecst_lab/run_r7_v3.py v3_fast    # 10 fast Pure v3 (MLP/HyperDCN/SynMoE, ~35 min)
  python -u presrecst_lab/run_r7_v3.py v3_attn1   # 6 Pure CrossAttn v3 across EM regimes (~45 min)
  python -u presrecst_lab/run_r7_v3.py v3_attn2   # 6 Hybrid CrossAttn-DCN/MoE/Wide224 (~48 min)
  python -u presrecst_lab/run_r7_v3.py v3_dual    # 6 Dual-Prior CrossAttn/MLP v3 with pos_order (~35 min)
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
from kdhr_lab.domain_calibration import compute_em_regime_posteriors, compute_presc_joint_em_posteriors
from kdhr_lab.domain_eval import build_domain_slices
from presrecst_lab.presrecst_models import PresRecSTPlusConfig, train_presrecst_plus_fold
from presrecst_lab.sdtkg_krr import SDTKGHyperKRRModel


def _worker(args):
    family, cfg_dict, fold_idx, seed, threads = args
    data = load_competition_data()
    ts_ids = data['test_ids']
    if fold_idx == -1:
        tr_ids, va_ids, tag = data['train_ids'], None, 'full'
        fixed_ep = cfg_dict.get('_full_ep', 22)
    else:
        tr_ids, va_ids = make_block_kfold_splits(data['train_ids'], 5)[fold_idx]
        tag = f'f{fold_idx}'
        fixed_ep = None
    clean = {k: v for k, v in cfg_dict.items() if not k.startswith('_')}
    if family == 'sdtkg_krr':
        m = SDTKGHyperKRRModel(**clean).fit(data, tr_ids, seed=seed)
        va_sc = m.predict(data, va_ids).astype(np.float32) if va_ids is not None else None
        ts_sc = m.predict(data, ts_ids).astype(np.float32)
        return fold_idx, va_ids, va_sc, ts_sc
    elif family == 'presrecst':
        cfg = PresRecSTPlusConfig(**clean)
        out = train_presrecst_plus_fold(data, tr_ids, va_ids, cfg, fold_tag=tag, test_ids=ts_ids, seed=seed, threads=threads, fixed_epoch=fixed_ep)
        va_sc = out['va_scores'].astype(np.float32) if out['va_scores'] is not None else None
        return fold_idx, va_ids, va_sc, out['ts_scores'].astype(np.float32)
    raise ValueError(family)


def _v3(**kw):
    d = dict(
        prior_mode='none',
        use_pos_order=True,
        pos_decay_init=0.08,
        use_pos_emb=True,
        spike_debias=0.35,
        swa_snapshots=5,
        epochs=22,
        _full_ep=22,
    )
    d.update(kw)
    return d


# 1. Closed-form SDTKG-KRR-v2: Position-aware 主症/兼症 + Unshrunk EM regimes (~45s each)
SPEC_KRR_V2 = [
    ('PK2_Pos_SH075',      'sdtkg_krr', dict(weight_mode='dedup_f1_sh075',          l2_reg=2.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM065',      'sdtkg_krr', dict(weight_mode='dedup_f1_em065',          l2_reg=2.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM065_pd50', 'sdtkg_krr', dict(weight_mode='dedup_f1_em065',          l2_reg=2.5, pos_decay=0.50, chief_weight=0.30)),
    ('PK2_Pos_JEM065',     'sdtkg_krr', dict(weight_mode='dedup_f1_jem065',         l2_reg=2.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM080',      'sdtkg_krr', dict(weight_mode='dedup_f1_em080',          l2_reg=2.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM095',      'sdtkg_krr', dict(weight_mode='dedup_f1_em095',          l2_reg=2.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM115',      'sdtkg_krr', dict(weight_mode='dedup_f1_em115',          l2_reg=2.8, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EM135',      'sdtkg_krr', dict(weight_mode='dedup_f1_em135',          l2_reg=3.0, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EMA05_100',  'sdtkg_krr', dict(weight_mode='dedup_f1_ema05_100',      l2_reg=2.8, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_JEMA05_100', 'sdtkg_krr', dict(weight_mode='dedup_f1_jema05_100',     l2_reg=2.8, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EMA03_100',  'sdtkg_krr', dict(weight_mode='dedup_f1_ema03_100',      l2_reg=3.2, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_JEMA03_100', 'sdtkg_krr', dict(weight_mode='dedup_f1_jema03_100',     l2_reg=3.2, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_EMA01_100',  'sdtkg_krr', dict(weight_mode='dedup_f1_ema01_100',      l2_reg=3.5, pos_decay=0.35, chief_weight=0.22)),
    ('PK2_Pos_SH80_EMA05', 'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_ema05_100', l2_reg=2.8, pos_decay=0.35, chief_weight=0.22)),
]

# 1b. Refined SDTKG-KRR-v2b: gentle pos_decay, sh80 dedup, K=12 NMF Joint-EM, Hyb12, & EM115/JEM095/JEM110!
SPEC_KRR_V2B = [
    ('PK2_GPos08_EM065', 'sdtkg_krr', dict(weight_mode='dedup_f1_em065',       l2_reg=2.5, pos_decay=0.08, chief_weight=0.0)),
    ('PK2_GPos15_EM065', 'sdtkg_krr', dict(weight_mode='dedup_f1_em065',       l2_reg=2.5, pos_decay=0.15, chief_weight=0.0)),
    ('PK2_SH80_EM065',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em065',  l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_NMF12_075',    'sdtkg_krr', dict(weight_mode='dedup_f1_nmf12_075',   l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_NMF12_100',    'sdtkg_krr', dict(weight_mode='dedup_f1_nmf12_100',   l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_HYB12_085',    'sdtkg_krr', dict(weight_mode='dedup_f1_hyb12_085',   l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_HYB12_105',    'sdtkg_krr', dict(weight_mode='dedup_f1_hyb12_105',   l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_EM115',        'sdtkg_krr', dict(weight_mode='dedup_f1_em115',       l2_reg=2.8, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_JEM095',       'sdtkg_krr', dict(weight_mode='dedup_f1_jem095',      l2_reg=2.6, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_JEM110',       'sdtkg_krr', dict(weight_mode='dedup_f1_jem110',      l2_reg=2.8, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_EMA05_080',    'sdtkg_krr', dict(weight_mode='dedup_f1_ema05_080',   l2_reg=2.6, pos_decay=0.00, chief_weight=0.0)),
    ('PK2_SH80_EM095',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em095',  l2_reg=2.5, pos_decay=0.00, chief_weight=0.0)),
]

# 1c. Exact c_sh dedup exponent sweep + combined SH + GPos08 + HYB12 (~6 min!)
SPEC_KRR_V2C = [
    ('PK2_SH00_EM065',         'sdtkg_krr', dict(weight_mode='dedup_f1_sh00_em065',      l2_reg=2.5, pos_decay=0.00)),
    ('PK2_SH50_EM065',         'sdtkg_krr', dict(weight_mode='dedup_f1_sh50_em065',      l2_reg=2.5, pos_decay=0.00)),
    ('PK2_SH70_EM065',         'sdtkg_krr', dict(weight_mode='dedup_f1_sh70_em065',      l2_reg=2.5, pos_decay=0.00)),
    ('PK2_SH90_EM065',         'sdtkg_krr', dict(weight_mode='dedup_f1_sh90_em065',      l2_reg=2.5, pos_decay=0.00)),
    ('PK2_SH100_EM065',        'sdtkg_krr', dict(weight_mode='dedup_f1_sh100_em065',     l2_reg=2.5, pos_decay=0.00)),
    ('PK2_SH80_GP08_EM065',    'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em065',      l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH100_GP08_EM065',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh100_em065',     l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_JEM065',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_jem065',     l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_EM080',    'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em080',      l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_HYB12_105','sdtkg_krr', dict(weight_mode='dedup_f1_sh80_hyb12_105',  l2_reg=2.5, pos_decay=0.08)),
]
# 1d. Full SH80 + GP08 SDTKG-KRR-v2d suite (~6.5 min, PK2_SH80_GP08_JEM065 hit 0.23492*!)
SPEC_KRR_V2D = [
    ('PK2_SH80_GP08_EM000',       'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em000',     l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_EM050',       'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em050',     l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_EM095',       'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em095',     l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_EM110',       'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em110',     l2_reg=2.8, pos_decay=0.08)),
    ('PK2_SH80_GP08_JEM080',      'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_jem080',    l2_reg=2.5, pos_decay=0.08)),
    ('PK2_SH80_GP08_JEM095',      'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_jem095',    l2_reg=2.6, pos_decay=0.08)),
    ('PK2_SH80_GP08_JEM110',      'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_jem110',    l2_reg=2.8, pos_decay=0.08)),
    ('PK2_SH80_GP08_EM065_L18',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em065',     l2_reg=1.8, pos_decay=0.08, sd_weight=0.35, tm_weight=0.32, single_weight=0.20)),
    ('PK2_SH80_GP08_JEM065_L18',  'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_jem065',    l2_reg=1.8, pos_decay=0.08, sd_weight=0.35, tm_weight=0.32, single_weight=0.20)),
    ('PK2_SH80_GP08_EM080_L32',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em080',     l2_reg=3.2, pos_decay=0.08, sd_weight=0.35, tm_weight=0.32, single_weight=0.18)),
    ('PK2_SH80_GP08_EM065_L4',    'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_em065',     l2_reg=4.0, pos_decay=0.08, poly_weights=(0.30, 0.35, 0.20, 0.15), rbf_gamma=2.2)),
    ('PK2_SH80_GP08_HYB12_120',   'sdtkg_krr', dict(weight_mode='dedup_f1_sh80_hyb12_120', l2_reg=2.5, pos_decay=0.08)),
]

# 2a. Quick 3-way Neural A/B on EM065 (sh80 + pos_order + spike_debias vs PS_Pure_MLP_EM065 0.23310!)
SPEC_V3_AB = [
    ('V3_AB_MLP_SH80_GP08_SP35',  'presrecst', _v3(arch='sdtkg_mlp', weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22, use_pos_order=True,  spike_debias=0.35)),
    ('V3_AB_MLP_SH80_GP08_SP00',  'presrecst', _v3(arch='sdtkg_mlp', weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22, use_pos_order=True,  spike_debias=0.00)),
    ('V3_AB_MLP_SH80_NOPOS_SP00', 'presrecst', _v3(arch='sdtkg_mlp', weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22, use_pos_order=False, spike_debias=0.00)),
]

# 2. Fast Pure PresRecST-v3 (SH80 + GP08: MLP / HyperDCN-ST / SynMoE)
SPEC_V3_FAST = [
    ('V3_Pure_MLP_SH80_JEM065',      'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_jem065',    exact_drop_prob=0.22)),
    ('V3_Pure_MLP_SH80_EM080',       'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_em080',     exact_drop_prob=0.24)),
    ('V3_Pure_MLP_SH80_EM095',       'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_em095',     exact_drop_prob=0.25)),
    ('V3_Pure_MLP_SH80_JEM095',      'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_jem095',    exact_drop_prob=0.25)),
    ('V3_Pure_MLP_SH80_EM110',       'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_em110',     exact_drop_prob=0.26)),
    ('V3_Pure_MLP_SH80_HYB12_120',   'presrecst', _v3(arch='sdtkg_mlp',    weight_mode='dedup_f1_sh80_hyb12_120', exact_drop_prob=0.23)),
    ('V3_Pure_HyperDCN_SH80_EM065',  'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em065',     exact_drop_prob=0.22)),
    ('V3_Pure_HyperDCN_SH80_JEM065', 'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_jem065',    exact_drop_prob=0.22)),
    ('V3_Pure_HyperDCN_SH80_EM080',  'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em080',     exact_drop_prob=0.24)),
    ('V3_Pure_HyperDCN_SH80_EM095',  'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em095',     exact_drop_prob=0.25)),
    ('V3_Pure_SynMoE_SH80_EM065',    'presrecst', _v3(arch='syndrome_moe', n_experts=8, weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22)),
    ('V3_Pure_SynMoE_SH80_EM080',    'presrecst', _v3(arch='syndrome_moe', n_experts=8, weight_mode='dedup_f1_sh80_em080', exact_drop_prob=0.24)),
]

# 3. Flagship Pure CrossAttn-v3 (SH80 + GP08 across full EM spectrum!)
SPEC_V3_ATTN1 = [
    ('V3_Pure_CrossAttn_SH80_EM000',     'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_em000',     exact_drop_prob=0.18)),
    ('V3_Pure_CrossAttn_SH80_EM050',     'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_em050',     exact_drop_prob=0.20)),
    ('V3_Pure_CrossAttn_SH80_EM065',     'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_em065',     exact_drop_prob=0.22)),
    ('V3_Pure_CrossAttn_SH80_JEM065',    'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_jem065',    exact_drop_prob=0.22)),
    ('V3_Pure_CrossAttn_SH80_EM080',     'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_em080',     exact_drop_prob=0.24)),
    ('V3_Pure_CrossAttn_SH80_EM095',     'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_em095',     exact_drop_prob=0.25)),
    ('V3_Pure_CrossAttn_SH80_JEM095',    'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_jem095',    exact_drop_prob=0.25)),
    ('V3_Pure_CrossAttn_SH80_HYB12_120', 'presrecst', _v3(arch='cross_attn', weight_mode='dedup_f1_sh80_hyb12_120', exact_drop_prob=0.23)),
]

# 4. Hybrid CrossAttn-DCN / CrossAttn-MoE + Wide/Seed2 HyperDCN superstars (SH80 + GP08!)
SPEC_V3_ATTN2 = [
    ('V3_Pure_CrossAttn_SH80_EM110',      'presrecst', _v3(arch='cross_attn',     weight_mode='dedup_f1_sh80_em110',  exact_drop_prob=0.26)),
    ('V3_Pure_CrossAttnDCN_SH80_EM065',   'presrecst', _v3(arch='cross_attn_dcn', weight_mode='dedup_f1_sh80_em065',  exact_drop_prob=0.22)),
    ('V3_Pure_CrossAttnDCN_SH80_JEM065',  'presrecst', _v3(arch='cross_attn_dcn', weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22)),
    ('V3_Pure_CrossAttnDCN_SH80_EM095',   'presrecst', _v3(arch='cross_attn_dcn', weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25)),
    ('V3_Pure_CrossAttnMoE_SH80_EM065',   'presrecst', _v3(arch='cross_attn_moe', n_experts=8, weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22)),
    ('V3_Pure_HyperDCN_SH80_JEM065_s2',   'presrecst', _v3(arch='hyper_dcn_st',   weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22, _seed_off=7001)),
    ('V3_Pure_HyperDCN_SH80_JEM065_W224', 'presrecst', _v3(arch='hyper_dcn_st',   dim=224, n_latent_sd=48, n_latent_tm=24, weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22)),
    ('V3_Pure_HyperDCN_SH80_EM095_W224',  'presrecst', _v3(arch='hyper_dcn_st',   dim=224, n_latent_sd=48, n_latent_tm=24, weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25)),
    ('V3_Pure_HyperDCN_SH80_EM125',       'presrecst', _v3(arch='hyper_dcn_st',   weight_mode='dedup_f1_sh80_em125',  exact_drop_prob=0.26)),
    ('V3_Pure_HyperDCN_SH80_JEM110',      'presrecst', _v3(arch='hyper_dcn_st',   weight_mode='dedup_f1_sh80_jem110', exact_drop_prob=0.26)),
]

# 5. Dual-Prior v3 with SH80 + GP08 + SP35 (builds clean SH80 dual priors automatically!)
SPEC_V3_DUAL = [
    ('V3_Dual_HyperDCN_SH80_EM065',   'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_em065',  exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_JEM065',  'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_EM080',   'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_em080',  exact_drop_prob=0.24, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_EM095',   'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25, epochs=20, _full_ep=20)),
    ('V3_Dual_MLP_SH80_EM065',        'presrecst', _v3(arch='sdtkg_mlp',      prior_mode='dual', weight_mode='dedup_f1_sh80_em065',  exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Dual_MLP_SH80_EM095',        'presrecst', _v3(arch='sdtkg_mlp',      prior_mode='dual', weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_EM065',  'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_em065',  exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_JEM065', 'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_EM080',  'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_em080',  exact_drop_prob=0.24, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_EM095',  'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25, epochs=20, _full_ep=20)),
]

# 6. Bonus Fast HyperDCN / SynMoE v3 (HyperDCN_SH80_JEM065 hit LB=0.24065*, E10=0.23888*, Prx=0.23476*!)
SPEC_V3_FAST2 = [
    ('V3_Pure_HyperDCN_SH80_EM000',     'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em000',     exact_drop_prob=0.18)),
    ('V3_Pure_HyperDCN_SH80_EM050',     'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em050',     exact_drop_prob=0.20)),
    ('V3_Pure_HyperDCN_SH80_JEM080',    'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_jem080',    exact_drop_prob=0.24)),
    ('V3_Pure_HyperDCN_SH80_JEM095',    'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_jem095',    exact_drop_prob=0.25)),
    ('V3_Pure_HyperDCN_SH80_EM110',     'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_em110',     exact_drop_prob=0.26)),
    ('V3_Pure_HyperDCN_SH80_HYB12_120', 'presrecst', _v3(arch='hyper_dcn_st', weight_mode='dedup_f1_sh80_hyb12_120', exact_drop_prob=0.23)),
    ('V3_Pure_SynMoE_SH80_JEM065',      'presrecst', _v3(arch='syndrome_moe', n_experts=8, weight_mode='dedup_f1_sh80_jem065', exact_drop_prob=0.22)),
    ('V3_Pure_SynMoE_SH80_EM095',       'presrecst', _v3(arch='syndrome_moe', n_experts=8, weight_mode='dedup_f1_sh80_em095',  exact_drop_prob=0.25)),
]

# 7. Surgical Dual-Prior f1(EM000) & xhi(EM110) + Wide-224 / CrossAttnDCN completion wave
SPEC_V3_DUAL_X = [
    ('V3_Dual_HyperDCN_SH80_EM110',      'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_em110', exact_drop_prob=0.26, epochs=20, _full_ep=20)),
    ('V3_Dual_MLP_SH80_EM110',           'presrecst', _v3(arch='sdtkg_mlp',      prior_mode='dual', weight_mode='dedup_f1_sh80_em110', exact_drop_prob=0.26, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_EM110',     'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_em110', exact_drop_prob=0.26, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_EM000',      'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', weight_mode='dedup_f1_sh80_em000', exact_drop_prob=0.18, epochs=20, _full_ep=20)),
    ('V3_Dual_MLP_SH80_EM000',           'presrecst', _v3(arch='sdtkg_mlp',      prior_mode='dual', weight_mode='dedup_f1_sh80_em000', exact_drop_prob=0.18, epochs=20, _full_ep=20)),
    ('V3_Dual_CrossAttn_SH80_EM000',     'presrecst', _v3(arch='cross_attn',     prior_mode='dual', weight_mode='dedup_f1_sh80_em000', exact_drop_prob=0.18, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_EM080_W224', 'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', dim=224, n_latent_sd=48, n_latent_tm=24, weight_mode='dedup_f1_sh80_em080', exact_drop_prob=0.24, epochs=20, _full_ep=20)),
    ('V3_Dual_HyperDCN_SH80_EM065_W224', 'presrecst', _v3(arch='hyper_dcn_st',   prior_mode='dual', dim=224, n_latent_sd=48, n_latent_tm=24, weight_mode='dedup_f1_sh80_em065', exact_drop_prob=0.22, epochs=20, _full_ep=20)),
    ('V3_Pure_HyperDCN_SH80_EM110_W224', 'presrecst', _v3(arch='hyper_dcn_st',   dim=224, n_latent_sd=48, n_latent_tm=24, weight_mode='dedup_f1_sh80_em110', exact_drop_prob=0.26)),
    ('V3_Pure_CrossAttnDCN_SH80_EM110',  'presrecst', _v3(arch='cross_attn_dcn', weight_mode='dedup_f1_sh80_em110', exact_drop_prob=0.26)),
]

ALL_SPECS = SPEC_KRR_V2 + SPEC_KRR_V2B + SPEC_KRR_V2C + SPEC_KRR_V2D + SPEC_V3_AB + SPEC_V3_FAST + SPEC_V3_ATTN1 + SPEC_V3_ATTN2 + SPEC_V3_DUAL + SPEC_V3_FAST2 + SPEC_V3_DUAL_X


def main():
    base = Path(__file__).resolve().parent
    oof_dir, ts_dir, f100_dir = base / 'cache_block', base / 'cache_test_block', base / 'cache_test_full100'
    for p in (oof_dir, ts_dir, f100_dir):
        p.mkdir(parents=True, exist_ok=True)

    data = load_competition_data()
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    em05 = compute_em_regime_posteriors(data, reg_alpha=0.05)
    jem05 = compute_presc_joint_em_posteriors(data, reg_alpha=0.05)
    feats, labs, tr_ids, ts_ids = data['features'], data['labels'], data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    m = sinfo['masks']
    reg_masks = [
        m['short'], (~m['short']) & m['anc_only'], (~m['short']) & (~m['anc_only']) & (~m['mod_any']),
        (~m['short']) & m['mod_any'] & (~m['mod_only']), (~m['short']) & m['mod_only'],
    ]
    tr_sc = Counter(s for u in tr_ids for s in feats[u]); ts_sc = Counter(s for u in ts_ids for s in feats[u])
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
        e05 = float(np.dot(em05['pi_em'], rf))
        j05 = float(np.dot(jem05['pi_em'], rf))
        ms_v = float(f1s[m['multi_sym']].mean())
        ms20, msst, f4, cold = float(f1s[mask_ms20].mean()), float(f1s[mask_msSt].mean()), float(f1s[mask_f4].mean()), float(f1s[m['cold_sym']].mean())
        prx = 0.25*f1s.mean() + 0.40*e10 + 0.15*ms20 + 0.10*msst + 0.10*cold
        # LB-aligned (Cold is only 0.33% of test!)
        prx_lb = 0.25*e05 + 0.25*j05 + 0.20*ms20 + 0.10*msst + 0.15*f4 + 0.05*ms_v
        print(
            f"{prefix} {name:34s} | All={f1s.mean():.5f} Ms={ms_v:.4f} MO={rf[4]:.4f} | "
            f"MS20={ms20:.4f} MSSt={msst:.4f} F4={f4:.4f} | E10={e10:.5f} E05={e05:.5f} J05={j05:.5f} | Prx={prx:.5f} LB={prx_lb:.5f}",
            flush=True,
        )

    args = sys.argv[1:]
    sel = []
    for a in (args or ['krr_v2']):
        if a == 'krr_v2': sel.extend(x[0] for x in SPEC_KRR_V2)
        elif a == 'krr_v2b': sel.extend(x[0] for x in SPEC_KRR_V2B)
        elif a == 'krr_v2c': sel.extend(x[0] for x in SPEC_KRR_V2C)
        elif a == 'krr_v2d': sel.extend(x[0] for x in SPEC_KRR_V2D)
        elif a == 'v3_ab': sel.extend(x[0] for x in SPEC_V3_AB)
        elif a == 'v3_fast': sel.extend(x[0] for x in SPEC_V3_FAST)
        elif a == 'v3_fast2': sel.extend(x[0] for x in SPEC_V3_FAST2)
        elif a == 'v3_attn1': sel.extend(x[0] for x in SPEC_V3_ATTN1)
        elif a == 'v3_attn2': sel.extend(x[0] for x in SPEC_V3_ATTN2)
        elif a == 'v3_dual': sel.extend(x[0] for x in SPEC_V3_DUAL)
        elif a == 'v3_dual_x': sel.extend(x[0] for x in SPEC_V3_DUAL_X)
        elif a == 'all': sel.extend(x[0] for x in ALL_SPECS)
        else: sel.append(a)
    sel_set = set(sel)
    print(f'Running {len(sel_set)} Round-7 PresRecST-v3 models (6-worker wave)...', flush=True)

    for idx_m, (name, fam, cfg_d) in enumerate(ALL_SPECS):
        if name not in sel_set:
            continue
        po, pt, pf = oof_dir / f'{name}.npy', ts_dir / f'{name}.npy', f100_dir / f'{name}.npy'
        if po.exists() and pt.exists() and pf.exists():
            show('[CACHED]', name, np.load(po))
            continue
        t0 = time.time()
        soff = int(cfg_d.get('_seed_off', 0))
        tasks = [(fam, cfg_d, f, 31026 + soff + 67 * idx_m + 23 * f, 2) for f in range(5)]
        tasks.append((fam, cfg_d, -1, 32026 + soff + 67 * idx_m, 2))
        oof = np.zeros((len(tr_ids), H), dtype=np.float32)
        ts_acc = np.zeros((len(ts_ids), H), dtype=np.float64)
        f100_sc = None
        with ProcessPoolExecutor(max_workers=6) as ex:
            for fi, va_ids, va_sc, ts_sc in ex.map(_worker, tasks):
                if fi == -1:
                    f100_sc = ts_sc
                else:
                    oof[[uid2pos[u] for u in va_ids]] = va_sc
                    ts_acc += ts_sc
        np.save(po, oof)
        np.save(pt, (ts_acc / 5.0).astype(np.float32))
        if f100_sc is not None:
            np.save(pf, f100_sc)
        show(f'[{time.time()-t0:5.1f}s]', name, oof)


if __name__ == '__main__':
    main()
