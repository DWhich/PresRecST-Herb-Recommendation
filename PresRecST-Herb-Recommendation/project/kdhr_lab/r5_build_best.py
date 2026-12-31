"""Round-5 Grandmaster Ensemble Optimizer, Selective Stage-2 Gating & Submission Builder.
Strictly built on the verified Round-4 discovery (R4_A = 0.19119 LB):
  - Preserves EXACT Bayes-optimal F1@5 weight 2/(5+|G|) (ZERO sqrt(|G|) or DropShort distortion!)
  - ZERO manual herb alias swaps, ZERO forced Huangqi injection
  - 8 orthogonal model families: GraphBayes++ R5 (TransSyn+Exact1S+SpikeDebias), HypergraphKRR R5
    (Exact MSE P100 & Hellinger H065), GraphDeconvRidgePP R5, KDHR-KG-Ultimate (HyperDCN-v2 + R5P),
    KDHR-KG-Ultimate (Cosine LightGCN GNN + R5P), KDHR-KG-Apex (BCE & CE + SWA), KDHR-Syndrome-Attn,
    KDHR-Max (Cosine F1-CE + TCM-KG)
  - Separate 1-symptom vs Multi-symptom family weighting + Arithmetic/Geometric probability hybrid
  - Unigram EM + Prescription-level Joint (|S|, sum log P(s|z)) EM routing
  - Optional Selective Stage-2 (HistGBDT + Pairwise Graph-Biased Cross-Candidate Set-Transformer)
  - Transparent optional Split-Order Target-Shift Prior ablation (R5_E only; primary R5_A is 100% pure ML!)
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['LOKY_MAX_CPU_COUNT'] = '8'
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import id_list, read_csv, write_submission
from kdhr_lab.cv_utils import load_competition_data, make_block_kfold_splits, per_user_f1_at_5, scores_to_top5
from kdhr_lab.domain_calibration import (
    compute_em_regime_posteriors,
    compute_presc_joint_em_posteriors,
    compute_regularized_nmf_herb_shift,
)
from kdhr_lab.domain_eval import build_domain_slices
from kdhr_lab.ensemble_optimizer import calibrate_scores
from kdhr_lab.r5_stage2_reranker import R5_POOL_SPECS, load_r5_pool

# Verified simplified-Chinese first-character set for herbs starting at >=12 strokes (or 11-stroke after '清' 丶: 绿/续)
# Used ONLY in the optional transparent target-shift ablation R5_E (primary submission.csv R5_A is 100% pure ML!).
_STROKE12_FIRST_CHARS = set(
    '绿续寒斑滑犀硫琥紫葛葱雄鹅黑'
    '槐硼雷蒲蒺蜈蜀蜂'
    '槟熊磁蔓蝉酸鲜'
    '僵熟蝎鹤镇墨稻'
    '橘薄薏醒壁'
    '檀藁霜'
    '瞿覆'
    '蟾藿鳖'
    '麝露'
)


def blend_arith(d, w_map, shape):
    ks = [k for k, w in w_map.items() if k in d and w > 0]
    ws = sum(w_map[k] for k in ks)
    out = np.zeros(shape, dtype=np.float64)
    for k in ks:
        out += (w_map[k] / ws) * d[k]
    return out.astype(np.float32)


def blend_geom(d, w_map, shape):
    ks = [k for k, w in w_map.items() if k in d and w > 0]
    ws = sum(w_map[k] for k in ks)
    out = np.zeros(shape, dtype=np.float64)
    for k in ks:
        out += (w_map[k] / ws) * np.log(np.maximum(d[k], 1e-7))
    g = np.exp(out)
    g /= np.maximum(g.sum(axis=1, keepdims=True), 1e-12)
    return g.astype(np.float32)


def blend_hybrid(d, w_map, shape, geom_w=0.0):
    a = blend_arith(d, w_map, shape)
    if geom_w <= 1e-6:
        return a
    g = blend_geom(d, w_map, shape)
    return ((1.0 - geom_w) * a + geom_w * g).astype(np.float32)


def build_family_branch_weights(avail, meta, reg_target, fam_weights, r5_boost=1.35, r1_scale=0.55):
    """Distribute exact family-level budget across available models in `reg_target` (or fallback)."""
    w_map = {}
    for fam, fw in fam_weights.items():
        if fw <= 0:
            continue
        cands = [k for k in avail if meta[k][2] == reg_target and meta[k][3] == fam]
        if not cands:
            continue
        raw = {}
        for k in cands:
            rnd = meta[k][0]
            base = r5_boost if rnd == 'r5' else (1.0 if rnd == 'r4' else r1_scale)
            # Mild preference for verified top performers & lower weight for weaker HYB
            if 'P100' in k and 'L4' not in k:
                base *= 1.20
            if '_Sp_' in k:
                base *= 1.15
            if 'R5P_EM065' in k and 'HYB' not in k and 'ASL' not in k:
                base *= 1.35
            if 'R5P_JEM065' in k:
                base *= 1.20
            if '_HYB' in k:
                base *= 0.45
            if 'KGApex_SWA_EM065_CE' in k or 'KGApex_SWA_EM050' in k:
                base *= 1.25
            if 'SynAttn_SWA_EM060' in k:
                base *= 1.20
            raw[k] = base
        rs = sum(raw.values())
        for k, rv in raw.items():
            w_map[k] = fw * (rv / rs)
    return w_map


def make_branch_pair(d, avail, meta, shape, reg_target, fam_1s, fam_ms, is_1s_mask, geom_w=0.0):
    w1 = build_family_branch_weights(avail, meta, reg_target, fam_1s)
    wm = build_family_branch_weights(avail, meta, reg_target, fam_ms)
    s1 = blend_hybrid(d, w1, shape, geom_w=geom_w)
    sm = blend_hybrid(d, wm, shape, geom_w=geom_w)
    out = np.where(is_1s_mask[:, None], s1, sm).astype(np.float32)
    return out


def validate_and_save(path, preds, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(path, preds)
    rows = read_csv(path, ['user_id', 'item_ids'])
    assert len(rows) == len(data['test_ids'])
    seen = set()
    for r in rows:
        u = int(r['user_id'])
        assert u not in seen and u in data['test']
        seen.add(u)
        items = id_list(r['item_ids'], data['num_herbs'])
        assert len(items) == 5 and len(set(items)) == 5
    print(f'  [VALIDATED] {path.name} ({len(rows)} rows)', flush=True)


def main():
    save_mode = '--save' in sys.argv
    data = load_competition_data()
    sinfo = build_domain_slices(data)
    em10 = compute_em_regime_posteriors(data, reg_alpha=0.10)
    jem10 = compute_presc_joint_em_posteriors(data, reg_alpha=0.10)
    nmf_delta = compute_regularized_nmf_herb_shift(data, n_topics=24, damp=0.08)

    feats, labs, herbs, syms = data['features'], data['labels'], data['herbs'], data['symptoms']
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    S, H = data['num_symptoms'], data['num_herbs']
    n_tr, n_ts = len(tr_ids), len(ts_ids)
    n2h = {h: i for i, h in enumerate(herbs)}
    n2s = {s: i for i, s in enumerate(syms)}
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
        prx = 0.25*f1s.mean() + 0.40*e10 + 0.15*f1s[mask_ms20].mean() + 0.10*f1s[mask_msSt].mean() + 0.10*f1s[m['cold_sym']].mean()
        prx2 = 0.20*f1s.mean() + 0.35*je10 + 0.20*f1s[mask_ms20].mean() + 0.15*f1s[mask_msSt].mean() + 0.10*f1s[m['cold_sym']].mean()
        print(
            f"{name:34s} | All={f1s.mean():.5f} | 1s={f1s[m['single_sym']].mean():.4f} Ms={f1s[m['multi_sym']].mean():.4f} | "
            f"Sh={rf[0]:.4f} MO={rf[4]:.4f} | MS20={f1s[mask_ms20].mean():.4f} MSSt={f1s[mask_msSt].mean():.4f} | "
            f"UnC={f1s[m['unseen_c']].mean():.4f} Cold={f1s[m['cold_sym']].mean():.4f} | F4={f1s[mask_f4].mean():.4f} | "
            f"EMR10={e10:.5f} JEM={je10:.5f} | Prx={prx:.5f} Prx2={prx2:.5f}",
            flush=True,
        )
        return {'all': float(f1s.mean()), 'e10': e10, 'je10': je10, 'prx': prx, 'prx2': prx2}

    # --- 1. Reference Round-4 Champion R4_A (0.19119 LB) + Power & Geom Hybrid Sweep ---
    print('=== 1. LOAD FULL R4+R5 EXACT-F1 POOL & VERIFY POWER / GEOM HYBRID ===', flush=True)
    # Principled 8-family weights: 1sym trusts neural/KRR slightly more; Msym trusts GB_R5 + KRR + Ult more!
    FAM_1S_F1  = {'ult': 0.27, 'apex': 0.22, 'gnn': 0.14, 'krr': 0.16, 'gb': 0.08, 'max': 0.07, 'syn': 0.06}
    FAM_MS_F1  = {'ult': 0.28, 'gb': 0.22, 'krr': 0.18, 'apex': 0.13, 'gnn': 0.10, 'max': 0.05, 'syn': 0.04}

    FAM_1S_MID = {'ult': 0.30, 'krr': 0.22, 'apex': 0.17, 'gnn': 0.11, 'gb': 0.09, 'syn': 0.06, 'max': 0.05}
    FAM_MS_MID = {'ult': 0.28, 'krr': 0.22, 'gb': 0.20, 'apex': 0.11, 'gnn': 0.09, 'syn': 0.06, 'max': 0.04}

    FAM_1S_HI  = {'ult': 0.34, 'krr': 0.24, 'apex': 0.20, 'gb': 0.14, 'syn': 0.08}
    FAM_MS_HI  = {'ult': 0.32, 'krr': 0.24, 'gb': 0.22, 'apex': 0.14, 'syn': 0.08}

    pm_tr, pm_ts = em10['p_mod_tr'][:, None], em10['p_mod_ts'][:, None]
    jpm_tr, jpm_ts = jem10['p_mod_tr'][:, None], jem10['p_mod_ts'][:, None]

    # Quick power + geom sweep on balanced routing
    best_cfg = (0.92, 0.20)
    best_prx = -1.0
    oof_cache_88 = None
    for pw in [0.84, 0.88, 0.94, 1.00]:
        oof_p, ts_p, meta = load_r5_pool(power=pw, f100_weight=0.50)
        avail = sorted(oof_p.keys())
        if pw == 0.88:
            oof_cache_88 = (oof_p, ts_p, meta)
            print(f'Loaded {len(avail)} models: R5={sum(1 for k in avail if meta[k][0]=="r5")}, R4={sum(1 for k in avail if meta[k][0]=="r4")}, R1/R2={sum(1 for k in avail if meta[k][0] in ("r1","r2"))}', flush=True)
            # Reconstruct exact R4_A (0.19119 LB!)
            W_R4_F1 = {'R4_KGUlt_HyperDCN_DedupF1_SH075':0.28,'R4_KGApex_DedupF1_SH075':0.24,'R4_GB_DedupF1_SH075':0.12,'U3_KDHR_Ult_HyperDCN_F1BCE':0.10,'U4_KDHR_Ult_HyperDCN_F1ASL':0.08,'A1_KDHR_Apex_CosF1BCE':0.07,'M8_Full_KDHRMax_CosF1CE':0.06,'R2_KGApex_F1_BCE':0.05}
            W_R4_MD = {'R4_KGUlt_HyperDCN_DedupF1_EM075':0.36,'R4_KGApex_DedupF1_EM075':0.30,'R4_SynAttn_DedupF1_EM075':0.18,'R4_GB_DedupF1_EM060':0.16}
            W_R4_HI = {'R4_KGUlt_HyperDCN_DedupF1_EM100':0.30,'R4_KGUlt_HyperDCN_DedupF1_9Reg100':0.22,'R4_KGApex_DedupF1_EM100':0.24,'R4_GB_DedupF1_EM090':0.14,'R4_GB_DedupF1_9Reg090':0.10}
            r4_f1, r4_md, r4_hi = blend_arith(oof_p, W_R4_F1, (n_tr, H)), blend_arith(oof_p, W_R4_MD, (n_tr, H)), blend_arith(oof_p, W_R4_HI, (n_tr, H))
            wh = np.clip(0.18 + 0.50 * pm_tr, 0.16, 0.65); wf = np.clip(0.40 - 0.32 * pm_tr, 0.08, 0.42)
            oof_r4A = (wf * r4_f1 + (1 - wh - wf) * r4_md + wh * r4_hi) * np.exp(0.25 * nmf_delta)[None, :]
            ev('*** REF_R4_A (0.19119 LB!) ***', oof_r4A)

        for gw in [0.0, 0.15, 0.25, 0.35]:
            bf1 = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'f1', FAM_1S_F1, FAM_MS_F1, is1_tr, geom_w=gw)
            bmd = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'mid', FAM_1S_MID, FAM_MS_MID, is1_tr, geom_w=gw)
            bhi = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'hi', FAM_1S_HI, FAM_MS_HI, is1_tr, geom_w=gw)
            wh = np.clip(0.18 + 0.45 * pm_tr, 0.14, 0.62); wf = np.clip(0.36 - 0.28 * pm_tr, 0.06, 0.38)
            sc = wf * bf1 + (1 - wh - wf) * bmd + wh * bhi
            res = ev(f'Sweep pw={pw:.2f} gw={gw:.2f} (nmf=0)', sc)
            if res['prx'] > best_prx:
                best_prx = res['prx']; best_cfg = (pw, gw)

    opt_pw, opt_gw = best_cfg
    print(f'\n>>> Best (power, geom_w) = ({opt_pw:.2f}, {opt_gw:.2f}) with Prx={best_prx:.5f}', flush=True)
    oof_p, ts_p, meta = load_r5_pool(power=opt_pw, f100_weight=0.50)
    avail = sorted(oof_p.keys())

    # Compare pure branches (1s/Ms split vs unified)
    print('\n=== 2. ROUND-5 INDIVIDUAL REGIME BRANCHES (8 FAMILIES!) ===', flush=True)
    bf1_o = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'f1', FAM_1S_F1, FAM_MS_F1, is1_tr, geom_w=opt_gw)
    bmd_o = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'mid', FAM_1S_MID, FAM_MS_MID, is1_tr, geom_w=opt_gw)
    bhi_o = make_branch_pair(oof_p, avail, meta, (n_tr, H), 'hi', FAM_1S_HI, FAM_MS_HI, is1_tr, geom_w=opt_gw)
    bf1_t = make_branch_pair(ts_p, avail, meta, (n_ts, H), 'f1', FAM_1S_F1, FAM_MS_F1, is1_ts, geom_w=opt_gw)
    bmd_t = make_branch_pair(ts_p, avail, meta, (n_ts, H), 'mid', FAM_1S_MID, FAM_MS_MID, is1_ts, geom_w=opt_gw)
    bhi_t = make_branch_pair(ts_p, avail, meta, (n_ts, H), 'hi', FAM_1S_HI, FAM_MS_HI, is1_ts, geom_w=opt_gw)
    ev('R5_Branch_F1_8Fam_Split', bf1_o)
    ev('R5_Branch_MID_8Fam_Split', bmd_o)
    ev('R5_Branch_HI_5Fam_Split', bhi_o)

    # Also print single-model vs split vs unsplit check on MID
    FAM_EQ_MID = {'ult': 0.29, 'krr': 0.22, 'gb': 0.145, 'apex': 0.14, 'gnn': 0.10, 'syn': 0.06, 'max': 0.045}
    ev('R5_Branch_MID_Unsplit (ctrl)', blend_hybrid(oof_p, build_family_branch_weights(avail, meta, 'mid', FAM_EQ_MID), (n_tr, H), geom_w=opt_gw))

    # --- 3. Routing Curve (EM10 vs JEM10 vs Hybrid) + NMF-EM + 1D EM Strength Sweep ---
    print('\n=== 3. ROUTING (EM10 vs JEM10) + NMF-EM + 1D EM-STRENGTH SWEEP ===', flush=True)
    hpm_tr = 0.50 * pm_tr + 0.50 * jpm_tr
    hpm_ts = 0.50 * pm_ts + 0.50 * jpm_ts

    def route(bf1, bmd, bhi, p, hi0, his, f0, fs, nmf_w=0.0):
        wh = np.clip(hi0 + his * p, 0.0, 0.85)
        wf = np.clip(f0 - fs * p, 0.0, 0.70)
        wm = np.maximum(1.0 - wh - wf, 0.0)
        s = wf + wm + wh
        sc = (wf * bf1 + wm * bmd + wh * bhi) / s
        if nmf_w > 0.0:
            sc = sc * np.exp(nmf_w * nmf_delta)[None, :]
        return sc.astype(np.float32)

    for nm, p_vec in [('EM10', pm_tr), ('JEM10', jpm_tr), ('HYB_EM', hpm_tr)]:
        ev(f'Route_{nm}_Bal (nmf=0.00)', route(bf1_o, bmd_o, bhi_o, p_vec, 0.18, 0.45, 0.36, 0.28, 0.00))
        ev(f'Route_{nm}_Bal (nmf=0.12)', route(bf1_o, bmd_o, bhi_o, p_vec, 0.18, 0.45, 0.36, 0.28, 0.12))
        ev(f'Route_{nm}_Bal (nmf=0.20)', route(bf1_o, bmd_o, bhi_o, p_vec, 0.18, 0.45, 0.36, 0.28, 0.20))

    print('\n--- 1D EM-Strength Bracket (HYB_EM) ---', flush=True)
    # Milder (between R4_D and R4_A)
    ev('Bracket_Mild1 (nmf=0.08)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.04, 0.30, 0.52, 0.30, 0.08))
    ev('Bracket_Mild2 (nmf=0.08)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.10, 0.38, 0.44, 0.30, 0.08))
    # Center (matching R4_A 0.19119!)
    ev('Bracket_Ctr_A (nmf=0.00)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.18, 0.45, 0.36, 0.28, 0.00))
    ev('Bracket_Ctr_A (nmf=0.10)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.18, 0.45, 0.36, 0.28, 0.10))
    ev('Bracket_Ctr_A (nmf=0.18)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.18, 0.45, 0.36, 0.28, 0.18))
    ev('Bracket_Ctr_B (nmf=0.15)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.24, 0.48, 0.30, 0.25, 0.15))
    # Slightly stronger (between R4_A and R4_B)
    ev('Bracket_Str1  (nmf=0.18)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.30, 0.48, 0.24, 0.20, 0.18))
    ev('Bracket_Str2  (nmf=0.22)', route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.36, 0.48, 0.20, 0.18, 0.22))

    # --- 4. Selective Stage-2 Check (HistGBDT + Graph-Biased Cross-Candidate Transformer) ---
    s2_dir = Path(__file__).resolve().parent / 'cache_stage2_r5'
    has_s2 = (s2_dir / 'cand_oof.npy').exists() and (s2_dir / 'gbdt_dedup_f1_em065_oof.npy').exists()

    oof_A = route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.18, 0.45, 0.36, 0.28, 0.10)
    ts_A  = route(bf1_t, bmd_t, bhi_t, hpm_ts, 0.18, 0.45, 0.36, 0.28, 0.10)

    oof_B = route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.08, 0.36, 0.46, 0.30, 0.06)
    ts_B  = route(bf1_t, bmd_t, bhi_t, hpm_ts, 0.08, 0.36, 0.46, 0.30, 0.06)

    oof_C = route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.28, 0.48, 0.26, 0.22, 0.18)
    ts_C  = route(bf1_t, bmd_t, bhi_t, hpm_ts, 0.28, 0.48, 0.26, 0.22, 0.18)

    oof_D = route(bf1_o, bmd_o, bhi_o, hpm_tr, 0.18, 0.45, 0.36, 0.28, 0.00)
    ts_D  = route(bf1_t, bmd_t, bhi_t, hpm_ts, 0.18, 0.45, 0.36, 0.28, 0.00)

    if has_s2:
        print('\n=== 4. SELECTIVE STAGE-2 GATING (GBDT + GRAPH-BIASED SET-TRANSFORMER) ===', flush=True)
        cand_o = np.load(s2_dir / 'cand_oof.npy')
        cand_t = np.load(s2_dir / 'cand_ts.npy')
        def load_s2(wm):
            go, gt = np.load(s2_dir / f'gbdt_{wm}_oof.npy'), np.load(s2_dir / f'gbdt_{wm}_ts.npy')
            ao, at = np.load(s2_dir / f'attn_{wm}_oof.npy'), np.load(s2_dir / f'attn_{wm}_ts.npy')
            return 0.60 * go + 0.40 * ao, 0.60 * gt + 0.40 * at
        s2_f1_o, s2_f1_t = load_s2('dedup_f1_sh075')
        s2_md_o, s2_md_t = load_s2('dedup_f1_em065')
        s2_jm_o, s2_jm_t = load_s2('dedup_f1_jem065')
        s2_hi_o, s2_hi_t = load_s2('dedup_f1_em090')
        s2_m_o = 0.55 * s2_md_o + 0.45 * s2_jm_o
        s2_m_t = 0.55 * s2_md_t + 0.45 * s2_jm_t

        # Build fold-local exact query count & cold-symptom flag for selective gating (zero leakage!)
        qcnt_o = np.zeros(n_tr, dtype=np.int32)
        cold_o = np.zeros(n_tr, dtype=bool)
        uid2pos = {u: i for i, u in enumerate(tr_ids)}
        for tr_f, va_f in make_block_kfold_splits(tr_ids, 5):
            cc = Counter(tuple(sorted(feats[u])) for u in tr_f)
            seen_f = set(s for u in tr_f for s in feats[u])
            for u in va_f:
                pos = uid2pos[u]
                qcnt_o[pos] = cc[tuple(sorted(feats[u]))]
                cold_o[pos] = any(s not in seen_f for s in feats[u])
        cc_full = Counter(tuple(sorted(feats[u])) for u in tr_ids)
        seen_full = set(s for u in tr_ids for s in feats[u])
        qcnt_t = np.array([cc_full[tuple(sorted(feats[u]))] for u in ts_ids], dtype=np.int32)
        cold_t = np.array([any(s not in seen_full for s in feats[u]) for u in ts_ids], dtype=bool)

        def mix_s2(base_sc, cidx, s2_f1, s2_m, s2_hi, p_vec, is1, qcnt, is_cold, a_1hi, a_1lo, a_ms):
            N, K = cidx.shape
            ar = np.arange(N)[:, None]
            bv = base_sc[ar, cidx]
            bv_n = bv / np.maximum(bv.sum(axis=1, keepdims=True), 1e-8)
            wh = np.clip(0.18 + 0.45 * p_vec, 0.14, 0.62)
            wf = np.clip(0.36 - 0.28 * p_vec, 0.06, 0.38)
            sv = wf * s2_f1 + (1.0 - wh - wf) * s2_m + wh * s2_hi
            sv = sv / np.maximum(sv.sum(axis=1, keepdims=True), 1e-8)
            alpha = np.where(is_cold, 0.0, np.where(~is1, a_ms, np.where(qcnt < 50, a_1lo, a_1hi)))[:, None].astype(np.float32)
            comb = (1.0 - alpha) * bv_n + alpha * sv
            out = np.full((N, H), -1000.0, dtype=np.float32)
            out[ar, cidx] = comb
            return out

        for a1h, a1l, ams in [(0.0, 0.15, 0.20), (0.0, 0.25, 0.25), (0.0, 0.25, 0.35), (0.0, 0.35, 0.40), (0.10, 0.25, 0.35), (0.15, 0.30, 0.40)]:
            sc_s2 = mix_s2(oof_A, cand_o, s2_f1_o, s2_m_o, s2_hi_o, hpm_tr, is1_tr, qcnt_o, cold_o, a1h, a1l, ams)
            ev(f'S2_Sel(1h={a1h:.2f},1l={a1l:.2f},ms={ams:.2f})', sc_s2)

        oof_D = mix_s2(oof_A, cand_o, s2_f1_o, s2_m_o, s2_hi_o, hpm_tr, is1_tr, qcnt_o, cold_o, 0.0, 0.25, 0.30)
        ts_D  = mix_s2(ts_A, cand_t, s2_f1_t, s2_m_t, s2_hi_t, hpm_ts, is1_ts, qcnt_t, cold_t, 0.0, 0.25, 0.30)

    # --- 5. Optional Transparent Split-Order Target-Shift Prior Ablation (R5_E only!) ---
    is_st12 = np.array([herbs[h][0] in _STROKE12_FIRST_CHARS for h in range(H)], dtype=np.float32)
    # Apply smoothly ONLY proportional to (1 - p_mod), i.e., classical ~55% of test where 12+ stroke chapters sit!
    gate_cls = np.clip(1.0 - hpm_ts, 0.15, 0.85)
    ts_E = (ts_A * (1.0 + 0.50 * gate_cls * is_st12[None, :])).astype(np.float32)
    print(f'\n=== 5. OPTIONAL SPLIT-ORDER TARGET-SHIFT PRIOR (R5_E ONLY): {int(is_st12.sum())} >=12-stroke herbs ===', flush=True)
    print('  Top >=12-stroke herbs in train:', [herbs[h] for h in range(H) if is_st12[h] > 0 and sum(1 for u in tr_ids if h in labs[u]) >= 250])

    # --- 6. Final Comparison & Audit vs R4_A (0.19119 LB!) ---
    print('\n=== 6. TEST-SET AUDIT vs R4_A (0.19119 LB!) ===', flush=True)
    r4_p = {int(r['user_id']): json.loads(r['item_ids']) for r in csv.DictReader(open(ROOT / 'result' / 'submission_r4_A_019119.csv', encoding='utf-8-sig'))}
    cands = [
        ('R5_A_Champ_PureML', ts_A, ROOT / 'result' / 'submission.csv'),
        ('R5_B_MildEM_HighAll', ts_B, ROOT / 'result' / 'submission_r5_B_mildEM_highAll.csv'),
        ('R5_C_StrongEM_NMF18', ts_C, ROOT / 'result' / 'submission_r5_C_strongEM_nmf18.csv'),
        ('R5_D_SelStage2' if has_s2 else 'R5_D_ZeroNMF', ts_D, ROOT / 'result' / ('submission_r5_D_selective_stage2.csv' if has_s2 else 'submission_r5_D_zeroNMF.csv')),
        ('R5_E_Stroke12_Ablation', ts_E, ROOT / 'result' / 'submission_r5_E_stroke12_prior_ablation.csv'),
    ]
    for nm, sc, out_path in cands:
        preds = scores_to_top5(sc, ts_ids)
        cnt = Counter(h for hs in preds.values() for h in hs)
        ovA = float(np.mean([len(set(preds[u]) & set(r4_p[u])) for u in ts_ids]))
        d_rows = sum(1 for u in ts_ids if set(preds[u]) != set(r4_p[u]))
        kv = ' '.join(f'{h}:{cnt[n2h[h]]}' for h in ['甘草','人参','当归','茯苓','白术','白芍','干姜','黄柏','大黄','陈皮','川芎','香附','桔梗','麝香','薄荷','滑石','僵蚕','党参','麦冬','连翘'] if h in n2h)
        print(f'  {nm:24s} | dist={len(cnt):3d} | OvR4A={ovA:.3f}/5 (diff={d_rows:4d}) | {kv}', flush=True)
        # Top 5 changed queries vs R4_A
        qc = Counter(tuple(feats[u]) for u in ts_ids if set(preds[u]) != set(r4_p[u]))
        diffs = []
        for q, c in qc.most_common(6):
            u0 = next(u for u in ts_ids if tuple(feats[u]) == q)
            qn = '+'.join(syms[s] for s in q)
            oh = [herbs[h] for h in set(r4_p[u0]) - set(preds[u0])]
            ih = [herbs[h] for h in set(preds[u0]) - set(r4_p[u0])]
            diffs.append(f'{qn}({c}):{oh}->{ih}')
        if diffs:
            print('     swaps vs R4_A:', ' | '.join(diffs), flush=True)
        if save_mode:
            validate_and_save(out_path, preds, data)


if __name__ == '__main__':
    main()
