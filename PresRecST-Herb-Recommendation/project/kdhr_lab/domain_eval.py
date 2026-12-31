"""Domain-Shift Evaluation Suite for TCM Prescription Recommendation (Round 2).
Evaluates any 27,012 x 805 Block 5-Fold OOF score matrix across:
  - All (27,012)
  - TW  (Out-of-fold P(test|S)/P(train|S) covariate-weighted)
  - HiTW (Top 20% highest P(test|S) train prescriptions)
  - Short (|G| <= 3) & Long (|G| >= 8)
  - ModOnly (Modern-style pharmacopoeia prescriptions without ancient-only aliases)
  - ModSym  (Prescriptions containing >=1 of the 11 top test-enriched modern symptoms)
  - UnseenC & ColdSym (Out-of-fold unseen symptom combinations & unseen symptoms)
  - Proxy = 0.50*All + 0.20*Long + 0.20*ModOnly + 0.10*ModSym (balanced classical+modern proxy)
"""
from pathlib import Path
import numpy as np

from kdhr_lab.cv_utils import (
    compute_test_importance_weights,
    load_competition_data,
    make_block_kfold_splits,
    per_user_f1_at_5,
    scores_to_top5,
)

TOP_MODERN_SYMS = [
    '腹泻', '疲乏', '食欲不振', '四肢麻木', '关节疼痛',
    '心悸', '胸闷', '多梦', '嗳气', '头晕', '胃痛',
]
MODERN_HERB_MARKERS = [
    '党参', '黄芪', '麦冬', '天冬', '白芍', '丹参', '连翘', '金银花',
    '红花', '山楂', '香附', '板蓝根', '苦杏仁', '水牛角', '人工牛黄',
    '鱼腥草', '法半夏', '制何首乌', '三七', '枸杞子', '薄荷', '川贝母',
    '浙贝母', '鸡血藤', '蒲公英', '淫羊藿', '女贞子', '墨旱莲',
]
ANCIENT_ONLY_MARKERS = [
    '人参', '麝香', '麦门冬', '天门冬', '芍药', '犀角', '羚羊角', '朱砂', '雄黄',
]


def build_domain_slices(data, tw=None):
    """Precompute boolean masks & index arrays over sorted data['train_ids']."""
    if tw is None:
        tw = compute_test_importance_weights(data)
    feats, labs = data['features'], data['labels']
    herbs, syms = data['herbs'], data['symptoms']
    train_ids = data['train_ids']
    n = len(train_ids)
    n2h = {h: i for i, h in enumerate(herbs)}
    n2s = {s: i for i, s in enumerate(syms)}

    mod_sym_set = {n2s[x] for x in TOP_MODERN_SYMS if x in n2s}
    mod_herb_set = {n2h[x] for x in MODERN_HERB_MARKERS if x in n2h}
    anc_herb_set = {n2h[x] for x in ANCIENT_ONLY_MARKERS if x in n2h}

    tw_arr = np.array([tw[u] for u in train_ids], dtype=np.float64)
    hitw_thresh = float(np.quantile(tw_arr, 0.80))

    masks = {
        'hitw': tw_arr >= hitw_thresh,
        'short': np.zeros(n, dtype=bool),
        'long': np.zeros(n, dtype=bool),
        'mod_only': np.zeros(n, dtype=bool),
        'mod_any': np.zeros(n, dtype=bool),
        'anc_only': np.zeros(n, dtype=bool),
        'mod_sym': np.zeros(n, dtype=bool),
        'unseen_c': np.zeros(n, dtype=bool),
        'cold_sym': np.zeros(n, dtype=bool),
        'single_sym': np.zeros(n, dtype=bool),
        'multi_sym': np.zeros(n, dtype=bool),
    }

    # Block 5-fold unseen_combo and cold_sym masks
    uid2pos = {u: i for i, u in enumerate(train_ids)}
    for tr_ids, va_ids in make_block_kfold_splits(train_ids, n_splits=5):
        tr_sets = set(tuple(sorted(feats[u])) for u in tr_ids)
        tr_syms = set(s for u in tr_ids for s in feats[u])
        for u in va_ids:
            i = uid2pos[u]
            st = tuple(sorted(feats[u]))
            if st not in tr_sets:
                if any(s not in tr_syms for s in st):
                    masks['cold_sym'][i] = True
                else:
                    masks['unseen_c'][i] = True

    for i, u in enumerate(train_ids):
        ss = feats[u]
        hs = labs[u]
        masks['single_sym'][i] = (len(ss) == 1)
        masks['multi_sym'][i] = (len(ss) > 1)
        masks['short'][i] = (len(hs) <= 3)
        masks['long'][i] = (len(hs) >= 8)
        has_mod_h = any(h in mod_herb_set for h in hs)
        has_anc_h = any(h in anc_herb_set for h in hs)
        masks['mod_any'][i] = has_mod_h
        masks['mod_only'][i] = has_mod_h and (not has_anc_h)
        masks['anc_only'][i] = has_anc_h and (not has_mod_h)
        masks['mod_sym'][i] = any(s in mod_sym_set for s in ss)

    return {'tw_arr': tw_arr, 'masks': masks, 'train_ids': train_ids}


def evaluate_domain_oof(scores, data, slice_info):
    """Fast vectorized multi-slice F1@5 evaluation on [27012, 805] OOF score matrix."""
    train_ids = slice_info['train_ids']
    preds = scores_to_top5(scores, train_ids)
    f1s = per_user_f1_at_5(preds, data['labels'], train_ids)
    tw_arr = slice_info['tw_arr']
    m = slice_info['masks']

    res = {
        'all': float(f1s.mean()),
        'tw': float(np.sum(f1s * tw_arr) / np.sum(tw_arr)),
    }
    for k, mask in m.items():
        res[k] = float(f1s[mask].mean()) if mask.any() else 0.0
    # Composite balanced classical+modern proxy
    res['proxy'] = 0.50 * res['all'] + 0.20 * res['long'] + 0.20 * res['mod_only'] + 0.10 * res['mod_sym']
    return res


def format_domain_row(name, res):
    return (
        f"{name:30s} | All={res['all']:.5f} | TW={res['tw']:.5f} | HiTW={res['hitw']:.5f} | "
        f"Long={res['long']:.5f} | ModO={res['mod_only']:.5f} | ModS={res['mod_sym']:.5f} | "
        f"UnC={res['unseen_c']:.4f} | Cold={res['cold_sym']:.4f} | Prx={res['proxy']:.5f}"
    )


def compute_oof_test_prob(data):
    """Return out-of-fold P(is_test | S) for both train_ids and test_ids (no test labels used)."""
    from scipy.sparse import lil_matrix
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    features = data['features']
    train_ids, test_ids = data['train_ids'], data['test_ids']
    all_ids = train_ids + test_ids
    n_tr, n_ts = len(train_ids), len(test_ids)
    S = data['num_symptoms']

    X = lil_matrix((len(all_ids), S + 2), dtype=np.float32)
    for row, uid in enumerate(all_ids):
        ss = features[uid]
        for s in ss:
            X[row, s] = 1.0
        X[row, S] = np.log1p(len(ss))
        X[row, S + 1] = float(len(ss) == 1)
    X = X.tocsr()
    y = np.array([0] * n_tr + [1] * n_ts, dtype=np.int64)
    oof_p = np.zeros(len(all_ids), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    for tr_i, va_i in skf.split(X, y):
        clf = LogisticRegression(C=0.4, max_iter=400)
        clf.fit(X[tr_i], y[tr_i])
        oof_p[va_i] = clf.predict_proba(X[va_i])[:, 1]
    # Convert to relative likelihood ratio r(S) = (p/(1-p)) * (n_tr/n_ts)
    p = np.clip(oof_p, 1e-4, 1.0 - 1e-4)
    ratio = (p / (1.0 - p)) * (n_tr / n_ts)
    return {
        'p_tr': p[:n_tr].astype(np.float32),
        'p_ts': p[n_tr:].astype(np.float32),
        'ratio_tr': ratio[:n_tr].astype(np.float32),
        'ratio_ts': ratio[n_tr:].astype(np.float32),
    }


if __name__ == '__main__':
    from kdhr_lab.build_final_submission import MODEL_SPECS, blend_super_ensemble
    data = load_competition_data()
    sinfo = build_domain_slices(data)
    print('Slice sizes:', {k: int(v.sum()) for k, v in sinfo['masks'].items()})
    cache_dir = Path(__file__).resolve().parent / 'cache_block'

    rows = []
    loaded = {}
    for p in sorted(cache_dir.glob('*.npy')):
        name = p.stem
        if name in MODEL_SPECS or name in ['M7_Full_KDHRMax_GNN', 'S2_HypergraphKernelPP', 'M5_Loss_F1BCE_Only', 'M4_Loss_F1CE_Only']:
            arr = np.load(p)
            loaded[name] = arr
            res = evaluate_domain_oof(arr, data, sinfo)
            rows.append((res['proxy'], format_domain_row(name, res)))

    ens_oof = blend_super_ensemble(loaded, data['train_ids'], data['features'])
    res_ens = evaluate_domain_oof(ens_oof, data, sinfo)
    rows.append((res_ens['proxy'], format_domain_row('*** R1_SuperEnsemble ***', res_ens)))

    print('\n=== Round-1 Domain-Shift Benchmark ===')
    for _, line in sorted(rows, key=lambda x: -x[0]):
        print(line)
