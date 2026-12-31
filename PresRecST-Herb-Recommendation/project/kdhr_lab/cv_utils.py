"""Leak-free CV splits (Block 5-Fold + Random 5-Fold + Test-Shift Reweighted), fast F1@5, slice diagnostics."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import load_data, load_name_vectors, write_submission
from metrics import f1_at_5


def load_competition_data(data_dir=None, features_dir=None):
    data_dir = Path(data_dir) if data_dir else ROOT / 'data'
    features_dir = Path(features_dir) if features_dir else ROOT / 'features'
    features, labels, test, herbs, symptoms = load_data(data_dir)
    sym_bge = load_name_vectors(
        features_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names'
    ).numpy().astype(np.float32)
    herb_bge = load_name_vectors(
        features_dir / 'herb_bge.npz', herbs, 'item_ids', 'herb_names'
    ).numpy().astype(np.float32)
    train_ids = sorted(labels.keys())
    test_ids = sorted(test.keys())
    return {
        'features': features,
        'labels': labels,
        'test': test,
        'herbs': herbs,
        'symptoms': symptoms,
        'sym_bge': sym_bge,
        'herb_bge': herb_bge,
        'train_ids': train_ids,
        'test_ids': test_ids,
        'num_symptoms': len(symptoms),
        'num_herbs': len(herbs),
    }


def make_block_kfold_splits(train_ids, n_splits=5):
    """Contiguous block K-Fold over sorted user_ids to eliminate adjacent formula-duplicate leakage."""
    ids = np.array(sorted(train_ids), dtype=np.int64)
    blocks = np.array_split(ids, n_splits)
    splits = []
    for k in range(n_splits):
        va_ids = blocks[k].tolist()
        tr_ids = np.concatenate([blocks[j] for j in range(n_splits) if j != k]).tolist()
        splits.append((tr_ids, va_ids))
    return splits


def make_kfold_splits(train_ids, n_splits=5, seed=2026):
    """Deterministic Random K-Fold split over sorted prescription user_ids."""
    ids = np.array(sorted(train_ids), dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    folds = np.array_split(perm, n_splits)
    splits = []
    for k in range(n_splits):
        val_idx = folds[k]
        val_mask = np.zeros(len(ids), dtype=bool)
        val_mask[val_idx] = True
        tr_ids = sorted(ids[~val_mask].tolist())
        va_ids = sorted(ids[val_mask].tolist())
        splits.append((tr_ids, va_ids))
    return splits


def compute_test_importance_weights(data, clip_min=0.25, clip_max=4.0):
    """Out-of-fold density ratio P(test|S)/P(train|S) to mirror test symptom covariate shift."""
    features = data['features']
    train_ids, test_ids = data['train_ids'], data['test_ids']
    all_ids = train_ids + test_ids
    n_tr, n_ts = len(train_ids), len(test_ids)
    X = lil_matrix((len(all_ids), data['num_symptoms'] + 1), dtype=np.float32)
    for row, uid in enumerate(all_ids):
        ss = features[uid]
        for s in ss:
            X[row, s] = 1.0
        X[row, data['num_symptoms']] = np.log1p(len(ss))
    X = X.tocsr()
    y = np.array([0] * n_tr + [1] * n_ts, dtype=np.int64)
    oof_p = np.zeros(len(all_ids), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    for tr_i, va_i in skf.split(X, y):
        clf = LogisticRegression(C=0.5, max_iter=300)
        clf.fit(X[tr_i], y[tr_i])
        oof_p[va_i] = clf.predict_proba(X[va_i])[:, 1]
    prior_ratio = n_tr / n_ts
    p_tr = np.clip(oof_p[:n_tr], 1e-4, 1.0 - 1e-4)
    w = (p_tr / (1.0 - p_tr)) * prior_ratio
    w = np.clip(w, clip_min, clip_max)
    w = w / w.mean()
    return {uid: float(wt) for uid, wt in zip(train_ids, w)}


def scores_to_top5(scores, user_ids):
    if not np.isfinite(scores).all():
        raise ValueError('Predicted scores contain NaN/Inf')
    ranked = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return {uid: row.tolist() for uid, row in zip(user_ids, ranked)}


def per_user_f1_at_5(predictions, labels, val_ids):
    out = np.empty(len(val_ids), dtype=np.float64)
    for i, uid in enumerate(val_ids):
        target = labels[uid]
        ranked = predictions[uid]
        hits = len(target.intersection(ranked))
        out[i] = 2.0 * hits / (5.0 + len(target))
    return out


def evaluate_score_matrix(scores, val_ids, labels, features=None, train_ids=None, sample_weights=None):
    preds = scores_to_top5(scores, val_ids)
    truth = {uid: labels[uid] for uid in val_ids}
    overall = f1_at_5(preds, truth)
    report = {'f1@5': overall, 'n': len(val_ids)}
    if sample_weights is not None:
        f1s = per_user_f1_at_5(preds, labels, val_ids)
        ws = np.array([sample_weights[u] for u in val_ids], dtype=np.float64)
        report['tw_f1@5'] = float(np.sum(f1s * ws) / np.sum(ws))
    if features is not None and train_ids is not None:
        tr_sets = set(tuple(sorted(features[u])) for u in train_ids)
        tr_syms = set(s for u in train_ids for s in features[u])
        slices = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
        for u in val_ids:
            st = tuple(sorted(features[u]))
            slices['single_sym' if len(st) == 1 else 'multi_sym'].append(u)
            if st in tr_sets:
                slices['seen_set'].append(u)
            elif any(s not in tr_syms for s in st):
                slices['cold_sym'].append(u)
            else:
                slices['unseen_combo'].append(u)
        for name, uids in slices.items():
            if uids:
                report[f'{name}_f1'] = f1_at_5({u: preds[u] for u in uids}, {u: truth[u] for u in uids})
                report[f'{name}_n'] = len(uids)
            else:
                report[f'{name}_f1'] = 0.0
                report[f'{name}_n'] = 0
    return report


def format_report(name, report):
    parts = [f"{name:28s} | F1@5={report['f1@5']:.5f}"]
    if 'tw_f1@5' in report:
        parts.append(f"TW={report['tw_f1@5']:.5f}")
    for key, label in [('single_sym', '1sym'), ('multi_sym', 'Msym'), ('seen_set', 'seen'), ('unseen_combo', 'unseenC'), ('cold_sym', 'cold')]:
        if f'{key}_f1' in report and report.get(f'{key}_n', 0) > 0:
            parts.append(f"{label}={report[f'{key}_f1']:.4f}({report[f'{key}_n']})")
    return ' | '.join(parts)
