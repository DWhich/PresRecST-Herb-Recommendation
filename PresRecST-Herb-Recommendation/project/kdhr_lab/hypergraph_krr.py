"""F1-Weighted Multi-Scale Hypergraph Kernel Ridge Regression (KRR-Graph) — Exact Closed-Form Non-Linear Graph Deconvolution.
Solves the exact F1-Bayes-optimal dual kernel system (K + lambda * diag(1/W_f1)) alpha = Y_bar over unique symptom sets!
Supports both raw F1-probability targets (L2) and Hellinger/Power targets (Y^p -> sharper resolution on signature herbs).
"""
from collections import defaultdict
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import (
    compute_test_importance_weights,
    evaluate_score_matrix,
    format_report,
    load_competition_data,
    make_block_kfold_splits,
)
from kdhr_lab.graph_builder import make_prescription_weights
from kdhr_lab.spectral_graph_models import _build_all_ss_kernels, _build_symptom_idf


class HypergraphKRRModel:
    """Closed-form Multi-Scale Non-Linear Prescription-Symptom Hypergraph Kernel Ridge Regression."""

    def __init__(
        self,
        l2_reg=6.0,
        idf_power=0.55,
        sem_alpha=0.30,
        func_alpha=0.25,
        cooc_alpha=0.15,
        bge_weight=0.55,
        char_weight=0.25,
        poly_weights=(0.35, 0.35, 0.20, 0.10),  # (linear, quad, cubic, rbf)
        rbf_gamma=1.8,
        target_power=1.0,       # 1.0 = exact F1-MSE; 0.65/0.50 = Hellinger-like sharper mid-prob resolution
        decorr_eta=1.2,
        len_pow=0.55,
        weight_mode='f1',
        use_transductive_ss=False,
        use_tcm_sym_syn=False,
    ):
        self.l2_reg = l2_reg
        self.idf_power = idf_power
        self.sem_alpha = sem_alpha
        self.func_alpha = func_alpha
        self.cooc_alpha = cooc_alpha
        self.bge_weight = bge_weight
        self.char_weight = char_weight
        self.poly_weights = poly_weights
        self.rbf_gamma = rbf_gamma
        self.target_power = target_power
        self.decorr_eta = decorr_eta
        self.len_pow = len_pow
        self.weight_mode = weight_mode
        self.use_transductive_ss = use_transductive_ss
        self.use_tcm_sym_syn = use_tcm_sym_syn

    def fit(self, data, tr_ids):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H

        self.idf, self.sym_df = _build_symptom_idf(features, tr_ids, S, power=self.idf_power)
        self.K_sem, self.K_cooc, self.K_func, self.sym_char = _build_all_ss_kernels(
            data, tr_ids, use_transductive_ss=self.use_transductive_ss, use_tcm_sym_syn=self.use_tcm_sym_syn
        )
        p_weights = None if self.weight_mode == 'f1' else make_prescription_weights(data, tr_ids, weight_mode=self.weight_mode)

        sb = data['sym_bge'].astype(np.float64)
        sb = sb - sb.mean(axis=0, keepdims=True)
        self.sym_bge_c = sb / np.maximum(np.linalg.norm(sb, axis=1, keepdims=True), 1e-8)

        # Redundancy matrix for decorrelation
        bge_raw = data['sym_bge'].astype(np.float64)
        bge_sim = np.clip(bge_raw @ bge_raw.T, 0.0, 1.0)
        self.S_redund = np.clip(0.5 * self.K_func + 0.3 * self.K_cooc + 0.2 * np.maximum(bge_sim - 0.55, 0.0) / 0.45, 0.0, 1.0)
        np.fill_diagonal(self.S_redund, 0.0)

        # Aggregate unique training symptom sets into exact F1 sufficient stats
        groups = defaultdict(list)
        for u in tr_ids:
            groups[tuple(sorted(features[u]))].append(u)
        uniq = sorted(groups.keys())
        n_u = len(uniq)
        M_f1 = np.zeros((n_u, H), dtype=np.float64)
        W_f1 = np.zeros(n_u, dtype=np.float64)
        for i, st in enumerate(uniq):
            for u in groups[st]:
                hs = list(labels[u])
                wf1 = (2.0 / (5.0 + len(hs))) if p_weights is None else float(p_weights[u])
                M_f1[i, hs] += wf1
                W_f1[i] += wf1

        Y_bar = M_f1 / np.maximum(W_f1[:, None], 1e-12)
        if self.target_power != 1.0:
            Y_target = np.power(np.maximum(Y_bar, 0.0), self.target_power)
        else:
            Y_target = Y_bar

        self.Phi_tr, self.Len_tr = self._encode(uniq)
        K_tr = self._kernel(self.Phi_tr, self.Len_tr, self.Phi_tr, self.Len_tr)

        # Exact weighted KRR: (K + lambda * diag(1/W_f1)) alpha = Y_target
        # Symmetrically scaled form for better conditioning:
        # (W^{1/2} K W^{1/2} + lambda I) beta = W^{1/2} Y_target, then alpha = W^{1/2} beta
        sw = np.sqrt(np.maximum(W_f1, 1e-12))
        A = (K_tr * sw[:, None]) * sw[None, :]
        A[np.arange(n_u), np.arange(n_u)] += self.l2_reg
        c, low = cho_factor(A, lower=True, check_finite=False)
        beta = cho_solve((c, low), Y_target * sw[:, None], check_finite=False)
        self.alpha = (beta * sw[:, None]).astype(np.float32)
        return self

    def _encode(self, sym_sets):
        n = len(sym_sets)
        raw = np.zeros((n, self.S), dtype=np.float64)
        lens = np.zeros(n, dtype=np.float64)
        for i, ss in enumerate(sym_sets):
            ns = len(ss)
            lens[i] = np.log1p(ns)
            idx = list(ss)
            ws = self.idf[idx].copy()
            if ns >= 2 and self.decorr_eta > 0:
                red = self.S_redund[np.ix_(idx, idx)].sum(axis=1)
                ws = ws / np.sqrt(1.0 + self.decorr_eta * red)
            ws = (ws / np.maximum(ws.sum(), 1e-12)) * (ns ** (1.0 - self.len_pow))
            raw[i, idx] = ws

        # Degree-adaptive multi-view graph smoothing
        deg_boost = 1.0 + 1.5 / (1.0 + np.log1p(self.sym_df))
        cold_mask = (self.sym_df == 0).astype(np.float64)
        has_cold = ((raw * cold_mask[None, :]).sum(axis=1, keepdims=True) > 0).astype(np.float64)
        a_sem = np.where(has_cold > 0, np.maximum(self.sem_alpha, 0.85), self.sem_alpha)
        g_sym = (
            raw
            + a_sem * ((raw * deg_boost[None, :]) @ self.K_sem)
            + self.func_alpha * (raw @ self.K_func)
            + self.cooc_alpha * (raw @ self.K_cooc)
        )
        g_sym = g_sym / np.maximum(np.linalg.norm(g_sym, axis=1, keepdims=True), 1e-12)

        raw_mean = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)
        g_bge = raw_mean @ self.sym_bge_c
        g_bge = g_bge / np.maximum(np.linalg.norm(g_bge, axis=1, keepdims=True), 1e-12)

        g_char = raw_mean @ self.sym_char
        g_char = g_char / np.maximum(np.linalg.norm(g_char, axis=1, keepdims=True), 1e-12)

        phi = np.hstack([g_sym, self.bge_weight * g_bge, self.char_weight * g_char])
        phi = phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12)
        return phi, lens

    def _kernel(self, Phi1, Len1, Phi2, Len2):
        dot = np.clip(Phi1 @ Phi2.T, -1.0, 1.0)
        sq_dist = np.maximum(2.0 - 2.0 * dot, 0.0)
        w1, w2, w3, wr = self.poly_weights
        # Add intercept constant 0.25 to represent global bias inside RKHS
        K = 0.25 + w1 * dot + w2 * (dot ** 2) + w3 * (dot ** 3) + wr * np.exp(-self.rbf_gamma * sq_dist)
        # Mild length similarity modulation
        len_diff = (Len1[:, None] - Len2[None, :]) ** 2
        K = K * (0.85 + 0.15 * np.exp(-0.5 * len_diff))
        return K

    def predict(self, data, user_ids):
        q_sets = [tuple(sorted(data['features'][u])) for u in user_ids]
        Phi_q, Len_q = self._encode(q_sets)
        K_q = self._kernel(Phi_q, Len_q, self.Phi_tr, self.Len_tr)
        pred = (K_q @ self.alpha).astype(np.float32)
        if self.target_power != 1.0:
            pred = np.power(np.clip(pred, 0.0, None), 1.0 / self.target_power)
        return pred


def main():
    data = load_competition_data()
    splits = make_block_kfold_splits(data['train_ids'], 5)
    tw = compute_test_importance_weights(data)
    uid2idx = {u: i for i, u in enumerate(data['train_ids'])}
    cd_oof = ROOT / 'kdhr_lab' / 'cache_block'
    cd_ts = ROOT / 'kdhr_lab' / 'cache_test_block'
    cd_oof.mkdir(parents=True, exist_ok=True)
    cd_ts.mkdir(parents=True, exist_ok=True)

    print('=== F1-Weighted Hypergraph Kernel Ridge Regression (KRR-Graph) on Block 5-Fold CV ===', flush=True)
    specs = [
        ('K1_HyperKRR_L2_5.0_P1.0', dict(l2_reg=5.0, target_power=1.0)),
        ('K2_HyperKRR_L2_8.0_P1.0', dict(l2_reg=8.0, target_power=1.0)),
        ('K3_HyperKRR_L2_4.0_Hellinger0.6', dict(l2_reg=4.0, target_power=0.60)),
        ('K4_HyperKRR_L2_6.0_Hellinger0.5', dict(l2_reg=6.0, target_power=0.50)),
        ('K5_HyperKRR_SharpPoly_P0.65', dict(l2_reg=5.0, target_power=0.65, poly_weights=(0.25, 0.35, 0.25, 0.15), rbf_gamma=2.5, len_pow=0.45)),
    ]
    for name, kw in specs:
        t0 = time.time()
        oof = np.zeros((len(data['train_ids']), data['num_herbs']), dtype=np.float32)
        ts_list = []
        slice_tot = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
        for tr_ids, va_ids in splits:
            m = HypergraphKRRModel(**kw).fit(data, tr_ids)
            sc = m.predict(data, va_ids)
            oof[[uid2idx[u] for u in va_ids]] = sc
            ts_list.append(m.predict(data, data['test_ids']))
            sr = evaluate_score_matrix(sc, va_ids, data['labels'], data['features'], tr_ids)
            for k in slice_tot:
                if sr.get(f'{k}_n', 0) > 0:
                    slice_tot[k].append((sr[f'{k}_f1'], sr[f'{k}_n']))
        rep = evaluate_score_matrix(oof, data['train_ids'], data['labels'], sample_weights=tw)
        for k, items in slice_tot.items():
            if items:
                tn = sum(n for _, n in items)
                rep[f'{k}_f1'] = sum(f * n for f, n in items) / tn
                rep[f'{k}_n'] = tn
        print(f'{format_report(name, rep)} ({time.time()-t0:.1f}s)', flush=True)
        np.save(cd_oof / f'{name}.npy', oof)
        np.save(cd_ts / f'{name}.npy', np.mean(ts_list, axis=0))


if __name__ == '__main__':
    main()
