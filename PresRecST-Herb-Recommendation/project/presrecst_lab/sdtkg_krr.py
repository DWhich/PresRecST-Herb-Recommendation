"""SDTKG-Enhanced Hypergraph Kernel Ridge Regression (PresRecST-SDTKG-KRR).
Extends exact closed-form F1-weighted Dual-Kernel Hypergraph Ridge with authentic 4-layer SDTKG
Symptom->Syndrome (62-dim Zang-Fu + NMF) & Symptom->TreatmentMethod (28-dim Pharmacopoeia) views
plus single-symptom indicator modulation and optional spike de-biasing.
"""
from collections import defaultdict
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kdhr_lab.graph_builder import make_prescription_weights
from kdhr_lab.spectral_graph_models import _build_all_ss_kernels, _build_symptom_idf
from presrecst_lab.sdtkg_and_priors import build_sdtkg_fold


class SDTKGHyperKRRModel:
    def __init__(
        self,
        l2_reg=2.5,
        idf_power=0.55,
        sem_alpha=0.30,
        func_alpha=0.25,
        cooc_alpha=0.15,
        bge_weight=0.55,
        char_weight=0.25,
        sd_weight=0.30,
        tm_weight=0.28,
        single_weight=0.16,
        poly_weights=(0.35, 0.35, 0.20, 0.10),
        rbf_gamma=1.8,
        target_power=1.0,
        decorr_eta=1.2,
        len_pow=0.55,
        weight_mode='dedup_f1_em065',
        n_latent_sd=36,
        spike_debias=0.35,
        pos_decay=0.0,
        chief_weight=0.0,
    ):
        self.l2_reg = l2_reg
        self.idf_power = idf_power
        self.sem_alpha = sem_alpha
        self.func_alpha = func_alpha
        self.cooc_alpha = cooc_alpha
        self.bge_weight = bge_weight
        self.char_weight = char_weight
        self.sd_weight = sd_weight
        self.tm_weight = tm_weight
        self.single_weight = single_weight
        self.poly_weights = poly_weights
        self.rbf_gamma = rbf_gamma
        self.target_power = target_power
        self.decorr_eta = decorr_eta
        self.len_pow = len_pow
        self.weight_mode = weight_mode
        self.n_latent_sd = n_latent_sd
        self.spike_debias = spike_debias
        self.pos_decay = float(pos_decay)
        self.chief_weight = float(chief_weight)

    def fit(self, data, tr_ids, seed=2026):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H

        self.idf, self.sym_df = _build_symptom_idf(features, tr_ids, S, power=self.idf_power)
        self.K_sem, self.K_cooc, self.K_func, self.sym_char = _build_all_ss_kernels(
            data, tr_ids, use_transductive_ss=True, use_tcm_sym_syn=True
        )
        p_weights = None if self.weight_mode == 'f1' else make_prescription_weights(data, tr_ids, weight_mode=self.weight_mode)
        sdtkg = build_sdtkg_fold(data, tr_ids, p_weights=p_weights, n_latent_sd=self.n_latent_sd, seed=seed)
        self.S_sd = sdtkg['A_s_sd_row'].numpy().astype(np.float64)
        self.S_tm = sdtkg['sym_eff_kg'].numpy().astype(np.float64)

        sb = data['sym_bge'].astype(np.float64)
        sb = sb - sb.mean(axis=0, keepdims=True)
        self.sym_bge_c = sb / np.maximum(np.linalg.norm(sb, axis=1, keepdims=True), 1e-8)

        bge_raw = data['sym_bge'].astype(np.float64)
        bge_sim = np.clip(bge_raw @ bge_raw.T, 0.0, 1.0)
        self.S_redund = np.clip(0.5 * self.K_func + 0.3 * self.K_cooc + 0.2 * np.maximum(bge_sim - 0.55, 0.0) / 0.45, 0.0, 1.0)
        np.fill_diagonal(self.S_redund, 0.0)

        # Optional per-(bin, herb) eponymous-chapter outlier de-biasing (strictly on tr_ids!)
        herb_bin_mult = None
        if self.spike_debias > 0.0:
            nb = 27
            hb = np.zeros((H, nb), dtype=np.float64)
            ab = set()
            for u in tr_ids:
                bi = min(int(u) // 1000, nb - 1)
                ab.add(bi)
                for h in labels[u]:
                    hb[h, bi] += 1.0
            ab = sorted(ab)
            if len(ab) >= 5:
                med = np.median(hb[:, ab], axis=1, keepdims=True)
                rat = np.where(hb > np.maximum(2.0 * med, 8.0), (med * 1.5) / np.maximum(hb, 1.0), 1.0)
                herb_bin_mult = 1.0 - self.spike_debias * (1.0 - rat)

        use_order = (self.pos_decay > 0.0) or (self.chief_weight > 0.0)
        groups = defaultdict(list)
        for u in tr_ids:
            groups[tuple(features[u]) if use_order else tuple(sorted(features[u]))].append(u)
        uniq = sorted(groups.keys())
        nu = len(uniq)
        M_f1 = np.zeros((nu, H), dtype=np.float64)
        W_f1 = np.zeros(nu, dtype=np.float64)
        for i, st in enumerate(uniq):
            for u in groups[st]:
                hs = list(labels[u])
                wf1 = (2.0 / (5.0 + len(hs))) if p_weights is None else float(p_weights[u])
                if herb_bin_mult is not None:
                    bi = min(int(u) // 1000, 26)
                    M_f1[i, hs] += wf1 * herb_bin_mult[hs, bi]
                else:
                    M_f1[i, hs] += wf1
                W_f1[i] += wf1

        Y_bar = M_f1 / np.maximum(W_f1[:, None], 1e-12)
        Y_target = np.power(np.maximum(Y_bar, 0.0), self.target_power) if self.target_power != 1.0 else Y_bar

        self.Phi_tr, self.Len_tr = self._encode(uniq)
        K_tr = self._kernel(self.Phi_tr, self.Len_tr, self.Phi_tr, self.Len_tr)
        sw = np.sqrt(np.maximum(W_f1, 1e-12))
        A = (K_tr * sw[:, None]) * sw[None, :]
        A[np.arange(nu), np.arange(nu)] += self.l2_reg
        c, low = cho_factor(A, lower=True, check_finite=False)
        beta = cho_solve((c, low), Y_target * sw[:, None], check_finite=False)
        self.alpha = (beta * sw[:, None]).astype(np.float32)
        return self

    def _encode(self, sym_sets):
        n = len(sym_sets)
        raw = np.zeros((n, self.S), dtype=np.float64)
        chief_raw = np.zeros((n, self.S), dtype=np.float64) if self.chief_weight > 0.0 else None
        lens = np.zeros(n, dtype=np.float64)
        is1 = np.zeros((n, 1), dtype=np.float64)
        for i, ss in enumerate(sym_sets):
            ns = len(ss)
            lens[i] = np.log1p(ns)
            is1[i, 0] = 1.0 if ns == 1 else 0.0
            idx = list(ss)
            ws = self.idf[idx].copy()
            if ns >= 2 and self.pos_decay > 0.0:
                ws = ws * np.exp(-self.pos_decay * np.arange(ns, dtype=np.float64))
            if ns >= 2 and self.decorr_eta > 0:
                red = self.S_redund[np.ix_(idx, idx)].sum(axis=1)
                ws = ws / np.sqrt(1.0 + self.decorr_eta * red)
            ws = (ws / np.maximum(ws.sum(), 1e-12)) * (ns ** (1.0 - self.len_pow))
            raw[i, idx] = ws
            if chief_raw is not None:
                chief_raw[i, idx[0]] = 1.0

        deg_boost = 1.0 + 1.5 / (1.0 + np.log1p(self.sym_df))
        cold_mask = (self.sym_df == 0).astype(np.float64)
        has_cold = ((raw * cold_mask[None, :]).sum(axis=1, keepdims=True) > 0).astype(np.float64)
        a_sem = np.where(has_cold > 0, np.maximum(self.sem_alpha, 0.85), self.sem_alpha)
        g_sym = raw + a_sem * ((raw * deg_boost[None, :]) @ self.K_sem) + self.func_alpha * (raw @ self.K_func) + self.cooc_alpha * (raw @ self.K_cooc)
        g_sym /= np.maximum(np.linalg.norm(g_sym, axis=1, keepdims=True), 1e-12)

        raw_m = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)
        g_bge = raw_m @ self.sym_bge_c
        g_bge /= np.maximum(np.linalg.norm(g_bge, axis=1, keepdims=True), 1e-12)
        g_char = raw_m @ self.sym_char
        g_char /= np.maximum(np.linalg.norm(g_char, axis=1, keepdims=True), 1e-12)
        g_sd = raw_m @ self.S_sd
        g_sd /= np.maximum(np.linalg.norm(g_sd, axis=1, keepdims=True), 1e-12)
        g_tm = raw_m @ self.S_tm
        g_tm /= np.maximum(np.linalg.norm(g_tm, axis=1, keepdims=True), 1e-12)

        parts = [
            g_sym,
            self.bge_weight * g_bge,
            self.char_weight * g_char,
            self.sd_weight * g_sd,
            self.tm_weight * g_tm,
            self.single_weight * is1,
        ]
        if chief_raw is not None:
            c_cold = ((chief_raw * cold_mask[None, :]).sum(axis=1, keepdims=True) > 0).astype(np.float64)
            ca_sem = np.where(c_cold > 0, np.maximum(self.sem_alpha, 0.85), self.sem_alpha)
            g_chief = chief_raw + ca_sem * ((chief_raw * deg_boost[None, :]) @ self.K_sem) + 0.20 * (chief_raw @ self.K_func)
            g_chief /= np.maximum(np.linalg.norm(g_chief, axis=1, keepdims=True), 1e-12)
            parts.append(self.chief_weight * g_chief)
        phi = np.hstack(parts)
        phi /= np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12)
        return phi, lens

    def _kernel(self, P1, L1, P2, L2):
        dot = np.clip(P1 @ P2.T, -1.0, 1.0)
        sq = np.maximum(2.0 - 2.0 * dot, 0.0)
        w1, w2, w3, wr = self.poly_weights
        K = 0.25 + w1 * dot + w2 * (dot ** 2) + w3 * (dot ** 3) + wr * np.exp(-self.rbf_gamma * sq)
        K *= (0.85 + 0.15 * np.exp(-0.5 * (L1[:, None] - L2[None, :]) ** 2))
        return K

    def predict(self, data, user_ids):
        use_order = (self.pos_decay > 0.0) or (self.chief_weight > 0.0)
        q = [tuple(data['features'][u]) if use_order else tuple(sorted(data['features'][u])) for u in user_ids]
        Pq, Lq = self._encode(q)
        pred = (self._kernel(Pq, Lq, self.Phi_tr, self.Len_tr) @ self.alpha).astype(np.float32)
        if self.target_power != 1.0:
            pred = np.power(np.clip(pred, 0.0, None), 1.0 / self.target_power)
        return pred
