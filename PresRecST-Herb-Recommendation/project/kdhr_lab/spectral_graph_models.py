"""Complementary Non-SGD / Closed-Form Graph Models aligned strictly with Bayes-optimal F1@5:
1. F1NaiveBayesGraphModel: Degree-Adaptive Multi-View Graph-Smoothed Log-Odds Lift (Zero SGD, pure Bayes)
2. HypergraphKernelPP: Char+BGE+Func Multi-Scale P-S-H Hypergraph Kernel++
3. GraphDeconvRidgePP: Multi-Scale Length Pooling + Multi-View Graph + Char/BGE + Pairs + GF-CF Low-Pass Herb Filter
"""
from collections import Counter, defaultdict
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kdhr_lab.graph_builder import build_bge_knn_graph, build_char_tfidf_matrix, make_prescription_weights, _ppmi, _sym_norm, _offdiag_row_norm
from kdhr_lab.tcm_kg import build_tcm_knowledge_graph


def _build_symptom_idf(features, tr_ids, S, power=0.7):
    df = np.zeros(S, dtype=np.float64)
    for u in tr_ids:
        for s in features[u]:
            df[s] += 1.0
    idf = np.log((len(tr_ids) + 1.0) / (df + 1.0)) + 1.0
    return np.power(idf, power), df


def _build_all_ss_kernels(data, tr_ids, sem_topk=12, use_transductive_ss=False, use_tcm_sym_syn=False, syn_beta=0.45):
    features, labels = data['features'], data['labels']
    S, H = data['num_symptoms'], data['num_herbs']
    sym_char = build_char_tfidf_matrix(data['symptoms'])
    K_sem = _offdiag_row_norm(
        build_bge_knn_graph(data['sym_bge'], top_k=sem_topk, min_sim=0.52, power=2.2, char_vecs=sym_char, char_weight=0.25)
    ).astype(np.float64)
    if use_tcm_sym_syn and syn_beta > 0.0:
        kg = build_tcm_knowledge_graph(data['herbs'], data['symptoms'], data['herb_bge'])
        A_syn = kg['A_ss_syn_off'].astype(np.float64)
        has_syn = (A_syn.sum(axis=1, keepdims=True) > 1e-6)
        K_sem = np.where(has_syn, (1.0 - syn_beta) * K_sem + syn_beta * A_syn, K_sem)

    W_sh = np.zeros((S, H), dtype=np.float64)
    W_ss = np.zeros((S, S), dtype=np.float64)
    for u in tr_ids:
        ss = features[u]
        hs = list(labels[u])
        wf1 = 2.0 / (5.0 + len(hs))
        sw = wf1 / np.sqrt(len(ss))
        for s in ss:
            W_sh[s, hs] += sw
        if not use_transductive_ss and len(ss) > 1:
            w = 1.0 / (len(ss) - 1.0)
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    W_ss[ss[i], ss[j]] += w
                    W_ss[ss[j], ss[i]] += w
    if use_transductive_ss:
        for ss in features.values():
            if len(ss) > 1:
                w = 1.0 / (len(ss) - 1.0)
                for i in range(len(ss)):
                    for j in range(i + 1, len(ss)):
                        W_ss[ss[i], ss[j]] += w
                        W_ss[ss[j], ss[i]] += w
    K_cooc = _offdiag_row_norm(_sym_norm(_ppmi(W_ss, cds=0.75) + 0.3 * np.log1p(W_ss))).astype(np.float64)

    sh_ppmi = _ppmi(W_sh, cds=0.75)
    norms = np.linalg.norm(sh_ppmi, axis=1, keepdims=True)
    sh_unit = np.where(norms > 1e-8, sh_ppmi / np.maximum(norms, 1e-8), 0.0)
    fsim = sh_unit @ sh_unit.T
    np.fill_diagonal(fsim, 0.0)
    K_func_raw = np.zeros_like(fsim)
    for i in range(S):
        if norms[i, 0] <= 1e-8:
            continue
        row = fsim[i]
        idx = np.argpartition(-row, min(12, S - 1))[:12]
        keep = row[idx] > 0.18
        K_func_raw[i, idx[keep]] = row[idx[keep]] ** 2
    K_func = _offdiag_row_norm(0.5 * (K_func_raw + K_func_raw.T)).astype(np.float64)
    return K_sem, K_cooc, K_func, sym_char


class F1NaiveBayesGraphModel:
    """Closed-form Degree-Adaptive Graph-Smoothed F1 Log-Odds Naive Bayes + Pairwise Lift."""

    def __init__(
        self,
        prior_m=1.4,
        pair_prior_m=1.2,
        pair_alpha=0.45,
        len_pow=0.60,
        idf_power=0.35,
        sem_w=0.35,
        func_w=0.35,
        cooc_w=0.30,
        deg_kappa=2.2,
        min_pair_cnt=4,
    ):
        self.prior_m = prior_m
        self.pair_prior_m = pair_prior_m
        self.pair_alpha = pair_alpha
        self.len_pow = len_pow
        self.idf_power = idf_power
        self.sem_w = sem_w
        self.func_w = func_w
        self.cooc_w = cooc_w
        self.deg_kappa = deg_kappa
        self.min_pair_cnt = min_pair_cnt

    def fit(self, data, tr_ids):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H
        self.idf, self.sym_df = _build_symptom_idf(features, tr_ids, S, power=self.idf_power)
        K_sem, K_cooc, K_func, _ = _build_all_ss_kernels(data, tr_ids)

        pop_f1 = np.zeros(H, dtype=np.float64)
        tot_w = 0.0
        sym_m = np.zeros((S, H), dtype=np.float64)
        sym_w = np.zeros(S, dtype=np.float64)
        pair_m = defaultdict(lambda: np.zeros(H, dtype=np.float64))
        pair_w = defaultdict(float)
        pair_cnt = Counter()

        for u in tr_ids:
            ss = tuple(sorted(features[u]))
            hs = list(labels[u])
            wf1 = 2.0 / (5.0 + len(hs))
            pop_f1[hs] += wf1
            tot_w += wf1
            sw = wf1 / (len(ss) ** 0.35)
            for s in ss:
                sym_m[s, hs] += sw
                sym_w[s] += sw
            if len(ss) >= 2:
                for i in range(len(ss)):
                    for j in range(i + 1, len(ss)):
                        p = (ss[i], ss[j])
                        pair_cnt[p] += 1
                        pair_m[p][hs] += wf1
                        pair_w[p] += wf1

        p_pop = np.clip((pop_f1 + 1e-4) / (tot_w + 1e-4 * H), 1e-6, 1.0 - 1e-6)
        self.log_prior = np.log(p_pop)

        # Base Empirical Bayes conditional probability p(h|s)
        p_s = (sym_m + self.prior_m * p_pop[None, :]) / (sym_w[:, None] + self.prior_m)
        # Degree-adaptive multi-view graph smoothing in probability space -> clean log-odds lift!
        K_mix = self.sem_w * K_sem + self.func_w * K_func + self.cooc_w * K_cooc
        # For cold symptoms (df==0), use pure K_sem!
        cold = (self.sym_df == 0)
        K_eff = K_mix.copy()
        K_eff[cold] = K_sem[cold]
        rs = K_eff.sum(axis=1, keepdims=True)
        K_eff = np.where(rs > 1e-12, K_eff / np.maximum(rs, 1e-12), 0.0)

        p_nbr = K_eff @ p_s
        lam = self.deg_kappa / (self.deg_kappa + np.log1p(self.sym_df) ** 1.4)
        lam[cold] = 1.0
        p_s_smooth = (1.0 - lam[:, None]) * p_s + lam[:, None] * p_nbr
        p_s_smooth = np.clip(p_s_smooth, 1e-6, 1.0 - 1e-6)
        self.llr_sym = (np.log(p_s_smooth) - self.log_prior[None, :]).astype(np.float32)

        # Pairwise residual log-odds lift over geometric mean of single symptoms
        self.llr_pair = {}
        for p, cnt in pair_cnt.items():
            if cnt < self.min_pair_cnt:
                continue
            s1, s2 = p
            base_p = np.clip(np.sqrt(p_s_smooth[s1] * p_s_smooth[s2]), 1e-6, 1.0 - 1e-6)
            p_p = (pair_m[p] + self.pair_prior_m * base_p) / (pair_w[p] + self.pair_prior_m)
            p_p = np.clip(p_p, 1e-6, 1.0 - 1e-6)
            self.llr_pair[p] = (np.log(p_p) - np.log(base_p)).astype(np.float32)
        return self

    def predict(self, data, user_ids):
        features = data['features']
        out = np.empty((len(user_ids), self.H), dtype=np.float32)
        for i, u in enumerate(user_ids):
            ss = tuple(sorted(features[u]))
            ns = len(ss)
            ws = self.idf[list(ss)]
            ws = (ws / ws.sum()) * (ns ** (1.0 - self.len_pow))
            score = self.log_prior + (ws[:, None] * self.llr_sym[list(ss)]).sum(axis=0)
            if ns >= 2 and self.pair_alpha > 0:
                p_lifts = []
                for a in range(ns):
                    for b in range(a + 1, ns):
                        v = self.llr_pair.get((ss[a], ss[b]))
                        if v is not None:
                            p_lifts.append(v)
                if p_lifts:
                    score = score + self.pair_alpha * (np.sum(p_lifts, axis=0) / np.sqrt(len(p_lifts)))
            out[i] = score
        return out


class HypergraphKernelPP:
    """Upgraded Multi-Scale P-S-H Hypergraph Kernel with Char+BGE+Func graphs & Degree-Adaptive cold bridging."""

    def __init__(
        self,
        idf_power=0.75,
        sem_alpha=0.26,
        func_alpha=0.20,
        cooc_alpha=0.10,
        scales=((1.5, 0.25), (3.0, 0.45), (6.0, 0.30)),
        prior_shrink=0.75,
        exact_boost=0.30,
    ):
        self.idf_power = idf_power
        self.sem_alpha = sem_alpha
        self.func_alpha = func_alpha
        self.cooc_alpha = cooc_alpha
        self.scales = scales
        self.prior_shrink = prior_shrink
        self.exact_boost = exact_boost

    def fit(self, data, tr_ids):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H
        self.idf, self.sym_df = _build_symptom_idf(features, tr_ids, S, power=self.idf_power)
        self.K_sem, self.K_cooc, self.K_func, _ = _build_all_ss_kernels(data, tr_ids)

        groups = defaultdict(list)
        pop_f1 = np.zeros(H, dtype=np.float64)
        tot_w = 0.0
        for u in tr_ids:
            st = tuple(sorted(features[u]))
            groups[st].append(u)
            hs = list(labels[u])
            wf1 = 2.0 / (5.0 + len(hs))
            pop_f1[hs] += wf1
            tot_w += wf1
        self.p_pop = pop_f1 / max(tot_w, 1e-12)

        uniq = sorted(groups.keys())
        n_u = len(uniq)
        self.uniq_map = {st: i for i, st in enumerate(uniq)}
        self.M_f1 = np.zeros((n_u, H), dtype=np.float64)
        self.W_f1 = np.zeros(n_u, dtype=np.float64)
        for i, st in enumerate(uniq):
            for u in groups[st]:
                hs = list(labels[u])
                wf1 = 2.0 / (5.0 + len(hs))
                self.M_f1[i, hs] += wf1
                self.W_f1[i] += wf1
        self.Phi_tr = self._encode_sets(uniq)
        return self

    def _encode_sets(self, sym_sets):
        n = len(sym_sets)
        raw = np.zeros((n, self.S), dtype=np.float64)
        for i, ss in enumerate(sym_sets):
            for s in ss:
                raw[i, s] = self.idf[s]
        # Degree-adaptive semantic boost for rare & cold symptoms
        deg_boost = 1.0 + 1.5 / (1.0 + np.log1p(self.sym_df))
        cold_mask = (self.sym_df == 0).astype(np.float64)
        raw_scaled = raw * deg_boost[None, :]
        has_cold = ((raw * cold_mask[None, :]).sum(axis=1, keepdims=True) > 0).astype(np.float64)
        a_sem = np.where(has_cold > 0, np.maximum(self.sem_alpha, 0.85), self.sem_alpha)
        phi = raw + a_sem * (raw_scaled @ self.K_sem) + self.func_alpha * (raw @ self.K_func) + self.cooc_alpha * (raw @ self.K_cooc)
        norms = np.linalg.norm(phi, axis=1, keepdims=True)
        return np.where(norms > 1e-12, phi / np.maximum(norms, 1e-12), 0.0)

    def predict(self, data, user_ids):
        features = data['features']
        q_sets = [tuple(sorted(features[u])) for u in user_ids]
        Phi_q = self._encode_sets(q_sets)
        sim = np.clip(Phi_q @ self.Phi_tr.T, 0.0, 1.0)
        exact_idx = np.array([self.uniq_map.get(st, -1) for st in q_sets], dtype=np.int64)
        out = np.zeros((len(user_ids), self.H), dtype=np.float64)
        for power, weight in self.scales:
            K = np.power(sim, power)
            if self.exact_boost > 0:
                ve = exact_idx >= 0
                K[ve, exact_idx[ve]] += self.exact_boost
            K[K < 1e-3] = 0.0
            num = K @ self.M_f1 + self.prior_shrink * self.p_pop[None, :]
            den = (K @ self.W_f1)[:, None] + self.prior_shrink
            out += weight * (num / den)
        return out.astype(np.float32)


class GraphDeconvRidgePP:
    """Upgraded Closed-Form F1-Weighted Multi-Scale Graph Ridge + Char/BGE + Pairs + GF-CF Low-Pass Herb Filter."""

    def __init__(
        self,
        l2_sym=10.0,
        l2_sym_sqrt=18.0,
        l2_ss=45.0,
        l2_bge=75.0,
        l2_char=55.0,
        l2_pair=35.0,
        l2_exact=35.0,
        min_pair_cnt=3,
        min_exact_cnt=3,
        gfcf_alpha=0.06,
        gfcf_rank=96,
        weight_mode='f1',
        use_transductive_ss=False,
        use_tcm_sym_syn=False,
    ):
        self.l2_sym = l2_sym
        self.l2_sym_sqrt = l2_sym_sqrt
        self.l2_ss = l2_ss
        self.l2_bge = l2_bge
        self.l2_char = l2_char
        self.l2_pair = l2_pair
        self.l2_exact = l2_exact
        self.min_pair_cnt = min_pair_cnt
        self.min_exact_cnt = min_exact_cnt
        self.gfcf_alpha = gfcf_alpha
        self.gfcf_rank = gfcf_rank
        self.weight_mode = weight_mode
        self.use_transductive_ss = use_transductive_ss
        self.use_tcm_sym_syn = use_tcm_sym_syn

    def fit(self, data, tr_ids):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H
        self.idf, self.sym_df = _build_symptom_idf(features, tr_ids, S, power=0.5)
        self.K_sem, self.K_cooc, self.K_func, self.sym_char = _build_all_ss_kernels(
            data, tr_ids, use_transductive_ss=self.use_transductive_ss, use_tcm_sym_syn=self.use_tcm_sym_syn
        )
        p_weights = None if self.weight_mode == 'f1' else make_prescription_weights(data, tr_ids, weight_mode=self.weight_mode)
        sb = data['sym_bge'].astype(np.float64)
        sb = sb - sb.mean(axis=0, keepdims=True)
        self.sym_bge_c = sb / np.maximum(np.linalg.norm(sb, axis=1, keepdims=True), 1e-8)

        pair_cnt, set_cnt = Counter(), Counter()
        for u in tr_ids:
            ss = tuple(sorted(features[u]))
            if len(ss) >= 2:
                set_cnt[ss] += 1
                for i in range(len(ss)):
                    for j in range(i + 1, len(ss)):
                        pair_cnt[(ss[i], ss[j])] += 1
        self.pair_vocab = {p: i for i, p in enumerate(sorted(p for p, c in pair_cnt.items() if c >= self.min_pair_cnt))}
        self.set_vocab = {st: i for i, st in enumerate(sorted(st for st, c in set_cnt.items() if c >= self.min_exact_cnt))}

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

        X, regs = self._build_features(uniq)
        A = (X * W_f1[:, None]).T @ X
        A[np.arange(A.shape[0]), np.arange(A.shape[0])] += regs
        c, low = cho_factor(A, lower=True, check_finite=False)
        self.W = cho_solve((c, low), X.T @ M_f1, check_finite=False).astype(np.float32)

        # GF-CF Ideal Low-Pass Spectral Herb Filter (top-k eigenvectors of normalized H-H co-occurrence)
        if self.gfcf_alpha > 0:
            G_h = np.zeros((H, H), dtype=np.float64)
            for u in tr_ids:
                hs = np.fromiter(labels[u], dtype=np.int64)
                wf1 = 2.0 / (5.0 + len(hs))
                G_h[np.ix_(hs, hs)] += wf1 / np.sqrt(max(len(hs), 1))
            np.fill_diagonal(G_h, 0.0)
            A_hn = _sym_norm(G_h)
            eigvals, eigvecs = np.linalg.eigh(A_hn)
            top = np.argsort(-eigvals)[:self.gfcf_rank]
            U = eigvecs[:, top]
            lam = np.maximum(eigvals[top], 0.0)
            self.U_lp = (U * np.sqrt(lam)[None, :]).astype(np.float32)
        else:
            self.U_lp = None
        return self

    def _build_features(self, sym_sets):
        n, S = len(sym_sets), self.S
        blocks, regs = [], []
        blocks.append(np.ones((n, 1), dtype=np.float64)); regs.append(np.array([1e-3]))

        X_raw = np.zeros((n, S), dtype=np.float64)
        lens = np.zeros((n, 1), dtype=np.float64)
        for i, ss in enumerate(sym_sets):
            lens[i, 0] = len(ss)
            for s in ss:
                X_raw[i, s] = self.idf[s]
        rsum = np.maximum(X_raw.sum(axis=1, keepdims=True), 1e-12)
        X_mean = X_raw / rsum
        X_sqrt = X_mean * np.sqrt(lens)
        blocks.append(X_mean); regs.append(np.full(S, self.l2_sym))
        blocks.append(X_sqrt); regs.append(np.full(S, self.l2_sym_sqrt))
        blocks.append(np.log1p(lens)); regs.append(np.array([5.0]))

        # Separated S-S cooc, func, and BGE+Char semantic blocks!
        blocks.append(X_mean @ (0.4 * self.K_sem + 0.35 * self.K_func + 0.25 * self.K_cooc))
        regs.append(np.full(S, self.l2_ss))

        blocks.append(X_mean @ self.sym_bge_c); regs.append(np.full(self.sym_bge_c.shape[1], self.l2_bge))
        blocks.append(X_mean @ self.sym_char); regs.append(np.full(self.sym_char.shape[1], self.l2_char))

        if self.pair_vocab:
            P = len(self.pair_vocab)
            Xp = np.zeros((n, P), dtype=np.float64)
            for i, ss in enumerate(sym_sets):
                ns = len(ss)
                if ns >= 2:
                    inv = 1.0 / np.sqrt(ns * (ns - 1) / 2.0)
                    for a in range(ns):
                        for b in range(a + 1, ns):
                            idx = self.pair_vocab.get((ss[a], ss[b]))
                            if idx is not None:
                                Xp[i, idx] = inv
            blocks.append(Xp); regs.append(np.full(P, self.l2_pair))

        if self.set_vocab:
            E = len(self.set_vocab)
            Xe = np.zeros((n, E), dtype=np.float64)
            for i, st in enumerate(sym_sets):
                idx = self.set_vocab.get(st)
                if idx is not None:
                    Xe[i, idx] = 1.0
            blocks.append(Xe); regs.append(np.full(E, self.l2_exact))

        return np.hstack(blocks), np.concatenate(regs)

    def predict(self, data, user_ids):
        features = data['features']
        q_sets = [tuple(sorted(features[u])) for u in user_ids]
        X, _ = self._build_features(q_sets)
        scores = (X @ self.W).astype(np.float32)
        if self.U_lp is not None:
            scores = scores + self.gfcf_alpha * ((scores @ self.U_lp) @ self.U_lp.T)
        return scores
