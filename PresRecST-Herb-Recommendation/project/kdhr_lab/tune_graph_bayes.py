"""Upgraded GraphBayes++: Bernoulli Log-Odds + Graph Redundancy Decorrelation + Hypergraph + H-H Smoothing."""
from collections import Counter, defaultdict
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import (
    compute_test_importance_weights,
    evaluate_score_matrix,
    format_report,
    load_competition_data,
    make_block_kfold_splits,
    make_kfold_splits,
)
from kdhr_lab.graph_builder import _offdiag_row_norm, _ppmi, _sym_norm, build_bge_knn_graph, build_char_tfidf_matrix
from kdhr_lab.tcm_kg import build_tcm_knowledge_graph

_GB_STATIC_CACHE = {}


def _get_gb_static_sem(data, use_tcm_sym_syn=False, syn_beta=0.45):
    key = (len(data['symptoms']), len(data['herbs']), bool(use_tcm_sym_syn), round(float(syn_beta), 3))
    if key not in _GB_STATIC_CACHE:
        sym_char = build_char_tfidf_matrix(data['symptoms'])
        K_sem = _offdiag_row_norm(
            build_bge_knn_graph(data['sym_bge'], top_k=12, min_sim=0.52, power=2.2, char_vecs=sym_char, char_weight=0.25)
        ).astype(np.float64)
        if use_tcm_sym_syn and syn_beta > 0.0:
            kg = build_tcm_knowledge_graph(data['herbs'], data['symptoms'], data['herb_bge'])
            A_syn = kg['A_ss_syn_off'].astype(np.float64)
            has_syn = (A_syn.sum(axis=1, keepdims=True) > 1e-6)
            K_sem = np.where(has_syn, (1.0 - syn_beta) * K_sem + syn_beta * A_syn, K_sem)
        _GB_STATIC_CACHE[key] = K_sem
    return _GB_STATIC_CACHE[key]


class GraphBayesPP:
    """Closed-form Multi-View Graph-Smoothed F1-Optimal Bayesian Log-Odds Model."""

    def __init__(
        self,
        use_bernoulli_odds=True,
        prior_m=1.4,
        pair_prior_m=1.2,
        exact_prior_m=1.8,
        pair_alpha=0.50,
        exact_alpha=0.0,
        len_pow=0.60,
        idf_power=0.35,
        sym_attr_pow=0.35,
        sem_w=0.35,
        func_w=0.35,
        cooc_w=0.20,
        hg_w=0.10,
        deg_kappa=2.2,
        deg_exp=1.4,
        hh_alpha=0.0,
        decorr_eta=0.0,
        decorr_beta=0.5,
        min_pair_cnt=3,
        min_exact_cnt=3,
        bge_temp=0.0,
        imp_weight_power=0.0,
        use_transductive_ss=False,
        use_tcm_sym_syn=False,
        syn_beta=0.45,
        exact1_alpha=0.0,
        exact1_m=5.0,
        spike_debias=0.0,
    ):
        self.use_bernoulli_odds = use_bernoulli_odds
        self.prior_m = prior_m
        self.pair_prior_m = pair_prior_m
        self.exact_prior_m = exact_prior_m
        self.pair_alpha = pair_alpha
        self.exact_alpha = exact_alpha
        self.len_pow = len_pow
        self.idf_power = idf_power
        self.sym_attr_pow = sym_attr_pow
        self.sem_w = sem_w
        self.func_w = func_w
        self.cooc_w = cooc_w
        self.hg_w = hg_w
        self.deg_kappa = deg_kappa
        self.deg_exp = deg_exp
        self.hh_alpha = hh_alpha
        self.decorr_eta = decorr_eta
        self.decorr_beta = decorr_beta
        self.min_pair_cnt = min_pair_cnt
        self.min_exact_cnt = min_exact_cnt
        self.bge_temp = bge_temp
        self.imp_weight_power = imp_weight_power
        self.use_transductive_ss = use_transductive_ss
        self.use_tcm_sym_syn = use_tcm_sym_syn
        self.syn_beta = syn_beta
        self.exact1_alpha = exact1_alpha
        self.exact1_m = exact1_m
        self.spike_debias = spike_debias

    @staticmethod
    def _to_odds(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    @staticmethod
    def _to_log(p):
        return np.log(np.clip(p, 1e-6, 1.0 - 1e-6))

    def fit(self, data, tr_ids, sample_weights=None):
        features, labels = data['features'], data['labels']
        S, H = data['num_symptoms'], data['num_herbs']
        self.S, self.H = S, H

        # Symptom DF & IDF
        df = np.zeros(S, dtype=np.float64)
        for u in tr_ids:
            for s in features[u]:
                df[s] += 1.0
        self.sym_df = df
        self.idf = np.power(np.log((len(tr_ids) + 1.0) / (df + 1.0)) + 1.0, self.idf_power)

        # Build multi-view S-S & H-H graphs strictly on tr_ids (transductive S-S uses unlabeled symptom lists only)
        K_sem = _get_gb_static_sem(data, use_tcm_sym_syn=self.use_tcm_sym_syn, syn_beta=self.syn_beta)

        # Optional per-(block-bin, herb) eponymous-chapter outlier spike de-biasing (strictly on tr_ids!)
        herb_bin_mult = None
        if self.spike_debias > 0.0:
            nb = 27
            hb = np.zeros((H, nb), dtype=np.float64)
            active_bins = set()
            for u in tr_ids:
                b_i = min(int(u) // 1000, nb - 1)
                active_bins.add(b_i)
                for h in labels[u]:
                    hb[h, b_i] += 1.0
            ab = sorted(active_bins)
            if len(ab) >= 5:
                med = np.median(hb[:, ab], axis=1, keepdims=True)
                rat = np.where(hb > np.maximum(2.0 * med, 8.0), (med * 1.5) / np.maximum(hb, 1.0), 1.0)
                herb_bin_mult = 1.0 - self.spike_debias * (1.0 - rat)

        W_sh = np.zeros((S, H), dtype=np.float64)
        W_ss = np.zeros((S, S), dtype=np.float64)
        W_hh = np.zeros((H, H), dtype=np.float64)

        pop_f1 = np.zeros(H, dtype=np.float64)
        tot_w = 0.0
        sym_m = np.zeros((S, H), dtype=np.float64)
        sym_w = np.zeros(S, dtype=np.float64)
        s1_m = np.zeros((S, H), dtype=np.float64) if self.exact1_alpha > 0.0 else None
        s1_w = np.zeros(S, dtype=np.float64) if self.exact1_alpha > 0.0 else None
        pair_m = defaultdict(lambda: np.zeros(H, dtype=np.float64))
        pair_w = defaultdict(float)
        pair_cnt = Counter()
        set_m = defaultdict(lambda: np.zeros(H, dtype=np.float64))
        set_w = defaultdict(float)
        set_cnt = Counter()

        for u in tr_ids:
            ss = tuple(sorted(features[u]))
            hs = list(labels[u])
            ns, nh = len(ss), len(hs)
            imp = 1.0 if (sample_weights is None or self.imp_weight_power == 0.0) else (sample_weights[u] ** self.imp_weight_power)
            wf1 = imp * (2.0 / (5.0 + nh))
            if herb_bin_mult is not None:
                b_i = min(int(u) // 1000, 26)
                w_vec = wf1 * herb_bin_mult[hs, b_i]
            else:
                w_vec = wf1
            pop_f1[hs] += w_vec
            tot_w += wf1
            if ns == 1 and s1_m is not None:
                s1_m[ss[0], hs] += w_vec
                s1_w[ss[0]] += wf1
            w_scale = 1.0 / (ns ** self.sym_attr_pow)
            for s in ss:
                sym_m[s, hs] += w_vec * w_scale
                sym_w[s] += wf1 * w_scale
                W_sh[s, hs] += wf1 / np.sqrt(ns)
            if ns >= 2:
                set_cnt[ss] += 1
                set_m[ss][hs] += w_vec
                set_w[ss] += wf1
                w_ss = 1.0 / (ns - 1.0)
                for i in range(ns):
                    for j in range(i + 1, ns):
                        p = (ss[i], ss[j])
                        pair_cnt[p] += 1
                        pair_m[p][hs] += w_vec
                        pair_w[p] += wf1
                        if not self.use_transductive_ss:
                            W_ss[ss[i], ss[j]] += w_ss
                            W_ss[ss[j], ss[i]] += w_ss
            if self.hh_alpha > 0 and nh >= 2:
                hs_arr = np.asarray(hs, dtype=np.int64)
                W_hh[np.ix_(hs_arr, hs_arr)] += wf1 / np.sqrt(nh - 1.0)

        if self.use_transductive_ss:
            for ss_u in features.values():
                ns_u = len(ss_u)
                if ns_u >= 2:
                    w_ss = 1.0 / (ns_u - 1.0)
                    for i in range(ns_u):
                        si = ss_u[i]
                        for j in range(i + 1, ns_u):
                            sj = ss_u[j]
                            W_ss[si, sj] += w_ss
                            W_ss[sj, si] += w_ss

        K_cooc = _offdiag_row_norm(_sym_norm(_ppmi(W_ss, cds=0.75) + 0.3 * np.log1p(W_ss))).astype(np.float64)

        # Functional S-H-S similarity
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

        # Hypergraph S-E-S (unique multi-symptom hyperedge co-membership)
        W_hg = np.zeros((S, S), dtype=np.float64)
        if self.use_transductive_ss:
            all_sc = Counter(tuple(sorted(v)) for v in features.values() if len(v) >= 2)
            for st, cnt in all_sc.items():
                ns = len(st)
                val = np.log1p(cnt * 0.6) / ns
                for i in range(ns):
                    for j in range(i + 1, ns):
                        W_hg[st[i], st[j]] += val
                        W_hg[st[j], st[i]] += val
        else:
            for st, w_st in set_w.items():
                ns = len(st)
                if ns >= 2:
                    val = np.log1p(w_st * 3.0) / ns
                    for i in range(ns):
                        for j in range(i + 1, ns):
                            W_hg[st[i], st[j]] += val
                            W_hg[st[j], st[i]] += val
        K_hg = _offdiag_row_norm(W_hg).astype(np.float64)

        # Redundancy similarity matrix for decorrelating co-occurring symptoms in a query
        # Combine functional similarity + cosine BGE similarity + normalized co-occurrence!
        bge_sim = np.clip(data['sym_bge'].astype(np.float64) @ data['sym_bge'].astype(np.float64).T, 0.0, 1.0)
        cooc_sim = _sym_norm(W_ss)
        self.S_redund = np.clip(0.45 * np.clip(fsim, 0.0, 1.0) + 0.35 * cooc_sim + 0.20 * np.maximum(bge_sim - 0.55, 0.0) / 0.45, 0.0, 1.0)
        np.fill_diagonal(self.S_redund, 0.0)

        p_pop = np.clip((pop_f1 + 1e-4) / (tot_w + 1e-4 * H), 1e-6, 1.0 - 1e-6)
        fn = self._to_odds if self.use_bernoulli_odds else self._to_log
        self.base_prior = fn(p_pop)

        p_s = (sym_m + self.prior_m * p_pop[None, :]) / (sym_w[:, None] + self.prior_m)
        K_mix = self.sem_w * K_sem + self.func_w * K_func + self.cooc_w * K_cooc + self.hg_w * K_hg
        cold = (self.sym_df == 0)
        K_eff = K_mix.copy()
        K_eff[cold] = K_sem[cold]
        rs = K_eff.sum(axis=1, keepdims=True)
        K_eff = np.where(rs > 1e-12, K_eff / np.maximum(rs, 1e-12), 0.0)

        p_nbr = K_eff @ p_s
        lam = self.deg_kappa / (self.deg_kappa + np.power(np.log1p(self.sym_df), self.deg_exp))
        lam[cold] = 1.0
        p_s_smooth = (1.0 - lam[:, None]) * p_s + lam[:, None] * p_nbr

        if self.hh_alpha > 0:
            np.fill_diagonal(W_hh, 0.0)
            A_hh = _offdiag_row_norm(_sym_norm(_ppmi(W_hh, cds=0.75) + 0.2 * np.log1p(W_hh))).astype(np.float64)
            p_s_smooth = (1.0 - self.hh_alpha) * p_s_smooth + self.hh_alpha * (p_s_smooth @ A_hh)

        p_s_smooth = np.clip(p_s_smooth, 1e-6, 1.0 - 1e-6)
        self.p_s_smooth = p_s_smooth
        self.llr_sym = (fn(p_s_smooth) - self.base_prior[None, :]).astype(np.float32)

        # Exact single-symptom Empirical Bayes residual lift (prevents multi-symptom EM skew on |S|=1 queries!)
        self.llr_exact1 = None
        self.s1_has = None
        if self.exact1_alpha > 0.0 and s1_m is not None:
            p_1 = np.clip((s1_m + self.exact1_m * p_s_smooth) / (s1_w[:, None] + self.exact1_m), 1e-6, 1.0 - 1e-6)
            self.llr_exact1 = (fn(p_1) - fn(p_s_smooth)).astype(np.float32)
            self.s1_has = (s1_w > 0.0)

        # Pairwise residual lift
        self.llr_pair = {}
        if self.pair_alpha > 0:
            for p, cnt in pair_cnt.items():
                if cnt < self.min_pair_cnt:
                    continue
                s1, s2 = p
                # Geometric mean in probability or avg in odds
                base_p = np.clip(np.sqrt(p_s_smooth[s1] * p_s_smooth[s2]), 1e-6, 1.0 - 1e-6)
                p_p = (pair_m[p] + self.pair_prior_m * base_p) / (pair_w[p] + self.pair_prior_m)
                self.llr_pair[p] = (fn(p_p) - fn(base_p)).astype(np.float32)

        # Exact multi-symptom set residual lift
        self.llr_exact = {}
        if self.exact_alpha > 0:
            for st, cnt in set_cnt.items():
                if cnt < self.min_exact_cnt:
                    continue
                # Base prediction for this exact set (before exact residual)
                base_logit = self._predict_base_set(st)
                if self.use_bernoulli_odds:
                    base_p = 1.0 / (1.0 + np.exp(-np.clip(base_logit, -30, 30)))
                else:
                    base_p = np.clip(np.exp(np.clip(base_logit, -30, 0)), 1e-6, 1.0 - 1e-6)
                p_e = (set_m[st] + self.exact_prior_m * base_p) / (set_w[st] + self.exact_prior_m)
                self.llr_exact[st] = (fn(p_e) - fn(base_p)).astype(np.float32)

        return self

    def _predict_base_set(self, ss):
        ns = len(ss)
        idx = list(ss)
        ws = self.idf[idx].copy()
        if ns >= 2 and self.decorr_eta > 0:
            sub_sim = self.S_redund[np.ix_(idx, idx)]
            red = sub_sim.sum(axis=1)
            ws = ws / np.power(1.0 + self.decorr_eta * red, self.decorr_beta)
        ws = (ws / ws.sum()) * (ns ** (1.0 - self.len_pow))
        score = self.base_prior + (ws[:, None] * self.llr_sym[idx]).sum(axis=0)
        if ns >= 2 and self.pair_alpha > 0:
            p_lifts = []
            for a in range(ns):
                for b in range(a + 1, ns):
                    v = self.llr_pair.get((ss[a], ss[b]))
                    if v is not None:
                        p_lifts.append(v)
            if p_lifts:
                score = score + self.pair_alpha * (np.sum(p_lifts, axis=0) / np.sqrt(len(p_lifts)))
        return score

    def predict(self, data, user_ids):
        features = data['features']
        out = np.empty((len(user_ids), self.H), dtype=np.float32)
        for i, u in enumerate(user_ids):
            ss = tuple(sorted(features[u]))
            score = self._predict_base_set(ss)
            if len(ss) == 1 and self.exact1_alpha > 0.0 and self.llr_exact1 is not None and self.s1_has[ss[0]]:
                score = score + self.exact1_alpha * self.llr_exact1[ss[0]]
            elif self.exact_alpha > 0 and len(ss) >= 2:
                v_e = self.llr_exact.get(ss)
                if v_e is not None:
                    score = score + self.exact_alpha * v_e
            out[i] = score
        return out


def eval_gb(name, data, splits, tw, **kwargs):
    t0 = time.time()
    uid2idx = {u: i for i, u in enumerate(data['train_ids'])}
    oof = np.zeros((len(data['train_ids']), data['num_herbs']), dtype=np.float32)
    slice_tot = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
    for tr_ids, va_ids in splits:
        m = GraphBayesPP(**kwargs).fit(data, tr_ids, sample_weights=tw)
        sc = m.predict(data, va_ids)
        oof[[uid2idx[u] for u in va_ids]] = sc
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
    return oof, rep


def main():
    data = load_competition_data()
    splits = make_block_kfold_splits(data['train_ids'], 5)
    tw = compute_test_importance_weights(data)
    cd = Path('kdhr_lab/cache_block')

    print('=== GraphBayes++ Controlled Ablations on Block 5-Fold CV (+ TW) ===', flush=True)
    eval_gb('GB0_Multinomial_Base', data, splits, tw, use_bernoulli_odds=False)
    eval_gb('GB1_Bernoulli_LogOdds', data, splits, tw, use_bernoulli_odds=True)
    eval_gb('GB2_Bern_Decorr(1.0)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.0, decorr_beta=0.6)
    eval_gb('GB3_Bern_Decorr(2.0)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=2.0, decorr_beta=0.7)
    eval_gb('GB4_Bern_LenPow(0.45)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45)
    eval_gb('GB5_Bern_LenPow(0.30)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.30)
    eval_gb('GB6_Bern_PairA(0.75)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45, pair_alpha=0.75)
    eval_gb('GB7_Bern_ExactA(0.45)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45, pair_alpha=0.75, exact_alpha=0.45)
    eval_gb('GB8_Bern_HH(0.06)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45, pair_alpha=0.75, exact_alpha=0.45, hh_alpha=0.06)
    eval_gb('GB9_Bern_DegKappa(1.2)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45, pair_alpha=0.75, exact_alpha=0.45, deg_kappa=1.2, prior_m=1.0)
    eval_gb('GB10_Bern_ImpShift(0.3)', data, splits, tw, use_bernoulli_odds=True, decorr_eta=1.5, decorr_beta=0.6, len_pow=0.45, pair_alpha=0.75, exact_alpha=0.45, deg_kappa=1.2, prior_m=1.0, imp_weight_power=0.30)


if __name__ == '__main__':
    main()
