"""KDHR-HyperDCN: Prescription-Symptom-Herb Hypergraph GNN + Degree-Adaptive Graph Gating + BGE-FM Synergy + DCN-v2."""
from dataclasses import dataclass
import copy
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from kdhr_lab.cv_utils import evaluate_score_matrix, format_report
from kdhr_lab.graph_builder import (
    build_fold_graphs,
    build_unique_symptom_dataset,
    pad_symptom_lists,
)
from kdhr_lab.kdhr_max import _build_pair_and_exact_vocabs, _center_norm, _encode_pairs_and_exacts


@dataclass
class HyperDCNConfig:
    dim: int = 160
    n_cross_layers: int = 2
    n_hyper_layers: int = 2
    use_degree_gate: bool = True
    use_hypergraph: bool = True
    use_dcn: bool = True
    use_bge_fm: bool = True
    use_pair_emb: bool = True
    use_exact_emb: bool = True
    min_pair_cnt: int = 3
    min_exact_cnt: int = 3
    use_hh_refine: bool = True
    dropout: float = 0.25
    cold_id_dropout: float = 0.15
    loss_type: str = 'f1_hybrid'   # 'f1_ce', 'f1_bce', 'f1_hybrid', 'f1_asl_hybrid'
    bce_weight: float = 0.25
    asl_gamma_neg: float = 2.0
    label_smooth: float = 0.0
    refine_tau: float = 1.5
    lr_full: float = 1.6e-2
    lr_deep: float = 4e-3
    wd_full: float = 2.0e-2
    wd_bge: float = 3.0e-2
    wd_pair: float = 5.5e-2
    wd_exact: float = 6.5e-2
    wd_deep: float = 2.0e-3
    epochs: int = 32
    batch_size: int = 384
    eval_every: int = 4
    use_ema: bool = True
    ema_decay: float = 0.90
    len_norm_init: float = 0.65
    imp_weight_power: float = 0.0


def build_hypergraph_operators(data, tr_ids, use_transductive_ss=False):
    """Build normalized Prescription-Symptom-Herb Hypergraph incidence operators strictly on tr_ids.
    Hyperedges = unique training symptom sets weighted by total F1 prescription mass W_e.
    Computes exact 2-step hypergraph propagation matrices:
      H_ss_hg: S -> Hyperedge -> S (normalized, off-diagonal) capturing multi-symptom formula clusters
      H_sh_hg: S -> Hyperedge -> H (normalized) capturing exact multi-symptom prescription attribution
      H_hh_hg: H -> Hyperedge -> H (normalized, off-diagonal) capturing co-prescription formula cliques
    """
    features, labels = data['features'], data['labels']
    S, H = data['num_symptoms'], data['num_herbs']
    from collections import defaultdict
    groups = defaultdict(list)
    for u in tr_ids:
        groups[tuple(sorted(features[u]))].append(u)
    uniq = sorted(groups.keys())
    E = len(uniq)

    # Build sparse-like dense matrices [S, E] and [H, E] (E ~ 3500 -> tiny: 390*3500 = 1.3M floats!)
    H_se = np.zeros((S, E), dtype=np.float32)
    H_he = np.zeros((H, E), dtype=np.float32)
    w_e = np.zeros(E, dtype=np.float32)

    for e, st in enumerate(uniq):
        tot_w = 0.0
        for u in groups[st]:
            hs = list(labels[u])
            wf1 = 2.0 / (5.0 + len(hs))
            tot_w += wf1
            H_he[hs, e] += wf1
        # Log-dampened hyperedge weight so super-frequent single symptoms don't overwhelm multi-sym hyperedges
        w_e[e] = np.log1p(tot_w * 3.0)
        H_se[list(st), e] = 1.0 / np.sqrt(len(st))
        if tot_w > 1e-8:
            H_he[:, e] /= tot_w  # conditional herb probability inside hyperedge e

    # Hypergraph Laplacian propagation: D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}
    # For S->E->S (multi-symptom hyperedges only contribute off-diagonal!)
    if use_transductive_ss:
        # Unsupervised transductive S-E-S hypergraph over ALL unlabeled user_features.csv (ZERO labels!)
        all_cnt = defaultdict(int)
        for ss in features.values():
            st = tuple(sorted(ss))
            if len(st) >= 2:
                all_cnt[st] += 1
        M_ss = np.zeros((S, S), dtype=np.float32)
        for st, cnt in all_cnt.items():
            ns = len(st)
            val = float(np.log1p(cnt) / ns)
            for i in range(ns):
                for j in range(i + 1, ns):
                    M_ss[st[i], st[j]] += val
                    M_ss[st[j], st[i]] += val
        np.fill_diagonal(M_ss, 0.0)
        rs = M_ss.sum(axis=1, keepdims=True)
        H_ss_hg = np.where(rs > 1e-8, M_ss / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
    else:
        d_es = np.maximum(H_se.sum(axis=0), 1e-8)
        H_se_w = H_se * (w_e / d_es)[None, :]
        M_ss = H_se_w @ H_se.T
        np.fill_diagonal(M_ss, 0.0)
        rs = M_ss.sum(axis=1, keepdims=True)
        H_ss_hg = np.where(rs > 1e-8, M_ss / np.maximum(rs, 1e-8), 0.0).astype(np.float32)

    d_es = np.maximum(H_se.sum(axis=0), 1e-8)
    H_se_w = H_se * (w_e / d_es)[None, :]

    # For S->E->H (hypergraph bipartite operator)
    M_sh = H_se_w @ H_he.T
    rs2 = np.sqrt(np.maximum(M_sh.sum(axis=1, keepdims=True), 1e-8))
    cs2 = np.sqrt(np.maximum(M_sh.sum(axis=0, keepdims=True), 1e-8))
    H_sh_hg = (M_sh / (rs2 * cs2)).astype(np.float32)

    # For H->E->H (herb clique operator across unique syndrome hyperedges)
    d_eh = np.maximum(H_he.sum(axis=0), 1e-8)
    H_he_w = H_he * (w_e / d_eh)[None, :]
    M_hh = H_he_w @ H_he.T
    np.fill_diagonal(M_hh, 0.0)
    # Keep top-30 per herb to prevent over-smoothing
    H_hh_top = np.zeros_like(M_hh)
    for i in range(H):
        row = M_hh[i]
        idx = np.argpartition(-row, min(30, H - 1))[:30]
        keep = row[idx] > 0
        H_hh_top[i, idx[keep]] = row[idx[keep]]
    rh = H_hh_top.sum(axis=1, keepdims=True)
    H_hh_hg = np.where(rh > 1e-8, H_hh_top / np.maximum(rh, 1e-8), 0.0).astype(np.float32)

    return {
        'H_ss_hg': torch.from_numpy(H_ss_hg),
        'H_sh_hg': torch.from_numpy(H_sh_hg),
        'H_hh_hg': torch.from_numpy(H_hh_hg),
    }


class CrossLayerV2(nn.Module):
    """Low-rank DCN-v2 cross layer: x_{l+1} = x_0 * (U (V^T x_l) + b) + x_l."""

    def __init__(self, d, rank=48, dropout=0.2):
        super().__init__()
        self.v = nn.Linear(d, rank, bias=False)
        self.u = nn.Linear(rank, d, bias=True)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.u.weight, std=0.02)
        nn.init.zeros_(self.u.bias)

    def forward(self, x0, xl):
        cross = x0 * self.u(self.drop(F.gelu(self.v(xl))))
        return self.norm(xl + cross)


class KDHRHyperDCN(nn.Module):
    def __init__(self, sym_bge, herb_bge, graphs, hg_ops, cfg: HyperDCNConfig, n_pairs=0, n_exacts=0):
        super().__init__()
        S, bge_d = sym_bge.shape
        H = herb_bge.shape[0]
        d = cfg.dim
        self.cfg = cfg
        self.S, self.H, self.d = S, H, d

        sym_bge_c = _center_norm(sym_bge)
        herb_bge_c = _center_norm(herb_bge)

        for k in [
            'A_sh', 'A_ss_cooc_off', 'A_ss_func_off', 'A_ss_sem_off', 'A_sh_2hop_off',
            'A_hh_cooc_off', 'A_hh_sem_off', 'P_hh_refine',
            'sym_char', 'herb_char', 'sym_idf', 'sym_seen', 'herb_seen',
        ]:
            self.register_buffer(k, graphs[k])
        for k, v in hg_ops.items():
            self.register_buffer(k, v)
        self.register_buffer('sym_bge', sym_bge_c)
        self.register_buffer('herb_bge', herb_bge_c)
        log_df = torch.log1p(torch.from_numpy(graphs['sym_df'].astype(np.float32)))
        self.register_buffer('sym_log_df', log_df)

        # Pooling controls + per-symptom specificity
        self.len_pow_raw = nn.Parameter(torch.tensor(math.log(cfg.len_norm_init / (1.0 - cfg.len_norm_init))))
        self.idf_pow_raw = nn.Parameter(torch.tensor(0.5))
        self.sym_spec = nn.Parameter(torch.zeros(S))

        # Degree-adaptive graph smoothing gate: rare symptoms lean much more on S-S & Hypergraph neighbors!
        if cfg.use_degree_gate:
            self.deg_gate_a = nn.Parameter(torch.tensor(0.8))
            self.deg_gate_b = nn.Parameter(torch.tensor(0.35))
        else:
            self.register_parameter('deg_gate_a', None)

        # === PATH 1: Degree-Adaptive Multi-View + Hypergraph Full-Rank Log-Odds ===
        self.W_full = nn.Parameter(torch.zeros(S, H))
        self.beta_ss_cooc = nn.Parameter(torch.tensor(0.15))
        self.beta_ss_func = nn.Parameter(torch.tensor(0.18))
        self.beta_ss_sem = nn.Parameter(torch.tensor(0.22))
        self.beta_sh_2hop = nn.Parameter(torch.tensor(0.12))
        self.beta_ss_hg = nn.Parameter(torch.tensor(0.18))
        self.beta_hh_cooc = nn.Parameter(torch.tensor(0.08))
        self.beta_hh_hg = nn.Parameter(torch.tensor(0.08))
        self.beta_hh_sem = nn.Parameter(torch.tensor(0.04))
        self.full_len_weight = nn.Parameter(torch.zeros(1, H))

        # Direct BGE + Char + Hadamard BGE-FM Synergy!
        self.W_bge_sym = nn.Parameter(torch.zeros(bge_d, H))
        self.W_char_sym = nn.Parameter(torch.zeros(graphs['sym_char'].shape[1], H))
        if cfg.use_bge_fm:
            self.W_bge_fm = nn.Parameter(torch.zeros(bge_d, H))
        else:
            self.register_parameter('W_bge_fm', None)

        # Sparse Pairwise & Exact Multi-Symptom Residuals
        self.pair_emb = nn.Embedding(n_pairs + 1, H, padding_idx=0) if (cfg.use_pair_emb and n_pairs > 0) else None
        if self.pair_emb is not None:
            nn.init.zeros_(self.pair_emb.weight)
        self.exact_emb = nn.Embedding(n_exacts + 1, H, padding_idx=0) if (cfg.use_exact_emb and n_exacts > 0) else None
        if self.exact_emb is not None:
            nn.init.zeros_(self.exact_emb.weight)

        # === PATH 2: Deep Prescription Hypergraph + DCN-v2 High-Order Synergy Encoder ===
        if cfg.use_dcn:
            self.sym_node_emb = nn.Embedding(S, d)
            self.herb_node_emb = nn.Embedding(H, d)
            nn.init.normal_(self.sym_node_emb.weight, std=0.18)
            nn.init.normal_(self.herb_node_emb.weight, std=0.18)
            self.sym_bge_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.herb_bge_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.hg_s_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.4]))
            self.hg_h_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.4]))
            self.cross_layers = nn.ModuleList([CrossLayerV2(d, rank=48, dropout=cfg.dropout) for _ in range(cfg.n_cross_layers)])
            self.deep_mlp = nn.Sequential(
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(2 * d, d),
            )
            self.dcn_scale = nn.Parameter(torch.tensor(math.log(1.5 / math.sqrt(d))))

        prior = graphs['herb_log_prior']
        self.herb_bias = nn.Parameter(0.35 * (prior - prior.mean()))
        self.hh_refine_gamma = nn.Parameter(torch.tensor(0.08)) if cfg.use_hh_refine else None
        self.drop = nn.Dropout(cfg.dropout)

    def _pool_weights(self, symptoms_pad):
        valid = symptoms_pad.ne(0)
        idf_pad = F.pad(self.sym_idf, (1, 0), value=0.0)
        idf = idf_pad[symptoms_pad]
        spec_pad = F.pad(self.sym_spec.clamp(-2.0, 2.0), (1, 0), value=0.0)
        w = torch.pow(idf.clamp_min(1e-4), self.idf_pow_raw.clamp(0.0, 2.0)) * torch.exp(spec_pad[symptoms_pad])
        w = w * valid.to(idf.dtype)
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        lens = valid.sum(dim=1, keepdim=True).to(idf.dtype).clamp_min(1.0)
        rho = torch.sigmoid(self.len_pow_raw)
        w_mean = w / w_sum
        w_norm = w_mean * torch.pow(lens, 1.0 - rho)
        return w_norm, w_mean, valid, lens

    def encode_hypergraph_nodes(self):
        s_id = self.sym_node_emb.weight * self.sym_seen.unsqueeze(-1)
        h_id = self.herb_node_emb.weight * self.herb_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=s_id.device) >= self.cfg.cold_id_dropout).to(s_id.dtype)
            s_id = s_id * keep
        s_sem = self.sym_bge_proj(self.sym_bge)
        h_sem = self.herb_bge_proj(self.herb_bge)
        x_s = self.drop(s_id + s_sem)
        x_h = self.drop(h_id + h_sem)

        # Hypergraph S-E-H bipartite propagation
        H_sh = self.H_sh_hg if self.cfg.use_hypergraph else self.A_sh
        H_hs = H_sh.T
        s1 = H_sh @ x_h
        h1 = H_hs @ x_s
        s2 = H_sh @ h1 + self.H_ss_hg @ x_s
        h2 = H_hs @ s1 + self.H_hh_hg @ x_h
        ws = F.softmax(self.hg_s_alpha, dim=0)
        wh = F.softmax(self.hg_h_alpha, dim=0)
        z_s = ws[0] * x_s + ws[1] * s1 + ws[2] * s2
        z_h = wh[0] * x_h + wh[1] * h1 + wh[2] * h2
        # Unseen symptoms propagate through semantic S-S graph
        s_cold = (1.0 - self.sym_seen).unsqueeze(-1)
        z_s = (1.0 - s_cold) * z_s + s_cold * (0.5 * s_sem + 0.5 * (self.A_ss_sem_off @ z_s))
        return z_s, z_h

    def forward(self, symptoms_pad, pair_pad=None, exact_ids=None):
        max_l = int(symptoms_pad.ne(0).sum(dim=1).max().item())
        symptoms_pad = symptoms_pad[:, :max(max_l, 1)]
        w_norm, w_mean, valid, lens = self._pool_weights(symptoms_pad)
        B = symptoms_pad.shape[0]
        logits = self.herb_bias.unsqueeze(0).expand(B, -1).clone()

        X_sym = logits.new_zeros((B, self.S + 1))
        X_sym.scatter_add_(1, symptoms_pad, w_norm)
        X_sym = X_sym[:, 1:]
        X_mean = logits.new_zeros((B, self.S + 1))
        X_mean.scatter_add_(1, symptoms_pad, w_mean)
        X_mean = X_mean[:, 1:]

        # --- Path 1: Degree-Adaptive Multi-View + Hypergraph Full-Rank Log-Odds ---
        W_seen = self.W_full * self.sym_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=W_seen.device) >= self.cfg.cold_id_dropout).to(W_seen.dtype)
            W_seen = W_seen * keep

        b_cooc = self.beta_ss_cooc.clamp(-0.1, 1.5)
        b_func = self.beta_ss_func.clamp(-0.1, 1.5)
        b_sem = self.beta_ss_sem.clamp(0.0, 1.5)
        b_sh2 = self.beta_sh_2hop.clamp(-0.1, 1.5)
        b_hg = self.beta_ss_hg.clamp(-0.1, 1.5) if self.cfg.use_hypergraph else 0.0

        A_ss_mix = (
            b_cooc * self.A_ss_cooc_off
            + b_func * self.A_ss_func_off
            + b_sem * self.A_ss_sem_off
            + b_sh2 * self.A_sh_2hop_off
            + b_hg * self.H_ss_hg
        )
        if self.deg_gate_a is not None:
            # Rare symptoms get higher smoothing gain; high-df symptoms stay crisp!
            deg_gain = 2.0 * torch.sigmoid(self.deg_gate_a - self.deg_gate_b.clamp(0.0, 2.0) * self.sym_log_df)
            A_ss_mix = A_ss_mix * deg_gain.unsqueeze(-1)
        cold_boost = (1.0 - self.sym_seen).unsqueeze(-1)
        A_ss_mix = (1.0 - cold_boost) * A_ss_mix + cold_boost * self.A_ss_sem_off

        X_prop = X_sym + X_sym @ A_ss_mix
        h_full = X_prop @ W_seen

        b_hhc = self.beta_hh_cooc.clamp(-0.2, 1.0)
        b_hhh = self.beta_hh_hg.clamp(-0.2, 1.0) if self.cfg.use_hypergraph else 0.0
        b_hhs = self.beta_hh_sem.clamp(-0.2, 1.0)
        A_hh_mix = b_hhc * self.A_hh_cooc_off + b_hhh * self.H_hh_hg + b_hhs * self.A_hh_sem_off
        h_full = h_full + h_full @ A_hh_mix
        logits = logits + h_full + torch.log1p(lens) * self.full_len_weight

        # Direct BGE + Char + Hadamard Pairwise BGE-FM Synergy!
        q_bge = X_mean @ self.sym_bge
        logits = logits + q_bge @ self.W_bge_sym + (X_mean @ self.sym_char) @ self.W_char_sym
        if self.W_bge_fm is not None:
            # Pairwise BGE elementwise interaction: 0.5 * ((sum w_i b_i)^2 - sum (w_i b_i)^2) -> zero for 1-sym!
            bge_pad = F.pad(self.sym_bge, (0, 0, 1, 0))
            bge_seq = bge_pad[symptoms_pad] * w_mean.unsqueeze(-1)
            bge_fm = 0.5 * (bge_seq.sum(dim=1).pow(2) - bge_seq.pow(2).sum(dim=1))
            logits = logits + bge_fm @ self.W_bge_fm

        # Pairwise & Exact multi-symptom residuals
        if self.pair_emb is not None and pair_pad is not None:
            p_cnt = pair_pad.ne(0).sum(dim=1, keepdim=True).to(logits.dtype).clamp_min(1.0)
            logits = logits + self.pair_emb(pair_pad).sum(dim=1) / torch.sqrt(p_cnt)
        if self.exact_emb is not None and exact_ids is not None:
            logits = logits + self.exact_emb(exact_ids)

        # --- Path 2: Deep Hypergraph + DCN-v2 High-Order Interaction ---
        if self.cfg.use_dcn:
            z_s, z_h = self.encode_hypergraph_nodes()
            z_s_pad = F.pad(z_s, (0, 0, 1, 0))
            x0 = (z_s_pad[symptoms_pad] * w_norm.unsqueeze(-1)).sum(dim=1)
            xc = x0
            for cl in self.cross_layers:
                xc = cl(x0, xc)
            z_set = xc + 0.5 * self.deep_mlp(x0)
            sc = self.dcn_scale.exp().clamp(0.05, 10.0)
            logits = logits + sc * (z_set @ z_h.T)

        if self.hh_refine_gamma is not None:
            probs = F.softmax(logits / self.cfg.refine_tau, dim=-1)
            logits = logits + self.hh_refine_gamma * (probs @ self.P_hh_refine)

        return logits


def _loss_fn(logits, M_f1, W_f1, cfg: HyperDCNConfig):
    w_sum = W_f1.sum().clamp_min(1e-6)
    if cfg.loss_type == 'f1_ce':
        log_p = F.log_softmax(logits, dim=-1)
        target = M_f1
        if cfg.label_smooth > 0.0:
            rm = M_f1.sum(dim=-1, keepdim=True)
            target = (1.0 - cfg.label_smooth) * M_f1 + cfg.label_smooth * (rm / logits.shape[1])
        return -(target * log_p).sum() / w_sum
    elif cfg.loss_type == 'f1_bce':
        return -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
    elif cfg.loss_type == 'f1_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        target = M_f1
        if cfg.label_smooth > 0.0:
            rm = M_f1.sum(dim=-1, keepdim=True)
            target = (1.0 - cfg.label_smooth) * M_f1 + cfg.label_smooth * (rm / logits.shape[1])
        l_ce = -(target * log_p).sum() / w_sum
        l_bce = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
        return l_ce + cfg.bce_weight * l_bce
    elif cfg.loss_type == 'f1_asl_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        l_ce = -(M_f1 * log_p).sum() / w_sum
        p_sig = torch.sigmoid(logits)
        neg_f = torch.pow(p_sig.detach(), cfg.asl_gamma_neg)
        l_asl = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * neg_f * F.logsigmoid(-logits)).sum() / w_sum
        return l_ce + cfg.bce_weight * l_asl
    raise ValueError(cfg.loss_type)


def train_hyper_dcn_fold(
    data, tr_ids, va_ids, cfg: HyperDCNConfig,
    graph_kwargs=None, sample_weights=None, test_ids=None, seed=2026, threads=4, fixed_epoch=None
):
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)

    graphs = build_fold_graphs(data, tr_ids, **(graph_kwargs or {}))
    hg_ops = build_hypergraph_operators(data, tr_ids)
    imp_w = {u: float(sample_weights[u] ** cfg.imp_weight_power) for u in tr_ids} if (sample_weights is not None and cfg.imp_weight_power > 0.0) else None
    ds = build_unique_symptom_dataset(data['features'], data['labels'], tr_ids, data['num_herbs'], importance_weights=imp_w)

    pair_vocab, exact_vocab = _build_pair_and_exact_vocabs(data['features'], tr_ids, cfg.min_pair_cnt, cfg.min_exact_cnt)
    pair_u, exact_u = _encode_pairs_and_exacts(ds['uniq_sets'], pair_vocab, exact_vocab)

    model = KDHRHyperDCN(
        torch.from_numpy(data['sym_bge']), torch.from_numpy(data['herb_bge']),
        graphs, hg_ops, cfg, n_pairs=len(pair_vocab), n_exacts=len(exact_vocab),
    )

    g_full, g_bge, g_pair, g_exact, g_deep, g_nowd = [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == 'W_full':
            g_full.append(p)
        elif name in ('W_bge_sym', 'W_char_sym', 'W_bge_fm'):
            g_bge.append(p)
        elif name.startswith('pair_emb'):
            g_pair.append(p)
        elif name.startswith('exact_emb'):
            g_exact.append(p)
        elif any(t in name for t in ('bias', 'alpha', 'scale', 'beta', 'gamma', 'pow', 'len_weight', 'deg_gate')):
            g_nowd.append(p)
        else:
            g_deep.append(p)

    param_groups = [
        {'params': g_full, 'lr': cfg.lr_full, 'weight_decay': cfg.wd_full},
        {'params': g_bge, 'lr': cfg.lr_full * 0.8, 'weight_decay': cfg.wd_bge},
        {'params': g_pair, 'lr': cfg.lr_full * 1.2, 'weight_decay': cfg.wd_pair},
        {'params': g_exact, 'lr': cfg.lr_full * 1.2, 'weight_decay': cfg.wd_exact},
        {'params': g_deep, 'lr': cfg.lr_deep, 'weight_decay': cfg.wd_deep},
        {'params': g_nowd, 'lr': cfg.lr_deep * 2.0, 'weight_decay': 0.0},
    ]
    param_groups = [g for g in param_groups if g['params']]
    opt = torch.optim.AdamW(param_groups)
    total_ep = fixed_epoch if fixed_epoch is not None else cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=cfg.lr_deep * 0.02)

    x_u, M_f1, W_f1 = ds['x_pad'], ds['M_f1'], ds['W_f1']
    n_u, total_w = x_u.shape[0], W_f1.sum().item()

    x_va = pad_symptom_lists(data['features'], va_ids) if va_ids is not None else None
    pair_va, exact_va = _encode_pairs_and_exacts([data['features'][u] for u in va_ids], pair_vocab, exact_vocab) if va_ids is not None else (None, None)
    x_ts = pad_symptom_lists(data['features'], test_ids) if test_ids is not None else None
    pair_ts, exact_ts = _encode_pairs_and_exacts([data['features'][u] for u in test_ids], pair_vocab, exact_vocab) if test_ids is not None else (None, None)

    ema_state, best_f1, best_ep, best_va, best_state = None, -1.0, total_ep, None, None
    rng = np.random.default_rng(seed)

    for ep in range(1, total_ep + 1):
        model.train()
        perm = rng.permutation(n_u)
        for start in range(0, n_u, cfg.batch_size):
            b = torch.as_tensor(perm[start:start + cfg.batch_size], dtype=torch.long)
            logits = model(x_u[b], pair_u[b], exact_u[b])
            w_ratio = W_f1[b].sum().item() / max(total_w * (len(b) / n_u), 1e-6)
            loss = _loss_fn(logits, M_f1[b], W_f1[b], cfg) * w_ratio
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        if cfg.use_ema:
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(cfg.ema_decay).add_(v.detach(), alpha=1.0 - cfg.ema_decay)
                        else:
                            ema_state[k].copy_(v)

        if fixed_epoch is None and x_va is not None and (ep % cfg.eval_every == 0 or ep == total_ep):
            saved = None
            if cfg.use_ema and ema_state is not None:
                saved = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_state)
            model.eval()
            with torch.inference_mode():
                va_scores = model(x_va, pair_va, exact_va).numpy()
            rep = evaluate_score_matrix(va_scores, va_ids, data['labels'])
            if rep['f1@5'] > best_f1:
                best_f1, best_ep, best_va = rep['f1@5'], ep, va_scores.copy()
                best_state = copy.deepcopy(model.state_dict())
            if saved is not None:
                model.load_state_dict(saved)

    if fixed_epoch is not None:
        if cfg.use_ema and ema_state is not None:
            model.load_state_dict(ema_state)
        best_state = copy.deepcopy(model.state_dict())
        model.eval()
        with torch.inference_mode():
            if x_va is not None:
                best_va = model(x_va, pair_va, exact_va).numpy()
                best_f1 = evaluate_score_matrix(best_va, va_ids, data['labels'])['f1@5']

    ts_scores = None
    if x_ts is not None and best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            ts_scores = model(x_ts, pair_ts, exact_ts).numpy()

    return {'va_scores': best_va, 'ts_scores': ts_scores, 'best_f1': best_f1, 'best_epoch': best_ep, 'state_dict': best_state}


def run_hyper_dcn_cv(name, data, splits, cfg: HyperDCNConfig, sample_weights=None, graph_kwargs=None, predict_test=False, seed=2026):
    t0 = time.time()
    uid2idx = {u: i for i, u in enumerate(data['train_ids'])}
    oof = np.zeros((len(data['train_ids']), data['num_herbs']), dtype=np.float32)
    ts_list, eps = [], []
    slice_tot = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
    for fold, (tr_ids, va_ids) in enumerate(splits):
        res = train_hyper_dcn_fold(
            data, tr_ids, va_ids, cfg,
            graph_kwargs=graph_kwargs, sample_weights=sample_weights,
            test_ids=data['test_ids'] if predict_test else None, seed=seed + fold,
        )
        va_idx = [uid2idx[u] for u in va_ids]
        oof[va_idx] = res['va_scores']
        eps.append(res['best_epoch'])
        if predict_test:
            ts_list.append(res['ts_scores'])
        sr = evaluate_score_matrix(res['va_scores'], va_ids, data['labels'], data['features'], tr_ids)
        for k in slice_tot:
            if sr.get(f'{k}_n', 0) > 0:
                slice_tot[k].append((sr[f'{k}_f1'], sr[f'{k}_n']))
    rep = evaluate_score_matrix(oof, data['train_ids'], data['labels'], sample_weights=sample_weights)
    for k, items in slice_tot.items():
        if items:
            tn = sum(n for _, n in items)
            rep[f'{k}_f1'] = sum(f * n for f, n in items) / tn
            rep[f'{k}_n'] = tn
    print(f'{format_report(name, rep)} | ep={eps} ({time.time()-t0:.1f}s)', flush=True)
    return {'oof': oof, 'test': np.mean(ts_list, axis=0) if ts_list else None, 'report': rep, 'eps': eps}
