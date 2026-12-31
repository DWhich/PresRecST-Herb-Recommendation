"""KDHR-Apex: Standalone Dual-Path Hyperspherical Cosine Multi-View KDHR GNN +
Graph Redundancy Decorrelation + Degree-Adaptive Multi-View/Hypergraph Gate + Cross-Modal KG + BGE-FM + Pair/Exact Residuals.
"""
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
from kdhr_lab.kdhr_hyper_dcn import build_hypergraph_operators


@dataclass
class KDHRAplexConfig:
    dim: int = 160
    n_sh_layers: int = 2
    n_ss_layers: int = 2
    n_hh_layers: int = 2
    use_cosine_gnn: bool = True
    use_decorr: bool = True
    decorr_eta_init: float = 1.2
    use_degree_gate: bool = True
    use_hypergraph: bool = True
    use_bge_fm: bool = True
    use_cross_modal_kg: bool = True
    use_pair_emb: bool = True
    use_exact_emb: bool = True
    min_pair_cnt: int = 3
    min_exact_cnt: int = 3
    use_hh_refine: bool = True
    dropout: float = 0.25
    node_dropout: float = 0.15
    cold_id_dropout: float = 0.15
    loss_type: str = 'f1_bce'       # 'f1_bce', 'f1_ce', 'f1_hybrid'
    bce_weight: float = 0.30
    cl_weight: float = 0.015
    cl_tau: float = 0.25
    label_smooth: float = 0.0
    refine_tau: float = 1.5
    lr_full: float = 1.6e-2
    lr_gnn: float = 6e-3
    wd_full: float = 2.5e-2
    wd_bge: float = 3.5e-2
    wd_pair: float = 6.0e-2
    wd_exact: float = 7.0e-2
    wd_gnn: float = 1.0e-3
    epochs: int = 28
    batch_size: int = 384
    eval_every: int = 4
    use_ema: bool = True
    ema_decay: float = 0.90
    len_norm_init: float = 0.55


class KDHRAplex(nn.Module):
    def __init__(self, sym_bge, herb_bge, graphs, hg_ops, S_redund, cfg: KDHRAplexConfig, n_pairs=0, n_exacts=0):
        super().__init__()
        S, bge_d = sym_bge.shape
        H = herb_bge.shape[0]
        d = cfg.dim
        self.cfg = cfg
        self.S, self.H, self.d = S, H, d

        sym_bge_c = _center_norm(sym_bge)
        herb_bge_c = _center_norm(herb_bge)

        for k in [
            'A_sh', 'A_ss', 'A_hh', 'P_hh_refine',
            'A_ss_cooc_off', 'A_ss_func_off', 'A_ss_sem_off', 'A_sh_2hop_off',
            'A_hh_cooc_off', 'A_hh_sem_off',
            'sym_char', 'herb_char', 'sym_idf', 'sym_seen', 'herb_seen',
        ]:
            self.register_buffer(k, graphs[k])
        for k, v in hg_ops.items():
            self.register_buffer(k, v)
        self.register_buffer('S_redund', S_redund)
        self.register_buffer('sym_bge', sym_bge_c)
        self.register_buffer('herb_bge', herb_bge_c)
        self.register_buffer('sym_log_df', torch.log1p(torch.from_numpy(graphs['sym_df'].astype(np.float32))))

        # Pooling controls + per-symptom chief-complaint specificity + redundancy decorrelation
        self.len_pow_raw = nn.Parameter(torch.tensor(math.log(cfg.len_norm_init / (1.0 - cfg.len_norm_init))))
        self.idf_pow_raw = nn.Parameter(torch.tensor(0.45))
        self.sym_spec = nn.Parameter(torch.zeros(S))
        if cfg.use_decorr:
            self.decorr_eta = nn.Parameter(torch.tensor(cfg.decorr_eta_init))
        else:
            self.register_parameter('decorr_eta', None)

        # Degree-adaptive multi-view + hypergraph full-rank log-odds
        self.W_full = nn.Parameter(torch.zeros(S, H))
        if cfg.use_degree_gate:
            self.deg_gate_a = nn.Parameter(torch.tensor(0.75))
            self.deg_gate_b = nn.Parameter(torch.tensor(0.32))
        else:
            self.register_parameter('deg_gate_a', None)
        self.beta_ss_cooc = nn.Parameter(torch.tensor(0.14))
        self.beta_ss_func = nn.Parameter(torch.tensor(0.16))
        self.beta_ss_sem = nn.Parameter(torch.tensor(0.20))
        self.beta_sh_2hop = nn.Parameter(torch.tensor(0.10))
        self.beta_ss_hg = nn.Parameter(torch.tensor(0.14))
        self.beta_hh_cooc = nn.Parameter(torch.tensor(0.08))
        self.beta_hh_hg = nn.Parameter(torch.tensor(0.06))
        self.beta_hh_sem = nn.Parameter(torch.tensor(0.04))
        self.full_len_weight = nn.Parameter(torch.zeros(1, H))

        # Semantic BGE + Char + Hadamard BGE-FM + Cross-Modal KG Bridge
        self.W_bge_sym = nn.Parameter(torch.zeros(bge_d, H))
        self.W_char_sym = nn.Parameter(torch.zeros(graphs['sym_char'].shape[1], H))
        self.W_bge_fm = nn.Parameter(torch.zeros(bge_d, H)) if cfg.use_bge_fm else None
        if cfg.use_cross_modal_kg:
            self.kg_sym_u = nn.Linear(bge_d, 64, bias=False)
            self.kg_herb_u = nn.Linear(bge_d, 64, bias=False)
            nn.init.normal_(self.kg_sym_u.weight, std=0.05)
            nn.init.normal_(self.kg_herb_u.weight, std=0.05)

        self.pair_emb = nn.Embedding(n_pairs + 1, H, padding_idx=0) if (cfg.use_pair_emb and n_pairs > 0) else None
        if self.pair_emb is not None:
            nn.init.zeros_(self.pair_emb.weight)
        self.exact_emb = nn.Embedding(n_exacts + 1, H, padding_idx=0) if (cfg.use_exact_emb and n_exacts > 0) else None
        if self.exact_emb is not None:
            nn.init.zeros_(self.exact_emb.weight)

        # Deep Multi-View KDHR GNN (S-MUGCN/H-MUGCN + S-GCN + H-KG-GCN + Hypergraph + FM)
        self.sym_id_emb = nn.Embedding(S, d)
        self.herb_id_emb = nn.Embedding(H, d)
        nn.init.normal_(self.sym_id_emb.weight, std=0.20)
        nn.init.normal_(self.herb_id_emb.weight, std=0.20)
        self.sym_sem_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.herb_sem_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.sym_init_gate = nn.Linear(2 * d, d)
        self.herb_init_gate = nn.Linear(2 * d, d)

        init_sh = torch.tensor([1.0] + [-0.3 * i for i in range(1, cfg.n_sh_layers + 1)], dtype=torch.float32)
        self.sh_s_alpha = nn.Parameter(init_sh.clone())
        self.sh_h_alpha = nn.Parameter(init_sh.clone())
        init_ss = torch.tensor([1.0] + [-0.3 * i for i in range(1, cfg.n_ss_layers + 1)], dtype=torch.float32)
        self.ss_alpha = nn.Parameter(init_ss.clone())
        init_hh = torch.tensor([1.0] + [-0.3 * i for i in range(1, cfg.n_hh_layers + 1)], dtype=torch.float32)
        self.hh_alpha = nn.Parameter(init_hh.clone())

        self.ss_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.hh_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.sym_view_gate = nn.Linear(2 * d, d)
        self.herb_view_gate = nn.Linear(2 * d, d)

        self.fm_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.fm_scale = nn.Parameter(torch.tensor(0.30))
        self.set_ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
        self.herb_out_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.gnn_scale = nn.Parameter(
            torch.tensor(math.log(12.0) if cfg.use_cosine_gnn else math.log(1.8 / math.sqrt(d)))
        )

        prior = graphs['herb_log_prior']
        self.herb_bias = nn.Parameter(0.35 * (prior - prior.mean()))
        self.hh_refine_gamma = nn.Parameter(torch.tensor(0.08)) if cfg.use_hh_refine else None
        self.node_drop = nn.Dropout(cfg.node_dropout)

    def _pool_weights(self, symptoms_pad):
        valid = symptoms_pad.ne(0)
        idf_pad = F.pad(self.sym_idf, (1, 0), value=0.0)
        idf = idf_pad[symptoms_pad]
        spec_pad = F.pad(self.sym_spec.clamp(-2.0, 2.0), (1, 0), value=0.0)
        w = torch.pow(idf.clamp_min(1e-4), self.idf_pow_raw.clamp(0.0, 2.0)) * torch.exp(spec_pad[symptoms_pad])
        w = w * valid.to(idf.dtype)

        # Graph redundancy decorrelation across co-occurring symptoms in each query!
        if self.decorr_eta is not None and symptoms_pad.shape[1] > 1:
            # S_redund padded with row/col 0 = 0
            S_pad = F.pad(self.S_redund, (1, 0, 1, 0), value=0.0)
            # Gather [B, L, L] pairwise redundancy for each prescription's symptoms
            idx_i = symptoms_pad.unsqueeze(2).expand(-1, -1, symptoms_pad.shape[1])
            idx_j = symptoms_pad.unsqueeze(1).expand(-1, symptoms_pad.shape[1], -1)
            sub_sim = S_pad[idx_i, idx_j] * valid.unsqueeze(1).to(idf.dtype)
            red = sub_sim.sum(dim=2)  # [B, L]
            eta = self.decorr_eta.clamp(0.0, 4.0)
            w = w / torch.sqrt(1.0 + eta * red)

        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        lens = valid.sum(dim=1, keepdim=True).to(idf.dtype).clamp_min(1.0)
        rho = torch.sigmoid(self.len_pow_raw)
        w_mean = w / w_sum
        w_norm = w_mean * torch.pow(lens, 1.0 - rho)
        return w_norm, w_mean, valid, lens

    def encode_gnn(self):
        sym_id = self.sym_id_emb.weight * self.sym_seen.unsqueeze(-1)
        herb_id = self.herb_id_emb.weight * self.herb_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=sym_id.device) >= self.cfg.cold_id_dropout).to(sym_id.dtype)
            sym_id = sym_id * keep

        sym_sem = self.sym_sem_proj(self.sym_bge)
        herb_sem = self.herb_sem_proj(self.herb_bge)
        g_s = torch.sigmoid(self.sym_init_gate(torch.cat([sym_id, sym_sem], dim=-1)))
        id_act = (sym_id.abs().sum(dim=-1, keepdim=True) > 1e-8).to(sym_id.dtype)
        x_s = id_act * (g_s * sym_id + (1.0 - g_s) * sym_sem) + (1.0 - id_act) * sym_sem

        g_h = torch.sigmoid(self.herb_init_gate(torch.cat([herb_id, herb_sem], dim=-1)))
        h_act = (herb_id.abs().sum(dim=-1, keepdim=True) > 1e-8).to(herb_id.dtype)
        x_h = h_act * (g_h * herb_id + (1.0 - g_h) * herb_sem) + (1.0 - h_act) * herb_sem

        x_sd, x_hd = self.node_drop(x_s), self.node_drop(x_h)
        A_sh_eff = 0.65 * self.A_sh + 0.35 * self.H_sh_hg if self.cfg.use_hypergraph else self.A_sh
        A_hs_eff = A_sh_eff.T
        hs, hh = x_sd, x_hd
        s_hops, h_hops = [hs], [hh]
        for _ in range(self.cfg.n_sh_layers):
            hs, hh = A_sh_eff @ hh, A_hs_eff @ hs
            s_hops.append(hs)
            h_hops.append(hh)
        ws = F.softmax(self.sh_s_alpha, dim=0)
        wh = F.softmax(self.sh_h_alpha, dim=0)
        y_s = sum(ws[l] * s_hops[l] for l in range(len(s_hops)))
        y_h = sum(wh[l] * h_hops[l] for l in range(len(h_hops)))

        es = x_sd
        ss_hops = [es]
        for _ in range(self.cfg.n_ss_layers):
            es = self.A_ss @ es
            ss_hops.append(es)
        wss = F.softmax(self.ss_alpha, dim=0)
        e_s = x_s + 0.5 * self.ss_proj(sum(wss[l] * ss_hops[l] for l in range(len(ss_hops))))

        eh = x_hd
        hh_hops = [eh]
        for _ in range(self.cfg.n_hh_layers):
            eh = self.A_hh @ eh
            hh_hops.append(eh)
        whh = F.softmax(self.hh_alpha, dim=0)
        e_h = x_h + 0.5 * self.hh_proj(sum(whh[l] * hh_hops[l] for l in range(len(hh_hops))))

        gs = torch.sigmoid(self.sym_view_gate(torch.cat([y_s, e_s], dim=-1)))
        gh = torch.sigmoid(self.herb_view_gate(torch.cat([y_h, e_h], dim=-1)))
        s_has_sh = (self.A_sh.sum(dim=1, keepdim=True) > 1e-6).to(x_s.dtype)
        h_has_sh = (self.A_sh.sum(dim=0, keepdim=True).T > 1e-6).to(x_h.dtype)
        z_s = s_has_sh * (gs * y_s + (1.0 - gs) * e_s) + (1.0 - s_has_sh) * e_s
        z_h = h_has_sh * (gh * y_h + (1.0 - gh) * e_h) + (1.0 - h_has_sh) * e_h
        z_h = z_h + 0.5 * self.herb_out_proj(z_h)
        return z_s, z_h, (y_s, e_s, y_h, e_h)

    def forward(self, symptoms_pad, pair_pad=None, exact_ids=None, return_views=False):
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

        # Degree-adaptive multi-view + hypergraph full-rank log-odds
        W_seen = self.W_full * self.sym_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=W_seen.device) >= self.cfg.cold_id_dropout).to(W_seen.dtype)
            W_seen = W_seen * keep
        A_ss_mix = (
            self.beta_ss_cooc.clamp(-0.1, 1.5) * self.A_ss_cooc_off
            + self.beta_ss_func.clamp(-0.1, 1.5) * self.A_ss_func_off
            + self.beta_ss_sem.clamp(0.0, 1.5) * self.A_ss_sem_off
            + self.beta_sh_2hop.clamp(-0.1, 1.5) * self.A_sh_2hop_off
            + (self.beta_ss_hg.clamp(-0.1, 1.5) * self.H_ss_hg if self.cfg.use_hypergraph else 0.0)
        )
        if self.deg_gate_a is not None:
            deg_gain = 2.0 * torch.sigmoid(self.deg_gate_a - self.deg_gate_b.clamp(0.0, 2.0) * self.sym_log_df)
            A_ss_mix = A_ss_mix * deg_gain.unsqueeze(-1)
        cold_boost = (1.0 - self.sym_seen).unsqueeze(-1)
        A_ss_mix = (1.0 - cold_boost) * A_ss_mix + cold_boost * self.A_ss_sem_off

        h_full = (X_sym + X_sym @ A_ss_mix) @ W_seen
        A_hh_mix = (
            self.beta_hh_cooc.clamp(-0.2, 1.0) * self.A_hh_cooc_off
            + (self.beta_hh_hg.clamp(-0.2, 1.0) * self.H_hh_hg if self.cfg.use_hypergraph else 0.0)
            + self.beta_hh_sem.clamp(-0.2, 1.0) * self.A_hh_sem_off
        )
        h_full = h_full + h_full @ A_hh_mix
        logits = logits + h_full + torch.log1p(lens) * self.full_len_weight

        # Semantic BGE + Char + Hadamard BGE-FM + Cross-Modal KG
        q_bge = X_mean @ self.sym_bge
        logits = logits + q_bge @ self.W_bge_sym + (X_mean @ self.sym_char) @ self.W_char_sym
        if self.W_bge_fm is not None:
            bge_pad = F.pad(self.sym_bge, (0, 0, 1, 0))
            bge_seq = bge_pad[symptoms_pad] * w_mean.unsqueeze(-1)
            bge_fm = 0.5 * (bge_seq.sum(dim=1).pow(2) - bge_seq.pow(2).sum(dim=1))
            logits = logits + bge_fm @ self.W_bge_fm
        if self.cfg.use_cross_modal_kg:
            q_kg = self.kg_sym_u(q_bge)
            h_kg = self.kg_herb_u(self.herb_bge)
            logits = logits + (q_kg @ h_kg.T) / math.sqrt(q_kg.shape[-1])

        if self.pair_emb is not None and pair_pad is not None:
            p_cnt = pair_pad.ne(0).sum(dim=1, keepdim=True).to(logits.dtype).clamp_min(1.0)
            logits = logits + self.pair_emb(pair_pad).sum(dim=1) / torch.sqrt(p_cnt)
        if self.exact_emb is not None and exact_ids is not None:
            logits = logits + self.exact_emb(exact_ids)

        # Deep Multi-View KDHR Cosine GNN
        z_s, z_h, views = self.encode_gnn()
        z_s_pad = F.pad(z_s, (0, 0, 1, 0))
        seq = z_s_pad[symptoms_pad]
        pooled = (seq * w_norm.unsqueeze(-1)).sum(dim=1)
        w_seq = seq * w_mean.unsqueeze(-1)
        fm_vec = 0.5 * (w_seq.sum(dim=1).pow(2) - w_seq.pow(2).sum(dim=1))
        pooled = pooled + self.fm_scale * self.fm_proj(fm_vec)
        z_set = pooled + 0.5 * self.set_ffn(pooled)
        if self.cfg.use_cosine_gnn:
            sc = self.gnn_scale.exp().clamp(1.0, 50.0)
            logits = logits + sc * (F.normalize(z_set, dim=-1) @ F.normalize(z_h, dim=-1).T)
        else:
            sc = self.gnn_scale.exp().clamp(0.05, 10.0)
            logits = logits + sc * (z_set @ z_h.T)

        if self.hh_refine_gamma is not None:
            probs = F.softmax(logits / self.cfg.refine_tau, dim=-1)
            logits = logits + self.hh_refine_gamma * (probs @ self.P_hh_refine)

        if return_views:
            return logits, views
        return logits


def _build_redund_tensor(data, graphs):
    bge = data['sym_bge'].astype(np.float32)
    bge_sim = np.clip(bge @ bge.T, 0.0, 1.0)
    f_sim = graphs['A_ss_func_off'].numpy()
    c_sim = graphs['A_ss_cooc_off'].numpy()
    # Symmetrize & clip
    S_red = np.clip(0.45 * (f_sim + f_sim.T) + 0.35 * (c_sim + c_sim.T) + 0.20 * np.maximum(bge_sim - 0.55, 0.0) / 0.45, 0.0, 1.0)
    np.fill_diagonal(S_red, 0.0)
    return torch.from_numpy(S_red.astype(np.float32))


def _info_nce(v1, v2, mask, tau=0.25):
    idx = mask.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() < 4:
        return v1.new_tensor(0.0)
    a = F.normalize(v1[idx], dim=-1)
    b = F.normalize(v2[idx], dim=-1)
    sim = (a @ b.T) / tau
    labels = torch.arange(idx.numel(), device=sim.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def train_kdhr_apex_fold(data, tr_ids, va_ids, cfg: KDHRAplexConfig, test_ids=None, seed=2026, threads=4, fixed_epoch=None):
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)

    graphs = build_fold_graphs(data, tr_ids)
    hg_ops = build_hypergraph_operators(data, tr_ids)
    S_redund = _build_redund_tensor(data, graphs)
    ds = build_unique_symptom_dataset(data['features'], data['labels'], tr_ids, data['num_herbs'])
    pair_vocab, exact_vocab = _build_pair_and_exact_vocabs(data['features'], tr_ids, cfg.min_pair_cnt, cfg.min_exact_cnt)
    pair_u, exact_u = _encode_pairs_and_exacts(ds['uniq_sets'], pair_vocab, exact_vocab)

    model = KDHRAplex(
        torch.from_numpy(data['sym_bge']), torch.from_numpy(data['herb_bge']),
        graphs, hg_ops, S_redund, cfg, n_pairs=len(pair_vocab), n_exacts=len(exact_vocab),
    )

    g_full, g_bge, g_pair, g_exact, g_gnn, g_nowd = [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == 'W_full':
            g_full.append(p)
        elif name in ('W_bge_sym', 'W_char_sym', 'W_bge_fm') or name.startswith('kg_'):
            g_bge.append(p)
        elif name.startswith('pair_emb'):
            g_pair.append(p)
        elif name.startswith('exact_emb'):
            g_exact.append(p)
        elif any(t in name for t in ('bias', 'alpha', 'scale', 'beta', 'gamma', 'pow', 'len_weight', 'deg_gate', 'decorr')):
            g_nowd.append(p)
        else:
            g_gnn.append(p)

    param_groups = [
        {'params': g_full, 'lr': cfg.lr_full, 'weight_decay': cfg.wd_full},
        {'params': g_bge, 'lr': cfg.lr_full * 0.8, 'weight_decay': cfg.wd_bge},
        {'params': g_pair, 'lr': cfg.lr_full * 1.1, 'weight_decay': cfg.wd_pair},
        {'params': g_exact, 'lr': cfg.lr_full * 1.1, 'weight_decay': cfg.wd_exact},
        {'params': g_gnn, 'lr': cfg.lr_gnn, 'weight_decay': cfg.wd_gnn},
        {'params': g_nowd, 'lr': cfg.lr_gnn * 1.5, 'weight_decay': 0.0},
    ]
    param_groups = [g for g in param_groups if g['params']]
    opt = torch.optim.AdamW(param_groups)
    total_ep = fixed_epoch if fixed_epoch is not None else cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=cfg.lr_gnn * 0.02)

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
            logits, views = model(x_u[b], pair_u[b], exact_u[b], return_views=True)
            w_sum = W_f1[b].sum().clamp_min(1e-6)
            w_ratio = w_sum.item() / max(total_w * (len(b) / n_u), 1e-6)
            if cfg.loss_type == 'f1_bce':
                loss = -(M_f1[b] * F.logsigmoid(logits) + (W_f1[b].unsqueeze(-1) - M_f1[b]) * F.logsigmoid(-logits)).sum() / w_sum
            elif cfg.loss_type == 'f1_ce':
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(M_f1[b] * log_p).sum() / w_sum
            else:
                log_p = F.log_softmax(logits, dim=-1)
                l_ce = -(M_f1[b] * log_p).sum() / w_sum
                l_bce = -(M_f1[b] * F.logsigmoid(logits) + (W_f1[b].unsqueeze(-1) - M_f1[b]) * F.logsigmoid(-logits)).sum() / w_sum
                loss = l_ce + cfg.bce_weight * l_bce
            if cfg.cl_weight > 0.0 and start == 0:
                y_s, e_s, y_h, e_h = views
                loss = loss + cfg.cl_weight * (_info_nce(y_s, e_s, graphs['sym_seen'], cfg.cl_tau) + _info_nce(y_h, e_h, graphs['herb_seen'], cfg.cl_tau))
            loss = loss * w_ratio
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
