"""KDHR-Ultimate: Unbiased Inner-Block OOF GraphBayes++ Prior + Residual Multi-View KDHR GNN & Hypergraph-DCN.
Strictly leak-free: inner-block OOF prior is built exclusively inside each outer training fold.
"""
from collections import defaultdict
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
from kdhr_lab.kdhr_hyper_dcn import CrossLayerV2, build_hypergraph_operators
from kdhr_lab.tune_graph_bayes import GraphBayesPP


@dataclass
class KDHRUltimateConfig:
    backbone: str = 'gnn'            # 'gnn' (Multi-View KDHR LightGCN+FM) or 'hyper_dcn' (Hypergraph + DCN-v2)
    dim: int = 160
    n_sh_layers: int = 2
    n_ss_layers: int = 2
    n_hh_layers: int = 2
    n_cross_layers: int = 2
    use_cosine_gnn: bool = False
    use_full_resid: bool = True      # Degree-adaptive multi-view full-rank residual correction
    use_bge_fm: bool = True          # Hadamard pairwise BGE synergy
    use_pair_emb: bool = True
    use_exact_emb: bool = True
    min_pair_cnt: int = 3
    min_exact_cnt: int = 3
    use_hh_refine: bool = True
    # Prior regularization
    prior_noise_std: float = 0.06
    prior_drop_prob: float = 0.08
    # Regularization
    dropout: float = 0.25
    node_dropout: float = 0.15
    cold_id_dropout: float = 0.15
    # Loss
    loss_type: str = 'f1_bce'        # 'f1_bce', 'f1_ce', 'f1_hybrid', 'f1_asl_hybrid'
    bce_weight: float = 0.30
    asl_gamma_neg: float = 2.0
    cl_weight: float = 0.015
    cl_tau: float = 0.25
    label_smooth: float = 0.0
    refine_tau: float = 1.5
    # Optimization
    lr_full: float = 1.0e-2
    lr_deep: float = 4.5e-3
    wd_full: float = 3.5e-2
    wd_bge: float = 4.5e-2
    wd_pair: float = 7.0e-2
    wd_exact: float = 8.0e-2
    wd_deep: float = 1.5e-3
    epochs: int = 28
    batch_size: int = 384
    eval_every: int = 4
    use_ema: bool = True
    ema_decay: float = 0.90
    len_norm_init: float = 0.55


DEFAULT_GB_KWARGS = dict(
    use_bernoulli_odds=True,
    prior_m=1.4,
    pair_prior_m=1.2,
    exact_prior_m=2.4,
    pair_alpha=0.42,
    exact_alpha=0.22,
    len_pow=0.48,
    idf_power=0.35,
    sym_attr_pow=0.65,
    sem_w=0.35,
    func_w=0.35,
    cooc_w=0.20,
    hg_w=0.10,
    deg_kappa=2.2,
    deg_exp=1.4,
    hh_alpha=0.0,
    decorr_eta=1.5,
    decorr_beta=0.6,
    min_pair_cnt=3,
    min_exact_cnt=3,
)


def build_inner_oof_gb_priors(data, tr_ids, va_ids=None, test_ids=None, gb_kwargs=None, n_inner=4):
    """Build strictly leak-free inner-block OOF GraphBayes++ Bernoulli log-odds priors for tr_ids,
    and full-fold GraphBayes++ priors for va_ids & test_ids."""
    gb_kwargs = dict(DEFAULT_GB_KWARGS if gb_kwargs is None else gb_kwargs)
    sorted_tr = np.array(sorted(tr_ids), dtype=np.int64)
    blocks = np.array_split(sorted_tr, n_inner)

    # Compute out-of-block prior for every prescription in tr_ids
    tr_uid_prior = {}
    for k in range(n_inner):
        in_va = blocks[k].tolist()
        in_tr = np.concatenate([blocks[j] for j in range(n_inner) if j != k]).tolist()
        gb = GraphBayesPP(**gb_kwargs).fit(data, in_tr)
        sc = gb.predict(data, in_va)
        for u, row in zip(in_va, sc):
            tr_uid_prior[u] = row

    # Full-fold GraphBayes++ for va_ids & test_ids
    gb_full = GraphBayesPP(**gb_kwargs).fit(data, tr_ids)
    va_prior = gb_full.predict(data, va_ids) if va_ids is not None else None
    ts_prior = gb_full.predict(data, test_ids) if test_ids is not None else None
    return tr_uid_prior, va_prior, ts_prior


def aggregate_unique_with_prior(data, tr_ids, tr_uid_prior):
    """Aggregate tr_ids to unique symptom sets along with F1-weighted inner-OOF prior logits."""
    features, labels = data['features'], data['labels']
    H = data['num_herbs']
    groups = defaultdict(list)
    for u in tr_ids:
        groups[tuple(sorted(features[u]))].append(u)
    uniq_sets = sorted(groups.keys())
    n_u = len(uniq_sets)
    max_len = max(len(s) for s in uniq_sets)
    x_pad = np.zeros((n_u, max_len), dtype=np.int64)
    M_f1 = np.zeros((n_u, H), dtype=np.float32)
    W_f1 = np.zeros(n_u, dtype=np.float32)
    prior_u = np.zeros((n_u, H), dtype=np.float32)

    for i, st in enumerate(uniq_sets):
        x_pad[i, :len(st)] = np.asarray(st, dtype=np.int64) + 1
        p_sum = np.zeros(H, dtype=np.float64)
        w_sum = 0.0
        for u in groups[st]:
            hs = list(labels[u])
            wf1 = 2.0 / (5.0 + len(hs))
            M_f1[i, hs] += wf1
            W_f1[i] += wf1
            p_sum += wf1 * tr_uid_prior[u]
            w_sum += wf1
        prior_u[i] = (p_sum / max(w_sum, 1e-12)).astype(np.float32)

    return {
        'uniq_sets': uniq_sets,
        'x_pad': torch.from_numpy(x_pad),
        'M_f1': torch.from_numpy(M_f1),
        'W_f1': torch.from_numpy(W_f1),
        'prior_u': torch.from_numpy(prior_u),
    }


class KDHRUltimate(nn.Module):
    def __init__(self, sym_bge, herb_bge, graphs, hg_ops, cfg: KDHRUltimateConfig, n_pairs=0, n_exacts=0):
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
        self.register_buffer('sym_bge', sym_bge_c)
        self.register_buffer('herb_bge', herb_bge_c)
        self.register_buffer('sym_log_df', torch.log1p(torch.from_numpy(graphs['sym_df'].astype(np.float32))))

        # Calibrated prior scale + length-dependent calibration
        self.prior_scale = nn.Parameter(torch.tensor(0.95))
        self.prior_len_coef = nn.Parameter(torch.tensor(0.0))
        self.prior_bias = nn.Parameter(torch.zeros(H))

        # Pooling controls
        self.len_pow_raw = nn.Parameter(torch.tensor(math.log(cfg.len_norm_init / (1.0 - cfg.len_norm_init))))
        self.idf_pow_raw = nn.Parameter(torch.tensor(0.45))
        self.sym_spec = nn.Parameter(torch.zeros(S))

        # Degree-adaptive residual graph smoothing
        if cfg.use_full_resid:
            self.W_full = nn.Parameter(torch.zeros(S, H))
            self.deg_gate_a = nn.Parameter(torch.tensor(0.6))
            self.deg_gate_b = nn.Parameter(torch.tensor(0.35))
            self.beta_ss_cooc = nn.Parameter(torch.tensor(0.12))
            self.beta_ss_func = nn.Parameter(torch.tensor(0.15))
            self.beta_ss_sem = nn.Parameter(torch.tensor(0.22))
            self.beta_ss_hg = nn.Parameter(torch.tensor(0.12))
            self.beta_hh_cooc = nn.Parameter(torch.tensor(0.06))
            self.beta_hh_hg = nn.Parameter(torch.tensor(0.06))
            self.full_len_weight = nn.Parameter(torch.zeros(1, H))

        # Semantic BGE + Char + Hadamard BGE-FM residual
        self.W_bge_sym = nn.Parameter(torch.zeros(bge_d, H))
        self.W_char_sym = nn.Parameter(torch.zeros(graphs['sym_char'].shape[1], H))
        self.W_bge_fm = nn.Parameter(torch.zeros(bge_d, H)) if cfg.use_bge_fm else None

        # Pairwise & exact set residual embeddings
        self.pair_emb = nn.Embedding(n_pairs + 1, H, padding_idx=0) if (cfg.use_pair_emb and n_pairs > 0) else None
        if self.pair_emb is not None:
            nn.init.zeros_(self.pair_emb.weight)
        self.exact_emb = nn.Embedding(n_exacts + 1, H, padding_idx=0) if (cfg.use_exact_emb and n_exacts > 0) else None
        if self.exact_emb is not None:
            nn.init.zeros_(self.exact_emb.weight)

        # === Deep Residual Multi-View KDHR Backbone ('gnn' or 'hyper_dcn') ===
        self.sym_id_emb = nn.Embedding(S, d)
        self.herb_id_emb = nn.Embedding(H, d)
        nn.init.normal_(self.sym_id_emb.weight, std=0.15)
        nn.init.normal_(self.herb_id_emb.weight, std=0.15)
        self.sym_sem_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.herb_sem_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))

        if cfg.backbone == 'gnn':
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
            self.fm_scale = nn.Parameter(torch.tensor(0.25))
            self.set_ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
            self.herb_out_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.deep_scale = nn.Parameter(
                torch.tensor(math.log(6.0) if cfg.use_cosine_gnn else math.log(0.8 / math.sqrt(d)))
            )
        elif cfg.backbone == 'hyper_dcn':
            self.hg_s_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.4]))
            self.hg_h_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.4]))
            self.cross_layers = nn.ModuleList([CrossLayerV2(d, rank=48, dropout=cfg.dropout) for _ in range(cfg.n_cross_layers)])
            self.deep_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
            self.deep_scale = nn.Parameter(torch.tensor(math.log(0.8 / math.sqrt(d))))
        else:
            raise ValueError(cfg.backbone)

        self.hh_refine_gamma = nn.Parameter(torch.tensor(0.05)) if cfg.use_hh_refine else None
        self.node_drop = nn.Dropout(cfg.node_dropout)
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

    def encode_deep_nodes(self):
        sym_id = self.sym_id_emb.weight * self.sym_seen.unsqueeze(-1)
        herb_id = self.herb_id_emb.weight * self.herb_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=sym_id.device) >= self.cfg.cold_id_dropout).to(sym_id.dtype)
            sym_id = sym_id * keep
        sym_sem = self.sym_sem_proj(self.sym_bge)
        herb_sem = self.herb_sem_proj(self.herb_bge)

        if self.cfg.backbone == 'gnn':
            g_s = torch.sigmoid(self.sym_init_gate(torch.cat([sym_id, sym_sem], dim=-1)))
            id_act = (sym_id.abs().sum(dim=-1, keepdim=True) > 1e-8).to(sym_id.dtype)
            x_s = id_act * (g_s * sym_id + (1.0 - g_s) * sym_sem) + (1.0 - id_act) * sym_sem

            g_h = torch.sigmoid(self.herb_init_gate(torch.cat([herb_id, herb_sem], dim=-1)))
            h_act = (herb_id.abs().sum(dim=-1, keepdim=True) > 1e-8).to(herb_id.dtype)
            x_h = h_act * (g_h * herb_id + (1.0 - g_h) * herb_sem) + (1.0 - h_act) * herb_sem

            x_sd, x_hd = self.node_drop(x_s), self.node_drop(x_h)
            hs, hh = x_sd, x_hd
            s_hops, h_hops = [hs], [hh]
            A_hs = self.A_sh.T
            for _ in range(self.cfg.n_sh_layers):
                hs, hh = self.A_sh @ hh, A_hs @ hs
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
        else:
            x_s = self.node_drop(sym_id + sym_sem)
            x_h = self.node_drop(herb_id + herb_sem)
            H_sh = self.H_sh_hg
            H_hs = H_sh.T
            s1, h1 = H_sh @ x_h, H_hs @ x_s
            s2 = H_sh @ h1 + self.H_ss_hg @ x_s
            h2 = H_hs @ s1 + self.H_hh_hg @ x_h
            ws = F.softmax(self.hg_s_alpha, dim=0)
            wh = F.softmax(self.hg_h_alpha, dim=0)
            z_s = ws[0] * x_s + ws[1] * s1 + ws[2] * s2
            z_h = wh[0] * x_h + wh[1] * h1 + wh[2] * h2
            s_cold = (1.0 - self.sym_seen).unsqueeze(-1)
            z_s = (1.0 - s_cold) * z_s + s_cold * (0.5 * sym_sem + 0.5 * (self.A_ss_sem_off @ z_s))
            return z_s, z_h, (s1, sym_sem, h1, herb_sem)

    def forward(self, symptoms_pad, prior_logits, pair_pad=None, exact_ids=None, return_views=False):
        max_l = int(symptoms_pad.ne(0).sum(dim=1).max().item())
        symptoms_pad = symptoms_pad[:, :max(max_l, 1)]
        w_norm, w_mean, valid, lens = self._pool_weights(symptoms_pad)
        B = symptoms_pad.shape[0]

        # Base unbiased GraphBayes++ prior with stochastic regularization during training
        p_in = prior_logits
        if self.training:
            if self.cfg.prior_noise_std > 0.0:
                p_in = p_in + torch.randn_like(p_in) * self.cfg.prior_noise_std
            if self.cfg.prior_drop_prob > 0.0:
                keep_p = (torch.rand(B, 1, device=p_in.device) >= self.cfg.prior_drop_prob).to(p_in.dtype)
                p_in = p_in * keep_p

        eff_scale = (self.prior_scale + self.prior_len_coef * torch.log1p(lens)).clamp(0.2, 2.0)
        logits = eff_scale * p_in + self.prior_bias.unsqueeze(0)

        # Sparse-pooled symptom representations
        X_sym = logits.new_zeros((B, self.S + 1))
        X_sym.scatter_add_(1, symptoms_pad, w_norm)
        X_sym = X_sym[:, 1:]
        X_mean = logits.new_zeros((B, self.S + 1))
        X_mean.scatter_add_(1, symptoms_pad, w_mean)
        X_mean = X_mean[:, 1:]

        # Degree-adaptive multi-view full-rank residual correction
        if self.cfg.use_full_resid:
            W_seen = self.W_full * self.sym_seen.unsqueeze(-1)
            if self.training and self.cfg.cold_id_dropout > 0.0:
                keep = (torch.rand(self.S, 1, device=W_seen.device) >= self.cfg.cold_id_dropout).to(W_seen.dtype)
                W_seen = W_seen * keep
            A_ss_mix = (
                self.beta_ss_cooc.clamp(-0.1, 1.2) * self.A_ss_cooc_off
                + self.beta_ss_func.clamp(-0.1, 1.2) * self.A_ss_func_off
                + self.beta_ss_sem.clamp(0.0, 1.2) * self.A_ss_sem_off
                + self.beta_ss_hg.clamp(-0.1, 1.2) * self.H_ss_hg
            )
            deg_gain = 2.0 * torch.sigmoid(self.deg_gate_a - self.deg_gate_b.clamp(0.0, 2.0) * self.sym_log_df)
            A_ss_mix = A_ss_mix * deg_gain.unsqueeze(-1)
            cold_boost = (1.0 - self.sym_seen).unsqueeze(-1)
            A_ss_mix = (1.0 - cold_boost) * A_ss_mix + cold_boost * self.A_ss_sem_off
            h_full = (X_sym + X_sym @ A_ss_mix) @ W_seen
            A_hh_mix = self.beta_hh_cooc.clamp(-0.2, 0.8) * self.A_hh_cooc_off + self.beta_hh_hg.clamp(-0.2, 0.8) * self.H_hh_hg
            h_full = h_full + h_full @ A_hh_mix
            logits = logits + h_full + torch.log1p(lens) * self.full_len_weight

        # Semantic BGE + Char + Hadamard BGE-FM synergy residual
        logits = logits + (X_mean @ self.sym_bge) @ self.W_bge_sym + (X_mean @ self.sym_char) @ self.W_char_sym
        if self.W_bge_fm is not None:
            bge_pad = F.pad(self.sym_bge, (0, 0, 1, 0))
            bge_seq = bge_pad[symptoms_pad] * w_mean.unsqueeze(-1)
            bge_fm = 0.5 * (bge_seq.sum(dim=1).pow(2) - bge_seq.pow(2).sum(dim=1))
            logits = logits + bge_fm @ self.W_bge_fm

        if self.pair_emb is not None and pair_pad is not None:
            p_cnt = pair_pad.ne(0).sum(dim=1, keepdim=True).to(logits.dtype).clamp_min(1.0)
            logits = logits + self.pair_emb(pair_pad).sum(dim=1) / torch.sqrt(p_cnt)
        if self.exact_emb is not None and exact_ids is not None:
            logits = logits + self.exact_emb(exact_ids)

        # Deep residual multi-view KDHR GNN or Hypergraph-DCN
        z_s, z_h, views = self.encode_deep_nodes()
        z_s_pad = F.pad(z_s, (0, 0, 1, 0))
        seq = z_s_pad[symptoms_pad]
        x0 = (seq * w_norm.unsqueeze(-1)).sum(dim=1)
        if self.cfg.backbone == 'gnn':
            w_seq = seq * w_mean.unsqueeze(-1)
            fm_vec = 0.5 * (w_seq.sum(dim=1).pow(2) - w_seq.pow(2).sum(dim=1))
            pooled = x0 + self.fm_scale * self.fm_proj(fm_vec)
            z_set = pooled + 0.5 * self.set_ffn(pooled)
            if self.cfg.use_cosine_gnn:
                sc = self.deep_scale.exp().clamp(0.5, 30.0)
                logits = logits + sc * (F.normalize(z_set, dim=-1) @ F.normalize(z_h, dim=-1).T)
            else:
                sc = self.deep_scale.exp().clamp(0.02, 5.0)
                logits = logits + sc * (z_set @ z_h.T)
        else:
            xc = x0
            for cl in self.cross_layers:
                xc = cl(x0, xc)
            z_set = xc + 0.5 * self.deep_mlp(x0)
            sc = self.deep_scale.exp().clamp(0.02, 5.0)
            logits = logits + sc * (z_set @ z_h.T)

        if self.hh_refine_gamma is not None:
            probs = F.softmax(logits / self.cfg.refine_tau, dim=-1)
            logits = logits + self.hh_refine_gamma * (probs @ self.P_hh_refine)

        if return_views:
            return logits, views
        return logits


def _info_nce(v1, v2, mask, tau=0.25):
    idx = mask.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() < 4:
        return v1.new_tensor(0.0)
    a = F.normalize(v1[idx], dim=-1)
    b = F.normalize(v2[idx], dim=-1)
    sim = (a @ b.T) / tau
    labels = torch.arange(idx.numel(), device=sim.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def compute_ultimate_loss(logits, M_f1, W_f1, cfg: KDHRUltimateConfig, views=None, sym_seen=None, herb_seen=None):
    w_sum = W_f1.sum().clamp_min(1e-6)
    if cfg.loss_type == 'f1_bce':
        loss = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
    elif cfg.loss_type == 'f1_ce':
        log_p = F.log_softmax(logits, dim=-1)
        target = M_f1
        if cfg.label_smooth > 0.0:
            rm = M_f1.sum(dim=-1, keepdim=True)
            target = (1.0 - cfg.label_smooth) * M_f1 + cfg.label_smooth * (rm / logits.shape[1])
        loss = -(target * log_p).sum() / w_sum
    elif cfg.loss_type == 'f1_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        loss_ce = -(M_f1 * log_p).sum() / w_sum
        loss_bce = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
        loss = loss_ce + cfg.bce_weight * loss_bce
    elif cfg.loss_type == 'f1_asl_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        loss_ce = -(M_f1 * log_p).sum() / w_sum
        p_sig = torch.sigmoid(logits)
        neg_f = torch.pow(p_sig.detach(), cfg.asl_gamma_neg)
        loss_asl = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * neg_f * F.logsigmoid(-logits)).sum() / w_sum
        loss = loss_ce + cfg.bce_weight * loss_asl
    else:
        raise ValueError(cfg.loss_type)

    if cfg.cl_weight > 0.0 and views is not None and sym_seen is not None and herb_seen is not None:
        y_s, e_s, y_h, e_h = views
        loss = loss + cfg.cl_weight * (_info_nce(y_s, e_s, sym_seen, cfg.cl_tau) + _info_nce(y_h, e_h, herb_seen, cfg.cl_tau))
    return loss


def train_kdhr_ultimate_fold(
    data, tr_ids, va_ids, cfg: KDHRUltimateConfig,
    precomputed_priors=None, gb_kwargs=None, test_ids=None, seed=2026, threads=4, fixed_epoch=None,
):
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)

    graphs = build_fold_graphs(data, tr_ids)
    hg_ops = build_hypergraph_operators(data, tr_ids)
    if precomputed_priors is not None:
        tr_uid_prior, va_prior_np, ts_prior_np = precomputed_priors
    else:
        tr_uid_prior, va_prior_np, ts_prior_np = build_inner_oof_gb_priors(
            data, tr_ids, va_ids=va_ids, test_ids=test_ids, gb_kwargs=gb_kwargs,
        )

    ds = aggregate_unique_with_prior(data, tr_ids, tr_uid_prior)
    pair_vocab, exact_vocab = _build_pair_and_exact_vocabs(data['features'], tr_ids, cfg.min_pair_cnt, cfg.min_exact_cnt)
    pair_u, exact_u = _encode_pairs_and_exacts(ds['uniq_sets'], pair_vocab, exact_vocab)

    model = KDHRUltimate(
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
        elif any(t in name for t in ('bias', 'alpha', 'scale', 'beta', 'gamma', 'pow', 'len_weight', 'deg_gate', 'prior_')):
            g_nowd.append(p)
        else:
            g_deep.append(p)

    param_groups = [
        {'params': g_full, 'lr': cfg.lr_full, 'weight_decay': cfg.wd_full},
        {'params': g_bge, 'lr': cfg.lr_full * 0.8, 'weight_decay': cfg.wd_bge},
        {'params': g_pair, 'lr': cfg.lr_full * 1.1, 'weight_decay': cfg.wd_pair},
        {'params': g_exact, 'lr': cfg.lr_full * 1.1, 'weight_decay': cfg.wd_exact},
        {'params': g_deep, 'lr': cfg.lr_deep, 'weight_decay': cfg.wd_deep},
        {'params': g_nowd, 'lr': cfg.lr_deep * 1.5, 'weight_decay': 0.0},
    ]
    param_groups = [g for g in param_groups if g['params']]
    opt = torch.optim.AdamW(param_groups)
    total_ep = fixed_epoch if fixed_epoch is not None else cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=cfg.lr_deep * 0.02)

    x_u, M_f1, W_f1, prior_u = ds['x_pad'], ds['M_f1'], ds['W_f1'], ds['prior_u']
    n_u, total_w = x_u.shape[0], W_f1.sum().item()

    x_va = pad_symptom_lists(data['features'], va_ids) if va_ids is not None else None
    p_va = torch.from_numpy(va_prior_np) if va_prior_np is not None else None
    pair_va, exact_va = _encode_pairs_and_exacts([data['features'][u] for u in va_ids], pair_vocab, exact_vocab) if va_ids is not None else (None, None)

    x_ts = pad_symptom_lists(data['features'], test_ids) if test_ids is not None else None
    p_ts = torch.from_numpy(ts_prior_np) if ts_prior_np is not None else None
    pair_ts, exact_ts = _encode_pairs_and_exacts([data['features'][u] for u in test_ids], pair_vocab, exact_vocab) if test_ids is not None else (None, None)

    ema_state, best_f1, best_ep, best_va, best_state = None, -1.0, total_ep, None, None
    rng = np.random.default_rng(seed)

    for ep in range(1, total_ep + 1):
        model.train()
        perm = rng.permutation(n_u)
        for start in range(0, n_u, cfg.batch_size):
            b = torch.as_tensor(perm[start:start + cfg.batch_size], dtype=torch.long)
            logits, views = model(x_u[b], prior_u[b], pair_u[b], exact_u[b], return_views=True)
            w_ratio = W_f1[b].sum().item() / max(total_w * (len(b) / n_u), 1e-6)
            loss = compute_ultimate_loss(
                logits, M_f1[b], W_f1[b], cfg,
                views=views if start == 0 else None,
                sym_seen=graphs['sym_seen'], herb_seen=graphs['herb_seen'],
            ) * w_ratio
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
                va_scores = model(x_va, p_va, pair_va, exact_va).numpy()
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
                best_va = model(x_va, p_va, pair_va, exact_va).numpy()
                best_f1 = evaluate_score_matrix(best_va, va_ids, data['labels'])['f1@5']

    ts_scores = None
    if x_ts is not None and best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            ts_scores = model(x_ts, p_ts, pair_ts, exact_ts).numpy()

    return {'va_scores': best_va, 'ts_scores': ts_scores, 'best_f1': best_f1, 'best_epoch': best_ep, 'state_dict': best_state}
