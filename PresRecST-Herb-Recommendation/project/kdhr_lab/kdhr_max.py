"""KDHR-Max: Multi-View Decomposed Graph-Convolved Log-Odds + Deep KDHR GNN + Cross-Modal BGE/Char KG + Pairwise Synergy + EASE Refinement."""
from collections import Counter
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
    make_prescription_weights,
    pad_symptom_lists,
)


@dataclass
class KDHRMaxConfig:
    # Architecture switches
    dim: int = 128
    n_sh_layers: int = 2
    n_ss_layers: int = 2
    n_hh_layers: int = 2
    use_full_graph: bool = True      # Multi-view decomposed full-rank graph-convolved log-odds
    use_gnn_path: bool = True        # Deep multi-view KDHR GNN (S-MUGCN/H-MUGCN + S-GCN + H-KG-GCN + FM)
    use_bge_skip: bool = True        # Direct BGE + Char linear skip
    use_cross_modal_kg: bool = True  # Bilinear BGE_sym <-> BGE_herb semantic KG bridge
    use_sym_spec: bool = True        # Learnable per-symptom chief-complaint specificity weight
    use_pair_emb: bool = True        # Regularized sparse pairwise symptom-synergy log-odds
    min_pair_cnt: int = 3
    use_exact_emb: bool = False      # Optional exact multi-symptom set residual
    min_exact_cnt: int = 3
    use_hh_refine: bool = True       # Top-k H-H pairing residual refinement
    use_ease_refine: bool = True     # Closed-form EASE^R H-H residual refinement
    use_cosine_gnn: bool = False
    # Regularization
    dropout: float = 0.25
    node_dropout: float = 0.15
    cold_id_dropout: float = 0.15
    # Loss
    loss_type: str = 'f1_hybrid'     # 'f1_ce', 'f1_bce', 'f1_hybrid', 'f1_asl_hybrid'
    bce_weight: float = 0.25
    asl_gamma_neg: float = 2.0
    cl_weight: float = 0.015
    cl_tau: float = 0.25
    label_smooth: float = 0.0
    refine_tau: float = 1.5
    # Optimization
    lr_full: float = 1.6e-2
    lr_gnn: float = 6e-3
    wd_full: float = 2.0e-2
    wd_bge: float = 3.0e-2
    wd_pair: float = 5.0e-2
    wd_exact: float = 5.0e-2
    wd_gnn: float = 1.0e-3
    epochs: int = 36
    batch_size: int = 256
    eval_every: int = 3
    use_ema: bool = True
    ema_decay: float = 0.90
    freq_power: float = 1.0
    len_norm_init: float = 0.65
    weight_mode: str = 'f1'
    use_tcm_kg: bool = False
    use_transductive_ss: bool = False
    compute_ease: bool = True
    imp_weight_power: float = 0.0


def _center_norm(x):
    xc = x - x.mean(dim=0, keepdim=True)
    return F.normalize(xc, dim=-1)


def _build_pair_and_exact_vocabs(features, tr_ids, min_pair_cnt=3, min_exact_cnt=3):
    pair_cnt = Counter()
    set_cnt = Counter()
    for u in tr_ids:
        ss = tuple(sorted(features[u]))
        if len(ss) >= 2:
            set_cnt[ss] += 1
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    pair_cnt[(ss[i], ss[j])] += 1
    pair_vocab = {p: i + 1 for i, (p, c) in enumerate(sorted(pair_cnt.items())) if c >= min_pair_cnt}
    # Re-index cleanly 1..P
    pair_vocab = {p: idx + 1 for idx, p in enumerate(sorted(p for p, c in pair_cnt.items() if c >= min_pair_cnt))}
    exact_vocab = {st: idx + 1 for idx, st in enumerate(sorted(st for st, c in set_cnt.items() if c >= min_exact_cnt))}
    return pair_vocab, exact_vocab


def _encode_pairs_and_exacts(sym_sets, pair_vocab, exact_vocab):
    n = len(sym_sets)
    pair_lists = []
    exact_ids = np.zeros(n, dtype=np.int64)
    max_p = 1
    for i, ss in enumerate(sym_sets):
        st = tuple(sorted(ss))
        exact_ids[i] = exact_vocab.get(st, 0)
        ps = []
        if len(st) >= 2 and pair_vocab:
            for a in range(len(st)):
                for b in range(a + 1, len(st)):
                    pid = pair_vocab.get((st[a], st[b]))
                    if pid is not None:
                        ps.append(pid)
        pair_lists.append(ps)
        if len(ps) > max_p:
            max_p = len(ps)
    pair_pad = np.zeros((n, max_p), dtype=np.int64)
    for i, ps in enumerate(pair_lists):
        if ps:
            pair_pad[i, :len(ps)] = ps
    return torch.from_numpy(pair_pad), torch.from_numpy(exact_ids)


class KDHRMax(nn.Module):
    def __init__(self, sym_bge, herb_bge, graphs, cfg: KDHRMaxConfig, n_pairs=0, n_exacts=0):
        super().__init__()
        S, bge_d = sym_bge.shape
        H = herb_bge.shape[0]
        d = cfg.dim
        self.cfg = cfg
        self.S, self.H, self.d = S, H, d

        sym_bge_c = _center_norm(sym_bge)
        herb_bge_c = _center_norm(herb_bge)

        # Register graph & semantic buffers
        for k in [
            'A_sh', 'A_ss', 'A_hh', 'P_hh_refine', 'B_ease',
            'A_ss_cooc_off', 'A_ss_func_off', 'A_ss_sem_off', 'A_sh_2hop_off',
            'A_hh_cooc_off', 'A_hh_sem_off',
            'sym_char', 'herb_char', 'sym_idf', 'sym_seen', 'herb_seen',
        ]:
            self.register_buffer(k, graphs[k])
        self.register_buffer('sym_bge', sym_bge_c)
        self.register_buffer('herb_bge', herb_bge_c)

        # Learnable symptom pooling controls
        self.len_pow_raw = nn.Parameter(torch.tensor(math.log(cfg.len_norm_init / (1.0 - cfg.len_norm_init))))
        self.idf_pow_raw = nn.Parameter(torch.tensor(0.5))
        if cfg.use_sym_spec:
            self.sym_spec = nn.Parameter(torch.zeros(S))
        else:
            self.register_parameter('sym_spec', None)

        # === PATH 1: Full-Rank Multi-View Decomposed Graph-Convolved Log-Odds ===
        if cfg.use_full_graph:
            self.W_full = nn.Parameter(torch.zeros(S, H))
            self.beta_ss_cooc = nn.Parameter(torch.tensor(0.15))
            self.beta_ss_func = nn.Parameter(torch.tensor(0.15))
            self.beta_ss_sem = nn.Parameter(torch.tensor(0.18))
            self.beta_sh_2hop = nn.Parameter(torch.tensor(0.10))
            self.beta_hh_cooc = nn.Parameter(torch.tensor(0.08))
            self.beta_hh_sem = nn.Parameter(torch.tensor(0.04))
            self.full_len_weight = nn.Parameter(torch.zeros(1, H))

        # === PATH 2: Direct BGE + Char Skip & Cross-Modal Semantic KG Bridge ===
        if cfg.use_bge_skip:
            self.W_bge_sym = nn.Parameter(torch.zeros(bge_d, H))
            self.W_char_sym = nn.Parameter(torch.zeros(graphs['sym_char'].shape[1], H))
        if cfg.use_cross_modal_kg:
            kg_r = 64
            self.kg_sym_u = nn.Linear(bge_d, kg_r, bias=False)
            self.kg_herb_u = nn.Linear(bge_d, kg_r, bias=False)
            nn.init.normal_(self.kg_sym_u.weight, std=0.05)
            nn.init.normal_(self.kg_herb_u.weight, std=0.05)

        # === PATH 3: Sparse Pairwise Symptom Synergy & Exact Set Residuals ===
        if cfg.use_pair_emb and n_pairs > 0:
            self.pair_emb = nn.Embedding(n_pairs + 1, H, padding_idx=0)
            nn.init.zeros_(self.pair_emb.weight)
        else:
            self.pair_emb = None
        if cfg.use_exact_emb and n_exacts > 0:
            self.exact_emb = nn.Embedding(n_exacts + 1, H, padding_idx=0)
            nn.init.zeros_(self.exact_emb.weight)
        else:
            self.exact_emb = None

        # === PATH 4: Deep Multi-View KDHR GNN (S-MUGCN/H-MUGCN + S-GCN + H-KG-GCN + FM) ===
        if cfg.use_gnn_path:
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

        # === PATH 5: Bias + Second-Order Herb-Herb Pairing & EASE Refinement ===
        prior = graphs['herb_log_prior']
        self.herb_bias = nn.Parameter(0.35 * (prior - prior.mean()))
        self.hh_refine_gamma = nn.Parameter(torch.tensor(0.08)) if cfg.use_hh_refine else None
        self.ease_refine_gamma = nn.Parameter(torch.tensor(0.05)) if cfg.use_ease_refine else None

        self.node_drop = nn.Dropout(cfg.node_dropout)

    def _pool_weights(self, symptoms_pad):
        valid = symptoms_pad.ne(0)
        idf_pad = F.pad(self.sym_idf, (1, 0), value=0.0)
        idf = idf_pad[symptoms_pad]
        w = torch.pow(idf.clamp_min(1e-4), self.idf_pow_raw.clamp(0.0, 2.0))
        if self.sym_spec is not None:
            spec_pad = F.pad(self.sym_spec.clamp(-2.0, 2.0), (1, 0), value=0.0)
            w = w * torch.exp(spec_pad[symptoms_pad])
        w = w * valid.to(idf.dtype)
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

        # S-H Multi-Hop LightGCN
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

        # S-S Multi-Hop GCN
        es = x_sd
        ss_hops = [es]
        for _ in range(self.cfg.n_ss_layers):
            es = self.A_ss @ es
            ss_hops.append(es)
        wss = F.softmax(self.ss_alpha, dim=0)
        e_s = x_s + 0.5 * self.ss_proj(sum(wss[l] * ss_hops[l] for l in range(len(ss_hops))))

        # H-H + BGE Knowledge GCN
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
        views = None

        # Dense sparse-pooled symptom profiles [B, S]
        X_sym = logits.new_zeros((B, self.S + 1))
        X_sym.scatter_add_(1, symptoms_pad, w_norm)
        X_sym = X_sym[:, 1:]
        X_mean = logits.new_zeros((B, self.S + 1))
        X_mean.scatter_add_(1, symptoms_pad, w_mean)
        X_mean = X_mean[:, 1:]

        # --- Path 1: Multi-View Decomposed Full-Rank Graph-Convolved Log-Odds ---
        if self.cfg.use_full_graph:
            W_seen = self.W_full * self.sym_seen.unsqueeze(-1)
            if self.training and self.cfg.cold_id_dropout > 0.0:
                keep = (torch.rand(self.S, 1, device=W_seen.device) >= self.cfg.cold_id_dropout).to(W_seen.dtype)
                W_seen = W_seen * keep
            b_cooc = self.beta_ss_cooc.clamp(-0.2, 1.5)
            b_func = self.beta_ss_func.clamp(-0.2, 1.5)
            b_sem = self.beta_ss_sem.clamp(0.0, 1.5)
            b_sh2 = self.beta_sh_2hop.clamp(-0.2, 1.5)
            # Optimal left-to-right associativity: (X_sym @ (I + A_ss_mix)) @ W_seen @ (I + A_hh_mix) -> 8x faster!
            A_ss_mix = (
                b_cooc * self.A_ss_cooc_off
                + b_func * self.A_ss_func_off
                + b_sem * self.A_ss_sem_off
                + b_sh2 * self.A_sh_2hop_off
            )
            cold_boost = (1.0 - self.sym_seen).unsqueeze(-1) * (1.0 - b_sem).clamp_min(0.0)
            A_ss_mix = A_ss_mix + cold_boost * self.A_ss_sem_off
            X_prop = X_sym + X_sym @ A_ss_mix
            h_full = X_prop @ W_seen

            b_hhc = self.beta_hh_cooc.clamp(-0.3, 1.0)
            b_hhs = self.beta_hh_sem.clamp(-0.2, 1.0)
            A_hh_mix = b_hhc * self.A_hh_cooc_off + b_hhs * self.A_hh_sem_off
            h_full = h_full + h_full @ A_hh_mix
            logits = logits + h_full + torch.log1p(lens) * self.full_len_weight

        # --- Path 2: Direct BGE + Char Skip & Cross-Modal Semantic KG ---
        if self.cfg.use_bge_skip:
            logits = logits + (X_mean @ self.sym_bge) @ self.W_bge_sym + (X_mean @ self.sym_char) @ self.W_char_sym
        if self.cfg.use_cross_modal_kg:
            q_kg = self.kg_sym_u(X_mean @ self.sym_bge)
            h_kg = self.kg_herb_u(self.herb_bge)
            logits = logits + (q_kg @ h_kg.T) / math.sqrt(q_kg.shape[-1])

        # --- Path 3: Sparse Pairwise Symptom Synergy & Exact Multi-Sym Set ---
        if self.pair_emb is not None and pair_pad is not None:
            p_valid = pair_pad.ne(0)
            p_cnt = p_valid.sum(dim=1, keepdim=True).to(logits.dtype).clamp_min(1.0)
            p_sum = self.pair_emb(pair_pad).sum(dim=1)
            logits = logits + p_sum / torch.sqrt(p_cnt)
        if self.exact_emb is not None and exact_ids is not None:
            logits = logits + self.exact_emb(exact_ids)

        # --- Path 4: Deep Multi-View KDHR GNN ---
        if self.cfg.use_gnn_path:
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

        # --- Path 5: Second-Order H-H Pairing & EASE Refinement ---
        # Only apply expensive H-H matmul on batches during training? No, fast single dense matmul!
        delta = None
        if self.hh_refine_gamma is not None:
            probs = F.softmax(logits / self.cfg.refine_tau, dim=-1)
            delta = self.hh_refine_gamma * (probs @ self.P_hh_refine)
        if self.ease_refine_gamma is not None:
            sig = torch.sigmoid(logits)
            e_delta = self.ease_refine_gamma * (sig @ self.B_ease)
            delta = e_delta if delta is None else (delta + e_delta)
        if delta is not None:
            logits = logits + delta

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


def compute_max_loss(logits, M_f1, W_f1, cfg: KDHRMaxConfig, views=None, sym_seen=None, herb_seen=None):
    w_sum = W_f1.sum().clamp_min(1e-6)
    if cfg.loss_type == 'f1_ce':
        log_p = F.log_softmax(logits, dim=-1)
        target = M_f1
        if cfg.label_smooth > 0.0:
            rm = M_f1.sum(dim=-1, keepdim=True)
            target = (1.0 - cfg.label_smooth) * M_f1 + cfg.label_smooth * (rm / logits.shape[1])
        loss = -(target * log_p).sum() / w_sum
    elif cfg.loss_type == 'f1_bce':
        loss = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
    elif cfg.loss_type == 'f1_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        target = M_f1
        if cfg.label_smooth > 0.0:
            rm = M_f1.sum(dim=-1, keepdim=True)
            target = (1.0 - cfg.label_smooth) * M_f1 + cfg.label_smooth * (rm / logits.shape[1])
        loss_ce = -(target * log_p).sum() / w_sum
        loss_bce = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * F.logsigmoid(-logits)).sum() / w_sum
        loss = loss_ce + cfg.bce_weight * loss_bce
    elif cfg.loss_type == 'f1_asl_hybrid':
        log_p = F.log_softmax(logits, dim=-1)
        loss_ce = -(M_f1 * log_p).sum() / w_sum
        p_sig = torch.sigmoid(logits)
        # Asymmetric Focal focusing on hard negative herbs (p_sig^gamma_neg)
        neg_focus = torch.pow(p_sig.detach(), cfg.asl_gamma_neg)
        loss_asl = -(M_f1 * F.logsigmoid(logits) + (W_f1.unsqueeze(-1) - M_f1) * neg_focus * F.logsigmoid(-logits)).sum() / w_sum
        loss = loss_ce + cfg.bce_weight * loss_asl
    else:
        raise ValueError(cfg.loss_type)

    if cfg.cl_weight > 0.0 and views is not None and sym_seen is not None and herb_seen is not None:
        y_s, e_s, y_h, e_h = views
        loss = loss + cfg.cl_weight * (_info_nce(y_s, e_s, sym_seen, cfg.cl_tau) + _info_nce(y_h, e_h, herb_seen, cfg.cl_tau))
    return loss


def train_kdhr_max_fold(
    data,
    tr_ids,
    va_ids,
    cfg: KDHRMaxConfig,
    graph_kwargs=None,
    sample_weights=None,
    test_ids=None,
    seed=2026,
    threads=4,
    fixed_epoch=None,
):
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)

    gkw = dict(graph_kwargs or {})
    if cfg.weight_mode != 'f1':
        gkw.setdefault('weight_mode', cfg.weight_mode)
    if cfg.use_tcm_kg:
        gkw.setdefault('use_tcm_kg', True)
    if cfg.use_transductive_ss:
        gkw.setdefault('use_transductive_ss', True)
    gkw.setdefault('compute_ease', cfg.compute_ease)
    graphs = build_fold_graphs(data, tr_ids, **gkw)
    imp_w = None
    if sample_weights is not None and cfg.imp_weight_power > 0.0:
        imp_w = {u: float(sample_weights[u] ** cfg.imp_weight_power) for u in tr_ids}
    p_weights = None if cfg.weight_mode == 'f1' else make_prescription_weights(data, tr_ids, weight_mode=cfg.weight_mode)
    ds = build_unique_symptom_dataset(data['features'], data['labels'], tr_ids, data['num_herbs'], importance_weights=imp_w, presc_weights=p_weights)

    pair_vocab, exact_vocab = _build_pair_and_exact_vocabs(
        data['features'], tr_ids, min_pair_cnt=cfg.min_pair_cnt, min_exact_cnt=cfg.min_exact_cnt
    )
    pair_u, exact_u = _encode_pairs_and_exacts(ds['uniq_sets'], pair_vocab, exact_vocab)

    model = KDHRMax(
        torch.from_numpy(data['sym_bge']),
        torch.from_numpy(data['herb_bge']),
        graphs,
        cfg,
        n_pairs=len(pair_vocab),
        n_exacts=len(exact_vocab),
    )

    # Fine-grained optimizer param groups
    g_full, g_bge, g_pair, g_exact, g_gnn, g_nowd = [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == 'W_full':
            g_full.append(p)
        elif name in ('W_bge_sym', 'W_char_sym') or name.startswith('kg_'):
            g_bge.append(p)
        elif name.startswith('pair_emb'):
            g_pair.append(p)
        elif name.startswith('exact_emb'):
            g_exact.append(p)
        elif any(t in name for t in ('bias', 'alpha', 'scale', 'beta', 'gamma', 'pow', 'len_weight')):
            g_nowd.append(p)
        elif name == 'sym_spec':
            g_gnn.append(p)
        else:
            g_gnn.append(p)

    param_groups = [
        {'params': g_full, 'lr': cfg.lr_full, 'weight_decay': cfg.wd_full},
        {'params': g_bge, 'lr': cfg.lr_full * 0.8, 'weight_decay': cfg.wd_bge},
        {'params': g_pair, 'lr': cfg.lr_full * 1.2, 'weight_decay': cfg.wd_pair},
        {'params': g_exact, 'lr': cfg.lr_full * 1.2, 'weight_decay': cfg.wd_exact},
        {'params': g_gnn, 'lr': cfg.lr_gnn, 'weight_decay': cfg.wd_gnn},
        {'params': g_nowd, 'lr': cfg.lr_gnn * 1.5, 'weight_decay': 0.0},
    ]
    param_groups = [g for g in param_groups if g['params']]
    opt = torch.optim.AdamW(param_groups)
    total_epochs = fixed_epoch if fixed_epoch is not None else cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=cfg.lr_gnn * 0.02)

    x_u, M_f1, W_f1 = ds['x_pad'], ds['M_f1'], ds['W_f1']
    if cfg.freq_power != 1.0:
        sc = torch.pow(W_f1.clamp_min(1e-6), cfg.freq_power - 1.0)
        M_f1 = M_f1 * sc.unsqueeze(-1)
        W_f1 = W_f1 * sc

    n_u = x_u.shape[0]
    total_w = W_f1.sum().item()

    x_va = pad_symptom_lists(data['features'], va_ids) if va_ids is not None else None
    pair_va, exact_va = (
        _encode_pairs_and_exacts([data['features'][u] for u in va_ids], pair_vocab, exact_vocab)
        if va_ids is not None else (None, None)
    )
    x_ts = pad_symptom_lists(data['features'], test_ids) if test_ids is not None else None
    pair_ts, exact_ts = (
        _encode_pairs_and_exacts([data['features'][u] for u in test_ids], pair_vocab, exact_vocab)
        if test_ids is not None else (None, None)
    )

    ema_state = None
    best_f1 = -1.0
    best_epoch = total_epochs
    best_va_scores = None
    best_state = None
    rng = np.random.default_rng(seed)

    for ep in range(1, total_epochs + 1):
        model.train()
        perm = rng.permutation(n_u)
        for start in range(0, n_u, cfg.batch_size):
            b = torch.as_tensor(perm[start:start + cfg.batch_size], dtype=torch.long)
            logits, views = model(x_u[b], pair_u[b], exact_u[b], return_views=True)
            frac = len(b) / n_u
            w_ratio = W_f1[b].sum().item() / max(total_w * frac, 1e-6)
            loss = compute_max_loss(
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

        if fixed_epoch is None and x_va is not None and (ep % cfg.eval_every == 0 or ep == total_epochs):
            saved = None
            if cfg.use_ema and ema_state is not None:
                saved = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_state)
            model.eval()
            with torch.inference_mode():
                va_scores = model(x_va, pair_va, exact_va).numpy()
            rep = evaluate_score_matrix(va_scores, va_ids, data['labels'])
            if rep['f1@5'] > best_f1:
                best_f1 = rep['f1@5']
                best_epoch = ep
                best_va_scores = va_scores.copy()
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
                best_va_scores = model(x_va, pair_va, exact_va).numpy()
                best_f1 = evaluate_score_matrix(best_va_scores, va_ids, data['labels'])['f1@5']

    ts_scores = None
    if x_ts is not None and best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            ts_scores = model(x_ts, pair_ts, exact_ts).numpy()

    return {
        'va_scores': best_va_scores,
        'ts_scores': ts_scores,
        'best_f1': best_f1,
        'best_epoch': best_epoch,
        'state_dict': best_state,
    }


def run_kdhr_max_cv(name, data, splits, cfg: KDHRMaxConfig, sample_weights=None, graph_kwargs=None, predict_test=False, seed=2026):
    t0 = time.time()
    uid2idx = {u: i for i, u in enumerate(data['train_ids'])}
    oof = np.zeros((len(data['train_ids']), data['num_herbs']), dtype=np.float32)
    ts_list, eps = [], []
    slice_tot = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
    for fold, (tr_ids, va_ids) in enumerate(splits):
        res = train_kdhr_max_fold(
            data, tr_ids, va_ids, cfg,
            graph_kwargs=graph_kwargs,
            sample_weights=sample_weights,
            test_ids=data['test_ids'] if predict_test else None,
            seed=seed + fold,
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
