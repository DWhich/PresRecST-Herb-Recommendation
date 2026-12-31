"""PresRecST++ (Upgraded Dong et al., JAMIA 2024):
1. VanillaPresRecST4PD: Faithful replica of official `PresRecST-master/script/model.py` (for honest baseline!).
2. PresRecSTPlus: Full 3-stage multi-task 理-法-方-药 (Symptom -> SDM -> TMM -> HRM) architecture:
   - Fixes official `BatchNorm1d(d, d)` (eps=64!) bug -> LayerNorm + GELU + Dropout + gated residuals
   - Fixes linear unscaled SDM/TMM matmul -> temperature-scaled multi-head softmax/sigmoid attention
   - Restores full 4-layer SDTKG heterogeneous LightGCN (S <-> SD <-> TM <-> H + transductive S-S/HG + H-H KG)
   - Restores full multi-task loss: L = L_HR(Exact-F1 Dedup-EM) + a_SD*L_SD(ZangFu+NMF) + a_TD*L_TD(28 Efficacies) + a_CL*L_CL
   - Adds explicit symbolic TCM reasoning bypass: sigmoid(z_sd) @ A_sd_h + sigmoid(z_tm) @ A_tm_h
   - Supports 3 progressive reasoning heads:
       * 'sdtkg_mlp'   : Faithful PresRecST Res1/Res2/Res3 progressive SDM -> TMM -> HRM
       * 'cross_attn'  : Multi-head Cross-Symptom SDM (unpooled symptom sequence -> disentangled syndromes -> TMM -> HRM)
       * 'syndrome_moe': Syndrome-routed Mixture of 8 Herb-Decoder Experts (adapts HRM subspace to inferred syndrome!)
   - Supports dual-path full-rank graph-convolved residual (`W_full` + BGE + Char + BGE-FM + pair + exact)
   - Supports flexible Bayesian/Kernel prior modes: 'none' (pure standalone!), 'gb', 'krr', 'dual' (query-gated GB_R5 + HyperKRR_P100!)
   - Supports 2nd-order 君臣佐使 H-H refinement (`P_hh_refine` + `A_hh_kg_off`) & 3-snapshot SWA-EMA!
"""
from collections import defaultdict
import copy
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from kdhr_lab.cv_utils import evaluate_score_matrix
from kdhr_lab.graph_builder import (
    build_fold_graphs,
    make_prescription_weights,
    pad_symptom_lists,
)
from kdhr_lab.kdhr_apex import _build_redund_tensor, _info_nce
from kdhr_lab.kdhr_hyper_dcn import CrossLayerV2, build_hypergraph_operators
from kdhr_lab.kdhr_max import _build_pair_and_exact_vocabs, _center_norm, _encode_pairs_and_exacts
from presrecst_lab.sdtkg_and_priors import build_sdtkg_fold, get_or_build_dual_priors


class VanillaPresRecST4PD(nn.Module):
    """Exact faithful port of `PresRecST-master/script/model.py` (including its BatchNorm1d(d, d) eps=d!)."""
    def __init__(self, S=390, H=805, d=64, n_syn=50, n_treat=75):
        super().__init__()
        self.sym_embedding = nn.Embedding(S, d)
        self.syn_embedding = nn.Embedding(n_syn, d)
        self.treat_embedding = nn.Embedding(n_treat, d)
        self.herb_embedding = nn.Embedding(H, d)
        self.mlp_sym = nn.Linear(d, d)
        self.mlp_treat_2 = nn.Linear(d * 2, d)
        self.bn_layer1 = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d, d), nn.ReLU(), nn.Linear(d, d))
        self.bn_layer2 = nn.Sequential(nn.Linear(2 * d, d), nn.BatchNorm1d(d, d), nn.ReLU(), nn.Linear(d, d))
        self.bn_layer3 = nn.Sequential(nn.Linear(3 * d, d), nn.BatchNorm1d(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, sym_oh):
        sym_agg = self.bn_layer1(self.mlp_sym(sym_oh @ self.sym_embedding.weight))
        judge_syn = sym_agg @ self.syn_embedding.weight.T
        get_syn = judge_syn @ self.syn_embedding.weight
        syn_agg = self.bn_layer2(torch.cat((sym_agg, get_syn), dim=-1))
        judge_tr = syn_agg @ self.treat_embedding.weight.T
        get_tr = judge_tr @ self.treat_embedding.weight
        treat_agg = self.mlp_treat_2(torch.cat((get_syn, get_tr), dim=-1))
        treat_agg = self.bn_layer3(torch.cat((sym_agg, syn_agg, treat_agg), dim=-1))
        return treat_agg @ self.herb_embedding.weight.T


def train_vanilla_presrecst_fold(data, tr_ids, va_ids, test_ids=None, epochs=30, batch_size=64, lr=1e-4, wd=7e-3, seed=2022, threads=4, shuffle=False):
    torch.set_num_threads(threads)
    torch.manual_seed(seed); np.random.seed(seed)
    S, H = data['num_symptoms'], data['num_herbs']
    feats, labs = data['features'], data['labels']

    def _to_oh(uids, with_y=False):
        X = np.zeros((len(uids), S), dtype=np.float32)
        Y = np.zeros((len(uids), H), dtype=np.float32) if with_y else None
        for i, u in enumerate(uids):
            X[i, feats[u]] = 1.0
            if with_y:
                Y[i, list(labs[u])] = 1.0
        return torch.from_numpy(X), (torch.from_numpy(Y) if with_y else None)

    Xtr, Ytr = _to_oh(tr_ids, True)
    Xva, _ = _to_oh(va_ids, False)
    Xts, _ = _to_oh(test_ids, False) if test_ids is not None else (None, None)

    model = VanillaPresRecST4PD(S, H, d=64)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.8)
    crit = nn.BCEWithLogitsLoss(reduction='sum')
    rng = np.random.default_rng(seed)
    n = len(tr_ids)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n) if shuffle else np.arange(n)
        for st in range(0, n, batch_size):
            b = order[st:st + batch_size]
            if len(b) < 2:
                continue
            bt = torch.as_tensor(b, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[bt]), Ytr[bt])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.inference_mode():
        va_sc = model(Xva).numpy()
        ts_sc = model(Xts).numpy() if Xts is not None else None
    return {'va_scores': va_sc, 'ts_scores': ts_sc}


@dataclass
class PresRecSTPlusConfig:
    arch: str = 'sdtkg_mlp'         # 'sdtkg_mlp', 'cross_attn', 'syndrome_moe', 'hyper_dcn_st', 'cross_attn_dcn', 'cross_attn_moe'
    dim: int = 160
    n_latent_sd: int = 36           # + 26 Zang-Fu = 62 syndromes total
    n_latent_tm: int = 16           # + 28 Pharmacopoeia efficacies = 44 treatment methods total
    n_sdtkg_layers: int = 2
    n_heads: int = 4
    n_experts: int = 8              # for 'syndrome_moe'
    use_sdtkg_gnn: bool = True
    use_multitask: bool = True
    use_symbolic_st: bool = True    # Explicit P(SD|S)@A_sd_h + P(TM|S)@A_tm_h bypass!
    use_bge_char: bool = True
    use_bge_fm: bool = True
    use_decorr: bool = True
    use_full_resid: bool = True
    use_pair_emb: bool = True
    use_exact_emb: bool = True
    exact_drop_prob: float = 0.22
    min_pair_cnt: int = 3
    min_exact_cnt: int = 3
    use_hh_refine: bool = True
    use_cosine_hrm: bool = False
    use_transductive_ss: bool = True
    prior_mode: str = 'dual'        # 'none', 'gb', 'krr', 'dual'
    prior_noise_std: float = 0.03
    prior_drop_prob: float = 0.04
    # Regularization
    dropout: float = 0.25
    node_dropout: float = 0.15
    cold_id_dropout: float = 0.18
    # Multi-task Loss & Weighting
    weight_mode: str = 'dedup_f1_em065'
    loss_type: str = 'f1_bce'       # 'f1_bce', 'f1_ce', 'f1_hybrid', 'f1_asl_hybrid'
    bce_weight: float = 0.30
    asl_gamma_neg: float = 1.8
    alpha_sd: float = 0.08
    alpha_tm: float = 0.10
    cl_weight: float = 0.015
    cl_tau: float = 0.25
    refine_tau: float = 1.5
    st_attn_temp: float = 1.0
    # Optimization
    lr_full: float = 8.0e-3
    lr_deep: float = 4.0e-3
    wd_full: float = 5.5e-2
    wd_st2h: float = 9.0e-2
    wd_bge: float = 5.5e-2
    wd_pair: float = 8.0e-2
    wd_exact: float = 1.0e-1
    wd_deep: float = 1.8e-3
    epochs: int = 20
    batch_size: int = 384
    use_ema: bool = True
    ema_decay: float = 0.90
    use_swa_ema: bool = True
    swa_snapshots: int = 3          # 3: (T-4, T-2, T); 5: (T-6, T-4, T-3, T-2, T)
    len_norm_init: float = 0.55
    use_pos_order: bool = False     # Authentic TCM 主症/次症/兼症 sequence ordering!
    pos_decay_init: float = 0.35
    use_pos_emb: bool = True
    spike_debias: float = 0.0       # Strictly fold-local per-1000-row-bin herb outlier capping


class PresRecSTPlus(nn.Module):
    """Full 3-Stage Multi-Task SDTKG PresRecST++ (理-法-方-药)."""
    def __init__(self, sym_bge, herb_bge, graphs, hg_ops, sdtkg, S_redund, cfg: PresRecSTPlusConfig, n_pairs=0, n_exacts=0):
        super().__init__()
        self.cfg = cfg
        S, bge_d = sym_bge.shape
        H = herb_bge.shape[0]
        K_sd = sdtkg['K_sd']
        n_tm_obs = sdtkg['n_tm']
        K_tm = n_tm_obs + cfg.n_latent_tm
        d = cfg.dim
        self.S, self.H, self.K_sd, self.n_tm_obs, self.K_tm, self.d = S, H, K_sd, n_tm_obs, K_tm, d

        # Static graph buffers
        for k in [
            'A_sh', 'A_ss', 'A_hh', 'P_hh_refine',
            'A_ss_cooc_off', 'A_ss_func_off', 'A_ss_sem_off',
            'A_hh_cooc_off', 'A_hh_kg_off', 'herb_kg', 'sym_eff_kg', 'M_sh_kg',
            'sym_char', 'herb_char', 'sym_idf', 'sym_seen', 'herb_seen',
        ]:
            self.register_buffer(k, graphs[k])
        for k, v in hg_ops.items():
            self.register_buffer(k, v)
        for k in ['A_s_sd_sym', 'A_sd_tm_sym', 'A_tm_h_sym', 'A_tm_h_col', 'A_sd_h_sym', 'A_sd_h_col', 'sd_init_feat', 'herb_tm_bin']:
            self.register_buffer(k, sdtkg[k])
        self.register_buffer('sym_bge', _center_norm(sym_bge))
        self.register_buffer('herb_bge', _center_norm(herb_bge))
        self.register_buffer('sym_log_df', torch.log1p(torch.from_numpy(graphs['sym_df'].astype(np.float32))))
        self.register_buffer('S_redund', S_redund)

        kg_h_dim = graphs['herb_kg'].shape[1]
        kg_s_dim = graphs['sym_eff_kg'].shape[1]

        # === 1. Prior Fusion Gate (none / gb / krr / query-gated dual GB+KRR!) ===
        if cfg.prior_mode == 'none' and 'herb_log_prior' in graphs:
            # Initialize bias to exact Bernoulli log-odds prior so prior-free models converge immediately!
            lp = graphs['herb_log_prior'].clamp(-10.0, -0.05)
            p_init = torch.exp(lp).clamp(1e-5, 0.95)
            self.herb_bias = nn.Parameter(torch.log(p_init / (1.0 - p_init)).clone())
        else:
            self.herb_bias = nn.Parameter(torch.zeros(H))
        if cfg.prior_mode == 'gb':
            self.w_gb = nn.Parameter(torch.tensor(0.95))
            self.w_gb_len = nn.Parameter(torch.tensor(0.0))
        elif cfg.prior_mode == 'krr':
            self.w_krr = nn.Parameter(torch.tensor(0.90))
            self.w_krr_len = nn.Parameter(torch.tensor(0.0))
        elif cfg.prior_mode == 'dual':
            # Smooth query-context gate conditioned on [is_single, log1p(|S|), min_sym_log_df, mean_sym_log_df]
            self.prior_gate = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 2))
            nn.init.zeros_(self.prior_gate[-1].weight)
            with torch.no_grad():
                self.prior_gate[-1].bias.copy_(torch.tensor([0.55, 0.45]))
            self.prior_total_scale = nn.Parameter(torch.tensor(1.02))
            # Mild per-herb reliability shift between GB and KRR
            self.prior_h_shift = nn.Parameter(torch.zeros(1, H))

        # === 2. Symptom Set Pooling (IDF + Specificity + Redundancy Decorrelation + Length Norm) ===
        self.len_pow_raw = nn.Parameter(torch.tensor(math.log(cfg.len_norm_init / (1.0 - cfg.len_norm_init))))
        self.idf_pow_raw = nn.Parameter(torch.tensor(0.45))
        self.sym_spec = nn.Parameter(torch.zeros(S))
        if cfg.use_decorr:
            self.decorr_eta = nn.Parameter(torch.tensor(0.8))
        if cfg.use_pos_order:
            # softplus(raw) == pos_decay_init
            pd0 = max(cfg.pos_decay_init, 1e-3)
            self.pos_decay_raw = nn.Parameter(torch.tensor(math.log(math.expm1(pd0))))
            if cfg.use_pos_emb:
                self.pos_emb = nn.Embedding(24, d)
                nn.init.normal_(self.pos_emb.weight, std=0.04)
            else:
                self.pos_emb = None
        else:
            self.pos_emb = None

        # === 3. 4-Layer SDTKG Node Representations (E_S, E_SD, E_TM, E_H) ===
        self.sym_id_emb = nn.Embedding(S, d)
        self.herb_id_emb = nn.Embedding(H, d)
        self.sd_id_emb = nn.Embedding(K_sd, d)
        self.tm_id_emb = nn.Embedding(K_tm, d)
        nn.init.normal_(self.sym_id_emb.weight, std=0.14)
        nn.init.normal_(self.herb_id_emb.weight, std=0.14)
        nn.init.normal_(self.sd_id_emb.weight, std=0.14)
        nn.init.normal_(self.tm_id_emb.weight, std=0.14)

        self.sd_feat_proj = nn.Sequential(nn.Linear(54, d), nn.GELU(), nn.Linear(d, d))
        self.tm_feat_proj = nn.Sequential(nn.Linear(n_tm_obs, d), nn.GELU(), nn.Linear(d, d))
        if cfg.use_bge_char:
            self.sym_sem_proj = nn.Sequential(nn.Linear(bge_d + kg_s_dim, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.herb_kg_proj = nn.Sequential(nn.Linear(kg_h_dim, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.herb_sem_proj = nn.Sequential(nn.Linear(bge_d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            self.herb_kg_gate = nn.Linear(2 * d, d)
        if cfg.use_sdtkg_gnn:
            self.g_s_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.35]))
            self.g_h_alpha = nn.Parameter(torch.tensor([1.0, 0.0, -0.35]))
            self.g_sd_alpha = nn.Parameter(torch.tensor([0.8, 0.2]))
            self.g_tm_alpha = nn.Parameter(torch.tensor([0.8, 0.2]))

        self.node_drop = nn.Dropout(cfg.node_dropout)

        # === 4. PresRecST 3-Stage Progressive Reasoning (SDM -> TMM -> HRM with Res1/Res2/Res3) ===
        self.sym_enc = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.sd_q_proj = nn.Linear(d, d)
        self.sd_k_proj = nn.Linear(d, d)
        self.sd_bias = nn.Parameter(torch.zeros(K_sd))
        self.tm_q_proj = nn.Linear(d, d)
        self.tm_k_proj = nn.Linear(d, d)
        self.tm_bias = nn.Parameter(torch.zeros(K_tm))

        if cfg.arch in ('cross_attn', 'cross_attn_dcn', 'cross_attn_moe'):
            # Unpooled Cross-Symptom SDM: syndrome prototypes query individual patient symptoms!
            self.sd_cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
            self.sd_cross_ln = nn.LayerNorm(d)
            self.tm_cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
            self.tm_cross_ln = nn.LayerNorm(d)
            self.sd_score_head = nn.Linear(d, 1)
            self.tm_score_head = nn.Linear(d, 1)
        if cfg.arch in ('hyper_dcn_st', 'cross_attn_dcn'):
            self.dcn_layers = nn.ModuleList([CrossLayerV2(d, rank=48, dropout=cfg.dropout) for _ in range(2)])
        if cfg.arch in ('syndrome_moe', 'cross_attn_moe'):
            # Syndrome-routed Mixture of Herb-Decoder Experts!
            self.moe_gate = nn.Linear(d + K_sd, cfg.n_experts)
            self.moe_experts = nn.ModuleList([
                nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
                for _ in range(cfg.n_experts)
            ])
            self.moe_scale = nn.Parameter(torch.tensor(0.35))

        # Res1-like (SDM output), Res2-like (TMM), Res3-like (HRM input) — fixed LayerNorm!
        self.res1_block = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.res2_mix = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.res3_block = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.LayerNorm(2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
        self.hrm_ln = nn.LayerNorm(d)
        self.herb_out_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.deep_scale = nn.Parameter(
            torch.tensor(math.log(6.0) if cfg.use_cosine_hrm else math.log(0.9 / math.sqrt(d)))
        )

        # Explicit symbolic 理-法-方-药 bypass (predicted syndrome/treatment -> herb via SDTKG!)
        if cfg.use_symbolic_st:
            self.alpha_sd2h = nn.Parameter(torch.tensor(0.18))
            self.alpha_tm2h = nn.Parameter(torch.tensor(0.22))
            self.W_sd2h = nn.Parameter(torch.zeros(K_sd, H))
            self.W_tm2h = nn.Parameter(torch.zeros(K_tm, H))

        # === 5. Dual-Path Full-Rank Graph-Convolved Residual (preserves sharp exact probabilities!) ===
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
            self.beta_hh_kg = nn.Parameter(torch.tensor(0.08))
            self.full_len_weight = nn.Parameter(torch.zeros(1, H))

        if cfg.use_bge_char:
            self.W_bge_sym = nn.Parameter(torch.zeros(bge_d, H))
            self.W_char_sym = nn.Parameter(torch.zeros(graphs['sym_char'].shape[1], H))
            self.W_eff_kg = nn.Parameter(torch.zeros(kg_s_dim, H))
            self.alpha_msh_kg = nn.Parameter(torch.tensor(0.28))
            self.W_bge_fm = nn.Parameter(torch.zeros(bge_d, H)) if cfg.use_bge_fm else None
        else:
            self.W_bge_fm = None

        self.pair_emb = nn.Embedding(n_pairs + 1, H, padding_idx=0) if (cfg.use_pair_emb and n_pairs > 0) else None
        if self.pair_emb is not None:
            nn.init.zeros_(self.pair_emb.weight)
        self.exact_emb = nn.Embedding(n_exacts + 1, H, padding_idx=0) if (cfg.use_exact_emb and n_exacts > 0) else None
        if self.exact_emb is not None:
            nn.init.zeros_(self.exact_emb.weight)

        if cfg.use_hh_refine:
            self.hh_refine_gamma = nn.Parameter(torch.tensor(0.05))
            self.hh_kg_refine_gamma = nn.Parameter(torch.tensor(0.03))
        else:
            self.hh_refine_gamma = None

    def _pool_weights(self, symptoms_pad):
        valid = symptoms_pad.ne(0)
        idf_pad = F.pad(self.sym_idf, (1, 0), value=0.0)
        idf = idf_pad[symptoms_pad]
        spec_pad = F.pad(self.sym_spec.clamp(-2.0, 2.0), (1, 0), value=0.0)
        w = torch.pow(idf.clamp_min(1e-4), self.idf_pow_raw.clamp(0.0, 2.0)) * torch.exp(spec_pad[symptoms_pad])
        if self.cfg.use_pos_order and symptoms_pad.shape[1] >= 2:
            pos_idx = torch.arange(symptoms_pad.shape[1], device=symptoms_pad.device, dtype=idf.dtype).unsqueeze(0)
            decay = F.softplus(self.pos_decay_raw).clamp(0.0, 1.5)
            w = w * torch.exp(-decay * pos_idx)
        if self.cfg.use_decorr and symptoms_pad.shape[1] >= 2:
            # Redundancy decorrelation among co-occurring symptoms in the same query
            s_idx = (symptoms_pad - 1).clamp_min(0)
            sim = self.S_redund[s_idx.unsqueeze(2), s_idx.unsqueeze(1)]  # [B, L, L]
            v_f = valid.to(sim.dtype)
            sim = sim * (v_f.unsqueeze(2) * v_f.unsqueeze(1))
            red = sim.sum(dim=2)
            w = w / torch.sqrt(1.0 + self.decorr_eta.clamp(0.0, 3.0) * red)
        w = w * valid.to(idf.dtype)
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        lens = valid.sum(dim=1, keepdim=True).to(idf.dtype).clamp_min(1.0)
        rho = torch.sigmoid(self.len_pow_raw)
        w_mean = w / w_sum
        w_norm = w_mean * torch.pow(lens, 1.0 - rho)
        return w_norm, w_mean, valid, lens

    def encode_sdtkg(self):
        sym_id = self.sym_id_emb.weight * self.sym_seen.unsqueeze(-1)
        herb_id = self.herb_id_emb.weight * self.herb_seen.unsqueeze(-1)
        if self.training and self.cfg.cold_id_dropout > 0.0:
            keep = (torch.rand(self.S, 1, device=sym_id.device) >= self.cfg.cold_id_dropout).to(sym_id.dtype)
            sym_id = sym_id * keep

        if self.cfg.use_bge_char:
            sym_sem = self.sym_sem_proj(torch.cat([self.sym_bge, self.sym_eff_kg], dim=-1))
            h_kg = self.herb_kg_proj(self.herb_kg)
            h_bge = self.herb_sem_proj(self.herb_bge)
            gk = torch.sigmoid(self.herb_kg_gate(torch.cat([h_kg, h_bge], dim=-1)))
            herb_attr = gk * h_kg + (1.0 - gk) * h_bge
        else:
            sym_sem = torch.zeros_like(sym_id)
            herb_attr = torch.zeros_like(herb_id)

        x_s = self.node_drop(sym_id + sym_sem)
        x_h = self.node_drop(herb_id + herb_attr)
        x_sd = self.sd_id_emb.weight + self.sd_feat_proj(self.sd_init_feat)
        tm_eye = torch.eye(self.n_tm_obs, device=x_s.device, dtype=x_s.dtype)
        tm_obs_emb = self.tm_feat_proj(tm_eye)
        x_tm = self.tm_id_emb.weight.clone()
        x_tm[:self.n_tm_obs] = x_tm[:self.n_tm_obs] + tm_obs_emb

        if not self.cfg.use_sdtkg_gnn:
            return x_s, x_sd, x_tm, x_h, (x_s, sym_sem, x_h, herb_attr)

        # 4-Layer Heterogeneous SDTKG Message Passing (S <-> SD <-> TM <-> H + Hypergraph + KG)
        # Step 1: S <-> H + SDTKG vertical links
        s_from_h = self.H_sh_hg @ x_h
        h_from_s = self.H_sh_hg.T @ x_s
        sd_1 = 0.45 * (self.A_s_sd_sym.T @ x_s) + 0.30 * (self.A_sd_tm_sym @ x_tm[:self.n_tm_obs]) + 0.25 * (self.A_sd_h_sym @ x_h)
        tm_obs_1 = 0.50 * (self.A_sd_tm_sym.T @ x_sd) + 0.50 * (self.A_tm_h_sym @ x_h)

        # Step 2: 2-hop S & H (combining hypergraph + SDTKG syndrome/treatment + pharmacopoeia KG)
        s_2 = 0.45 * (self.H_sh_hg @ h_from_s) + 0.30 * (self.H_ss_hg @ x_s) + 0.25 * (self.A_s_sd_sym @ sd_1)
        h_2 = 0.40 * (self.H_sh_hg.T @ s_from_h) + 0.25 * (self.H_hh_hg @ x_h) + 0.20 * (self.A_hh_kg_off @ x_h) + 0.15 * (self.A_tm_h_sym.T @ tm_obs_1)

        ws = F.softmax(self.g_s_alpha, dim=0)
        wh = F.softmax(self.g_h_alpha, dim=0)
        wsd = F.softmax(self.g_sd_alpha, dim=0)
        wtm = F.softmax(self.g_tm_alpha, dim=0)

        z_s = ws[0] * x_s + ws[1] * s_from_h + ws[2] * s_2
        z_h = wh[0] * x_h + wh[1] * h_from_s + wh[2] * h_2
        z_sd = wsd[0] * x_sd + wsd[1] * sd_1
        z_tm_obs = wtm[0] * x_tm[:self.n_tm_obs] + wtm[1] * tm_obs_1
        z_tm = torch.cat([z_tm_obs, x_tm[self.n_tm_obs:]], dim=0) if self.cfg.n_latent_tm > 0 else z_tm_obs

        # Cold-start symptom semantic projection
        s_cold = (1.0 - self.sym_seen).unsqueeze(-1)
        z_s = (1.0 - s_cold) * z_s + s_cold * (0.5 * sym_sem + 0.5 * (self.A_ss_sem_off @ z_s))
        z_h = z_h + 0.4 * self.herb_out_proj(z_h)
        return z_s, z_sd, z_tm, z_h, (s_from_h, sym_sem, h_from_s, herb_attr)

    def forward(self, symptoms_pad, gb_prior=None, krr_prior=None, pair_pad=None, exact_ids=None, return_aux=False):
        max_l = int(symptoms_pad.ne(0).sum(dim=1).max().item())
        symptoms_pad = symptoms_pad[:, :max(max_l, 1)]
        w_norm, w_mean, valid, lens = self._pool_weights(symptoms_pad)
        B = symptoms_pad.shape[0]
        device, dtype = symptoms_pad.device, self.herb_bias.dtype

        # === A. Prior Residual Base ===
        logits = self.herb_bias.unsqueeze(0).expand(B, self.H).clone()
        if self.cfg.prior_mode == 'gb' and gb_prior is not None:
            gp = gb_prior
            if self.training:
                if self.cfg.prior_noise_std > 0: gp = gp + torch.randn_like(gp) * self.cfg.prior_noise_std
                if self.cfg.prior_drop_prob > 0: gp = gp * (torch.rand(B, 1, device=device) >= self.cfg.prior_drop_prob).to(dtype)
            logits = logits + (self.w_gb + self.w_gb_len * torch.log1p(lens)).clamp(0.2, 2.0) * gp
        elif self.cfg.prior_mode == 'krr' and krr_prior is not None:
            kp = krr_prior
            if self.training:
                if self.cfg.prior_noise_std > 0: kp = kp + torch.randn_like(kp) * self.cfg.prior_noise_std
                if self.cfg.prior_drop_prob > 0: kp = kp * (torch.rand(B, 1, device=device) >= self.cfg.prior_drop_prob).to(dtype)
            logits = logits + (self.w_krr + self.w_krr_len * torch.log1p(lens)).clamp(0.2, 2.0) * kp
        elif self.cfg.prior_mode == 'dual' and gb_prior is not None and krr_prior is not None:
            gp, kp = gb_prior, krr_prior
            if self.training:
                if self.cfg.prior_noise_std > 0:
                    gp = gp + torch.randn_like(gp) * self.cfg.prior_noise_std
                    kp = kp + torch.randn_like(kp) * self.cfg.prior_noise_std
                if self.cfg.prior_drop_prob > 0:
                    drop_g = (torch.rand(B, 1, device=device) >= self.cfg.prior_drop_prob).to(dtype)
                    drop_k = (torch.rand(B, 1, device=device) >= self.cfg.prior_drop_prob).to(dtype)
                    gp = gp * drop_g; kp = kp * drop_k
            df_pad = F.pad(self.sym_log_df, (1, 0), value=10.0)
            df_q = df_pad[symptoms_pad]
            min_df = df_q.min(dim=1, keepdim=True).values.clamp(0.0, 10.0) / 10.0
            df_pad0 = F.pad(self.sym_log_df, (1, 0), value=0.0)
            mean_df = (df_pad0[symptoms_pad] * w_mean).sum(dim=1, keepdim=True) / 10.0
            is_1 = (lens <= 1.5).to(dtype)
            ctx = torch.cat([is_1, torch.log1p(lens) / 2.5, min_df, mean_df], dim=-1)
            gw = F.softmax(self.prior_gate(ctx), dim=-1)  # [B, 2]
            # Per-herb gentle reliability shift between GB and KRR
            alpha_h = torch.sigmoid(torch.logit(gw[:, 0:1].clamp(0.05, 0.95)) + self.prior_h_shift.clamp(-1.0, 1.0))
            p_mix = alpha_h * gp + (1.0 - alpha_h) * kp
            logits = logits + self.prior_total_scale.clamp(0.25, 2.0) * p_mix

        # === B. Dual-Path Full-Rank Graph-Convolved Residual ===
        X_sym = logits.new_zeros((B, self.S + 1)).scatter_add_(1, symptoms_pad, w_norm)[:, 1:]
        X_mean = logits.new_zeros((B, self.S + 1)).scatter_add_(1, symptoms_pad, w_mean)[:, 1:]

        if self.cfg.use_full_resid:
            W_seen = self.W_full * self.sym_seen.unsqueeze(-1)
            if self.training and self.cfg.cold_id_dropout > 0:
                W_seen = W_seen * (torch.rand(self.S, 1, device=device) >= self.cfg.cold_id_dropout).to(dtype)
            A_ss_mix = (
                self.beta_ss_cooc.clamp(-0.1, 1.2) * self.A_ss_cooc_off
                + self.beta_ss_func.clamp(-0.1, 1.2) * self.A_ss_func_off
                + self.beta_ss_sem.clamp(0.0, 1.2) * self.A_ss_sem_off
                + self.beta_ss_hg.clamp(-0.1, 1.2) * self.H_ss_hg
            )
            deg_gain = 2.0 * torch.sigmoid(self.deg_gate_a - self.deg_gate_b.clamp(0.0, 2.0) * self.sym_log_df)
            A_ss_mix = A_ss_mix * deg_gain.unsqueeze(-1)
            cb = (1.0 - self.sym_seen).unsqueeze(-1)
            A_ss_mix = (1.0 - cb) * A_ss_mix + cb * self.A_ss_sem_off
            h_full = (X_sym + X_sym @ A_ss_mix) @ W_seen
            A_hh_mix = (
                self.beta_hh_cooc.clamp(-0.2, 0.8) * self.A_hh_cooc_off
                + self.beta_hh_hg.clamp(-0.2, 0.8) * self.H_hh_hg
                + self.beta_hh_kg.clamp(-0.2, 0.8) * self.A_hh_kg_off
            )
            h_full = h_full + h_full @ A_hh_mix
            logits = logits + h_full + torch.log1p(lens) * self.full_len_weight

        if self.cfg.use_bge_char:
            logits = (
                logits
                + (X_mean @ self.sym_bge) @ self.W_bge_sym
                + (X_mean @ self.sym_char) @ self.W_char_sym
                + (X_mean @ self.sym_eff_kg) @ self.W_eff_kg
                + self.alpha_msh_kg.clamp(-0.5, 3.0) * (X_mean @ self.M_sh_kg)
            )
            if self.W_bge_fm is not None:
                bp = F.pad(self.sym_bge, (0, 0, 1, 0))[symptoms_pad] * w_mean.unsqueeze(-1)
                bfm = 0.5 * (bp.sum(dim=1).pow(2) - bp.pow(2).sum(dim=1))
                logits = logits + bfm @ self.W_bge_fm

        if self.pair_emb is not None and pair_pad is not None:
            pc = pair_pad.ne(0).sum(dim=1, keepdim=True).to(dtype).clamp_min(1.0)
            logits = logits + self.pair_emb(pair_pad).sum(dim=1) / torch.sqrt(pc)
        if self.exact_emb is not None and exact_ids is not None:
            ex = self.exact_emb(exact_ids)
            if self.training and self.cfg.exact_drop_prob > 0:
                ex = ex * (torch.rand((B, 1), device=device) >= self.cfg.exact_drop_prob).to(dtype)
            logits = logits + ex

        # === C. PresRecST 3-Stage Progressive Reasoning: Symptom -> SDM -> TMM -> HRM ===
        z_s, z_sd, z_tm, z_h, views = self.encode_sdtkg()
        z_s_pad = F.pad(z_s, (0, 0, 1, 0))
        seq_s = z_s_pad[symptoms_pad]  # [B, L, d]
        if self.pos_emb is not None:
            p_i = torch.arange(seq_s.shape[1], device=device, dtype=torch.long).clamp_max(23)
            seq_s = seq_s + self.pos_emb(p_i).unsqueeze(0)
        sym_pool = (seq_s * w_norm.unsqueeze(-1)).sum(dim=1)  # [B, d]
        sym_agg = sym_pool + self.sym_enc(sym_pool)
        inv_s = 1.0 / (math.sqrt(self.d) * max(self.cfg.st_attn_temp, 0.2))

        if self.cfg.arch in ('cross_attn', 'cross_attn_dcn', 'cross_attn_moe'):
            # Multi-head Cross-Symptom SDM (syndromes directly attend over unpooled symptoms!)
            kpm = ~valid  # [B, L], True = pad
            q_sd = z_sd.unsqueeze(0).expand(B, -1, -1)  # [B, K_sd, d]
            sd_ctx, _ = self.sd_cross_attn(q_sd, seq_s, seq_s, key_padding_mask=kpm, need_weights=False)
            sd_rep = self.sd_cross_ln(q_sd + sd_ctx)
            logits_sd = self.sd_score_head(sd_rep).squeeze(-1) + self.sd_bias.unsqueeze(0) + (self.sd_q_proj(sym_agg) @ self.sd_k_proj(z_sd).T) * inv_s
            p_sd = F.softmax(logits_sd, dim=-1)
            get_syn = torch.bmm(p_sd.unsqueeze(1), sd_rep).squeeze(1)
            syn_agg = sym_agg + self.res1_block(torch.cat([sym_agg, get_syn], dim=-1))

            # TMM: treatment methods attend over [active top-syndromes? full sd_rep + seq_s]
            kv_tm = torch.cat([seq_s, syn_agg.unsqueeze(1), get_syn.unsqueeze(1)], dim=1)
            kpm_tm = torch.cat([kpm, torch.zeros((B, 2), dtype=torch.bool, device=device)], dim=1)
            q_tm = z_tm.unsqueeze(0).expand(B, -1, -1)
            tm_ctx, _ = self.tm_cross_attn(q_tm, kv_tm, kv_tm, key_padding_mask=kpm_tm, need_weights=False)
            tm_rep = self.tm_cross_ln(q_tm + tm_ctx)
            logits_tm = self.tm_score_head(tm_rep).squeeze(-1) + self.tm_bias.unsqueeze(0) + (self.tm_q_proj(syn_agg) @ self.tm_k_proj(z_tm).T) * inv_s
            p_tm = F.softmax(logits_tm, dim=-1)
            get_treat = torch.bmm(p_tm.unsqueeze(1), tm_rep).squeeze(1)
        else:
            # Stage 1: SDM (Syndrome Differentiation Module)
            logits_sd = (self.sd_q_proj(sym_agg) @ self.sd_k_proj(z_sd).T) * inv_s + self.sd_bias.unsqueeze(0)
            p_sd = F.softmax(logits_sd, dim=-1)
            get_syn = p_sd @ z_sd
            # Res1-like
            syn_agg = sym_agg + self.res1_block(torch.cat([sym_agg, get_syn], dim=-1))

            # Stage 2: TMM (Treatment Method Determination Module)
            logits_tm = (self.tm_q_proj(syn_agg) @ self.tm_k_proj(z_tm).T) * inv_s + self.tm_bias.unsqueeze(0)
            p_tm = F.softmax(logits_tm, dim=-1)
            get_treat = p_tm @ z_tm

        # Res2-like & Res3-like (faithful to PresRecST_framework.png!)
        treat_mid = self.res2_mix(torch.cat([get_syn, get_treat], dim=-1))
        treat_agg = self.hrm_ln(syn_agg + self.res3_block(torch.cat([sym_agg, syn_agg, treat_mid], dim=-1)))

        if self.cfg.arch in ('hyper_dcn_st', 'cross_attn_dcn'):
            xc = treat_agg
            for cl in self.dcn_layers:
                xc = cl(treat_agg, xc)
            treat_agg = xc
        if self.cfg.arch in ('syndrome_moe', 'cross_attn_moe'):
            # Route across 8 syndrome-specialized herb experts using [treat_agg, sigmoid(logits_sd)]!
            mg = F.softmax(self.moe_gate(torch.cat([treat_agg, torch.sigmoid(logits_sd)], dim=-1)), dim=-1)  # [B, E]
            exp_outs = torch.stack([e(treat_agg) for e in self.moe_experts], dim=1)  # [B, E, d]
            moe_vec = (mg.unsqueeze(-1) * exp_outs).sum(dim=1)
            treat_agg = treat_agg + self.moe_scale * moe_vec

        # Stage 3: HRM (Herb Recommendation Module)
        if self.cfg.use_cosine_hrm:
            sc = self.deep_scale.exp().clamp(0.5, 25.0)
            logits = logits + sc * (F.normalize(treat_agg, dim=-1) @ F.normalize(z_h, dim=-1).T)
        else:
            sc = self.deep_scale.exp().clamp(0.02, 5.0)
            logits = logits + sc * (treat_agg @ z_h.T)

        # Explicit symbolic 理-法-方-药 bypass (Syndrome/Treatment -> Herb!)
        if self.cfg.use_symbolic_st:
            prob_sd = torch.sigmoid(logits_sd)
            prob_tm = torch.sigmoid(logits_tm)
            logits = (
                logits
                + self.alpha_sd2h.clamp(-0.5, 2.0) * (prob_sd @ self.A_sd_h_col)
                + self.alpha_tm2h.clamp(-0.5, 2.0) * (prob_tm[:, :self.n_tm_obs] @ self.A_tm_h_col)
                + prob_sd @ self.W_sd2h
                + prob_tm @ self.W_tm2h
            )

        # 2nd-Order 君臣佐使 H-H Refinement
        if self.hh_refine_gamma is not None:
            pr = F.softmax(logits / self.cfg.refine_tau, dim=-1)
            logits = logits + self.hh_refine_gamma * (pr @ self.P_hh_refine) + self.hh_kg_refine_gamma * (pr @ self.A_hh_kg_off)

        if return_aux:
            return logits, logits_sd, logits_tm[:, :self.n_tm_obs], views
        return logits


def _aggregate_unique_sdtkg(data, tr_ids, p_weights, sdtkg, priors=None, use_pos_order=False, spike_debias=0.0):
    """Exact Rao-Blackwellized aggregation over unique symptom sets/sequences (exact gradient!)."""
    features, labels = data['features'], data['labels']
    H, K_sd, n_tm = data['num_herbs'], sdtkg['K_sd'], sdtkg['n_tm']
    y_sd_map, y_tm_map, ann_ok_map = sdtkg['y_sd_map'], sdtkg['y_tm_map'], sdtkg['ann_ok_map']

    uid2p = {int(u): i for i, u in enumerate(priors['tr_ids'])} if priors is not None else None
    has_gb = priors is not None and priors['gb_tr'] is not None
    has_krr = priors is not None and priors['krr_tr'] is not None

    herb_bin_mult = None
    if spike_debias > 0.0:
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
            herb_bin_mult = (1.0 - spike_debias * (1.0 - rat)).astype(np.float32)

    groups = defaultdict(list)
    for u in tr_ids:
        groups[tuple(features[u]) if use_pos_order else tuple(sorted(features[u]))].append(u)
    uniq = sorted(groups.keys())
    nu = len(uniq)
    max_l = max(len(s) for s in uniq)

    x_pad = np.zeros((nu, max_l), dtype=np.int64)
    M_h = np.zeros((nu, H), dtype=np.float32)
    W_h = np.zeros(nu, dtype=np.float32)
    M_sd = np.zeros((nu, K_sd), dtype=np.float32)
    M_tm = np.zeros((nu, n_tm), dtype=np.float32)
    W_ann = np.zeros(nu, dtype=np.float32)
    gb_u = np.zeros((nu, H), dtype=np.float32) if has_gb else None
    krr_u = np.zeros((nu, H), dtype=np.float32) if has_krr else None

    for i, st in enumerate(uniq):
        x_pad[i, :len(st)] = np.asarray(st, dtype=np.int64) + 1
        w_sum = 0.0
        g_acc = np.zeros(H, dtype=np.float64) if has_gb else None
        k_acc = np.zeros(H, dtype=np.float64) if has_krr else None
        for u in groups[st]:
            hs = list(labels[u])
            wu = float(p_weights[u])
            if herb_bin_mult is not None:
                bi = min(int(u) // 1000, 26)
                M_h[i, hs] += wu * herb_bin_mult[hs, bi]
            else:
                M_h[i, hs] += wu
            W_h[i] += wu
            M_sd[i] += wu * y_sd_map[u]
            ok = ann_ok_map[u]
            if ok > 0:
                M_tm[i] += wu * y_tm_map[u]
                W_ann[i] += wu
            if has_gb:
                pi = uid2p[u]
                g_acc += wu * priors['gb_tr'][pi]
                if has_krr:
                    k_acc += wu * priors['krr_tr'][pi]
            w_sum += wu
        if has_gb:
            gb_u[i] = (g_acc / max(w_sum, 1e-12)).astype(np.float32)
        if has_krr:
            krr_u[i] = (k_acc / max(w_sum, 1e-12)).astype(np.float32)

    return {
        'uniq_sets': uniq,
        'x_pad': torch.from_numpy(x_pad),
        'M_h': torch.from_numpy(M_h),
        'W_h': torch.from_numpy(W_h),
        'M_sd': torch.from_numpy(M_sd),
        'M_tm': torch.from_numpy(M_tm),
        'W_ann': torch.from_numpy(W_ann),
        'gb_u': torch.from_numpy(gb_u) if has_gb else None,
        'krr_u': torch.from_numpy(krr_u) if has_krr else None,
    }


def train_presrecst_plus_fold(data, tr_ids, va_ids, cfg: PresRecSTPlusConfig, fold_tag='f0', test_ids=None, seed=2026, threads=2, fixed_epoch=None):
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)

    graphs = build_fold_graphs(
        data, tr_ids, weight_mode=cfg.weight_mode,
        use_tcm_kg=True, compute_ease=False, use_transductive_ss=cfg.use_transductive_ss,
    )
    hg_ops = build_hypergraph_operators(data, tr_ids, use_transductive_ss=cfg.use_transductive_ss)
    p_weights = make_prescription_weights(data, tr_ids, weight_mode=cfg.weight_mode)
    sdtkg = build_sdtkg_fold(data, tr_ids, p_weights=p_weights, n_latent_sd=cfg.n_latent_sd, seed=seed)
    S_redund = _build_redund_tensor(data, graphs)

    priors = None
    if cfg.prior_mode != 'none':
        need_krr = cfg.prior_mode in ('krr', 'dual')
        priors = get_or_build_dual_priors(
            data, tr_ids, weight_mode=cfg.weight_mode, fold_tag=fold_tag,
            va_ids=va_ids, test_ids=test_ids, n_inner=4, use_krr=need_krr,
        )

    ds = _aggregate_unique_sdtkg(
        data, tr_ids, p_weights, sdtkg, priors=priors,
        use_pos_order=cfg.use_pos_order, spike_debias=cfg.spike_debias,
    )
    pair_vocab, exact_vocab = _build_pair_and_exact_vocabs(data['features'], tr_ids, cfg.min_pair_cnt, cfg.min_exact_cnt)
    pair_u, exact_u = _encode_pairs_and_exacts(ds['uniq_sets'], pair_vocab, exact_vocab)

    model = PresRecSTPlus(
        torch.from_numpy(data['sym_bge']), torch.from_numpy(data['herb_bge']),
        graphs, hg_ops, sdtkg, S_redund, cfg,
        n_pairs=len(pair_vocab), n_exacts=len(exact_vocab),
    )

    # Fine-grained AdamW parameter groups
    g_full, g_st2h, g_bge, g_pair, g_exact, g_deep, g_nowd = [], [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == 'W_full':
            g_full.append(p)
        elif name in ('W_sd2h', 'W_tm2h'):
            g_st2h.append(p)
        elif name in ('W_bge_sym', 'W_char_sym', 'W_bge_fm', 'W_eff_kg'):
            g_bge.append(p)
        elif name.startswith('pair_emb'):
            g_pair.append(p)
        elif name.startswith('exact_emb'):
            g_exact.append(p)
        elif any(t in name for t in ('bias', 'alpha', 'scale', 'beta', 'gamma', 'pow', 'len_weight', 'deg_gate', 'prior_', 'w_gb', 'w_krr', 'decorr', 'moe_scale', 'pos_decay')):
            g_nowd.append(p)
        else:
            g_deep.append(p)

    # When prior_mode == 'none', give W_full a faster LR & lighter WD so standalone PresRecST converges cleanly
    lr_f = cfg.lr_full * (1.85 if cfg.prior_mode == 'none' else 1.0)
    wd_f = cfg.wd_full * (0.50 if cfg.prior_mode == 'none' else 1.0)
    param_groups = [
        {'params': g_full, 'lr': lr_f, 'weight_decay': wd_f},
        {'params': g_st2h, 'lr': cfg.lr_full * 0.85, 'weight_decay': cfg.wd_st2h},
        {'params': g_bge, 'lr': lr_f * 0.8, 'weight_decay': cfg.wd_bge},
        {'params': g_pair, 'lr': lr_f * 1.0, 'weight_decay': cfg.wd_pair},
        {'params': g_exact, 'lr': lr_f * 1.0, 'weight_decay': cfg.wd_exact},
        {'params': g_deep, 'lr': cfg.lr_deep, 'weight_decay': cfg.wd_deep},
        {'params': g_nowd, 'lr': cfg.lr_deep * 1.4, 'weight_decay': 0.0},
    ]
    param_groups = [g for g in param_groups if g['params']]
    opt = torch.optim.AdamW(param_groups)
    total_ep = fixed_epoch if fixed_epoch is not None else cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=cfg.lr_deep * 0.02)

    x_u, M_h, W_h, M_sd, M_tm, W_ann = ds['x_pad'], ds['M_h'], ds['W_h'], ds['M_sd'], ds['M_tm'], ds['W_ann']
    gb_u, krr_u = ds['gb_u'], ds['krr_u']
    nu, total_w = x_u.shape[0], W_h.sum().item()

    x_va = pad_symptom_lists(data['features'], va_ids) if va_ids is not None else None
    gb_va = torch.from_numpy(priors['gb_va']) if (priors is not None and priors['gb_va'] is not None) else None
    krr_va = torch.from_numpy(priors['krr_va']) if (priors is not None and priors['krr_va'] is not None) else None
    pair_va, exact_va = _encode_pairs_and_exacts([data['features'][u] for u in va_ids], pair_vocab, exact_vocab) if va_ids is not None else (None, None)

    x_ts = pad_symptom_lists(data['features'], test_ids) if test_ids is not None else None
    gb_ts = torch.from_numpy(priors['gb_ts']) if (priors is not None and priors['gb_ts'] is not None) else None
    krr_ts = torch.from_numpy(priors['krr_ts']) if (priors is not None and priors['krr_ts'] is not None) else None
    pair_ts, exact_ts = _encode_pairs_and_exacts([data['features'][u] for u in test_ids], pair_vocab, exact_vocab) if test_ids is not None else (None, None)

    def _infer(x, gp, kp, pp, ep_id, chunk=512):
        outs = []
        n_rows = x.shape[0]
        for st in range(0, n_rows, chunk):
            ed = min(st + chunk, n_rows)
            outs.append(model(
                x[st:ed],
                gp[st:ed] if gp is not None else None,
                kp[st:ed] if kp is not None else None,
                pp[st:ed] if pp is not None else None,
                ep_id[st:ed] if ep_id is not None else None,
            ).numpy().astype(np.float64))
        return np.vstack(outs)

    ema_state = None
    va_acc = None; ts_acc = None; n_snap = 0
    best_f1 = -1.0; best_va = None; best_state = None
    rng = np.random.default_rng(seed)

    for ep in range(1, total_ep + 1):
        model.train()
        perm = rng.permutation(nu)
        for st in range(0, nu, cfg.batch_size):
            b = torch.as_tensor(perm[st:st + cfg.batch_size], dtype=torch.long)
            logits, l_sd, l_tm, views = model(
                x_u[b],
                gb_u[b] if gb_u is not None else None,
                krr_u[b] if krr_u is not None else None,
                pair_u[b], exact_u[b], return_aux=True,
            )
            wb = W_h[b]; w_sum = wb.sum().clamp_min(1e-6)
            w_ratio = w_sum.item() / max(total_w * (len(b) / nu), 1e-6)

            if cfg.loss_type == 'f1_bce':
                loss_hr = -(M_h[b] * F.logsigmoid(logits) + (wb.unsqueeze(-1) - M_h[b]) * F.logsigmoid(-logits)).sum() / w_sum
            elif cfg.loss_type == 'f1_ce':
                loss_hr = -(M_h[b] * F.log_softmax(logits, dim=-1)).sum() / w_sum
            elif cfg.loss_type == 'f1_hybrid':
                lc = -(M_h[b] * F.log_softmax(logits, dim=-1)).sum() / w_sum
                lb = -(M_h[b] * F.logsigmoid(logits) + (wb.unsqueeze(-1) - M_h[b]) * F.logsigmoid(-logits)).sum() / w_sum
                loss_hr = lc + cfg.bce_weight * lb
            elif cfg.loss_type == 'f1_asl_hybrid':
                lc = -(M_h[b] * F.log_softmax(logits, dim=-1)).sum() / w_sum
                ps = torch.sigmoid(logits).detach()
                la = -(M_h[b] * F.logsigmoid(logits) + (wb.unsqueeze(-1) - M_h[b]) * torch.pow(ps, cfg.asl_gamma_neg) * F.logsigmoid(-logits)).sum() / w_sum
                loss_hr = lc + cfg.bce_weight * la
            else:
                raise ValueError(cfg.loss_type)

            loss = loss_hr
            # Multi-task PresRecST 理-法-方-药 auxiliary losses (L_SD + L_TD)!
            if cfg.use_multitask:
                if cfg.alpha_sd > 0:
                    y_sd_b = (M_sd[b] / wb.unsqueeze(-1).clamp_min(1e-6)).clamp(0.0, 1.0)
                    l_sd_bce = -(y_sd_b * F.logsigmoid(l_sd) + (1.0 - y_sd_b) * F.logsigmoid(-l_sd)).mean(dim=-1)
                    loss_sd = (wb * l_sd_bce).sum() / w_sum
                    loss = loss + cfg.alpha_sd * loss_sd * 10.0  # scaled to comparable magnitude to sum-over-805 BCE
                if cfg.alpha_tm > 0:
                    wa = W_ann[b]; wa_sum = wa.sum()
                    if wa_sum.item() > 1e-6:
                        y_tm_b = (M_tm[b] / wa.unsqueeze(-1).clamp_min(1e-6)).clamp(0.0, 1.0)
                        l_tm_bce = -(y_tm_b * F.logsigmoid(l_tm) + (1.0 - y_tm_b) * F.logsigmoid(-l_tm)).mean(dim=-1)
                        loss_tm = (wa * l_tm_bce).sum() / wa_sum.clamp_min(1e-6)
                        loss = loss + cfg.alpha_tm * loss_tm * 10.0

            if cfg.cl_weight > 0 and st == 0 and cfg.use_bge_char and cfg.use_sdtkg_gnn:
                ys, es, yh, eh = views
                loss = loss + cfg.cl_weight * (_info_nce(ys, es, graphs['sym_seen'], cfg.cl_tau) + _info_nce(yh, eh, graphs['herb_seen'], cfg.cl_tau))

            opt.zero_grad(set_to_none=True)
            (loss * w_ratio).backward()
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

        snap_eps = (total_ep - 6, total_ep - 4, total_ep - 3, total_ep - 2, total_ep) if cfg.swa_snapshots >= 5 else (total_ep - 4, total_ep - 2, total_ep)
        if cfg.use_swa_ema and ep in snap_eps:
            saved = None
            if cfg.use_ema and ema_state is not None:
                saved = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_state)
            model.eval()
            with torch.inference_mode():
                if x_va is not None:
                    vs = _infer(x_va, gb_va, krr_va, pair_va, exact_va)
                    va_acc = vs if va_acc is None else (va_acc + vs)
                if x_ts is not None:
                    ts = _infer(x_ts, gb_ts, krr_ts, pair_ts, exact_ts)
                    ts_acc = ts if ts_acc is None else (ts_acc + ts)
            n_snap += 1
            if saved is not None:
                model.load_state_dict(saved)
        elif not cfg.use_swa_ema and fixed_epoch is None and x_va is not None and ep >= total_ep - 8 and (ep % 4 == 0 or ep == total_ep):
            saved = None
            if cfg.use_ema and ema_state is not None:
                saved = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_state)
            model.eval()
            with torch.inference_mode():
                vs = _infer(x_va, gb_va, krr_va, pair_va, exact_va).astype(np.float32)
            f1 = evaluate_score_matrix(vs, va_ids, data['labels'])['f1@5']
            if f1 > best_f1:
                best_f1, best_va = f1, vs
                best_state = copy.deepcopy(model.state_dict())
            if saved is not None:
                model.load_state_dict(saved)

    if cfg.use_swa_ema:
        out_va = (va_acc / max(n_snap, 1)).astype(np.float32) if va_acc is not None else None
        out_ts = (ts_acc / max(n_snap, 1)).astype(np.float32) if ts_acc is not None else None
        return {'va_scores': out_va, 'ts_scores': out_ts, 'best_epoch': total_ep}

    if fixed_epoch is not None and cfg.use_ema and ema_state is not None:
        model.load_state_dict(ema_state)
        best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        out_ts = _infer(x_ts, gb_ts, krr_ts, pair_ts, exact_ts).astype(np.float32) if x_ts is not None else None
        if best_va is None and x_va is not None:
            best_va = _infer(x_va, gb_va, krr_va, pair_va, exact_va).astype(np.float32)
    return {'va_scores': best_va, 'ts_scores': out_ts, 'best_epoch': total_ep}
