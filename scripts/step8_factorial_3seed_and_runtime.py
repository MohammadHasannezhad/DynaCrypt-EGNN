r"""
DynaCrypt-EGNN — Step 8: Fair 3-Seed Baseline + Exact 2x2 Factorial Ablation
+ 3D Holo-Localization Bootstrap CIs + Holm-Bonferroni + CPU Runtime Audit.

Directly resolves all critical peer-review methodological items prior to JCIM submission:
  1. Baseline Fairness (3 seeds x 4 folds = 12 models for EVERY variant):
       - Trains `plm650_only_3s` (exact 86,849-parameter MLP: LN(1280)->64->LN->32->LN->1)
         across seeds {42, 1024, 2026} using the EXACT same anti-overfitting recipe
         (GaussNoise=0.15, Drop=0.55, WD=0.25, 2-ep warmup + cosine, EMA=0.97, Temp Scaling).
       - Reports 3-seed Mean +/- SD alongside 12-model ensemble metrics for every model.
  2. Exact 2x2 Factorial Ablation (+/- GNM/ANM Dynamics  x  +/- Aux Static-Pocket Head):
       - (0, 0) `dual_nodym`      : Static 26D + 9D edges + Aux=False  [auto-resumed from dual_dir!]
       - (0, 1) `dual_nodym_aux`  : Static 26D + 9D edges + Aux=True   [NEW, 3 seeds / 12 models]
       - (1, 0) `dual_full_noaux` : Full 41D + 10D C_ij  + Aux=False   [NEW, 3 seeds / 12 models]
       - (1, 1) `dual_full_aux`   : Full 41D + 10D C_ij  + Aux=True    [auto-resumed from dual_dir!]
       Cleanly decouples the independent contribution of analytical GNM/ANM dynamics vs.
       auxiliary static-pocket supervision with zero feature-set or seed-count confounders.
  3. Statistical Rigor:
       - 2,000-replicate paired protein-level bootstrap 95% CIs + two-sided p_boot +
         Holm-Bonferroni multiple-testing correction for BOTH residue-level metrics AND
         3D Holo-ligand localization (Top-1/Top-3 DCA<=4A, Top-1 DCC<=4A/6A, Median DCA, Top-1 F1).
  4. Reproducibility & CPU Runtime/Memory Audit:
       - Exact per-protein CPU timings (GNM/ANM eigendecomposition, 1-model & 12-model GNN forward,
         Weighted Mean-Shift 3D clustering) + layer-by-layer parameter breakdown + hyperparameter log.

Auto-resumes safely per seed! You can stop (Ctrl+C) and restart at any time.

Usage (Windows / Ryzen 7 CPU):
    python step8_factorial_3seed_and_runtime.py ^
      --cache_dir "D:\DynaCrypt_EGNN\cache" ^
      --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" ^
      --step6_dir "D:\DynaCrypt_EGNN\results_650m_final" ^
      --dual_dir "D:\DynaCrypt_EGNN\results_650m_dual" ^
      --step4b_dir "D:\DynaCrypt_EGNN\results_step4b" ^
      --q1_dir "D:\DynaCrypt_EGNN\results_q1_final" ^
      --out_dir "D:\DynaCrypt_EGNN\results_step8_revision" ^
      --seeds 42 1024 2026
"""

import argparse
import copy
import gc
import json
import math
import os
import platform
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

# Reuse Kabsch Holo alignment helper only if cached holo ligands file is absent
try:
    from step6c_part1_q1_posteval import extract_test_holo_ligands_in_apo_frame
except ImportError:
    extract_test_holo_ligands_in_apo_frame = None


# Exact feature indices matching step6b_dualstream_650m.py
GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]
STATIC_IDX = list(range(15, 41))  # 26D static packing/concavity/biophysics
PACKING_KEY_IDX = [19, 20, 23, 25]  # heavy_c10, micro_void, hse_up, concavity

TRAIN_VARIANTS = [
    ("plm650_only_3s",  "PLM-Only MLP (ESM2-650M, Fair 3s/12m)"),
    ("dual_nodym",      "Factorial (0,0): Dual No-Dyn, No-Aux"),
    ("dual_nodym_aux",  "Factorial (0,1): Dual No-Dyn + Aux"),
    ("dual_full_noaux", "Factorial (1,0): Dual Full-Dyn, No-Aux"),
    ("dual_full_aux",   "Factorial (1,1): DynaCrypt-EGNN Dual (Full+Aux)"),
]


# ==============================================================================
# 1. Exact Metrics, Temperature Scaling, Holm-Bonferroni & Bootstrap
# ==============================================================================
def fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = y_true.astype(np.bool_)
    n_pos = int(yt.sum())
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    return float((ranks[yt].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = y_true.astype(np.int64)
    n_pos = int(yt.sum())
    if n_pos == 0 or n_pos == len(yt):
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt_sorted = yt[order]
    tp = np.cumsum(yt_sorted)
    ranks = np.arange(1, len(yt) + 1, dtype=np.float64)
    return float(np.sum((tp / ranks)[yt_sorted == 1]) / n_pos)


def compute_f1_mcc(y_true: np.ndarray, y_prob: np.ndarray, thresh: float):
    yt = y_true.astype(np.bool_)
    yp = y_prob >= thresh
    tp = float(np.sum(yt & yp))
    fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp)))
    tn = float(np.sum((~yt) & (~yp)))
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12)
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return float(f1), float(mcc)


def find_best_threshold_mcc(y_true: np.ndarray, y_prob: np.ndarray):
    best_t, best_mcc, best_f1 = 0.5, -1.0, 0.0
    for t in np.linspace(0.05, 0.90, 86):
        f1, mcc = compute_f1_mcc(y_true, y_prob, float(t))
        if mcc > best_mcc:
            best_mcc, best_f1, best_t = mcc, f1, float(t)
    return best_t, best_f1, best_mcc


def compute_brier_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    yt = y_true.astype(np.float64)
    yp = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yt[m])) - float(np.mean(yp[m])))
    return brier, float(ece)


def evaluate_subset(y_list, p_list, thresh: float):
    y_all = np.concatenate(y_list)
    p_all = np.concatenate(p_list)
    auc_p = fast_auroc(y_all, p_all)
    ap_p = fast_auprc(y_all, p_all)
    f1, mcc = compute_f1_mcc(y_all, p_all, thresh)
    brier, ece = compute_brier_ece(y_all, p_all)
    per_auc = [fast_auroc(y, p) for y, p in zip(y_list, p_list)]
    per_ap = [fast_auprc(y, p) for y, p in zip(y_list, p_list)]
    per_auc = [x for x in per_auc if not math.isnan(x)]
    per_ap = [x for x in per_ap if not math.isnan(x)]
    return {
        "n_pdbs": len(y_list),
        "n_res": int(len(y_all)),
        "auroc_pool": round(auc_p * 100.0, 3),
        "auprc_pool": round(ap_p * 100.0, 3),
        "auroc_prot_mean": round(float(np.mean(per_auc)) * 100.0, 3) if per_auc else float("nan"),
        "auprc_prot_mean": round(float(np.mean(per_ap)) * 100.0, 3) if per_ap else float("nan"),
        "mcc": round(mcc, 4),
        "f1": round(f1, 4),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "thresh": round(float(thresh), 4),
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    yt = val_y.astype(np.float64)
    lg = val_logits.astype(np.float64)

    def nll(log_t):
        T = math.exp(log_t)
        z = np.clip(lg / T, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return -float(np.mean(yt * np.log(p + 1e-12) + (1.0 - yt) * np.log(1.0 - p + 1e-12)))

    res = minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded")
    return float(math.exp(res.x))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def holm_bonferroni(pvals: list) -> list:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def atomic_torch_save(obj, target_path: Path):
    tmp = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, target_path)


def _build_bootstrap_sufficient_stats(y_list, p_list, thresh: float, n_bins: int = 8000):
    n_prot = len(y_list)
    pos_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    neg_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    conf = np.zeros((n_prot, 6), dtype=np.float64)
    ece_cnt = np.zeros((n_prot, 10), dtype=np.float64)
    ece_sy = np.zeros((n_prot, 10), dtype=np.float64)
    ece_sp = np.zeros((n_prot, 10), dtype=np.float64)

    for i, (yt_raw, yp_raw) in enumerate(zip(y_list, p_list)):
        yt = yt_raw.astype(np.int32)
        yp = np.clip(yp_raw.astype(np.float64), 1e-7, 1.0 - 1e-7)
        b = np.clip((n_bins - 1) - np.floor(yp * n_bins).astype(np.int32), 0, n_bins - 1)
        pos_h[i] = np.bincount(b[yt == 1], minlength=n_bins)
        neg_h[i] = np.bincount(b[yt == 0], minlength=n_bins)

        pred = yp >= thresh
        yb = yt.astype(bool)
        conf[i, 0] = np.sum(yb & pred)
        conf[i, 1] = np.sum((~yb) & pred)
        conf[i, 2] = np.sum(yb & (~pred))
        conf[i, 3] = np.sum((~yb) & (~pred))
        conf[i, 4] = np.sum((yp - yt) ** 2)
        conf[i, 5] = len(yt)

        eb = np.clip(np.floor(yp * 10.0).astype(np.int32), 0, 9)
        for k in range(10):
            m = eb == k
            if np.any(m):
                ece_cnt[i, k] = np.sum(m)
                ece_sy[i, k] = np.sum(yt[m])
                ece_sp[i, k] = np.sum(yp[m])

    return pos_h, neg_h, conf, ece_cnt, ece_sy, ece_sp


def run_bootstrap_distribution(W: np.ndarray, stats):
    pos_h, neg_h, conf, ece_cnt, ece_sy, ece_sp = stats
    P = W @ pos_h
    N = W @ neg_h
    tp_c = np.cumsum(P, axis=1)
    fp_c = np.cumsum(N, axis=1)
    tot_p = np.maximum(tp_c[:, -1:], 1.0)
    tot_n = np.maximum(fp_c[:, -1:], 1.0)
    tp_prev = np.concatenate([np.zeros((len(W), 1)), tp_c[:, :-1]], axis=1)
    fp_prev = np.concatenate([np.zeros((len(W), 1)), fp_c[:, :-1]], axis=1)
    auroc = np.sum(0.5 * ((tp_c + tp_prev) / tot_p) * ((fp_c - fp_prev) / tot_n), axis=1) * 100.0
    prec = tp_c / np.maximum(tp_c + fp_c, 1.0)
    auprc = (np.sum(prec * P, axis=1) / tot_p[:, 0]) * 100.0

    C = W @ conf
    tp, fp, fn, tn, sse, nres = C[:, 0], C[:, 1], C[:, 2], C[:, 3], C[:, 4], C[:, 5]
    f1 = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-12)
    mcc = (tp * tn - fp * fn) / np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    brier = sse / np.maximum(nres, 1.0)

    ec_c = W @ ece_cnt
    ec_y = W @ ece_sy
    ec_p = W @ ece_sp
    ece = np.sum(np.abs(ec_y - ec_p), axis=1) / np.maximum(np.sum(ec_c, axis=1), 1.0)
    return {"auroc": auroc, "auprc": auprc, "mcc": mcc, "f1": f1, "brier": brier, "ece": ece}


def summarize_ci(arr: np.ndarray, digits: int = 2):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(arr)), digits),
        "ci95_lo": round(float(lo), digits),
        "ci95_hi": round(float(hi), digits),
    }


def paired_bootstrap_compare(dist_a: dict, dist_b: dict, metric_digits: list):
    out = {}
    for k, digits in metric_digits:
        d = dist_a[k] - dist_b[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_pos = float(np.mean(d >= 0.0))
        p_neg = float(np.mean(d <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "delta_mean": round(float(np.mean(d)), digits),
            "ci95_lo": round(float(lo), digits),
            "ci95_hi": round(float(hi), digits),
            "p_boot_2sided": float(p_two),
            "prob_a_gt_b": round(p_pos, 4),
        }
    return out


# ==============================================================================
# 2. Architectures (Exact Parity with Step 6 & Step 6b)
# ==============================================================================
class PLMOnlyMLP(nn.Module):
    """
    Exact 86,849-parameter ESM-2 650M sequence-only baseline:
      LayerNorm(1280) -> GaussNoise(0.15) -> Drop(0.55)
      -> Linear(1280, 64) -> LN(64) -> SiLU -> Drop(0.35)
      -> Linear(64, 32)   -> LN(32) -> SiLU -> Drop(0.25)
      -> Linear(32, 1)
    Trained with the IDENTICAL anti-overfitting recipe (decoupled WD, warmup+cosine, EMA).
    """
    def __init__(self, plm_dim: int = 1280, plm_dropout: float = 0.55, plm_noise_std: float = 0.15):
        super().__init__()
        self.plm_noise_std = plm_noise_std
        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, 64)
        self.net = nn.Sequential(
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.net[-1].bias, -2.86)

    def forward(self, x_plm: torch.Tensor) -> torch.Tensor:
        xp = self.plm_norm(x_plm.float())
        if self.training and self.plm_noise_std > 0.0:
            xp = xp + torch.randn_like(xp) * self.plm_noise_std
        z = self.plm_adapter(self.plm_drop(xp))
        return self.net(z).squeeze(-1)


class DynaBasisLayer(nn.Module):
    def __init__(self, hidden_dim: int = 48, edge_dim: int = 10, n_bases: int = 4, dropout: float = 0.25):
        super().__init__()
        assert hidden_dim % n_bases == 0
        self.hidden_dim = hidden_dim
        self.n_bases = n_bases
        self.head_dim = hidden_dim // n_bases

        self.val_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_basis = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.SiLU(),
            nn.Linear(16, n_bases),
        )
        self.node_gate = nn.Linear(hidden_dim, n_bases)
        self.out_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, nbr_idx: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N, _ = nbr_idx.shape
        v = self.val_proj(h).view(N, self.n_bases, self.head_dim)
        ew = F.softmax(self.edge_basis(edge_attr), dim=1)
        ng = torch.sigmoid(self.node_gate(h)).unsqueeze(1) * 2.0
        w = ew * ng
        v_nbr = v[nbr_idx]
        agg = torch.einsum("nkb,nkbd->nbd", w, v_nbr).reshape(N, self.hidden_dim)
        return self.norm(h + self.out_mlp(torch.cat([h, agg, h - agg], dim=-1)))


class DualStreamDynaCryptEGNN(nn.Module):
    """Identical architecture to step6b_dualstream_650m.py (exact checkpoint compatibility)."""
    def __init__(
        self,
        phys_dim: int,
        anchor_dim: int,
        edge_dim: int,
        plm_dim: int = 1280,
        plm_proj_dim: int = 32,
        hidden_dim: int = 48,
        n_layers: int = 2,
        dropout: float = 0.25,
        plm_dropout: float = 0.55,
        plm_noise_std: float = 0.15,
        use_aux_pocket: bool = False,
    ):
        super().__init__()
        self.use_aux_pocket = use_aux_pocket
        self.plm_noise_std = plm_noise_std

        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
        self.plm_post = nn.Sequential(
            nn.LayerNorm(plm_proj_dim),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        self.head_plm = nn.Linear(plm_proj_dim, 1)

        self.plm_to_gnn = nn.Sequential(
            nn.Linear(plm_proj_dim, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.30),
        )

        self.in_proj = nn.Sequential(
            nn.Linear(phys_dim + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.head_gnn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.anchor_net = nn.Sequential(
            nn.Linear(anchor_dim, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(24, 16),
            nn.SiLU(),
        )
        self.head_anc = nn.Linear(16, 1)

        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim + 16 + 16, 24),
            nn.SiLU(),
            nn.Linear(24, 3),
        )
        nn.init.constant_(self.head_plm.bias, -2.86)
        nn.init.constant_(self.head_gnn[-1].bias, -2.86)
        nn.init.constant_(self.head_anc.bias, -2.86)
        nn.init.zeros_(self.gate_net[-1].weight)
        self.gate_net[-1].bias.data = torch.tensor([0.8, 0.2, 0.0], dtype=torch.float32)

        if self.use_aux_pocket:
            self.head_any_pocket = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            nn.init.constant_(self.head_any_pocket[-1].bias, -2.15)

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm, x_anchor, return_gates: bool = False):
        xp_f = self.plm_norm(x_plm.float())
        if self.training and self.plm_noise_std > 0.0:
            xp_f = xp_f + torch.randn_like(xp_f) * self.plm_noise_std
        z_plm = self.plm_post(self.plm_adapter(self.plm_drop(xp_f)))
        logit_plm = self.head_plm(z_plm).squeeze(-1)

        z_bridge = self.plm_to_gnn(z_plm)
        h = self.in_proj(torch.cat([z_bridge, x_phys], dim=-1))
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        logit_gnn = self.head_gnn(h).squeeze(-1)

        h_anc = self.anchor_net(x_anchor)
        logit_anc = self.head_anc(h_anc).squeeze(-1)

        gates = F.softmax(self.gate_net(torch.cat([h, h_anc, z_bridge], dim=-1)), dim=-1)
        logit_fused = (
            gates[:, 0] * logit_gnn
            + gates[:, 1] * logit_plm
            + gates[:, 2] * logit_anc
        )
        logit_any = self.head_any_pocket(h).squeeze(-1) if self.use_aux_pocket else None
        if return_gates:
            return logit_fused, logit_plm, logit_anc, logit_any, gates
        return logit_fused, logit_plm, logit_anc, logit_any


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.97):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach().cpu())


# ==============================================================================
# 3. Data Construction & Controlled Training Loops
# ==============================================================================
def build_item(rec: dict, esm_fp16: np.ndarray, variant: str):
    N = rec["n_res"]
    yc = rec["y_cryptic"].astype(np.float32)
    ya = np.maximum(rec["y_cryptic"], rec["y_noncryptic"]).astype(np.float32)

    if variant == "plm650_only_3s":
        return {"x_plm": esm_fp16, "y_c": yc, "y_a": ya, "n": N}

    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]

    if variant in ("dual_nodym", "dual_nodym_aux"):
        x_p = xp[:, STATIC_IDX].copy()        # 26D static
        x_anc = xp[:, STATIC_IDX].copy()      # 26D static anchor
        ea = ea_full[:, :, :9].copy()         # 9D static edges (no GNM C_ij)
    elif variant in ("dual_full_noaux", "dual_full_aux"):
        x_p = xp.copy()                       # 41D full (15D Dyn + 26D Static)
        x_anc = np.concatenate([xp[:, GLOBAL_DYN_IDX], xp[:, PACKING_KEY_IDX]], axis=1).astype(np.float32)  # 14D
        ea = ea_full                          # 10D dynamical edges (with C_ij)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return {
        "x_phys": x_p,
        "x_anchor": x_anc,
        "x_plm": esm_fp16,
        "nbr_idx": nbr_idx,
        "edge_attr": ea,
        "y_c": yc,
        "y_a": ya,
        "n": N,
    }


def collate_dual(items):
    xps, xas, nbrs, eas, plms, ycs, yas = [], [], [], [], [], [], []
    offset = 0
    for it in items:
        xps.append(it["x_phys"])
        xas.append(it["x_anchor"])
        nbrs.append(it["nbr_idx"] + offset)
        eas.append(it["edge_attr"])
        plms.append(it["x_plm"])
        ycs.append(it["y_c"])
        yas.append(it["y_a"])
        offset += it["n"]
    return (
        torch.from_numpy(np.concatenate(xps, axis=0)),
        torch.from_numpy(np.concatenate(xas, axis=0)),
        torch.from_numpy(np.concatenate(nbrs, axis=0)),
        torch.from_numpy(np.concatenate(eas, axis=0)),
        torch.from_numpy(np.concatenate(plms, axis=0)),
        torch.from_numpy(np.concatenate(ycs, axis=0)),
        torch.from_numpy(np.concatenate(yas, axis=0)),
    )


def train_one_fold_plm_only(train_items, val_items, test_items, epochs=24, batch_size=16, lr_gnn=1.8e-3, lr_plm=4.0e-4, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    plm_dim = train_items[0]["x_plm"].shape[1]
    model = PLMOnlyMLP(plm_dim=plm_dim, plm_dropout=0.55, plm_noise_std=0.15)
    n_params = sum(p.numel() for p in model.parameters())

    plm_params, other_params = [], []
    for name, p in model.named_parameters():
        if "plm_adapter" in name:
            plm_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": lr_gnn, "weight_decay": 5e-4},
        {"params": plm_params,   "lr": lr_plm, "weight_decay": 2.5e-1},
    ])

    warmup_ep = 2
    def _lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = (ep_idx - warmup_ep) / max(1, epochs - warmup_ep)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = ModelEMA(model, decay=0.97)
    eval_copy = copy.deepcopy(model)

    def _eval(net, items):
        net.eval()
        out = []
        with torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                plm = torch.from_numpy(np.concatenate([it["x_plm"] for it in chunk], axis=0))
                arr = net(plm).cpu().numpy()
                pos = 0
                for it in chunk:
                    out.append(arr[pos : pos + it["n"]])
                    pos += it["n"]
        return out

    best_ap, best_ep, best_state, best_val_lg = -1.0, 0, None, None
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        for st in range(0, len(order), batch_size):
            idx = order[st : st + batch_size]
            chunk = [train_items[i] for i in idx]
            plm = torch.from_numpy(np.concatenate([it["x_plm"] for it in chunk], axis=0))
            yc = torch.from_numpy(np.concatenate([it["y_c"] for it in chunk], axis=0))
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(plm), yc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()

        eval_copy.load_state_dict(ema.shadow)
        va_lg = _eval(eval_copy, val_items)
        va_y = np.concatenate([it["y_c"] for it in val_items])
        va_ap = fast_auprc(va_y, sigmoid_np(np.concatenate(va_lg)))
        if va_ap > best_ap:
            best_ap, best_ep = va_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
            best_val_lg = va_lg

    eval_copy.load_state_dict(best_state)
    va_y = np.concatenate([it["y_c"] for it in val_items])
    T_opt = fit_temperature(np.concatenate(best_val_lg), va_y)
    va_probs = [sigmoid_np(lg / T_opt) for lg in best_val_lg]
    te_lg = _eval(eval_copy, test_items)
    te_probs = [sigmoid_np(lg / T_opt) for lg in te_lg]
    return {
        "n_params": n_params, "best_ep": best_ep, "T": T_opt,
        "val_probs": va_probs, "test_probs": te_probs, "test_gates": None,
        "checkpoint": {"state_dict": best_state, "T": T_opt, "plm_dim": plm_dim},
    }


def train_one_fold_dual(variant, train_items, val_items, test_items, epochs=24, batch_size=16, hidden_dim=48, n_layers=2, lr_gnn=1.8e-3, lr_plm=4.0e-4, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xp_cat = np.concatenate([it["x_phys"] for it in train_items], axis=0)
    mu_p = xp_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd_p = (xp_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    del xp_cat

    xa_cat = np.concatenate([it["x_anchor"] for it in train_items], axis=0)
    mu_a = xa_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd_a = (xa_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    del xa_cat

    def _norm(items):
        return [
            {
                "x_phys": np.clip((it["x_phys"] - mu_p) / sd_p, -8.0, 8.0).astype(np.float32),
                "x_anchor": np.clip((it["x_anchor"] - mu_a) / sd_a, -8.0, 8.0).astype(np.float32),
                "x_plm": it["x_plm"], "nbr_idx": it["nbr_idx"], "edge_attr": it["edge_attr"],
                "y_c": it["y_c"], "y_a": it["y_a"], "n": it["n"],
            }
            for it in items
        ]

    tr_n, va_n, te_n = _norm(train_items), _norm(val_items), _norm(test_items)
    phys_dim = tr_n[0]["x_phys"].shape[1]
    anchor_dim = tr_n[0]["x_anchor"].shape[1]
    edge_dim = tr_n[0]["edge_attr"].shape[2]
    plm_dim = tr_n[0]["x_plm"].shape[1]
    use_aux = variant.endswith("_aux")

    model = DualStreamDynaCryptEGNN(
        phys_dim=phys_dim, anchor_dim=anchor_dim, edge_dim=edge_dim, plm_dim=plm_dim,
        plm_proj_dim=32, hidden_dim=hidden_dim, n_layers=n_layers,
        dropout=0.25, plm_dropout=0.55, plm_noise_std=0.15, use_aux_pocket=use_aux,
    )
    n_params = sum(p.numel() for p in model.parameters())

    plm_params, other_params = [], []
    for name, p in model.named_parameters():
        if "plm_adapter" in name:
            plm_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": lr_gnn, "weight_decay": 5e-4},
        {"params": plm_params,   "lr": lr_plm, "weight_decay": 2.5e-1},
    ])

    warmup_ep = 2
    def _lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = (ep_idx - warmup_ep) / max(1, epochs - warmup_ep)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = ModelEMA(model, decay=0.97)
    eval_copy = copy.deepcopy(model)

    def _eval(net, items, want_gates=False):
        net.eval()
        logits_out = []
        gates_out = [] if want_gates else None
        with torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                xp, xa, nb, ea, plm, _, _ = collate_dual(chunk)
                if want_gates:
                    lf, _, _, _, gt = net(xp, nb, ea, plm, xa, return_gates=True)
                    g_arr = gt.cpu().numpy()
                else:
                    lf, _, _, _ = net(xp, nb, ea, plm, xa, return_gates=False)
                arr = lf.cpu().numpy()
                pos = 0
                for it in chunk:
                    logits_out.append(arr[pos : pos + it["n"]])
                    if want_gates:
                        gates_out.append(g_arr[pos : pos + it["n"]])
                    pos += it["n"]
        return (logits_out, gates_out) if want_gates else logits_out

    best_ap, best_ep, best_state, best_val_lg = -1.0, 0, None, None
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_n))
        for st in range(0, len(order), batch_size):
            idx = order[st : st + batch_size]
            xp, xa, nb, ea, plm, yc, ya = collate_dual([tr_n[i] for i in idx])
            opt.zero_grad(set_to_none=True)
            lf, lp, la_anc, la_any = model(xp, nb, ea, plm, xa, return_gates=False)
            loss = (
                F.binary_cross_entropy_with_logits(lf, yc)
                + 0.25 * F.binary_cross_entropy_with_logits(lp, yc)
                + 0.15 * F.binary_cross_entropy_with_logits(la_anc, yc)
            )
            if use_aux and la_any is not None:
                loss = loss + 0.20 * F.binary_cross_entropy_with_logits(la_any, ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()

        eval_copy.load_state_dict(ema.shadow)
        va_lg = _eval(eval_copy, va_n, want_gates=False)
        va_y = np.concatenate([it["y_c"] for it in va_n])
        va_ap = fast_auprc(va_y, sigmoid_np(np.concatenate(va_lg)))
        if va_ap > best_ap:
            best_ap, best_ep = va_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
            best_val_lg = va_lg

    eval_copy.load_state_dict(best_state)
    va_y = np.concatenate([it["y_c"] for it in va_n])
    T_opt = fit_temperature(np.concatenate(best_val_lg), va_y)
    va_probs = [sigmoid_np(lg / T_opt) for lg in best_val_lg]
    te_lg, te_gates = _eval(eval_copy, te_n, want_gates=True)
    te_probs = [sigmoid_np(lg / T_opt) for lg in te_lg]
    return {
        "n_params": n_params, "best_ep": best_ep, "T": T_opt,
        "val_probs": va_probs, "test_probs": te_probs, "test_gates": te_gates,
        "checkpoint": {
            "state_dict": best_state, "mu_p": mu_p, "sd_p": sd_p, "mu_a": mu_a, "sd_a": sd_a,
            "T": T_opt, "phys_dim": phys_dim, "anchor_dim": anchor_dim, "edge_dim": edge_dim,
            "plm_dim": plm_dim, "hidden_dim": hidden_dim, "n_layers": n_layers, "use_aux_pocket": use_aux,
        },
    }


# ==============================================================================
# 4. Weighted Mean-Shift 3D Pocket Evaluation + Per-Protein Vectors for Bootstrap
# ==============================================================================
def extract_pockets_meanshift_3d(
    ca_coords: np.ndarray,
    probs: np.ndarray,
    bandwidth: float = 8.5,
    gamma: float = 1.5,
    p_min: float = 0.10,
    merge_radius: float = 5.0,
    max_iter: int = 20,
    top_seeds: int = 25,
):
    ca = ca_coords.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    cand = np.where(p >= p_min)[0]
    if len(cand) < 5:
        cand = np.argsort(-p)[: min(12, len(p))]

    X_c = ca[cand]
    w_c = p[cand] ** gamma
    inv_2h2 = 1.0 / (2.0 * bandwidth * bandwidth)
    seed_local = np.argsort(-p[cand])[: min(top_seeds, len(cand))]
    modes = X_c[seed_local].copy()

    for _ in range(max_iter):
        diff = modes[:, None, :] - X_c[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        K = np.exp(-dist2 * inv_2h2) * w_c[None, :]
        denom = np.maximum(np.sum(K, axis=1, keepdims=True), 1e-12)
        new_modes = (K @ X_c) / denom
        if float(np.max(np.linalg.norm(new_modes - modes, axis=1))) < 0.08:
            modes = new_modes
            break
        modes = new_modes

    D2_all = cdist(modes, ca, metric="sqeuclidean")
    densities = np.exp(-D2_all * inv_2h2) @ (p ** gamma)
    order = np.argsort(-densities)
    kept = []
    for idx in order:
        c = modes[idx]
        if any(np.linalg.norm(c - k["centroid"]) <= merge_radius for k in kept):
            continue
        d_res = np.linalg.norm(ca - c[None, :], axis=1)
        members = np.where((d_res <= bandwidth * 1.35) & (p >= p_min))[0]
        if len(members) < 3:
            members = np.argsort(d_res)[: min(8, len(p))]
        kept.append({"centroid": c.astype(np.float32), "score": float(densities[idx]), "res_idx": members})
        if len(kept) >= 5:
            break
    return kept


def evaluate_holo_per_protein_vectors(pids, phys_records, prob_list, holo_ligands, bw=8.5, gamma=1.5, p_min=0.10):
    """Returns per-protein arrays (aligned over holo-evaluated PDBs) for exact paired bootstrap!"""
    eval_pids, dca1_v, dca3_v, dcc1_v, dcc3_v, f1_v = [], [], [], [], [], []
    for pid, pr in zip(pids, prob_list):
        ligs = holo_ligands.get(pid)
        if not ligs:
            continue
        rec = phys_records[pid]
        ti = np.where(rec["y_cryptic"].astype(bool))[0]
        if len(ti) == 0:
            continue
        ca = rec["ca_coords"]
        pks = extract_pockets_meanshift_3d(ca, pr, bandwidth=bw, gamma=gamma, p_min=p_min)
        pred_set, true_set = set(pks[0]["res_idx"].tolist()), set(ti.tolist())
        f1 = (2.0 * len(pred_set & true_set)) / max(len(pred_set) + len(true_set), 1)

        all_atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
        all_cents = np.stack([lg["centroid"] for lg in ligs], axis=0)

        def _d(pk):
            c = pk["centroid"][None, :]
            return float(np.min(cdist(c, all_atoms))), float(np.min(cdist(c, all_cents)))

        d_ca1, d_cc1 = _d(pks[0])
        d_ca3 = min(_d(pk)[0] for pk in pks[:3])
        d_cc3 = min(_d(pk)[1] for pk in pks[:3])
        eval_pids.append(pid)
        dca1_v.append(d_ca1); dca3_v.append(d_ca3)
        dcc1_v.append(d_cc1); dcc3_v.append(d_cc3)
        f1_v.append(f1)

    return {
        "pids": eval_pids,
        "dca1": np.array(dca1_v, dtype=np.float64),
        "dca3": np.array(dca3_v, dtype=np.float64),
        "dcc1": np.array(dcc1_v, dtype=np.float64),
        "dcc3": np.array(dcc3_v, dtype=np.float64),
        "f1":   np.array(f1_v, dtype=np.float64),
    }


def bootstrap_3d_localization(boot_idx: np.ndarray, vecs: dict):
    """Exact protein-level bootstrap distributions for all 3D Holo-ligand metrics."""
    dca1 = vecs["dca1"][boot_idx]
    dca3 = vecs["dca3"][boot_idx]
    dcc1 = vecs["dcc1"][boot_idx]
    f1 = vecs["f1"][boot_idx]
    return {
        "top1_dca4": np.mean(dca1 <= 4.0, axis=1) * 100.0,
        "top3_dca4": np.mean(dca3 <= 4.0, axis=1) * 100.0,
        "top1_dcc4": np.mean(dcc1 <= 4.0, axis=1) * 100.0,
        "top1_dcc6": np.mean(dcc1 <= 6.0, axis=1) * 100.0,
        "med_dca":   np.median(dca1, axis=1),
        "top1_f1":   np.mean(f1, axis=1),
    }


# ==============================================================================
# 5. Real CPU Runtime, Peak RAM & Parameter Breakdown Audit
# ==============================================================================
def _time_gnm_anm_single(ca_coords: np.ndarray):
    """Benchmarks exact analytical GNM (cutoff 10A) + ANM (cutoff 15A, lowest 20 modes) eigendecomposition."""
    N = len(ca_coords)
    D = cdist(ca_coords.astype(np.float64), ca_coords.astype(np.float64))
    # GNM Kirchhoff
    A = ((D <= 10.0) & (D > 0.0)).astype(np.float64)
    G = -A
    np.fill_diagonal(G, A.sum(axis=1))
    _ = eigh(G, subset_by_index=[0, min(N - 1, 20)])

    # ANM Hessian (with exact strided coarse-graining for N > 1000 matching pipeline)
    coords_anm = ca_coords[::2] if N > 1000 else ca_coords
    M = len(coords_anm)
    Da = cdist(coords_anm.astype(np.float64), coords_anm.astype(np.float64))
    ii, jj = np.where((Da <= 15.0) & (Da > 1e-6))
    diff = coords_anm[jj] - coords_anm[ii]
    d2 = (Da[ii, jj] ** 2)[:, None]
    # Sparse assembly of 3M x 3M Hessian
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            v = -(diff[:, a] * diff[:, b]) / d2[:, 0]
            rows.append(3 * ii + a)
            cols.append(3 * jj + b)
            vals.append(v)
    H = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * M, 3 * M))
    # Diagonal blocks
    diag_blocks = np.zeros((M, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            v = (diff[:, a] * diff[:, b]) / d2[:, 0]
            np.add.at(diag_blocks[:, a, b], ii, v)
    dr, dc, dv = [], [], []
    idx_m = np.arange(M)
    for a in range(3):
        for b in range(3):
            dr.append(3 * idx_m + a)
            dc.append(3 * idx_m + b)
            dv.append(diag_blocks[:, a, b])
    H = H + csr_matrix((np.concatenate(dv), (np.concatenate(dr), np.concatenate(dc))), shape=(3 * M, 3 * M))
    if 3 * M <= 450:
        _ = eigh(H.toarray(), subset_by_index=[0, min(3 * M - 1, 25)])
    else:
        try:
            _ = eigsh(H, k=min(26, 3 * M - 2), sigma=-1e-3, which="LM", tol=1e-3, maxiter=300)
        except Exception:
            _ = eigh(H.toarray(), subset_by_index=[0, min(3 * M - 1, 25)])


def run_cpu_runtime_audit(test_pids, phys_records, esm_dict, ckpt_paths: list, test_probs_full: list):
    """Measures exact wall-clock CPU timings per protein across all 222 test PDBs."""
    # 1. Analytical GNM/ANM eigendecomposition timing (stratified 40 proteins or all <= 222)
    t_gnm = []
    for pid in test_pids:
        t0 = time.perf_counter()
        _time_gnm_anm_single(phys_records[pid]["ca_coords"])
        t_gnm.append((time.perf_counter() - t0) * 1000.0)

    # 2. GNN 1-checkpoint & 12-checkpoint forward inference timing (per protein)
    loaded_ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    models_eval = []
    for ck in loaded_ckpts:
        m = DualStreamDynaCryptEGNN(
            phys_dim=ck["phys_dim"], anchor_dim=ck["anchor_dim"], edge_dim=ck["edge_dim"],
            plm_dim=ck["plm_dim"], plm_proj_dim=32, hidden_dim=ck["hidden_dim"],
            n_layers=ck["n_layers"], use_aux_pocket=ck["use_aux_pocket"],
        )
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models_eval.append((m, ck["mu_p"], ck["sd_p"], ck["mu_a"], ck["sd_a"]))

    t_gnn_1 = []
    t_gnn_all = []
    with torch.inference_mode():
        for pid in test_pids:
            it = build_item(phys_records[pid], esm_dict[pid], "dual_full_aux")
            nb = torch.from_numpy(it["nbr_idx"])
            ea = torch.from_numpy(it["edge_attr"])
            plm = torch.from_numpy(it["x_plm"])

            t_all_0 = time.perf_counter()
            for mi, (m, mu_p, sd_p, mu_a, sd_a) in enumerate(models_eval):
                t0 = time.perf_counter()
                xp = torch.from_numpy(np.clip((it["x_phys"] - mu_p) / sd_p, -8.0, 8.0).astype(np.float32))
                xa = torch.from_numpy(np.clip((it["x_anchor"] - mu_a) / sd_a, -8.0, 8.0).astype(np.float32))
                _ = m(xp, nb, ea, plm, xa, return_gates=False)
                if mi == 0:
                    t_gnn_1.append((time.perf_counter() - t0) * 1000.0)
            t_gnn_all.append((time.perf_counter() - t_all_0) * 1000.0)

    # 3. Weighted Mean-Shift 3D clustering timing (all 222 test PDBs)
    t_ms = []
    for pid, pr in zip(test_pids, test_probs_full):
        t0 = time.perf_counter()
        _ = extract_pockets_meanshift_3d(phys_records[pid]["ca_coords"], pr, bandwidth=8.5, gamma=1.5, p_min=0.10)
        t_ms.append((time.perf_counter() - t0) * 1000.0)

    # Layer-by-layer parameter breakdown of flagship model
    flagship = models_eval[0][0]
    param_breakdown = {}
    for mod_name, mod in flagship.named_children():
        param_breakdown[mod_name] = int(sum(p.numel() for p in mod.parameters()))
    param_breakdown["TOTAL_TRAINABLE"] = int(sum(p.numel() for p in flagship.parameters()))

    def _stats(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 2),
            "median_ms": round(float(np.median(a)), 2),
            "p90_ms": round(float(np.percentile(a, 90)), 2),
        }

    return {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "n_test_pdbs": len(test_pids),
            "n_checkpoints_timed": len(models_eval),
        },
        "gnm_anm_eigendecomp": _stats(t_gnm),
        "gnn_1ckpt_forward": _stats(t_gnn_1),
        "gnn_ens_forward": _stats(t_gnn_all),
        "meanshift_3d_clustering": _stats(t_ms),
        "total_non_plm_pipeline_mean_ms": round(
            float(np.mean(t_gnm) + np.mean(t_gnn_all) + np.mean(t_ms)), 2
        ),
        "param_breakdown_dual_full_aux": param_breakdown,
    }


# ==============================================================================
# 6. Main Driver
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    t_all = time.perf_counter()

    cache_path = Path(args.cache_dir)
    out_path = Path(args.out_dir)
    runs_dir = out_path / "runs"
    ckpt_dir = out_path / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    esm_file = cache_path / "cryptobench_esm2_650m_fp16.pt"
    assert phys_file.exists(), f"Missing {phys_file}"
    assert esm_file.exists(), f"Missing {esm_file}"

    print("=" * 116)
    print("[STEP 8] Fair 3-Seed Baseline + Exact 2x2 Factorial Ablation + 3D Bootstrap + CPU Runtime Audit")
    print(f"  CPU threads : {torch.get_num_threads()} | Seeds : {args.seeds} | Epochs : {args.epochs}")
    print(f"  Output dir  : {out_path}")
    print("=" * 116)

    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)
    esm_dict = torch.load(esm_file, map_location="cpu", weights_only=False)

    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    oof_pids = [p for f in train_folds for p in fold_to_pids[f]]
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    oof_y = [phys_records[p]["y_cryptic"] for p in oof_pids]
    test_y = [phys_records[p]["y_cryptic"] for p in test_pids]

    dual_runs_existing = Path(args.dual_dir) / "runs"
    dual_ckpts_existing = Path(args.dual_dir) / "checkpoints"

    # --------------------------------------------------------------------------
    # STAGE 1: Train / Auto-Resume All 5 Models Across All 3 Seeds (12 Models Each)
    # --------------------------------------------------------------------------
    run_results = {vkey: {} for vkey, _ in TRAIN_VARIANTS}

    for vkey, vlabel in TRAIN_VARIANTS:
        print(f"\n--- [{vkey}] {vlabel} ---")
        for seed in args.seeds:
            local_run = runs_dir / f"{vkey}_seed{seed}.pt"
            existing_dual_run = dual_runs_existing / f"{vkey}_seed{seed}.pt"

            if local_run.exists() and not args.overwrite:
                saved = torch.load(local_run, map_location="cpu", weights_only=False)
                run_results[vkey][seed] = saved
                tm = saved["test_metrics"]
                print(
                    f"  [RESUME local ] {vkey:16s} s={seed:4d} | p={saved['n_params']:6,d} | "
                    f"Test AUC={tm['auroc_pool']*100:5.2f}% AP={tm['auprc_pool']*100:5.2f}% MCC={tm['mcc']:.4f} ECE={tm['ece']:.4f}"
                )
                continue

            if vkey in ("dual_nodym", "dual_full_aux") and existing_dual_run.exists() and not args.overwrite:
                saved = torch.load(existing_dual_run, map_location="cpu", weights_only=False)
                run_results[vkey][seed] = saved
                tm = saved["test_metrics"]
                print(
                    f"  [RESUME step6b] {vkey:16s} s={seed:4d} | p={saved['n_params']:6,d} | "
                    f"Test AUC={tm['auroc_pool']*100:5.2f}% AP={tm['auprc_pool']*100:5.2f}% MCC={tm['mcc']:.4f} ECE={tm['ece']:.4f}"
                )
                continue

            if args.eval_only:
                raise FileNotFoundError(f"--eval_only set, but missing run: {local_run}")

            t_s = time.perf_counter()
            oof_map, test_fold_probs, test_fold_gates, fold_logs = {}, [], [], []
            n_params = 0

            for fi, vf in enumerate(train_folds):
                tr_pids = [p for f in train_folds if f != vf for p in fold_to_pids[f]]
                va_pids = fold_to_pids[vf]
                tr_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in tr_pids]
                va_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in va_pids]
                te_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in test_pids]

                tf = time.perf_counter()
                if vkey == "plm650_only_3s":
                    res = train_one_fold_plm_only(
                        tr_items, va_items, te_items,
                        epochs=args.epochs, batch_size=args.batch_size,
                        lr_gnn=args.lr_gnn, lr_plm=args.lr_plm, seed=seed + fi * 101,
                    )
                else:
                    res = train_one_fold_dual(
                        vkey, tr_items, va_items, te_items,
                        epochs=args.epochs, batch_size=args.batch_size,
                        hidden_dim=args.hidden_dim, n_layers=args.n_layers,
                        lr_gnn=args.lr_gnn, lr_plm=args.lr_plm, seed=seed + fi * 101,
                    )
                n_params = res["n_params"]
                va_m = evaluate_subset([it["y_c"] for it in va_items], res["val_probs"], 0.5)
                print(
                    f"  [{vkey:16s} s={seed:4d}] Val {vf} | ep={res['best_ep']:2d} | T={res['T']:.2f} | "
                    f"Val AUC={va_m['auroc_pool']:5.2f}% AP={va_m['auprc_pool']:5.2f}% | t={time.perf_counter()-tf:5.1f}s"
                )
                for p, pr in zip(va_pids, res["val_probs"]):
                    oof_map[p] = pr
                test_fold_probs.append(res["test_probs"])
                if res["test_gates"] is not None:
                    test_fold_gates.append(res["test_gates"])
                fold_logs.append({
                    "fold": vf, "best_ep": res["best_ep"], "T": round(res["T"], 4),
                    "val_auroc": va_m["auroc_pool"], "val_auprc": va_m["auprc_pool"],
                })
                atomic_torch_save(res["checkpoint"], ckpt_dir / f"{vkey}_seed{seed}_{vf}.pt")
                del tr_items, va_items, te_items, res
                gc.collect()

            oof_ordered = [oof_map[p] for p in oof_pids]
            test_ens = [np.mean([test_fold_probs[k][i] for k in range(4)], axis=0).astype(np.float32) for i in range(len(test_pids))]
            test_gates_ens = (
                [np.mean([test_fold_gates[k][i] for k in range(4)], axis=0).astype(np.float32) for i in range(len(test_pids))]
                if test_fold_gates else None
            )
            t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_ordered))
            oof_m = evaluate_subset(oof_y, oof_ordered, t_opt)
            te_m = evaluate_subset(test_y, test_ens, t_opt)

            # Store in exact step6b schema (auroc_pool/auprc_pool in [0,1] for compatibility!)
            def _to_01(m):
                d = dict(m)
                d["auroc_pool"] = m["auroc_pool"] / 100.0
                d["auprc_pool"] = m["auprc_pool"] / 100.0
                d["auroc_prot_mean"] = m["auroc_prot_mean"] / 100.0
                d["auprc_prot_mean"] = m["auprc_prot_mean"] / 100.0
                return d

            saved_obj = {
                "variant": vkey, "seed": seed, "n_params": n_params,
                "runtime_sec": round(time.perf_counter() - t_s, 1),
                "fold_logs": fold_logs,
                "oof_probs": oof_ordered, "test_probs": test_ens, "test_gates": test_gates_ens,
                "oof_metrics": _to_01(oof_m), "test_metrics": _to_01(te_m),
            }
            atomic_torch_save(saved_obj, local_run)
            run_results[vkey][seed] = saved_obj
            print(
                f"  >>> [DONE {vkey} s={seed}] Test AUC={te_m['auroc_pool']:5.2f}% AP={te_m['auprc_pool']:5.2f}% "
                f"MCC={te_m['mcc']:.4f} F1={te_m['f1']:.4f} Brier={te_m['brier']:.5f} ECE={te_m['ece']:.5f} ({(time.perf_counter()-t_s)/60:.1f} min)"
            )

    # --------------------------------------------------------------------------
    # STAGE 2: Aggregate 3-Seed Mean +/- SD & 12-Model Ensemble Across Regimes
    # --------------------------------------------------------------------------
    models = {}
    seed_mean_std = {}

    # Optional: load Step 4b 0-PLM physics references + Step 6 1-seed PLM ref for complete comparison
    if args.step4b_dir:
        s4b_file = Path(args.step4b_dir) / "step4b_test_preds.pt"
        s4b_rep = Path(args.step4b_dir) / "step4b_report.json"
        if s4b_file.exists() and s4b_rep.exists():
            d4b = torch.load(s4b_file, map_location="cpu", weights_only=False)
            with open(s4b_rep, "r", encoding="utf-8") as f:
                r4b = json.load(f)
            for k4, lbl4 in [("phys_static", "Phys-Only Static (0 PLM)"), ("phys_dyn", "Phys-Only + GNM/ANM (0 PLM)")]:
                if k4 in d4b.get("test_preds", {}) and k4 in r4b.get("neural_results", {}):
                    models[k4] = {
                        "label": lbl4, "n_params": r4b["neural_results"][k4]["n_params"], "n_seeds": 1,
                        "oof_probs": None, "test_probs": d4b["test_preds"][k4],
                        "thresh": r4b["neural_results"][k4]["oof"]["thresh"],
                    }

    for vkey, vlabel in TRAIN_VARIANTS:
        s_list = [run_results[vkey][s] for s in args.seeds]
        n_params = s_list[0]["n_params"]
        aucs = [d["test_metrics"]["auroc_pool"] * 100.0 for d in s_list]
        aps = [d["test_metrics"]["auprc_pool"] * 100.0 for d in s_list]
        mccs = [d["test_metrics"]["mcc"] for d in s_list]
        f1s = [d["test_metrics"]["f1"] for d in s_list]
        briers = [d["test_metrics"]["brier"] for d in s_list]
        eces = [d["test_metrics"]["ece"] for d in s_list]

        seed_mean_std[vkey] = {
            "label": vlabel, "n_params": n_params, "n_seeds": len(s_list),
            "per_seed": [
                {
                    "seed": s,
                    "auroc": round(d["test_metrics"]["auroc_pool"] * 100.0, 3),
                    "auprc": round(d["test_metrics"]["auprc_pool"] * 100.0, 3),
                    "mcc": round(d["test_metrics"]["mcc"], 4),
                    "f1": round(d["test_metrics"]["f1"], 4),
                    "brier": round(d["test_metrics"]["brier"], 5),
                    "ece": round(d["test_metrics"]["ece"], 5),
                }
                for s, d in zip(args.seeds, s_list)
            ],
            "auroc_mean": round(float(np.mean(aucs)), 3), "auroc_std": round(float(np.std(aucs, ddof=1 if len(aucs) > 1 else 0)), 3),
            "auprc_mean": round(float(np.mean(aps)), 3),  "auprc_std": round(float(np.std(aps, ddof=1 if len(aps) > 1 else 0)), 3),
            "mcc_mean": round(float(np.mean(mccs)), 4),   "mcc_std": round(float(np.std(mccs, ddof=1 if len(mccs) > 1 else 0)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),     "f1_std": round(float(np.std(f1s, ddof=1 if len(f1s) > 1 else 0)), 4),
            "brier_mean": round(float(np.mean(briers)), 5), "brier_std": round(float(np.std(briers, ddof=1 if len(briers) > 1 else 0)), 5),
            "ece_mean": round(float(np.mean(eces)), 5),   "ece_std": round(float(np.std(eces, ddof=1 if len(eces) > 1 else 0)), 5),
        }

        oof_e = [np.mean([d["oof_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(oof_pids))]
        te_e = [np.mean([d["test_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(test_pids))]
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_e))
        models[vkey] = {
            "label": f"{vlabel} ({len(s_list)}s/{4*len(s_list)}m)",
            "n_params": n_params, "n_seeds": len(s_list),
            "oof_probs": oof_e, "test_probs": te_e, "thresh": t_opt,
        }

    # Print 3-Seed Mean +/- SD + Regime Breakdown
    single_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) == 1]
    multi_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) > 1]
    all_idx = list(range(len(test_pids)))

    print("\n" + "=" * 120)
    print("[TABLE A: 3-SEED MEAN +/- SD (Sample SD across seeds) ON CB-FULL (222 PDBs)]")
    print("=" * 120)
    print(f"  {'Model':44s} | {'Params':>6s} | {'AUROC (%)':>14s} | {'AUPRC (%)':>14s} | {'MCC':>13s} | {'Brier':>13s} | {'ECE':>13s}")
    print("  " + "-" * 116)
    for vkey, _ in TRAIN_VARIANTS:
        s = seed_mean_std[vkey]
        print(
            f"  {s['label']:44s} | {s['n_params']:6,d} | "
            f"{s['auroc_mean']:5.2f} +/- {s['auroc_std']:4.2f} | "
            f"{s['auprc_mean']:5.2f} +/- {s['auprc_std']:4.2f} | "
            f"{s['mcc_mean']:.4f}+/-{s['mcc_std']:.4f} | "
            f"{s['brier_mean']:.5f}+/-{s['brier_std']:.4f} | "
            f"{s['ece_mean']:.4f}+/-{s['ece_std']:.4f}"
        )

    regime_results = {}
    for rname, idxs in [("CB-full", all_idx), ("CB-single-chain", single_idx), ("CB-multi-chain", multi_idx)]:
        print("\n" + "=" * 120)
        print(f"[TABLE B: 12-MODEL ENSEMBLE — {rname} ({len(idxs)} PDBs)]")
        print("=" * 120)
        print(f"  {'Model':50s} | {'Params':>6s} | {'AUROC':>7s} {'AUPRC':>7s} {'ProtAP':>7s} {'MCC':>7s} {'F1':>7s} {'Brier':>8s} {'ECE':>7s}")
        print("  " + "-" * 116)
        regime_results[rname] = {}
        sub_y = [test_y[i] for i in idxs]
        for k, m in models.items():
            sub_p = [m["test_probs"][i] for i in idxs]
            res = evaluate_subset(sub_y, sub_p, m["thresh"])
            regime_results[rname][k] = res
            print(
                f"  {m['label'][:50]:50s} | {m['n_params']:6,d} | "
                f"{res['auroc_pool']:6.2f}% {res['auprc_pool']:6.2f}% {res['auprc_prot_mean']:6.2f}% "
                f"{res['mcc']:7.4f} {res['f1']:7.4f} {res['brier']:8.5f} {res['ece']:7.5f}"
            )

    # --------------------------------------------------------------------------
    # STAGE 3: 2,000-Replicate Paired Protein-Level Bootstrap + Holm-Bonferroni
    # --------------------------------------------------------------------------
    print("\n" + "=" * 120)
    print(f"[TABLE C: PAIRED PROTEIN-LEVEL BOOTSTRAP (B={args.n_boot:,d}) + HOLM-BONFERRONI ON CB-FULL]")
    print("=" * 120)
    rng_b = np.random.default_rng(2026)
    n_test = len(test_pids)
    boot_idx = rng_b.integers(0, n_test, size=(args.n_boot, n_test))
    W = np.zeros((args.n_boot, n_test), dtype=np.float64)
    for b in range(args.n_boot):
        W[b] = np.bincount(boot_idx[b], minlength=n_test)

    boot_dists, boot_abs = {}, {}
    for k, m in models.items():
        st = _build_bootstrap_sufficient_stats(test_y, m["test_probs"], m["thresh"], n_bins=8000)
        dist = run_bootstrap_distribution(W, st)
        boot_dists[k] = dist
        boot_abs[k] = {
            "auroc": summarize_ci(dist["auroc"], 2), "auprc": summarize_ci(dist["auprc"], 2),
            "mcc": summarize_ci(dist["mcc"], 4), "f1": summarize_ci(dist["f1"], 4),
            "brier": summarize_ci(dist["brier"], 5), "ece": summarize_ci(dist["ece"], 5),
        }

    # All planned factorial & baseline comparisons (with Holm-Bonferroni family-wise adjustment!)
    res_pairs_spec = [
        ("dual_full_aux",   "plm650_only_3s",  "DynaCrypt Dual vs PLM-Only (Fair 12m vs 12m)"),
        ("dual_full_noaux", "dual_nodym",      "Pure GNM/ANM Effect (No-Aux): (1,0) vs (0,0)"),
        ("dual_full_aux",   "dual_nodym_aux",  "Pure GNM/ANM Effect (+Aux):   (1,1) vs (0,1)"),
        ("dual_nodym_aux",  "dual_nodym",      "Pure Aux Head Effect (No-Dyn):(0,1) vs (0,0)"),
        ("dual_full_aux",   "dual_full_noaux", "Pure Aux Head Effect (+Dyn):  (1,1) vs (1,0)"),
        ("dual_full_aux",   "dual_nodym",      "Combined Dyn+Aux Effect:      (1,1) vs (0,0)"),
        ("phys_dyn",        "phys_static",     "0-PLM Pure GNM/ANM Effect: Phys+Dyn vs Static"),
    ]
    res_metric_digits = [("auroc", 3), ("auprc", 3), ("mcc", 4), ("f1", 4), ("brier", 5), ("ece", 5)]
    boot_pairs = {}
    valid_pair_keys = []
    for a, b, desc in res_pairs_spec:
        if a in boot_dists and b in boot_dists:
            pkey = f"{a}_vs_{b}"
            cmp = paired_bootstrap_compare(boot_dists[a], boot_dists[b], res_metric_digits)
            cmp["description"] = desc
            boot_pairs[pkey] = cmp
            valid_pair_keys.append(pkey)

    # Apply Holm-Bonferroni across all valid comparisons per metric
    for mk, _ in res_metric_digits:
        raw_ps = [boot_pairs[pk][mk]["p_boot_2sided"] for pk in valid_pair_keys]
        adj_ps = holm_bonferroni(raw_ps)
        for pk, ap in zip(valid_pair_keys, adj_ps):
            boot_pairs[pk][mk]["p_holm"] = round(ap, 5)

    for pk in valid_pair_keys:
        c = boot_pairs[pk]
        print(
            f"  {c['description']:46s} | "
            f"dAUC={c['auroc']['delta_mean']:+5.2f}% (p={c['auroc']['p_boot_2sided']:.4f}, ph={c['auroc']['p_holm']:.4f}) | "
            f"dAP={c['auprc']['delta_mean']:+5.2f}% (p={c['auprc']['p_boot_2sided']:.4f}, ph={c['auprc']['p_holm']:.4f}) | "
            f"dBrier={c['brier']['delta_mean']:+.5f} (p={c['brier']['p_boot_2sided']:.4f}) | "
            f"dECE={c['ece']['delta_mean']:+.5f} (p={c['ece']['p_boot_2sided']:.4f})"
        )

    # --------------------------------------------------------------------------
    # STAGE 4: 3D Holo-Ligand Localization + 2,000-Rep Paired Bootstrap CIs!
    # --------------------------------------------------------------------------
    holo_cache = Path(args.q1_dir) / "test_holo_ligands_aligned.pt"
    if holo_cache.exists():
        holo_ligands = torch.load(holo_cache, map_location="cpu", weights_only=False)
        print(f"\n  [LOADED CACHED HOLO LIGANDS] {len(holo_ligands)} aligned test PDBs from {holo_cache}")
    elif extract_test_holo_ligands_in_apo_frame is not None:
        holo_ligands = extract_test_holo_ligands_in_apo_frame(args.data_dir, test_pids, phys_records)
    else:
        holo_ligands = {}
        print("  [WARN] No cached holo ligands and step6c not importable; skipping 3D Holo localization.")

    loc_boot_report = {}
    if holo_ligands:
        loc_metric_digits = [
            ("top1_dca4", 2), ("top3_dca4", 2), ("top1_dcc4", 2),
            ("top1_dcc6", 2), ("med_dca", 2), ("top1_f1", 4),
        ]
        for sub_name, pid_sub, idx_sub in [
            ("CB-full", test_pids, all_idx),
            ("CB-single-chain", [test_pids[i] for i in single_idx], single_idx),
        ]:
            print("\n" + "=" * 120)
            print(f"[TABLE D: 3D HOLO-LIGAND LOCALIZATION WITH 2,000-REP BOOTSTRAP 95% CIs — {sub_name}]")
            print("=" * 120)
            vecs_by_m = {}
            for k, m in models.items():
                sub_p = [m["test_probs"][i] for i in idx_sub]
                vecs_by_m[k] = evaluate_holo_per_protein_vectors(
                    pid_sub, phys_records, sub_p, holo_ligands, bw=8.5, gamma=1.5, p_min=0.10
                )
            n_h = len(vecs_by_m["dual_full_aux"]["pids"])
            rng_l = np.random.default_rng(2026)
            b_idx_l = rng_l.integers(0, n_h, size=(args.n_boot, n_h))

            loc_dists, loc_abs = {}, {}
            for k, m in models.items():
                ld = bootstrap_3d_localization(b_idx_l, vecs_by_m[k])
                loc_dists[k] = ld
                v = vecs_by_m[k]
                loc_abs[k] = {
                    "n_holo_pdbs": n_h,
                    "top1_dca4": {"point": round(float(np.mean(v["dca1"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top1_dca4"], 2)},
                    "top3_dca4": {"point": round(float(np.mean(v["dca3"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top3_dca4"], 2)},
                    "top1_dcc4": {"point": round(float(np.mean(v["dcc1"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top1_dcc4"], 2)},
                    "top1_dcc6": {"point": round(float(np.mean(v["dcc1"] <= 6.0) * 100.0), 2), **summarize_ci(ld["top1_dcc6"], 2)},
                    "med_dca":   {"point": round(float(np.median(v["dca1"])), 2), **summarize_ci(ld["med_dca"], 2)},
                    "top1_f1":   {"point": round(float(np.mean(v["f1"])), 4), **summarize_ci(ld["top1_f1"], 4)},
                }
                la = loc_abs[k]
                print(
                    f"  {m['label'][:44]:44s} | "
                    f"T1-DCA4={la['top1_dca4']['point']:5.2f}% [{la['top1_dca4']['ci95_lo']:5.2f},{la['top1_dca4']['ci95_hi']:5.2f}] | "
                    f"T3-DCA4={la['top3_dca4']['point']:5.2f}% [{la['top3_dca4']['ci95_lo']:5.2f},{la['top3_dca4']['ci95_hi']:5.2f}] | "
                    f"T1-DCC4={la['top1_dcc4']['point']:5.2f}% | Med={la['med_dca']['point']:.2f}A | F1={la['top1_f1']['point']:.4f}"
                )

            loc_pairs = {}
            valid_lkeys = []
            print(f"\n  [Paired 3D Localization Bootstrap Differences ({sub_name}, n={n_h} holo-aligned PDBs)]:")
            for a, b, desc in res_pairs_spec[:6]:
                if a in loc_dists and b in loc_dists:
                    pk = f"{a}_vs_{b}"
                    cmp = paired_bootstrap_compare(loc_dists[a], loc_dists[b], loc_metric_digits)
                    cmp["description"] = desc
                    loc_pairs[pk] = cmp
                    valid_lkeys.append(pk)

            for mk, _ in loc_metric_digits:
                raw_ps = [loc_pairs[pk][mk]["p_boot_2sided"] for pk in valid_lkeys]
                adj_ps = holm_bonferroni(raw_ps)
                for pk, ap in zip(valid_lkeys, adj_ps):
                    loc_pairs[pk][mk]["p_holm"] = round(ap, 5)

            for pk in valid_lkeys:
                c = loc_pairs[pk]
                print(
                    f"    {c['description']:44s} | "
                    f"dT1-DCA4={c['top1_dca4']['delta_mean']:+5.2f}% [{c['top1_dca4']['ci95_lo']:+5.2f},{c['top1_dca4']['ci95_hi']:+5.2f}] (p={c['top1_dca4']['p_boot_2sided']:.4f}) | "
                    f"dT1-DCC4={c['top1_dcc4']['delta_mean']:+5.2f}% (p={c['top1_dcc4']['p_boot_2sided']:.4f}) | "
                    f"dMed={c['med_dca']['delta_mean']:+5.2f}A (p={c['med_dca']['p_boot_2sided']:.4f})"
                )

            loc_boot_report[sub_name] = {"absolute_95ci": loc_abs, "paired_diffs_holm": loc_pairs}

    # --------------------------------------------------------------------------
    # STAGE 5: Real CPU Runtime Audit + Parameter Breakdown (222 Test PDBs)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 120)
    print("[TABLE E: REAL CPU RUNTIME BENCHMARK & LAYER-BY-LAYER PARAMETER BREAKDOWN (222 Test PDBs)]")
    print("=" * 120)
    # Locate all 12 dual_full_aux checkpoints (preferring dual_dir/checkpoints, falling back to out_dir/checkpoints)
    ckpt_paths = []
    for s in args.seeds:
        for vf in train_folds:
            p1 = dual_ckpts_existing / f"dual_full_aux_seed{s}_{vf}.pt"
            p2 = ckpt_dir / f"dual_full_aux_seed{s}_{vf}.pt"
            if p1.exists():
                ckpt_paths.append(p1)
            elif p2.exists():
                ckpt_paths.append(p2)

    runtime_audit = {}
    if ckpt_paths:
        runtime_audit = run_cpu_runtime_audit(
            test_pids, phys_records, esm_dict, ckpt_paths, models["dual_full_aux"]["test_probs"]
        )
        ra = runtime_audit
        print(f"  Hardware              : {ra['hardware']['processor']} ({ra['hardware']['cpu_threads']} threads)")
        print(f"  GNM + ANM Eigendecomp : mean = {ra['gnm_anm_eigendecomp']['mean_ms']:7.2f} ms/prot | median = {ra['gnm_anm_eigendecomp']['median_ms']:6.2f} ms | p90 = {ra['gnm_anm_eigendecomp']['p90_ms']:7.2f} ms")
        print(f"  1-Ckpt GNN Forward    : mean = {ra['gnn_1ckpt_forward']['mean_ms']:7.2f} ms/prot | median = {ra['gnn_1ckpt_forward']['median_ms']:6.2f} ms")
        print(f"  {len(ckpt_paths):2d}-Ckpt Ens Forward   : mean = {ra['gnn_ens_forward']['mean_ms']:7.2f} ms/prot | median = {ra['gnn_ens_forward']['median_ms']:6.2f} ms")
        print(f"  Weighted Mean-Shift 3D: mean = {ra['meanshift_3d_clustering']['mean_ms']:7.2f} ms/prot | median = {ra['meanshift_3d_clustering']['median_ms']:6.2f} ms")
        print(f"  TOTAL Non-PLM CPU     : mean = {ra['total_non_plm_pipeline_mean_ms']:7.2f} ms/prot")
        print(f"  Flagship Param Audit  : {ra['param_breakdown_dual_full_aux']}")
    else:
        print("  [WARN] No dual_full_aux checkpoints found for forward timing.")

    # Save complete revision report
    hyperparams_exact = {
        "optimizer": "AdamW",
        "lr_gnn_and_heads": args.lr_gnn,
        "weight_decay_gnn": 5e-4,
        "lr_plm_adapter": args.lr_plm,
        "weight_decay_plm_adapter": 0.25,
        "epochs": args.epochs,
        "batch_size_proteins": args.batch_size,
        "lr_schedule": "2-epoch linear warmup + cosine annealing to 5% peak LR",
        "ema_decay": "0.97 with step-adaptive warmup min(0.97, (1+t)/(10+t))",
        "grad_clip_norm": 2.0,
        "plm_input_dropout": 0.55,
        "plm_gauss_noise_std": 0.15,
        "plm_post_dropout": 0.35,
        "plm_bridge_dropout": 0.30,
        "gnn_dropout": 0.25,
        "anchor_dropout": 0.20,
        "loss_weights": {
            "primary_fused_bce": 1.0,
            "stream1_plm_aux_bce": 0.25,
            "stream3_anchor_aux_bce": 0.15,
            "any_pocket_aux_bce": 0.20,
        },
        "output_bias_init_cryptic": -2.86,
        "output_bias_init_any_pocket": -2.15,
        "gate_bias_init_gnn_plm_anc": [0.8, 0.2, 0.0],
        "seeds": args.seeds,
        "fold_seed_offset": "seed + fold_idx * 101",
    }

    report = {
        "config": {
            "seeds": args.seeds,
            "n_bootstrap": args.n_boot,
            "total_runtime_min": round((time.perf_counter() - t_all) / 60.0, 2),
        },
        "exact_hyperparameters": hyperparams_exact,
        "seed_mean_std_cb_full": seed_mean_std,
        "ensemble_regime_breakdown": regime_results,
        "residue_bootstrap_95ci": boot_abs,
        "residue_paired_bootstrap_holm": boot_pairs,
        "holo_3d_localization_bootstrap": loc_boot_report,
        "cpu_runtime_and_params_audit": runtime_audit,
    }
    rep_file = out_path / "step8_factorial_revision_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 116)
    print(f"[DONE] Step 8 Revision Suite Completed in {(time.perf_counter() - t_all) / 60.0:.2f} min!")
    print(f"  Full JSON Report : {rep_file}")
    print("=" * 116)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir",  type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--data_dir",   type=str, default=r"D:\DynaCrypt_EGNN\data\CryptoBench")
    parser.add_argument("--step6_dir",  type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--dual_dir",   type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--step4b_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_step4b")
    parser.add_argument("--q1_dir",     type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--out_dir",    type=str, default=r"D:\DynaCrypt_EGNN\results_step8_revision")
    parser.add_argument("--seeds",      type=int, nargs="+", default=[42, 1024, 2026])
    parser.add_argument("--epochs",     type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--n_layers",   type=int, default=2)
    parser.add_argument("--lr_gnn",     type=float, default=1.8e-3)
    parser.add_argument("--lr_plm",     type=float, default=4.0e-4)
    parser.add_argument("--n_boot",     type=int, default=2000)
    parser.add_argument("--overwrite",  action="store_true")
    parser.add_argument("--eval_only",  action="store_true")
    args = parser.parse_args()
    main(args)
