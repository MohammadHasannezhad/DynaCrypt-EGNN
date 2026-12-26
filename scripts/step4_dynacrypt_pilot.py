r"""
DynaCrypt-EGNN — Step 4: Leak-Free Multi-Scale PLM Bottleneck + E(3)-Invariant
Dynamical Basis GNN (4-Fold Official CV + Zero-Shot 222-PDB Official Test).

Evaluates a strictly controlled ablation ladder on official CryptoBench splits:
  (A) Fast Linear / Logistic Probes (< 30s total):
      1. PLM-Only (ESM2-150M raw residue, zero 3D structure)
      2. Physics-Only Linear (41D GNM/ANM + Packing + Bio, zero PLM)
      3. PLM + Static-Geo Linear (no GNM/ANM dynamics)
      4. PLM + Static-Geo + Dynamics Linear (full features, linear)
  (B) Ultra-Compact E(3)-Invariant Neural Models (4-fold ensemble -> zero-shot Test):
      5. Physics-Only DynaCrypt-EGNN (41D + 10D dyn edges, zero PLM)
      6. PLM-Only MLP (25D seq-only PLM bottleneck, zero 3D graph)
      7. No-Dynamics EGNN (25D PLM + 26D Static-Geo/Bio + 9D static edges)
      8. Full DynaCrypt-EGNN (25D PLM + 41D Dyn/Geo/Bio + 10D dynamical edges with GNM C_ij)

Includes:
  - Strict nested cross-fitting inside each training fold (zero homology/label leakage).
  - Official CryptoBench metrics: AUROC, AUPRC, F1, MCC (val-tuned threshold), Brier, ECE.
  - Paired per-protein Wilcoxon signed-rank tests (Full vs No-Dynamics vs PLM-Only).
  - Cryptic vs Non-Cryptic (Static) Pocket discrimination audit.
  - pRMSD opening-magnitude stratification & Flexible-Loop Trap audit.
  - Peak RAM < 3.5 GB (safe for Ryzen 7 + 12 GB RAM).

Usage:
    1) Fast 1-fold preview (~5-7 min):
       python step4_dynacrypt_pilot.py --cache_dir "D:\DynaCrypt_EGNN\cache" --folds 0
    2) Full 4-fold CV + 222-PDB official test benchmark (~25-35 min):
       python step4_dynacrypt_pilot.py --cache_dir "D:\DynaCrypt_EGNN\cache"
"""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh as scipy_eigh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon


# ==============================================================================
# 1. Pure-NumPy/SciPy Metrics (Zero pandas/sklearn NumPy-2.x Warnings!)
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
    prec = tp / ranks
    # Average precision (exact step-function integral, identical to sklearn average_precision_score)
    return float(np.sum(prec[yt_sorted == 1]) / n_pos)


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
    """Tune threshold strictly on internal validation set (never on test!)."""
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


def evaluate_predictions(y_true_list, y_prob_list, thresh: float):
    y_all = np.concatenate(y_true_list)
    p_all = np.concatenate(y_prob_list)
    auroc_pool = fast_auroc(y_all, p_all)
    auprc_pool = fast_auprc(y_all, p_all)
    f1, mcc = compute_f1_mcc(y_all, p_all, thresh)
    brier, ece = compute_brier_ece(y_all, p_all)

    per_auroc, per_auprc = [], []
    for yt, yp in zip(y_true_list, y_prob_list):
        a = fast_auroc(yt, yp)
        ap = fast_auprc(yt, yp)
        if not math.isnan(a):
            per_auroc.append(a)
        if not math.isnan(ap):
            per_auprc.append(ap)

    return {
        "auroc_pool": auroc_pool,
        "auprc_pool": auprc_pool,
        "auroc_prot_mean": float(np.mean(per_auroc)) if per_auroc else float("nan"),
        "auprc_prot_mean": float(np.mean(per_auprc)) if per_auprc else float("nan"),
        "f1": f1,
        "mcc": mcc,
        "brier": brier,
        "ece": ece,
        "thresh": float(thresh),
        "per_prot_auroc": per_auroc,
        "per_prot_auprc": per_auprc,
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """1-parameter post-hoc Temperature Scaling (strictly fitted on validation)."""
    from scipy.optimize import minimize_scalar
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


# ==============================================================================
# 2. Streaming Leak-Free Multi-Scale PLM Bottleneck (Zero-RAM-Spike!)
# ==============================================================================
def _gaussian_pool_emb(ca: np.ndarray, emb_f32: np.ndarray, sigma: float, cutoff: float) -> np.ndarray:
    """Strictly E(3)-invariant 3D Gaussian spatial pooling of PLM embeddings."""
    D = cdist(ca, ca, metric="euclidean").astype(np.float32)
    W = np.exp(-0.5 * (D / sigma) ** 2) * (D <= cutoff)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
    return (W @ emb_f32).astype(np.float32)


def _seq_window_pool_emb(emb_f32: np.ndarray, radius: int = 4) -> np.ndarray:
    """Sequence-only (0-structure) Gaussian window smoothing for PLM-Only baseline."""
    N = emb_f32.shape[0]
    offs = np.arange(-radius, radius + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (offs / (radius / 2.0)) ** 2)
    kern /= kern.sum()
    pad = np.pad(emb_f32, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(emb_f32)
    for k_i, w in enumerate(kern):
        out += w * pad[k_i : k_i + N]
    return out


def _compute_all_fold_sufficient_stats(train_folds, fold_to_pids, phys_records, esm_dict):
    """
    SINGLE-PASS additive sufficient statistics over the 4 official train folds!
    Computes (X^T X, X^T y, sum(X), sum(y), N) for all 4 views ('raw', 'seq_w4', 'geo_6A', 'geo_12A')
    in a single pass over the 885 train PDBs (~25-35x faster than re-accumulating per fold!).
    Peak extra RAM: < 30 MB!
    """
    modes = ("raw", "seq_w4", "geo_6A", "geo_12A")
    stats = {}
    for f in train_folds:
        f_stats = {}
        for pid in fold_to_pids[f]:
            emb = esm_dict[pid].astype(np.float32)
            ca = phys_records[pid]["ca_coords"]
            y = phys_records[pid]["y_cryptic"].astype(np.float32)
            D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)

            # 6A and 12A Gaussian pooling reusing the single pairwise distance matrix D_ca
            W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
            W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
            W12 = np.exp(-0.5 * (D_ca / 12.0) ** 2) * (D_ca <= 20.0)
            W12 /= np.maximum(W12.sum(axis=1, keepdims=True), 1e-8)

            views = {
                "raw": emb,
                "seq_w4": _seq_window_pool_emb(emb, radius=4),
                "geo_6A": (W6 @ emb).astype(np.float32),
                "geo_12A": (W12 @ emb).astype(np.float32),
            }
            D = emb.shape[1]
            for m in modes:
                X = views[m]
                if m not in f_stats:
                    f_stats[m] = [
                        np.zeros((D, D), dtype=np.float64),
                        np.zeros((D,), dtype=np.float64),
                        np.zeros((D,), dtype=np.float64),
                        0.0,
                        0,
                    ]
                # Fast float32 BLAS SGEMM accumulated into float64!
                f_stats[m][0] += (X.T @ X).astype(np.float64)
                f_stats[m][1] += (X.T @ y).astype(np.float64)
                f_stats[m][2] += X.sum(axis=0, dtype=np.float64)
                f_stats[m][3] += float(y.sum())
                f_stats[m][4] += X.shape[0]
        stats[f] = f_stats
    return stats


def _sum_fold_stats(fold_names, all_fold_stats, mode: str):
    xtx = sum(all_fold_stats[f][mode][0] for f in fold_names)
    xty = sum(all_fold_stats[f][mode][1] for f in fold_names)
    xsum = sum(all_fold_stats[f][mode][2] for f in fold_names)
    ysum = sum(all_fold_stats[f][mode][3] for f in fold_names)
    ntot = sum(all_fold_stats[f][mode][4] for f in fold_names)
    return xtx, xty, xsum, ysum, ntot


def _solve_centered_ridge(xtx, xty, xsum, ysum, ntot, alpha: float):
    """Exact closed-form Ridge regression with intercept from sufficient statistics."""
    mu_x = xsum / ntot
    mu_y = ysum / ntot
    cov_xx = xtx - ntot * np.outer(mu_x, mu_x)
    cov_xy = xty - ntot * mu_x * mu_y
    D = len(mu_x)
    A = cov_xx + alpha * np.eye(D, dtype=np.float64)
    w = np.linalg.solve(A, cov_xy)
    b = mu_y - float(np.dot(mu_x, w))
    return w.astype(np.float32), float(b), mu_x.astype(np.float32), cov_xx


def _fit_plm_projector_from_stats(fold_names, all_fold_stats, use_3d_spatial: bool = True, alpha: float = 1e4, pca_dim: int = 16):
    """
    Fits leak-free Ridge probes + Top-16 PCA subspace in ~30 ms directly from additive fold stats!
    """
    xtx_r, xty_r, xs_r, ys_r, n_r = _sum_fold_stats(fold_names, all_fold_stats, "raw")
    w_raw, b_raw, mu_raw, cov_raw = _solve_centered_ridge(xtx_r, xty_r, xs_r, ys_r, n_r, alpha=alpha)

    D_r = cov_raw.shape[0]
    evals, evecs = scipy_eigh(
        cov_raw / max(1, n_r),
        subset_by_index=[max(0, D_r - pca_dim), D_r - 1],
        driver="evr",
        check_finite=False,
    )
    idx_top = np.argsort(evals)[::-1]
    pca_comps = evecs[:, idx_top].astype(np.float32)
    pca_stds = np.sqrt(np.maximum(evals[idx_top], 1e-6)).astype(np.float32)

    if use_3d_spatial:
        xtx_6, xty_6, xs_6, ys_6, n_6 = _sum_fold_stats(fold_names, all_fold_stats, "geo_6A")
        w_s1, b_s1, _, _ = _solve_centered_ridge(xtx_6, xty_6, xs_6, ys_6, n_6, alpha=alpha)
        xtx_12, xty_12, xs_12, ys_12, n_12 = _sum_fold_stats(fold_names, all_fold_stats, "geo_12A")
        w_s2, b_s2, _, _ = _solve_centered_ridge(xtx_12, xty_12, xs_12, ys_12, n_12, alpha=alpha)
    else:
        xtx_w, xty_w, xs_w, ys_w, n_w = _sum_fold_stats(fold_names, all_fold_stats, "seq_w4")
        w_s1, b_s1, _, _ = _solve_centered_ridge(xtx_w, xty_w, xs_w, ys_w, n_w, alpha=alpha)
        w_s2, b_s2 = w_s1.copy(), b_s1

    return {
        "use_3d_spatial": use_3d_spatial,
        "w_raw": w_raw, "b_raw": b_raw,
        "w_s1": w_s1, "b_s1": b_s1,
        "w_s2": w_s2, "b_s2": b_s2,
        "mu_raw": mu_raw,
        "pca_comps": pca_comps,
        "pca_stds": pca_stds,
    }


def _transform_plm_bottleneck(pids, phys_records, esm_dict, proj: dict) -> dict:
    """
    Transform each protein's 640D ESM-2 into a compact, leak-free 25D representation:
      [0:3]   raw Ridge score, scale-1 Ridge score, scale-2 Ridge score (x10)
      [3:6]   within-protein Z-scores of the 3 Ridge scores
      [6:8]   multi-scale contrasts: (raw - s1) and (s1 - s2)
      [8]     normalized L2 norm of ESM-2 vector
      [9:25]  Top-16 standardized PCA semantic coordinates of raw ESM-2
    Note: linear linearity W @ (E @ w) == (W @ E) @ w makes 3D spatial pooling O(N^2) on 1D vectors (~0.05 ms/protein!).
    """
    out = {}
    use_3d = proj["use_3d_spatial"]
    for pid in pids:
        emb = esm_dict[pid].astype(np.float32)
        s0 = emb @ proj["w_raw"] + proj["b_raw"]
        if use_3d:
            # Exact algebraic identity: (W @ emb) @ w_s == W @ (emb @ w_s) -> 640x faster!
            ca = phys_records[pid]["ca_coords"]
            D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)
            W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
            W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
            W12 = np.exp(-0.5 * (D_ca / 12.0) ** 2) * (D_ca <= 20.0)
            W12 /= np.maximum(W12.sum(axis=1, keepdims=True), 1e-8)
            s1 = W6 @ (emb @ proj["w_s1"]) + proj["b_s1"]
            s2 = W12 @ (emb @ proj["w_s2"]) + proj["b_s2"]
        else:
            raw_for_s1 = (emb @ proj["w_s1"])[:, None]
            s1 = _seq_window_pool_emb(raw_for_s1, radius=4)[:, 0] + proj["b_s1"]
            s2 = _seq_window_pool_emb(s1[:, None], radius=6)[:, 0]

        z0 = (s0 - s0.mean()) / (s0.std() + 1e-6)
        z1 = (s1 - s1.mean()) / (s1.std() + 1e-6)
        z2 = (s2 - s2.mean()) / (s2.std() + 1e-6)
        c01 = (s0 - s1) * 10.0
        c12 = (s1 - s2) * 10.0
        norm_e = np.linalg.norm(emb, axis=1) / 25.0

        pca16 = ((emb - proj["mu_raw"]) @ proj["pca_comps"]) / proj["pca_stds"]
        pca16 = np.clip(pca16, -6.0, 6.0)

        feat25 = np.concatenate([
            (s0 * 10.0)[:, None],
            (s1 * 10.0)[:, None],
            (s2 * 10.0)[:, None],
            z0[:, None],
            z1[:, None],
            z2[:, None],
            c01[:, None],
            c12[:, None],
            norm_e[:, None],
            pca16,
        ], axis=1).astype(np.float32)
        out[pid] = feat25
    return out


def build_nested_fold_plm_bottleneck(train_fold_names, val_fold_name, fold_to_pids, test_pids, phys_records, esm_dict, all_fold_stats, use_3d_spatial: bool = True, alpha: float = 1e4):
    """
    Strictly leak-free nested cross-fitting using precomputed additive fold stats:
      - Each inner train fold f in train_fold_names gets predictions from a projector fit ONLY on (train_fold_names \ {f}).
      - Validation fold & test set get predictions from a projector fit on ALL 3 train_fold_names.
    ZERO homology leakage and ZERO in-sample Ridge overfitting!
    """
    feats = {}
    for inner_val_f in train_fold_names:
        inner_tr_fs = [f for f in train_fold_names if f != inner_val_f]
        inner_va_pids = fold_to_pids[inner_val_f]
        proj_in = _fit_plm_projector_from_stats(inner_tr_fs, all_fold_stats, use_3d_spatial=use_3d_spatial, alpha=alpha)
        feats.update(_transform_plm_bottleneck(inner_va_pids, phys_records, esm_dict, proj_in))

    proj_full = _fit_plm_projector_from_stats(train_fold_names, all_fold_stats, use_3d_spatial=use_3d_spatial, alpha=alpha)
    feats.update(_transform_plm_bottleneck(fold_to_pids[val_fold_name], phys_records, esm_dict, proj_full))
    feats.update(_transform_plm_bottleneck(test_pids, phys_records, esm_dict, proj_full))
    return feats


# ==============================================================================
# 3. Ultra-Compact E(3)-Invariant DynaCrypt-EGNN Architecture (CPU-Optimized!)
# ==============================================================================
class DynaBasisLayer(nn.Module):
    """
    Strictly E(3)-invariant Geometric-Dynamical Basis Graph Convolution Layer.
    - Learns B=4 directional/dynamical edge basis filters from edge_attr
      (CA/SC distances, 4-bin RBF, side-chain orientations, seq_sep, and GNM C_ij!).
    - Applies learned node-conditioned shear gating to aggregate both mean & contrast signals.
    """
    def __init__(self, hidden_dim: int = 40, edge_dim: int = 10, n_bases: int = 4, dropout: float = 0.20):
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
        # h: [N, H], nbr_idx: [N, k], edge_attr: [N, k, E_d]
        N, k = nbr_idx.shape
        v = self.val_proj(h).view(N, self.n_bases, self.head_dim)   # [N, B, hd]
        ew = F.softmax(self.edge_basis(edge_attr), dim=1)            # [N, k, B]
        ng = torch.sigmoid(self.node_gate(h)).unsqueeze(1) * 2.0     # [N, 1, B]
        w = ew * ng                                                  # [N, k, B]

        v_nbr = v[nbr_idx]                                           # [N, k, B, hd]
        agg = torch.einsum("nkb,nkbd->nbd", w, v_nbr).reshape(N, self.hidden_dim)
        # Explicit local contrast (h - agg) highlights pocket-opening boundaries vs uniform regions!
        upd = self.out_mlp(torch.cat([h, agg, h - agg], dim=-1))
        return self.norm(h + upd)


class DynaCryptEGNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int = 10, hidden_dim: int = 40, n_layers: int = 2, dropout: float = 0.20):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, nbr_idx: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        return self.head(h).squeeze(-1)


class PLMOnlyMLP(nn.Module):
    """Parameter-matched 0-structure baseline operating purely on sequence PLM bottleneck."""
    def __init__(self, in_dim: int = 25, hidden_dim: int = 64, dropout: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, nbr_idx=None, edge_attr=None) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ==============================================================================
# 4. Training & Batching Utilities (Zero-Leakage Normalization + Fixed-k Batch)
# ==============================================================================
def prepare_graph_item(rec: dict, plm_feat: np.ndarray, variant: str):
    """
    Assemble node features x and edge_attr strictly according to ablation variant:
      - 'physics_only': 41D x_phys + 10D dynamical edge_attr
      - 'plm_only':     25D seq-only PLM bottleneck (no graph used)
      - 'no_dynamics':  25D PLM + 26D Static Geo/Bio (x_phys[:, 15:41]) + 9D static edge_attr (no C_ij!)
      - 'full':         25D PLM + 41D Full x_phys (Dyn+Geo+Bio) + 10D dynamical edge_attr (with C_ij!)
    """
    N = rec["n_res"]
    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]

    if variant == "physics_only":
        x = xp.copy()
        ea = ea_full
    elif variant == "plm_only":
        x = plm_feat.copy()
        ea = ea_full[:, :, :1]  # unused
    elif variant == "no_dynamics":
        x = np.concatenate([plm_feat, xp[:, 15:41]], axis=1).astype(np.float32)  # 25 + 26 = 51D
        ea = ea_full[:, :, :9].copy()  # Drops dim 9 = GNM dynamical cross-correlation C_ij!
    elif variant == "full":
        x = np.concatenate([plm_feat, xp], axis=1).astype(np.float32)            # 25 + 41 = 66D
        ea = ea_full
    else:
        raise ValueError(variant)

    return {
        "x": x,
        "nbr_idx": nbr_idx,
        "edge_attr": ea,
        "y": rec["y_cryptic"].astype(np.float32),
        "n": N,
    }


def collate_graphs(items: list):
    """Concatenate a mini-batch of fixed-k graphs with exact index offset."""
    xs, nbrs, eas, ys = [], [], [], []
    offset = 0
    for it in items:
        xs.append(it["x"])
        nbrs.append(it["nbr_idx"] + offset)
        eas.append(it["edge_attr"])
        ys.append(it["y"])
        offset += it["n"]
    return (
        torch.from_numpy(np.concatenate(xs, axis=0)),
        torch.from_numpy(np.concatenate(nbrs, axis=0)),
        torch.from_numpy(np.concatenate(eas, axis=0)),
        torch.from_numpy(np.concatenate(ys, axis=0)),
    )


def train_one_fold_model(
    variant: str,
    train_items: list,
    val_items: list,
    test_items: list,
    epochs: int = 18,
    batch_size: int = 16,
    hidden_dim: int = 40,
    n_layers: int = 2,
    lr: float = 2.5e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fit feature standardization strictly on train_items
    x_tr_cat = np.concatenate([it["x"] for it in train_items], axis=0)
    mu = x_tr_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (x_tr_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    del x_tr_cat

    def _norm(items):
        out = []
        for it in items:
            out.append({
                "x": np.clip((it["x"] - mu) / sd, -8.0, 8.0).astype(np.float32),
                "nbr_idx": it["nbr_idx"],
                "edge_attr": it["edge_attr"],
                "y": it["y"],
                "n": it["n"],
            })
        return out

    tr_norm = _norm(train_items)
    va_norm = _norm(val_items)
    te_norm = _norm(test_items)

    in_dim = tr_norm[0]["x"].shape[1]
    edge_dim = tr_norm[0]["edge_attr"].shape[2]

    if variant == "plm_only":
        model = PLMOnlyMLP(in_dim=in_dim, hidden_dim=64, dropout=0.20)
    else:
        model = DynaCryptEGNN(
            in_dim=in_dim, edge_dim=edge_dim,
            hidden_dim=hidden_dim, n_layers=n_layers, dropout=0.20,
        )

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def _predict_logits(items):
        model.eval()
        preds = []
        with torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                xb, nb, eb, _ = collate_graphs(chunk)
                lg = model(xb, nb, eb).cpu().numpy()
                pos = 0
                for it in chunk:
                    preds.append(lg[pos : pos + it["n"]])
                    pos += it["n"]
        return preds

    best_score = -1.0
    best_state = None
    best_val_logits = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_norm))
        for st in range(0, len(order), batch_size):
            batch_idx = order[st : st + batch_size]
            xb, nb, eb, yb = collate_graphs([tr_norm[i] for i in batch_idx])
            opt.zero_grad(set_to_none=True)
            logits = model(xb, nb, eb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validate on official internal validation fold
        va_logits_list = _predict_logits(va_norm)
        va_all_y = np.concatenate([it["y"] for it in va_norm])
        va_all_p = sigmoid_np(np.concatenate(va_logits_list))
        va_auprc = fast_auprc(va_all_y, va_all_p)
        va_auroc = fast_auroc(va_all_y, va_all_p)
        # Checkpoint selection criterion: AUPRC (primary for 5.4% imbalanced pockets)
        if va_auprc > best_score:
            best_score = va_auprc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = va_logits_list

    model.load_state_dict(best_state)
    # Fit post-hoc temperature strictly on validation fold
    va_all_y = np.concatenate([it["y"] for it in va_norm])
    T_opt = fit_temperature(np.concatenate(best_val_logits), va_all_y)
    va_probs_list = [sigmoid_np(lg / T_opt) for lg in best_val_logits]
    test_logits_list = _predict_logits(te_norm)
    test_probs_list = [sigmoid_np(lg / T_opt) for lg in test_logits_list]

    return {
        "n_params": n_params,
        "best_ep": best_ep,
        "temperature": T_opt,
        "val_logits": best_val_logits,
        "val_probs": va_probs_list,
        "test_logits": test_logits_list,
        "test_probs": test_probs_list,
    }


# ==============================================================================
# 5. Fast Linear Benchmark Ladder (< 30 Seconds!)
# ==============================================================================
def run_fast_linear_probes(fold_to_pids, test_pids, phys_records, esm_dict):
    """
    Runs 4 leak-free Ridge probes across all 4 official folds -> zero-shot 222-PDB test:
      1. PLM-Only Linear (raw ESM2-150M)
      2. Physics-Only Linear (41D GNM/ANM + Packing + Bio)
      3. PLM + Static-Geo Linear (25D PLM + 26D Static Geo/Bio)
      4. PLM + Full Physics/Dynamics Linear (25D PLM + 41D Full)
    """
    print("\n" + "=" * 86)
    print("[PART A] Fast Leak-Free Linear Probe Ladder (4-Fold CV + 222-PDB Official Test)")
    print("=" * 86)
    train_folds = ["train-0", "train-1", "train-2", "train-3"]

    def _fit_eval_linear(get_feat_fn, alpha=100.0):
        oof_y, oof_p = [], []
        test_prob_folds = []
        for vf in train_folds:
            tr_fs = [f for f in train_folds if f != vf]
            tr_pids = [p for f in tr_fs for p in fold_to_pids[f]]
            va_pids = fold_to_pids[vf]

            feat_map = get_feat_fn(tr_fs, vf)
            X_tr = np.concatenate([feat_map[p] for p in tr_pids], axis=0).astype(np.float64)
            y_tr = np.concatenate([phys_records[p]["y_cryptic"] for p in tr_pids], axis=0).astype(np.float64)

            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0) + 1e-6
            X_tr_n = (X_tr - mu) / sd
            # Standardize + Ridge closed-form
            D = X_tr_n.shape[1]
            mu_y = float(y_tr.mean())
            w = np.linalg.solve(X_tr_n.T @ X_tr_n + alpha * np.eye(D), X_tr_n.T @ (y_tr - mu_y))

            for p in va_pids:
                Xn = (feat_map[p].astype(np.float64) - mu) / sd
                sc = np.clip(Xn @ w + mu_y, 0.0, 1.0).astype(np.float32)
                oof_y.append(phys_records[p]["y_cryptic"])
                oof_p.append(sc)

            te_fold = []
            for p in test_pids:
                Xn = (feat_map[p].astype(np.float64) - mu) / sd
                te_fold.append(np.clip(Xn @ w + mu_y, 0.0, 1.0).astype(np.float32))
            test_prob_folds.append(te_fold)

        # Average 4-fold ensemble on test
        test_ens = [np.mean([test_prob_folds[f][i] for f in range(4)], axis=0) for i in range(len(test_pids))]
        test_y = [phys_records[p]["y_cryptic"] for p in test_pids]
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_p))
        oof_m = evaluate_predictions(oof_y, oof_p, t_opt)
        te_m = evaluate_predictions(test_y, test_ens, t_opt)
        return oof_m, te_m

    # Single-pass additive sufficient statistics + nested PLM bottlenecks (reused for Part B too!)
    plm_seq_cache = {}
    plm_geo_cache = {}
    t0 = time.perf_counter()
    all_fold_stats = _compute_all_fold_sufficient_stats(train_folds, fold_to_pids, phys_records, esm_dict)
    t_st = time.perf_counter()
    for vf in train_folds:
        tr_fs = [f for f in train_folds if f != vf]
        plm_seq_cache[vf] = build_nested_fold_plm_bottleneck(tr_fs, vf, fold_to_pids, test_pids, phys_records, esm_dict, all_fold_stats, use_3d_spatial=False, alpha=1e4)
        plm_geo_cache[vf] = build_nested_fold_plm_bottleneck(tr_fs, vf, fold_to_pids, test_pids, phys_records, esm_dict, all_fold_stats, use_3d_spatial=True, alpha=1e4)
    print(f"  Built 4-fold leak-free nested PLM bottlenecks in {time.perf_counter()-t0:.1f}s (stats={t_st-t0:.1f}s, transforms={time.perf_counter()-t_st:.1f}s).")

    probes = [
        ("Linear: Physics-Only (41D, 0 PLM)",
         lambda tr_fs, vf: {p: phys_records[p]["x_phys"] for p in phys_records}),
        ("Linear: PLM-Only (ESM2-150M seq)",
         lambda tr_fs, vf: plm_seq_cache[vf]),
        ("Linear: PLM + Static-Geo (No Dyn)",
         lambda tr_fs, vf: {p: np.concatenate([plm_geo_cache[vf][p], phys_records[p]["x_phys"][:, 15:41]], axis=1) for p in plm_geo_cache[vf]}),
        ("Linear: PLM + Static-Geo + GNM/ANM",
         lambda tr_fs, vf: {p: np.concatenate([plm_geo_cache[vf][p], phys_records[p]["x_phys"]], axis=1) for p in plm_geo_cache[vf]}),
    ]

    linear_results = {}
    print(f"  {'Model':38s} | {'OOF AUC':>8s} {'OOF AP':>8s} | {'Test AUC':>8s} {'Test AP':>8s} {'Test MCC':>8s} {'Test F1':>8s}")
    print("  " + "-" * 96)
    for name, fn in probes:
        oof_m, te_m = _fit_eval_linear(fn, alpha=500.0)
        linear_results[name] = {"oof": {k: v for k, v in oof_m.items() if not k.startswith("per_")},
                                "test": {k: v for k, v in te_m.items() if not k.startswith("per_")}}
        print(
            f"  {name:38s} | {oof_m['auroc_pool']*100:7.2f}% {oof_m['auprc_pool']*100:7.2f}% | "
            f"{te_m['auroc_pool']*100:7.2f}% {te_m['auprc_pool']*100:7.2f}% {te_m['mcc']:8.4f} {te_m['f1']:8.4f}"
        )

    return linear_results, plm_seq_cache, plm_geo_cache


# ==============================================================================
# 6. Main Driver: Full Neural Ablation Ladder + Scientific Audits
# ==============================================================================
def run_step4(
    cache_dir: str,
    out_dir: str,
    folds_to_run: list,
    epochs: int = 18,
    batch_size: int = 16,
    hidden_dim: int = 40,
    n_layers: int = 2,
    seed: int = 42,
):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    cache_path = Path(cache_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    esm_file = cache_path / "cryptobench_esm2_150m_fp16.pt"
    assert phys_file.exists(), f"Missing {phys_file}"
    assert esm_file.exists(), f"Missing {esm_file}"

    print("=" * 86)
    print(f"[STEP 4] DynaCrypt-EGNN Proof-of-Concept & Controlled Ablation Ladder")
    print(f"  CPU threads: {torch.get_num_threads()} | Folds: {folds_to_run} | Epochs: {epochs} | H={hidden_dim}, L={n_layers}")
    print("=" * 86)

    t_all = time.perf_counter()
    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)
    esm_dict = torch.load(esm_file, map_location="cpu", weights_only=False)
    assert len(phys_records) == len(esm_dict), "Mismatch between physics and ESM caches!"

    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    print(f"Loaded {len(phys_records)} PDBs -> Train folds: {[len(fold_to_pids[f]) for f in train_folds]} | Official Test: {len(test_pids)}")

    # Part A: Instant linear probe ladder + precomputed leak-free nested PLM bottlenecks
    linear_results, plm_seq_cache, plm_geo_cache = run_fast_linear_probes(
        fold_to_pids, test_pids, phys_records, esm_dict
    )
    # Free raw 682 MB float16 embeddings immediately — we no longer need them!
    del esm_dict
    gc.collect()

    # Part B: Neural ablation ladder
    variants = [
        ("physics_only", "Physics-Only DynaCrypt-EGNN (0 PLM)"),
        ("plm_only",     "PLM-Only MLP (ESM2-150M, 0 3D)"),
        ("no_dynamics",  "No-Dynamics EGNN (PLM + Static Geo)"),
        ("full",         "Full DynaCrypt-EGNN (PLM + Geo + GNM/ANM)"),
    ]

    selected_val_folds = [train_folds[i] for i in folds_to_run]
    neural_summary = {}
    test_preds_store = {}
    oof_preds_store = {}
    test_y_list = [phys_records[p]["y_cryptic"] for p in test_pids]

    print("\n" + "=" * 86)
    print(f"[PART B] Ultra-Compact E(3)-Invariant Neural Models (Folds={selected_val_folds})")
    print("=" * 86)

    for vkey, vlabel in variants:
        t_v = time.perf_counter()
        oof_y, oof_p = [], []
        test_fold_probs = []
        n_params = 0

        for f_idx, vf in enumerate(selected_val_folds):
            tr_fs = [f for f in train_folds if f != vf]
            tr_pids = [p for f in tr_fs for p in fold_to_pids[f]]
            va_pids = fold_to_pids[vf]
            plm_map = plm_seq_cache[vf] if vkey == "plm_only" else plm_geo_cache[vf]

            tr_items = [prepare_graph_item(phys_records[p], plm_map[p], vkey) for p in tr_pids]
            va_items = [prepare_graph_item(phys_records[p], plm_map[p], vkey) for p in va_pids]
            te_items = [prepare_graph_item(phys_records[p], plm_map[p], vkey) for p in test_pids]

            t_f = time.perf_counter()
            res = train_one_fold_model(
                variant=vkey,
                train_items=tr_items,
                val_items=va_items,
                test_items=te_items,
                epochs=epochs,
                batch_size=batch_size,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                seed=seed + f_idx * 101,
            )
            n_params = res["n_params"]
            va_m = evaluate_predictions([it["y"] for it in va_items], res["val_probs"], 0.5)
            print(
                f"  [{vkey:12s}] Val {vf} | params={n_params:6,d} | best_ep={res['best_ep']:2d} | "
                f"T={res['temperature']:.2f} | Val AUC={va_m['auroc_pool']*100:5.2f}% AP={va_m['auprc_pool']*100:5.2f}% | "
                f"time={time.perf_counter()-t_f:5.1f}s"
            )
            oof_y.extend([phys_records[p]["y_cryptic"] for p in va_pids])
            oof_p.extend(res["val_probs"])
            test_fold_probs.append(res["test_probs"])
            del tr_items, va_items, te_items
            gc.collect()

        # Ensemble predictions across trained folds on official 222-PDB test set
        test_ens = [
            np.mean([test_fold_probs[k][i] for k in range(len(test_fold_probs))], axis=0).astype(np.float32)
            for i in range(len(test_pids))
        ]
        # Tune threshold strictly on OOF validation predictions (zero test leakage!)
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_p))
        oof_m = evaluate_predictions(oof_y, oof_p, t_opt)
        te_m = evaluate_predictions(test_y_list, test_ens, t_opt)

        test_preds_store[vkey] = test_ens
        oof_preds_store[vkey] = (oof_y, oof_p)
        neural_summary[vkey] = {
            "label": vlabel,
            "n_params": n_params,
            "runtime_sec": round(time.perf_counter() - t_v, 1),
            "oof": {k: v for k, v in oof_m.items() if not k.startswith("per_")},
            "test": {k: v for k, v in te_m.items() if not k.startswith("per_")},
            "test_per_prot_auroc": te_m["per_prot_auroc"],
            "test_per_prot_auprc": te_m["per_prot_auprc"],
        }

    # Print Clean Summary Table
    print("\n" + "=" * 102)
    print(f"[OFFICIAL 222-PDB TEST SUMMARY] Controlled Ablation Ladder (ESM2-150M Pilot)")
    print("=" * 102)
    print(f"  {'Model':42s} | {'Params':>7s} | {'AUROC':>7s} {'AUPRC':>7s} {'F1':>7s} {'MCC':>7s} {'Brier':>7s} {'ECE':>7s}")
    print("  " + "-" * 98)
    for vkey, vlabel in variants:
        s = neural_summary[vkey]
        tm = s["test"]
        print(
            f"  {vlabel:42s} | {s['n_params']:7,d} | {tm['auroc_pool']*100:6.2f}% {tm['auprc_pool']*100:6.2f}% "
            f"{tm['f1']:7.4f} {tm['mcc']:7.4f} {tm['brier']:7.4f} {tm['ece']:7.4f}"
        )

    # Part C: Statistical & Biophysical Scientific Audits on Official 222-PDB Test Set
    print("\n" + "=" * 102)
    print("[PART C] Paired Wilcoxon Tests & Biophysical Mechanistic Audits (222 Test PDBs)")
    print("=" * 102)
    full_ap = np.array(neural_summary["full"]["test_per_prot_auprc"])
    full_auc = np.array(neural_summary["full"]["test_per_prot_auroc"])
    stats_audit = {}
    for cmp_key in ["no_dynamics", "plm_only", "physics_only"]:
        cmp_ap = np.array(neural_summary[cmp_key]["test_per_prot_auprc"])
        cmp_auc = np.array(neural_summary[cmp_key]["test_per_prot_auroc"])
        d_ap = full_ap - cmp_ap
        d_auc = full_auc - cmp_auc
        _, p_ap = wilcoxon(full_ap, cmp_ap) if np.any(d_ap != 0) else (0.0, 1.0)
        _, p_auc = wilcoxon(full_auc, cmp_auc) if np.any(d_auc != 0) else (0.0, 1.0)
        wins_ap = int(np.sum(d_ap > 0))
        wins_auc = int(np.sum(d_auc > 0))
        stats_audit[f"full_vs_{cmp_key}"] = {
            "delta_prot_auroc_pct": round(float(np.mean(d_auc) * 100), 3),
            "p_auroc": float(p_auc),
            "wins_auroc": f"{wins_auc}/{len(d_auc)}",
            "delta_prot_auprc_pct": round(float(np.mean(d_ap) * 100), 3),
            "p_auprc": float(p_ap),
            "wins_auprc": f"{wins_ap}/{len(d_ap)}",
        }
        print(
            f"  Full vs {cmp_key:12s} | dAUC={np.mean(d_auc)*100:+6.2f}% (p={p_auc:.2e}, wins={wins_auc}/{len(d_auc)}) | "
            f"dAUPRC={np.mean(d_ap)*100:+6.2f}% (p={p_ap:.2e}, wins={wins_ap}/{len(d_ap)})"
        )

    # Audit 1: Cryptic vs Non-Cryptic (Static Already-Open) Pocket Discrimination
    print("\n  [Audit 1] Cryptic vs. Non-Cryptic (Static) Pocket Discrimination on Test PDBs:")
    cryptic_vs_static = {}
    for vkey in ["plm_only", "no_dynamics", "full"]:
        p_crypt, p_nonc, p_other = [], [], []
        for idx_p, pid in enumerate(test_pids):
            r = phys_records[pid]
            yc = r["y_cryptic"].astype(bool)
            yn = r["y_noncryptic"].astype(bool) & (~yc)
            yo = (~yc) & (~yn)
            pr = test_preds_store[vkey][idx_p]
            if np.any(yn):  # Only PDBs containing annotated non-cryptic pockets
                p_crypt.append(pr[yc])
                p_nonc.append(pr[yn])
                p_other.append(pr[yo])
        if p_crypt:
            ac = np.concatenate(p_crypt)
            an = np.concatenate(p_nonc)
            ao = np.concatenate(p_other)
            auc_c_vs_n = fast_auroc(
                np.concatenate([np.ones(len(ac)), np.zeros(len(an))]),
                np.concatenate([ac, an]),
            )
            cryptic_vs_static[vkey] = {
                "mean_p_cryptic": round(float(ac.mean()), 4),
                "mean_p_noncryptic": round(float(an.mean()), 4),
                "mean_p_other": round(float(ao.mean()), 4),
                "auroc_cryptic_vs_noncryptic": round(auc_c_vs_n * 100, 2),
            }
            print(
                f"    {vkey:12s} | Mean P(Cryptic)={ac.mean():.4f} vs P(Static-Pocket)={an.mean():.4f} "
                f"vs P(Other)={ao.mean():.4f} | AUROC(Cryptic vs Static)={auc_c_vs_n*100:.2f}%"
            )

    # Audit 2: pRMSD Opening-Magnitude Stratification (Large > 3.0 A vs Moderate <= 3.0 A)
    print("\n  [Audit 2] Opening-Magnitude Stratification (Large pRMSD > 3.0 A vs Moderate <= 3.0 A):")
    prmsd_audit = {}
    for regime_name, cond in [("Moderate (<=3.0 A)", lambda x: x <= 3.0), ("Large (>3.0 A)", lambda x: x > 3.0)]:
        idxs = [i for i, p in enumerate(test_pids) if not math.isnan(phys_records[p]["max_prmsd"]) and cond(phys_records[p]["max_prmsd"])]
        sub_y = [test_y_list[i] for i in idxs]
        res_r = {}
        line = f"    {regime_name:20s} (n={len(idxs):3d}) | "
        for vkey in ["no_dynamics", "full"]:
            sub_p = [test_preds_store[vkey][i] for i in idxs]
            a = fast_auroc(np.concatenate(sub_y), np.concatenate(sub_p))
            ap = fast_auprc(np.concatenate(sub_y), np.concatenate(sub_p))
            res_r[vkey] = {"auroc": round(a * 100, 2), "auprc": round(ap * 100, 2)}
            line += f"{vkey}: AUC={a*100:.2f}% AP={ap*100:.2f}% | "
        prmsd_audit[regime_name] = res_r
        print(line)

    # Audit 3: Flexible-Loop Trap Audit (High-MSF convex protruding loops: gnm_msf_all > 1.5 & concavity < 0)
    print("\n  [Audit 3] Flexible-Loop Trap Audit (Non-cryptic high-MSF protruding loops):")
    loop_audit = {}
    for vkey in ["no_dynamics", "full"]:
        t_opt = neural_summary[vkey]["oof"]["thresh"]
        fp_loops, n_loops = 0, 0
        p_loops = []
        for idx_p, pid in enumerate(test_pids):
            r = phys_records[pid]
            xp = r["x_phys"]
            # gnm_msf_all = col 0; concavity = col 25 (15 + 10)
            is_flex_loop = (r["y_cryptic"] == 0) & (xp[:, 0] > 1.5) & (xp[:, 25] < 0.0)
            if np.any(is_flex_loop):
                pr = test_preds_store[vkey][idx_p][is_flex_loop]
                p_loops.append(pr)
                fp_loops += int(np.sum(pr >= t_opt))
                n_loops += int(np.sum(is_flex_loop))
        fpr_loop = 100.0 * fp_loops / max(1, n_loops)
        mean_pl = float(np.concatenate(p_loops).mean()) if p_loops else 0.0
        loop_audit[vkey] = {"n_loop_res": n_loops, "loop_fpr_pct": round(fpr_loop, 2), "mean_p_loop": round(mean_pl, 4)}
        print(f"    {vkey:12s} | N_flex_loops={n_loops:,} | Loop FPR={fpr_loop:5.2f}% | Mean P(Flex-Loop)={mean_pl:.4f}")

    # Save JSON report + test predictions for downstream plotting & pocket-clustering
    report = {
        "config": {
            "folds_run": selected_val_folds,
            "epochs": epochs,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "seed": seed,
            "total_runtime_min": round((time.perf_counter() - t_all) / 60.0, 2),
        },
        "linear_probes": linear_results,
        "neural_models": {
            k: {m: v for m, v in d.items() if not m.startswith("test_per_prot")}
            for k, d in neural_summary.items()
        },
        "wilcoxon_audits": stats_audit,
        "cryptic_vs_static_audit": cryptic_vs_static,
        "prmsd_audit": prmsd_audit,
        "flexible_loop_audit": loop_audit,
    }
    rep_file = out_path / "step4_pilot_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    preds_file = out_path / "step4_pilot_test_preds.pt"
    torch.save({"test_pids": test_pids, "test_preds": test_preds_store}, preds_file)

    print("\n" + "=" * 86)
    print(f"[DONE] Step 4 Completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")
    print(f"  Saved report      : {rep_file}")
    print(f"  Saved predictions : {preds_file}")
    print("=" * 86)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_pilot")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="Which CV folds to train (0..3)")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=40)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_step4(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        folds_to_run=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        seed=args.seed,
    )
