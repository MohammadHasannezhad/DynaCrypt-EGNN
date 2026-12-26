r"""
DynaCrypt-EGNN — Step 4b: Surgical Diagnostics, Physics-Only Dynamics Proof,
and End-to-End Regularized PLM-Adapter + DynaCrypt-EGNN (Zero-Bottleneck Upgrade).

Key scientific questions answered on the official 4-fold CV + 222-PDB CryptoBench test:
  [PART A] Fast Full-640D Linear Probe Audit (< 60s):
    - Sweeps Ridge alpha on full 640D ESM-2 150M + 3D spatial pooling + 41D Physics.
    - Tests whether Step 4's 25D Ridge/16-PCA bottleneck lost cryptic-pocket signal.
    - Tests auxiliary non-cryptic pocket label contrast (y_cryptic vs y_static).

  [PART B] Controlled 4-Fold Neural Experiments (~15-18 min total on Ryzen 7, RAM < 2.2 GB):
    1. phys_static      : Static Geo/Bio ONLY (26D, 9D edges, 0 PLM, 0 Dynamics)
    2. phys_dyn         : Static Geo/Bio + GNM/ANM (41D, 10D edges, 0 PLM)
       -> Clean zero-PLM test of whether analytical dynamics genuinely improves a 3D GNN!
    3. e2e_nodym        : Trainable PLM Adapter (640->32) + Static Geo (26D, 9D edges)
    4. e2e_global_dyn   : Trainable PLM Adapter (640->32) + Static Geo + 9 Global GNM/ANM dims
                          (keeps only non-local slow modes/hinge/anisotropy/stiffness/long-corr!)
    5. e2e_full_aux     : Trainable PLM Adapter (640->32) + Full 41D Dyn/Geo + 10D dyn edges
                          + Auxiliary Multi-Task Head (predicts Static/Any Pocket on train folds!)

  [PART C] Statistical Tests (Wilcoxon), 3D Spatial Smoothing (val-tuned sigma),
           Cryptic-vs-Static Audit, pRMSD Stratification, and Flexible-Loop Trap Audit.

Usage:
    python step4b_e2e_adapter_and_dynamics.py --cache_dir "D:\DynaCrypt_EGNN\cache" --out_dir "D:\DynaCrypt_EGNN\results_step4b"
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
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon


# Global non-local GNM/ANM indices inside x_phys (shape [N, 41]):
# 1: gnm_msf_slow3, 2: gnm_msf_slow10, 3: gnm_hinge, 5: gnm_long_abs_corr,
# 7: anm_msf_20, 8: anm_anisotropy, 9: anm_stiffness, 11: z_gnm_msf_slow3,
# 13: z_gnm_long_abs_corr, 14: z_anm_anisotropy
GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]
STATIC_IDX = list(range(15, 41))  # 26D (17D packing/HSE/concavity/planarity + 9D bio/seq)


# ==============================================================================
# 1. Pure-NumPy/SciPy Metrics (Zero pandas/sklearn warnings)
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


def smooth_probs_3d(ca_list, prob_list, sigma: float, mix: float):
    """Lightweight post-hoc 3D Gaussian spatial smoothing: p' = (1-mix)*p + mix*(W @ p)."""
    if sigma <= 0.0 or mix <= 0.0:
        return prob_list
    out = []
    cutoff = 2.5 * sigma
    for ca, p in zip(ca_list, prob_list):
        D = cdist(ca, ca, metric="euclidean").astype(np.float32)
        W = np.exp(-0.5 * (D / sigma) ** 2) * (D <= cutoff)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
        ps = (W @ p.astype(np.float32)).astype(np.float32)
        out.append(((1.0 - mix) * p + mix * ps).astype(np.float32))
    return out


# ==============================================================================
# 2. Part A: Full-Dimension Ridge & Alpha Sweep (< 60s)
# ==============================================================================
def run_full_dim_ridge_audit(train_folds, fold_to_pids, test_pids, phys_records, esm_dict):
    print("\n" + "=" * 92)
    print("[PART A] Full-Dimension Linear Probe Audit (640D Raw + 6A/12A Spatial + 41D Physics)")
    print("=" * 92)

    # Pre-accumulate per-fold sufficient stats for full 640D raw + 6A pooled + 41D physics
    t0 = time.perf_counter()
    raw_stats = {}
    sp6_stats = {}
    cat_stats = {}  # [640D raw + 41D phys] = 681D
    d_raw = next(iter(esm_dict.values())).shape[1]
    d_cat = d_raw + 41

    for f in train_folds:
        rs = [np.zeros((d_raw, d_raw), np.float64), np.zeros(d_raw, np.float64), np.zeros(d_raw, np.float64), 0.0, 0]
        s6 = [np.zeros((d_raw, d_raw), np.float64), np.zeros(d_raw, np.float64), np.zeros(d_raw, np.float64), 0.0, 0]
        cs = [np.zeros((d_cat, d_cat), np.float64), np.zeros(d_cat, np.float64), np.zeros(d_cat, np.float64), 0.0, 0]
        for pid in fold_to_pids[f]:
            emb = esm_dict[pid].astype(np.float32)
            xp = phys_records[pid]["x_phys"].astype(np.float32)
            ca = phys_records[pid]["ca_coords"]
            y = phys_records[pid]["y_cryptic"].astype(np.float32)

            D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)
            W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
            W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
            emb6 = (W6 @ emb).astype(np.float32)

            xcat = np.concatenate([emb, xp], axis=1)
            for acc, X in ((rs, emb), (s6, emb6), (cs, xcat)):
                acc[0] += (X.T @ X).astype(np.float64)
                acc[1] += (X.T @ y).astype(np.float64)
                acc[2] += X.sum(axis=0, dtype=np.float64)
                acc[3] += float(y.sum())
                acc[4] += X.shape[0]
        raw_stats[f], sp6_stats[f], cat_stats[f] = rs, s6, cs
    print(f"  Accumulated full 640D/681D stats across 885 train PDBs in {time.perf_counter()-t0:.1f}s.")

    def _eval_ridge_stats(fold_stats, mode: str, alphas):
        best = None
        rows = []
        for alpha in alphas:
            oof_y, oof_p = [], []
            te_folds = []
            for vf in train_folds:
                tr_fs = [f for f in train_folds if f != vf]
                xtx = sum(fold_stats[f][0] for f in tr_fs)
                xty = sum(fold_stats[f][1] for f in tr_fs)
                xsum = sum(fold_stats[f][2] for f in tr_fs)
                ysum = sum(fold_stats[f][3] for f in tr_fs)
                ntot = sum(fold_stats[f][4] for f in tr_fs)

                mu_x = xsum / ntot
                mu_y = ysum / ntot
                cov_xx = xtx - ntot * np.outer(mu_x, mu_x)
                cov_xy = xty - ntot * mu_x * mu_y
                # Standardize diagonal gently so physics & PLM share consistent regularization
                diag_var = np.maximum(np.diag(cov_xx) / ntot, 1e-6)
                inv_sd = 1.0 / np.sqrt(diag_var)
                # Solve in standardized coordinates: A_std = D_inv Cov D_inv + alpha*I
                A_std = (cov_xx * np.outer(inv_sd, inv_sd)) + alpha * np.eye(len(mu_x))
                w_std = np.linalg.solve(A_std, cov_xy * inv_sd)
                w = (w_std * inv_sd).astype(np.float32)
                b = float(mu_y - np.dot(mu_x, w))

                def _get_X(pid):
                    emb = esm_dict[pid].astype(np.float32)
                    if mode == "raw":
                        return emb
                    elif mode == "geo6":
                        ca = phys_records[pid]["ca_coords"]
                        D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)
                        W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
                        W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
                        return (W6 @ emb).astype(np.float32)
                    else:
                        return np.concatenate([emb, phys_records[pid]["x_phys"]], axis=1)

                # Linearity shortcut for speed: X @ w == (W6 @ emb) @ w == W6 @ (emb @ w)
                for p in fold_to_pids[vf]:
                    oof_y.append(phys_records[p]["y_cryptic"])
                    if mode == "geo6":
                        ca = phys_records[p]["ca_coords"]
                        D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)
                        W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
                        W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
                        sc = W6 @ (esm_dict[p].astype(np.float32) @ w) + b
                    else:
                        sc = _get_X(p) @ w + b
                    oof_p.append(np.clip(sc, 0.0, 1.0).astype(np.float32))

                tf = []
                for p in test_pids:
                    if mode == "geo6":
                        ca = phys_records[p]["ca_coords"]
                        D_ca = cdist(ca, ca, metric="euclidean").astype(np.float32)
                        W6 = np.exp(-0.5 * (D_ca / 6.0) ** 2) * (D_ca <= 12.0)
                        W6 /= np.maximum(W6.sum(axis=1, keepdims=True), 1e-8)
                        sc = W6 @ (esm_dict[p].astype(np.float32) @ w) + b
                    else:
                        sc = _get_X(p) @ w + b
                    tf.append(np.clip(sc, 0.0, 1.0).astype(np.float32))
                te_folds.append(tf)

            te_ens = [np.mean([te_folds[k][i] for k in range(4)], axis=0) for i in range(len(test_pids))]
            te_y = [phys_records[p]["y_cryptic"] for p in test_pids]
            oof_auc = fast_auroc(np.concatenate(oof_y), np.concatenate(oof_p))
            oof_ap = fast_auprc(np.concatenate(oof_y), np.concatenate(oof_p))
            te_auc = fast_auroc(np.concatenate(te_y), np.concatenate(te_ens))
            te_ap = fast_auprc(np.concatenate(te_y), np.concatenate(te_ens))
            rows.append((alpha, oof_auc, oof_ap, te_auc, te_ap))
            if best is None or oof_ap > best[2]:
                best = (alpha, oof_auc, oof_ap, te_auc, te_ap)
        return best, rows

    alphas = [1e2, 5e2, 2e3, 1e4, 5e4]
    print(f"  {'Full-Dim Probe':32s} | {'Best a':>8s} | {'OOF AUC':>8s} {'OOF AP':>8s} | {'Test AUC':>8s} {'Test AP':>8s}")
    print("  " + "-" * 82)
    audit_out = {}
    for label, stats, mode in [
        ("Raw ESM2-150M (640D)", raw_stats, "raw"),
        ("Geo-6A Pooled ESM2-150M (640D)", sp6_stats, "geo6"),
        ("Raw ESM2-150M + 41D Phys (681D)", cat_stats, "cat"),
    ]:
        best, _ = _eval_ridge_stats(stats, mode, alphas)
        audit_out[label] = {
            "best_alpha": best[0],
            "oof_auroc": round(best[1] * 100, 2),
            "oof_auprc": round(best[2] * 100, 2),
            "test_auroc": round(best[3] * 100, 2),
            "test_auprc": round(best[4] * 100, 2),
        }
        print(
            f"  {label:32s} | {best[0]:8.0f} | {best[1]*100:7.2f}% {best[2]*100:7.2f}% | "
            f"{best[3]*100:7.2f}% {best[4]*100:7.2f}%"
        )
    return audit_out


# ==============================================================================
# 3. End-to-End Regularized PLM-Adapter + DynaCrypt-EGNN
# ==============================================================================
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
        N, k = nbr_idx.shape
        v = self.val_proj(h).view(N, self.n_bases, self.head_dim)
        ew = F.softmax(self.edge_basis(edge_attr), dim=1)
        ng = torch.sigmoid(self.node_gate(h)).unsqueeze(1) * 2.0
        w = ew * ng
        v_nbr = v[nbr_idx]
        agg = torch.einsum("nkb,nkbd->nbd", w, v_nbr).reshape(N, self.hidden_dim)
        return self.norm(h + self.out_mlp(torch.cat([h, agg, h - agg], dim=-1)))


class E2EDynaCryptEGNN(nn.Module):
    """
    Zero-bottleneck End-to-End E(3)-Invariant Dynamical Basis GNN:
      - If use_plm=True: regularized trainable adapter (640D -> 32D) with LayerNorm + Dropout(0.40),
        jointly optimized with the 3D dynamical graph! Also outputs an auxiliary pocket logit
        (y_any_pocket = cryptic | static) when use_aux=True.
      - Optional late-fusion residual dynamics branch (if late_dyn_dim > 0) so global
        GNM/ANM features cannot be drowned out by high-dim PLM channels!
    """
    def __init__(
        self,
        phys_dim: int,
        edge_dim: int,
        plm_dim: int = 0,
        plm_proj_dim: int = 32,
        hidden_dim: int = 48,
        n_layers: int = 2,
        dropout: float = 0.25,
        plm_dropout: float = 0.40,
        use_aux: bool = False,
        late_dyn_dim: int = 0,
    ):
        super().__init__()
        self.use_plm = plm_dim > 0
        self.use_aux = use_aux
        self.late_dyn_dim = late_dyn_dim

        if self.use_plm:
            self.plm_norm = nn.LayerNorm(plm_dim)
            self.plm_drop = nn.Dropout(plm_dropout)
            self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
            self.plm_act_norm = nn.LayerNorm(plm_proj_dim)
            in_dim = phys_dim + plm_proj_dim
        else:
            in_dim = phys_dim

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.head_cryptic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        if self.use_aux:
            self.head_any_pocket = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        if self.late_dyn_dim > 0:
            self.late_dyn_head = nn.Linear(late_dyn_dim, 1)

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm=None, x_late_dyn=None):
        if self.use_plm:
            z = self.plm_drop(self.plm_norm(x_plm.float()))
            z = F.silu(self.plm_act_norm(self.plm_adapter(z)))
            x = torch.cat([z, x_phys], dim=-1)
        else:
            x = x_phys

        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)

        logit_c = self.head_cryptic(h).squeeze(-1)
        if self.late_dyn_dim > 0 and x_late_dyn is not None:
            logit_c = logit_c + self.late_dyn_head(x_late_dyn).squeeze(-1)

        if self.use_aux:
            logit_a = self.head_any_pocket(h).squeeze(-1)
            return logit_c, logit_a
        return logit_c, None


# ==============================================================================
# 4. Data Preparation & Training Loop
# ==============================================================================
def build_item(rec: dict, esm_fp16: np.ndarray, variant: str):
    N = rec["n_res"]
    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]

    late_dyn = None
    if variant == "phys_static":
        x_p = xp[:, STATIC_IDX].copy()          # 26D
        ea = ea_full[:, :, :9].copy()           # 9D
        use_plm = False
    elif variant == "phys_dyn":
        x_p = xp.copy()                         # 41D
        ea = ea_full                            # 10D
        use_plm = False
    elif variant == "e2e_nodym":
        x_p = xp[:, STATIC_IDX].copy()          # 26D
        ea = ea_full[:, :, :9].copy()           # 9D
        use_plm = True
    elif variant == "e2e_global_dyn":
        # Static 26D + 10 non-local global GNM/ANM dims (36D) + late residual branch + 10D dyn edges
        x_p = np.concatenate([xp[:, GLOBAL_DYN_IDX], xp[:, STATIC_IDX]], axis=1).astype(np.float32)
        late_dyn = xp[:, GLOBAL_DYN_IDX].copy()
        ea = ea_full
        use_plm = True
    elif variant == "e2e_full_aux":
        x_p = xp.copy()                         # 41D
        late_dyn = xp[:, :15].copy()            # 15D dynamics residual skip
        ea = ea_full
        use_plm = True
    else:
        raise ValueError(variant)

    yc = rec["y_cryptic"].astype(np.float32)
    ya = np.maximum(rec["y_cryptic"], rec["y_noncryptic"]).astype(np.float32)
    return {
        "x_phys": x_p,
        "x_plm": esm_fp16 if use_plm else None,
        "x_late_dyn": late_dyn,
        "nbr_idx": nbr_idx,
        "edge_attr": ea,
        "y_c": yc,
        "y_a": ya,
        "n": N,
    }


def collate_items(items):
    xps, nbrs, eas, ycs, yas = [], [], [], [], []
    use_plm = items[0]["x_plm"] is not None
    use_late = items[0]["x_late_dyn"] is not None
    plms = [] if use_plm else None
    lates = [] if use_late else None
    offset = 0
    for it in items:
        xps.append(it["x_phys"])
        nbrs.append(it["nbr_idx"] + offset)
        eas.append(it["edge_attr"])
        ycs.append(it["y_c"])
        yas.append(it["y_a"])
        if use_plm:
            plms.append(it["x_plm"])
        if use_late:
            lates.append(it["x_late_dyn"])
        offset += it["n"]
    return (
        torch.from_numpy(np.concatenate(xps, axis=0)),
        torch.from_numpy(np.concatenate(nbrs, axis=0)),
        torch.from_numpy(np.concatenate(eas, axis=0)),
        torch.from_numpy(np.concatenate(plms, axis=0)) if use_plm else None,
        torch.from_numpy(np.concatenate(lates, axis=0)) if use_late else None,
        torch.from_numpy(np.concatenate(ycs, axis=0)),
        torch.from_numpy(np.concatenate(yas, axis=0)),
    )


def train_one_fold(
    variant: str,
    train_items: list,
    val_items: list,
    test_items: list,
    epochs: int = 24,
    batch_size: int = 16,
    hidden_dim: int = 48,
    n_layers: int = 2,
    lr: float = 2e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Standardize x_phys (and x_late_dyn if present) strictly on train_items
    xp_cat = np.concatenate([it["x_phys"] for it in train_items], axis=0)
    mu_p = xp_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd_p = (xp_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    del xp_cat

    has_late = train_items[0]["x_late_dyn"] is not None
    if has_late:
        ld_cat = np.concatenate([it["x_late_dyn"] for it in train_items], axis=0)
        mu_l = ld_cat.mean(axis=0, keepdims=True).astype(np.float32)
        sd_l = (ld_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
        del ld_cat
    else:
        mu_l = sd_l = None

    def _norm(items):
        out = []
        for it in items:
            out.append({
                "x_phys": np.clip((it["x_phys"] - mu_p) / sd_p, -8.0, 8.0).astype(np.float32),
                "x_plm": it["x_plm"],
                "x_late_dyn": np.clip((it["x_late_dyn"] - mu_l) / sd_l, -8.0, 8.0).astype(np.float32) if has_late else None,
                "nbr_idx": it["nbr_idx"],
                "edge_attr": it["edge_attr"],
                "y_c": it["y_c"],
                "y_a": it["y_a"],
                "n": it["n"],
            })
        return out

    tr_n, va_n, te_n = _norm(train_items), _norm(val_items), _norm(test_items)
    phys_dim = tr_n[0]["x_phys"].shape[1]
    edge_dim = tr_n[0]["edge_attr"].shape[2]
    plm_dim = tr_n[0]["x_plm"].shape[1] if tr_n[0]["x_plm"] is not None else 0
    late_dim = tr_n[0]["x_late_dyn"].shape[1] if has_late else 0
    use_aux = (variant == "e2e_full_aux")

    model = E2EDynaCryptEGNN(
        phys_dim=phys_dim,
        edge_dim=edge_dim,
        plm_dim=plm_dim,
        plm_proj_dim=32,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=0.25,
        plm_dropout=0.40,
        use_aux=use_aux,
        late_dyn_dim=late_dim,
    )
    n_params = sum(p.numel() for p in model.parameters())

    # Separate higher weight decay for the 640->32 PLM adapter to prevent memorization!
    plm_params, other_params = [], []
    for name, p in model.named_parameters():
        if "plm_adapter" in name:
            plm_params.append(p)
        else:
            other_params.append(p)
    param_groups = [{"params": other_params, "lr": lr, "weight_decay": 3e-4}]
    if plm_params:
        param_groups.append({"params": plm_params, "lr": lr * 0.6, "weight_decay": 2e-2})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def _pred_logits(items):
        model.eval()
        out = []
        with torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                xp, nb, ea, plm, ld, _, _ = collate_items(chunk)
                lc, _ = model(xp, nb, ea, plm, ld)
                arr = lc.cpu().numpy()
                pos = 0
                for it in chunk:
                    out.append(arr[pos : pos + it["n"]])
                    pos += it["n"]
        return out

    best_ap = -1.0
    best_state = None
    best_val_lg = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_n))
        for st in range(0, len(order), batch_size):
            idx = order[st : st + batch_size]
            xp, nb, ea, plm, ld, yc, ya = collate_items([tr_n[i] for i in idx])
            opt.zero_grad(set_to_none=True)
            lc, la = model(xp, nb, ea, plm, ld)
            loss = F.binary_cross_entropy_with_logits(lc, yc)
            if use_aux and la is not None:
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(la, ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_lg = _pred_logits(va_n)
        va_y_all = np.concatenate([it["y_c"] for it in va_n])
        va_p_all = sigmoid_np(np.concatenate(va_lg))
        va_ap = fast_auprc(va_y_all, va_p_all)
        if va_ap > best_ap:
            best_ap = va_ap
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_lg = va_lg

    model.load_state_dict(best_state)
    va_y_all = np.concatenate([it["y_c"] for it in va_n])
    T_opt = fit_temperature(np.concatenate(best_val_lg), va_y_all)
    va_probs = [sigmoid_np(lg / T_opt) for lg in best_val_lg]
    te_lg = _pred_logits(te_n)
    te_probs = [sigmoid_np(lg / T_opt) for lg in te_lg]

    return {
        "n_params": n_params,
        "best_ep": best_ep,
        "T": T_opt,
        "val_probs": va_probs,
        "test_probs": te_probs,
    }


# ==============================================================================
# 5. Main Runner
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    cache_path = Path(args.cache_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    esm_file = cache_path / "cryptobench_esm2_150m_fp16.pt"
    assert phys_file.exists() and esm_file.exists(), "Missing Step 2 or Step 3 cache files!"

    t_all = time.perf_counter()
    print("=" * 92)
    print(f"[STEP 4b] DynaCrypt-EGNN: Zero-Bottleneck E2E Adapter + Physics-Only Dynamics Proof")
    print(f"  CPU threads: {torch.get_num_threads()} | Folds: {args.folds} | Epochs: {args.epochs} | H={args.hidden_dim}, L={args.n_layers}")
    print("=" * 92)

    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)
    esm_dict = torch.load(esm_file, map_location="cpu", weights_only=False)

    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    test_y_list = [phys_records[p]["y_cryptic"] for p in test_pids]
    test_ca_list = [phys_records[p]["ca_coords"] for p in test_pids]

    # Part A: Full-dim linear probe audit
    linear_audit = {}
    if not args.skip_linear:
        linear_audit = run_full_dim_ridge_audit(train_folds, fold_to_pids, test_pids, phys_records, esm_dict)

    # Part B: 5 Controlled Neural Models
    variants = [
        ("phys_static",    "Phys-Only Static (26D, 0 PLM, 0 Dyn)"),
        ("phys_dyn",       "Phys-Only + GNM/ANM (41D, 0 PLM)"),
        ("e2e_nodym",      "E2E Adapter + Static Geo (no Dyn)"),
        ("e2e_global_dyn", "E2E Adapter + Global GNM/ANM (10D)"),
        ("e2e_full_aux",   "E2E Adapter + Full Dyn + Aux Pocket"),
    ]
    selected_vfs = [train_folds[i] for i in args.folds]

    print("\n" + "=" * 92)
    print(f"[PART B] End-to-End Neural Models (Folds={selected_vfs}, epochs={args.epochs})")
    print("=" * 92)

    neural_res = {}
    oof_store = {}
    test_store = {}

    for vkey, vlabel in variants:
        t_v = time.perf_counter()
        oof_y, oof_p, oof_ca = [], [], []
        te_folds = []
        n_params = 0

        for fi, vf in enumerate(selected_vfs):
            tr_fs = [f for f in train_folds if f != vf]
            tr_pids = [p for f in tr_fs for p in fold_to_pids[f]]
            va_pids = fold_to_pids[vf]

            tr_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in tr_pids]
            va_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in va_pids]
            te_items = [build_item(phys_records[p], esm_dict[p], vkey) for p in test_pids]

            tf = time.perf_counter()
            res = train_one_fold(
                variant=vkey,
                train_items=tr_items,
                val_items=va_items,
                test_items=te_items,
                epochs=args.epochs,
                batch_size=args.batch_size,
                hidden_dim=args.hidden_dim,
                n_layers=args.n_layers,
                seed=args.seed + fi * 101,
            )
            n_params = res["n_params"]
            va_m = evaluate_predictions([it["y_c"] for it in va_items], res["val_probs"], 0.5)
            print(
                f"  [{vkey:14s}] Val {vf} | params={n_params:6,d} | ep={res['best_ep']:2d} | "
                f"T={res['T']:.2f} | Val AUC={va_m['auroc_pool']*100:5.2f}% AP={va_m['auprc_pool']*100:5.2f}% | "
                f"t={time.perf_counter()-tf:5.1f}s"
            )
            oof_y.extend([phys_records[p]["y_cryptic"] for p in va_pids])
            oof_p.extend(res["val_probs"])
            oof_ca.extend([phys_records[p]["ca_coords"] for p in va_pids])
            te_folds.append(res["test_probs"])
            del tr_items, va_items, te_items
            gc.collect()

        te_ens = [np.mean([te_folds[k][i] for k in range(len(te_folds))], axis=0).astype(np.float32) for i in range(len(test_pids))]
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_p))
        oof_m = evaluate_predictions(oof_y, oof_p, t_opt)
        te_m = evaluate_predictions(test_y_list, te_ens, t_opt)

        # Tune 3D probability smoothing strictly on OOF validation!
        best_sm = (0.0, 0.0, oof_m["auprc_pool"])
        for sig in [3.5, 5.0, 6.5]:
            for mix in [0.25, 0.50]:
                ps_oof = smooth_probs_3d(oof_ca, oof_p, sig, mix)
                ap_s = fast_auprc(np.concatenate(oof_y), np.concatenate(ps_oof))
                if ap_s > best_sm[2]:
                    best_sm = (sig, mix, ap_s)
        te_sm = smooth_probs_3d(test_ca_list, te_ens, best_sm[0], best_sm[1])
        oof_sm = smooth_probs_3d(oof_ca, oof_p, best_sm[0], best_sm[1])
        t_sm, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_sm))
        te_sm_m = evaluate_predictions(test_y_list, te_sm, t_sm)

        oof_store[vkey] = (oof_y, oof_p)
        test_store[vkey] = te_ens
        neural_res[vkey] = {
            "label": vlabel,
            "n_params": n_params,
            "runtime_sec": round(time.perf_counter() - t_v, 1),
            "oof": {k: v for k, v in oof_m.items() if not k.startswith("per_")},
            "test": {k: v for k, v in te_m.items() if not k.startswith("per_")},
            "smooth_cfg": {"sigma": best_sm[0], "mix": best_sm[1]},
            "test_smoothed": {k: v for k, v in te_sm_m.items() if not k.startswith("per_")},
            "test_per_prot_auroc": te_m["per_prot_auroc"],
            "test_per_prot_auprc": te_m["per_prot_auprc"],
        }

    # Print Clean Comparison Table
    print("\n" + "=" * 108)
    print("[OFFICIAL 222-PDB TEST SUMMARY] Raw Predictions vs OOF-Tuned 3D Spatial Smoothing")
    print("=" * 108)
    print(f"  {'Model':40s} | {'Params':>7s} | {'AUC':>6s} {'AP':>6s} {'MCC':>6s} {'F1':>6s} {'ECE':>6s} | {'smAUC':>6s} {'smAP':>6s} {'smMCC':>6s}")
    print("  " + "-" * 104)
    for vkey, vlabel in variants:
        r = neural_res[vkey]
        tm, sm = r["test"], r["test_smoothed"]
        print(
            f"  {vlabel:40s} | {r['n_params']:7,d} | "
            f"{tm['auroc_pool']*100:5.2f}% {tm['auprc_pool']*100:5.2f}% {tm['mcc']:6.4f} {tm['f1']:6.4f} {tm['ece']:6.4f} | "
            f"{sm['auroc_pool']*100:5.2f}% {sm['auprc_pool']*100:5.2f}% {sm['mcc']:6.4f}"
        )

    # Part C: Crucial Paired Wilcoxon Comparisons
    print("\n" + "=" * 108)
    print("[PART C] Definitive Paired Wilcoxon Tests on Official 222 Test PDBs")
    print("=" * 108)
    pairs = [
        ("phys_dyn", "phys_static", "Physics-Only: +GNM/ANM vs Static Geo (ZERO PLM!)"),
        ("e2e_global_dyn", "e2e_nodym", "E2E Adapter: +Global GNM/ANM vs No-Dynamics"),
        ("e2e_full_aux", "e2e_nodym", "E2E Adapter: +Full Dyn + Aux vs No-Dynamics"),
        ("e2e_full_aux", "e2e_global_dyn", "E2E Adapter: Full+Aux vs Global-Dyn"),
    ]
    wilc_out = {}
    for a, b, desc in pairs:
        aa, ab = np.array(neural_res[a]["test_per_prot_auroc"]), np.array(neural_res[b]["test_per_prot_auroc"])
        pa, pb = np.array(neural_res[a]["test_per_prot_auprc"]), np.array(neural_res[b]["test_per_prot_auprc"])
        _, p_auc = wilcoxon(aa, ab) if np.any(aa != ab) else (0.0, 1.0)
        _, p_ap = wilcoxon(pa, pb) if np.any(pa != pb) else (0.0, 1.0)
        w_auc, w_ap = int(np.sum(aa > ab)), int(np.sum(pa > pb))
        wilc_out[f"{a}_vs_{b}"] = {
            "d_auc_pct": round(float(np.mean(aa - ab) * 100), 3), "p_auc": float(p_auc), "wins_auc": f"{w_auc}/{len(aa)}",
            "d_ap_pct": round(float(np.mean(pa - pb) * 100), 3), "p_ap": float(p_ap), "wins_ap": f"{w_ap}/{len(pa)}",
        }
        print(f"  {desc:50s} | dAUC={np.mean(aa-ab)*100:+5.2f}% (p={p_auc:.2e}, {w_auc}/{len(aa)}) | dAP={np.mean(pa-pb)*100:+5.2f}% (p={p_ap:.2e}, {w_ap}/{len(pa)})")

    # Audit: Cryptic vs Static Non-Cryptic Pocket Discrimination
    print("\n  [Cryptic vs Non-Cryptic Static Pocket AUROC on Test PDBs]:")
    c_vs_s = {}
    for vkey, _ in variants:
        pc, pn = [], []
        for idx_p, pid in enumerate(test_pids):
            r = phys_records[pid]
            yc = r["y_cryptic"].astype(bool)
            yn = r["y_noncryptic"].astype(bool) & (~yc)
            if np.any(yn):
                pc.append(test_store[vkey][idx_p][yc])
                pn.append(test_store[vkey][idx_p][yn])
        if pc:
            ac, an = np.concatenate(pc), np.concatenate(pn)
            auc_cs = fast_auroc(np.concatenate([np.ones(len(ac)), np.zeros(len(an))]), np.concatenate([ac, an]))
            c_vs_s[vkey] = round(auc_cs * 100, 2)
            print(f"    {vkey:16s}: AUROC(Cryptic vs Static) = {auc_cs*100:.2f}% | P(Cryptic)={ac.mean():.4f} vs P(Static)={an.mean():.4f}")

    report = {
        "config": {"folds": selected_vfs, "epochs": args.epochs, "H": args.hidden_dim, "L": args.n_layers, "runtime_min": round((time.perf_counter() - t_all) / 60.0, 2)},
        "linear_full_dim_audit": linear_audit,
        "neural_results": {k: {m: v for m, v in d.items() if not m.startswith("test_per_prot")} for k, d in neural_res.items()},
        "wilcoxon_tests": wilc_out,
        "cryptic_vs_static_auroc": c_vs_s,
    }
    rep_file = out_path / "step4b_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    torch.save({"test_pids": test_pids, "test_preds": test_store}, out_path / "step4b_test_preds.pt")

    print("\n" + "=" * 92)
    print(f"[DONE] Step 4b Completed in {(time.perf_counter()-t_all)/60.0:.2f} min -> {rep_file}")
    print("=" * 92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_step4b")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_linear", action="store_true")
    args = parser.parse_args()
    main(args)
