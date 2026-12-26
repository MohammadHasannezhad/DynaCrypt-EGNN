r"""
DynaCrypt-EGNN — Step 6: Final Q1 Publication Benchmark on ESM-2 650M (1280D)
with Multi-Seed Ensemble, Holm-Bonferroni Paired Tests, 3D Pocket Clustering (DCC/DCA),
and Checkpoint Export for Zero-Shot External Validation & PyMOL Case Studies.

Controlled Q1 Ablation Ladder (Official 4-Fold CV -> Zero-Shot 222-PDB Official Test):
  1. plm650_only    : Sequence-Only E2E MLP on ESM-2 650M (0 3D structure, 0 dynamics)
  2. e2e650_nodym   : E2E Adapter (1280->32) + 26D Static Geo/Bio + 9D static edges (0 dynamics)
  3. e2e650_dyn     : E2E Adapter (1280->32) + 10D Global GNM/ANM + 26D Static Geo/Bio
                      + 10D dynamical edges (GNM C_ij) + Global-Dyn residual skip
  4. dynacrypt_full : Locked Final DynaCrypt-EGNN = E2E Adapter (1280->32) + Full 41D
                      (GNM/ANM + Packing/Concavity/Bio) + 10D dynamical edges (C_ij)
                      + 10D Global-Dyn residual skip + Aux Any-Pocket Multi-Task Head

Crash-Proof Resumability & Low-RAM Design (Ryzen 7 + 12 GB RAM):
  - Keeps 1280D embeddings in float16 until mini-batch forward pass (Peak RAM < 3.5 GB).
  - Atomically checkpoints every completed (variant, seed) run in `out_dir/runs/`.
  - Re-running with more seeds (e.g., first `--seeds 42`, then `--seeds 42 1024 2026`)
    automatically skips finished runs and computes full mean +/- std & multi-seed ensemble!
  - Exports trained weights + normalization stats + temperatures for `dynacrypt_full`
    so Step 6b (Zero-Shot External Benchmark) & Step 7 (PyMOL) need zero retraining.

Usage:
    1) Fast 1-seed full 4-fold benchmark (~75-85 min for all 4 variants):
       python step6_dynacrypt_650m_final.py --cache_dir "D:\DynaCrypt_EGNN\cache" --out_dir "D:\DynaCrypt_EGNN\results_650m_final" --seeds 42
    2) Add seeds 1024 & 2026 later (auto-resumes seed 42, produces full 3-seed Q1 tables!):
       python step6_dynacrypt_650m_final.py --cache_dir "D:\DynaCrypt_EGNN\cache" --out_dir "D:\DynaCrypt_EGNN\results_650m_final" --seeds 42 1024 2026
"""

import argparse
import gc
import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon


# Non-local global GNM/ANM feature indices inside x_phys [N, 41]:
# 1: gnm_msf_slow3, 2: gnm_msf_slow10, 3: gnm_hinge, 5: gnm_long_abs_corr,
# 7: anm_msf_20, 8: anm_anisotropy, 9: anm_stiffness, 11: z_gnm_msf_slow3,
# 13: z_gnm_long_abs_corr, 14: z_anm_anisotropy
GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]
STATIC_IDX = list(range(15, 41))  # 26D static geometry, packing, concavity, biophysics

ALL_VARIANTS = [
    ("plm650_only",    "PLM-Only MLP (ESM2-650M, 0 3D)"),
    ("e2e650_nodym",   "No-Dynamics EGNN (650M + Static Geo)"),
    ("e2e650_dyn",     "Global-Dyn EGNN (650M + Geo + GNM/ANM)"),
    ("dynacrypt_full", "DynaCrypt-EGNN (650M + Full Dyn + Aux)"),
]


# ==============================================================================
# 1. Pure-NumPy/SciPy Metrics & Holm-Bonferroni Correction (Zero Warnings)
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


def holm_bonferroni(pvals: list) -> list:
    """Exact step-down Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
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


# ==============================================================================
# 2. 3D Pocket-Level Clustering & Docking Localization Metrics (DCC / DCA)
# ==============================================================================
def _connected_components_3d(coords: np.ndarray, radius: float = 8.0) -> list:
    """Single-linkage connected components of 3D points within `radius` A."""
    n = len(coords)
    if n == 0:
        return []
    D = cdist(coords, coords, metric="euclidean")
    visited = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = [i]
        while q:
            u = q.popleft()
            nbrs = np.where((D[u] <= radius) & (~visited))[0]
            for v in nbrs:
                visited[v] = True
                q.append(int(v))
                comp.append(int(v))
        comps.append(comp)
    return comps


def extract_predicted_pockets_3d(
    ca_coords: np.ndarray,
    probs: np.ndarray,
    seed_thresh: float = 0.25,
    link_radius: float = 8.0,
    min_cluster_size: int = 3,
):
    """
    Converts residue-level probabilities into ranked 3D candidate pockets:
      1. Select candidate residues with p >= seed_thresh (fallback to top-8 residues if too few).
      2. Cluster in 3D via connected components (CA distance <= link_radius).
      3. Rank clusters by integrated pocket score = sum(p_i^1.5).
      4. Compute probability-weighted 3D centroid for each pocket.
    """
    sel = np.where(probs >= seed_thresh)[0]
    if len(sel) < min_cluster_size:
        top_k = min(max(min_cluster_size, 8), len(probs))
        sel = np.argsort(-probs)[:top_k]

    comps = _connected_components_3d(ca_coords[sel], radius=link_radius)
    pockets = []
    for c_local in comps:
        res_idx = sel[c_local]
        if len(res_idx) < min_cluster_size and len(comps) > 1:
            continue
        p_sub = probs[res_idx].astype(np.float64)
        score = float(np.sum(p_sub ** 1.5))
        w = p_sub / max(float(p_sub.sum()), 1e-8)
        centroid = (ca_coords[res_idx].astype(np.float64) * w[:, None]).sum(axis=0)
        pockets.append({
            "res_idx": res_idx,
            "score": score,
            "centroid": centroid.astype(np.float32),
            "size": int(len(res_idx)),
        })

    if not pockets:
        # Fallback: single pocket around top-8 residues
        top_k = min(8, len(probs))
        res_idx = np.argsort(-probs)[:top_k]
        p_sub = probs[res_idx].astype(np.float64)
        w = p_sub / max(float(p_sub.sum()), 1e-8)
        centroid = (ca_coords[res_idx].astype(np.float64) * w[:, None]).sum(axis=0)
        pockets.append({
            "res_idx": res_idx,
            "score": float(np.sum(p_sub ** 1.5)),
            "centroid": centroid.astype(np.float32),
            "size": int(len(res_idx)),
        })

    pockets.sort(key=lambda d: d["score"], reverse=True)
    return pockets


def evaluate_3d_pocket_localization(pids, phys_records, prob_list, seed_thresh: float):
    """
    Evaluates Top-1 and Top-3 3D cryptic pocket localization across all proteins:
      - Ground-truth cryptic pockets = 3D connected components (<= 10 A) of y_cryptic == 1.
      - DCC: Distance from predicted pocket centroid to nearest true pocket centroid (<= 4 A, <= 6 A).
      - DCA: Distance from predicted pocket centroid to nearest true pocket CA atom (<= 4 A).
      - Top-1 Residue F1 & Jaccard (IoU) overlap with true cryptic pocket residues.
    """
    n_eval = 0
    dcc4_top1 = dcc6_top1 = dca4_top1 = 0
    dcc4_top3 = dcc6_top3 = dca4_top3 = 0
    top1_f1s, top1_ious, top1_dccs = [], [], []

    for pid, probs in zip(pids, prob_list):
        rec = phys_records[pid]
        ca = rec["ca_coords"]
        yc = rec["y_cryptic"].astype(bool)
        true_idx = np.where(yc)[0]
        if len(true_idx) == 0:
            continue
        n_eval += 1

        # Ground-truth pocket components & centroids
        gt_comps = _connected_components_3d(ca[true_idx], radius=10.0)
        gt_centroids = np.stack([ca[true_idx[c]].mean(axis=0) for c in gt_comps], axis=0)
        gt_ca_all = ca[true_idx]

        pred_pockets = extract_predicted_pockets_3d(ca, probs, seed_thresh=seed_thresh, link_radius=8.0, min_cluster_size=3)

        def _pocket_dists(pk):
            c = pk["centroid"][None, :]
            dcc = float(np.min(cdist(c, gt_centroids)))
            dca = float(np.min(cdist(c, gt_ca_all)))
            return dcc, dca

        # Top-1
        d_cc1, d_ca1 = _pocket_dists(pred_pockets[0])
        top1_dccs.append(d_cc1)
        if d_cc1 <= 4.0:
            dcc4_top1 += 1
        if d_cc1 <= 6.0:
            dcc6_top1 += 1
        if d_ca1 <= 4.0:
            dca4_top1 += 1

        # Top-1 residue overlap with ground-truth cryptic residues
        pred_set = set(pred_pockets[0]["res_idx"].tolist())
        true_set = set(true_idx.tolist())
        inter = len(pred_set & true_set)
        union = len(pred_set | true_set)
        f1 = (2.0 * inter) / max(len(pred_set) + len(true_set), 1)
        iou = inter / max(union, 1)
        top1_f1s.append(f1)
        top1_ious.append(iou)

        # Top-3
        top3 = pred_pockets[:3]
        d_cc3 = min(_pocket_dists(pk)[0] for pk in top3)
        d_ca3 = min(_pocket_dists(pk)[1] for pk in top3)
        if d_cc3 <= 4.0:
            dcc4_top3 += 1
        if d_cc3 <= 6.0:
            dcc6_top3 += 1
        if d_ca3 <= 4.0:
            dca4_top3 += 1

    denom = max(1, n_eval)
    return {
        "n_proteins": n_eval,
        "seed_thresh": round(float(seed_thresh), 3),
        "top1_dca4_pct": round(100.0 * dca4_top1 / denom, 2),
        "top3_dca4_pct": round(100.0 * dca4_top3 / denom, 2),
        "top1_dcc4_pct": round(100.0 * dcc4_top1 / denom, 2),
        "top1_dcc6_pct": round(100.0 * dcc6_top1 / denom, 2),
        "top3_dcc4_pct": round(100.0 * dcc4_top3 / denom, 2),
        "top3_dcc6_pct": round(100.0 * dcc6_top3 / denom, 2),
        "median_top1_dcc_A": round(float(np.median(top1_dccs)), 2) if top1_dccs else float("nan"),
        "top1_pocket_f1": round(float(np.mean(top1_f1s)), 4) if top1_f1s else 0.0,
        "top1_pocket_iou": round(float(np.mean(top1_ious)), 4) if top1_ious else 0.0,
    }


# ==============================================================================
# 3. Architectures (Parameter-Matched Sequence Baseline + Locked DynaCrypt-EGNN)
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


class E2EPLMOnlyMLP(nn.Module):
    """Parameter-matched sequence-only baseline on ESM-2 650M (zero 3D structure)."""
    def __init__(self, plm_dim: int = 1280, hidden_dim: int = 64, dropout: float = 0.25, plm_dropout: float = 0.45):
        super().__init__()
        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm=None, x_late_dyn=None):
        z = self.plm_adapter(self.plm_drop(self.plm_norm(x_plm.float())))
        return self.mlp(z).squeeze(-1), None


class DynaCryptEGNN650M(nn.Module):
    """
    Locked Final DynaCrypt-EGNN Architecture (ESM-2 650M, E(3)-Invariant, CPU-Only):
      - Regularized trainable PLM Adapter (1280 -> 32) with LayerNorm + Dropout(0.45) + high WD.
      - 2-layer Geometric-Dynamical Basis GNN with explicit local contrast (h - agg)
        and GNM C_ij dynamical cross-correlation edges.
      - Dedicated non-local 10D Global GNM/ANM residual skip branch (initialized small).
      - Auxiliary multi-task head predicting any ligand-binding pocket (cryptic | static).
    """
    def __init__(
        self,
        phys_dim: int,
        edge_dim: int,
        plm_dim: int = 1280,
        plm_proj_dim: int = 32,
        hidden_dim: int = 48,
        n_layers: int = 2,
        dropout: float = 0.25,
        plm_dropout: float = 0.45,
        use_aux: bool = False,
        late_dyn_dim: int = 0,
    ):
        super().__init__()
        self.use_aux = use_aux
        self.late_dyn_dim = late_dyn_dim

        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
        self.plm_act_norm = nn.LayerNorm(plm_proj_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(phys_dim + plm_proj_dim, hidden_dim),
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
            nn.init.normal_(self.late_dyn_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.late_dyn_head.bias)

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm=None, x_late_dyn=None):
        z = self.plm_drop(self.plm_norm(x_plm.float()))
        z = F.silu(self.plm_act_norm(self.plm_adapter(z)))
        h = self.in_proj(torch.cat([z, x_phys], dim=-1))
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
# 4. Data Assembly & Fold Training (Zero-Leakage Normalization + Checkpoints)
# ==============================================================================
def build_item(rec: dict, esm_fp16: np.ndarray, variant: str):
    N = rec["n_res"]
    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]

    late_dyn = None
    if variant == "plm650_only":
        x_p = np.zeros((N, 1), dtype=np.float32)  # unused placeholder
        ea = ea_full[:, :, :1]
    elif variant == "e2e650_nodym":
        x_p = xp[:, STATIC_IDX].copy()            # 26D
        ea = ea_full[:, :, :9].copy()             # 9D (no GNM C_ij)
    elif variant == "e2e650_dyn":
        x_p = np.concatenate([xp[:, GLOBAL_DYN_IDX], xp[:, STATIC_IDX]], axis=1).astype(np.float32)  # 36D
        late_dyn = xp[:, GLOBAL_DYN_IDX].copy()   # 10D non-local dynamics residual
        ea = ea_full                              # 10D (with GNM C_ij)
    elif variant == "dynacrypt_full":
        x_p = xp.copy()                           # 41D full physics/dynamics
        late_dyn = xp[:, GLOBAL_DYN_IDX].copy()   # 10D non-local dynamics residual (cleanest non-local skip!)
        ea = ea_full                              # 10D (with GNM C_ij)
    else:
        raise ValueError(variant)

    yc = rec["y_cryptic"].astype(np.float32)
    ya = np.maximum(rec["y_cryptic"], rec["y_noncryptic"]).astype(np.float32)
    return {
        "x_phys": x_p,
        "x_plm": esm_fp16,
        "x_late_dyn": late_dyn,
        "nbr_idx": nbr_idx,
        "edge_attr": ea,
        "y_c": yc,
        "y_a": ya,
        "n": N,
    }


def collate_items(items):
    xps, nbrs, eas, plms, ycs, yas = [], [], [], [], [], []
    use_late = items[0]["x_late_dyn"] is not None
    lates = [] if use_late else None
    offset = 0
    for it in items:
        xps.append(it["x_phys"])
        nbrs.append(it["nbr_idx"] + offset)
        eas.append(it["edge_attr"])
        plms.append(it["x_plm"])
        ycs.append(it["y_c"])
        yas.append(it["y_a"])
        if use_late:
            lates.append(it["x_late_dyn"])
        offset += it["n"]
    return (
        torch.from_numpy(np.concatenate(xps, axis=0)),
        torch.from_numpy(np.concatenate(nbrs, axis=0)),
        torch.from_numpy(np.concatenate(eas, axis=0)),
        torch.from_numpy(np.concatenate(plms, axis=0)),
        torch.from_numpy(np.concatenate(lates, axis=0)) if use_late else None,
        torch.from_numpy(np.concatenate(ycs, axis=0)),
        torch.from_numpy(np.concatenate(yas, axis=0)),
    )


def train_one_fold(
    variant: str,
    train_items: list,
    val_items: list,
    test_items: list,
    epochs: int = 20,
    batch_size: int = 16,
    hidden_dim: int = 48,
    n_layers: int = 2,
    lr: float = 2.0e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fit standardization strictly on train_items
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
    plm_dim = tr_n[0]["x_plm"].shape[1]
    late_dim = tr_n[0]["x_late_dyn"].shape[1] if has_late else 0
    use_aux = (variant == "dynacrypt_full")

    if variant == "plm650_only":
        model = E2EPLMOnlyMLP(plm_dim=plm_dim, hidden_dim=64, dropout=0.25, plm_dropout=0.45)
    else:
        model = DynaCryptEGNN650M(
            phys_dim=phys_dim,
            edge_dim=edge_dim,
            plm_dim=plm_dim,
            plm_proj_dim=32,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=0.25,
            plm_dropout=0.45,
            use_aux=use_aux,
            late_dyn_dim=late_dim,
        )

    n_params = sum(p.numel() for p in model.parameters())

    plm_params, other_params = [], []
    for name, p in model.named_parameters():
        if "plm_adapter" in name:
            plm_params.append(p)
        else:
            other_params.append(p)
    param_groups = [
        {"params": other_params, "lr": lr, "weight_decay": 3e-4},
        {"params": plm_params, "lr": lr * 0.5, "weight_decay": 3e-2},
    ]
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
        "checkpoint": {
            "state_dict": best_state,
            "mu_p": mu_p,
            "sd_p": sd_p,
            "mu_l": mu_l,
            "sd_l": sd_l,
            "T": T_opt,
            "phys_dim": phys_dim,
            "edge_dim": edge_dim,
            "plm_dim": plm_dim,
            "late_dim": late_dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "use_aux": use_aux,
        },
    }


# ==============================================================================
# 5. Main Resumable Multi-Seed Runner + Comprehensive Q1 Audits
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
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

    variants = [(k, lbl) for k, lbl in ALL_VARIANTS if k in args.variants]
    train_folds = ["train-0", "train-1", "train-2", "train-3"]

    t_all = time.perf_counter()
    print("=" * 98)
    print(f"[STEP 6] DynaCrypt-EGNN Final Q1 Benchmark on ESM-2 650M (1280D)")
    print(f"  CPU threads: {torch.get_num_threads()} | Variants: {[v[0] for v in variants]} | Seeds: {args.seeds}")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | Hidden: {args.hidden_dim} | Layers: {args.n_layers}")
    print("=" * 98)

    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)
    esm_dict = torch.load(esm_file, map_location="cpu", weights_only=False)
    assert len(phys_records) == len(esm_dict), "Mismatch between physics and ESM-2 650M caches!"

    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    oof_pids_ordered = [p for f in train_folds for p in fold_to_pids[f]]
    oof_y_list = [phys_records[p]["y_cryptic"] for p in oof_pids_ordered]
    test_y_list = [phys_records[p]["y_cryptic"] for p in test_pids]

    # Run (or resume) every (variant, seed) 4-fold experiment
    run_results = {vkey: {} for vkey, _ in variants}

    for vkey, vlabel in variants:
        print(f"\n--- Variant: {vkey} ({vlabel}) ---")
        for seed in args.seeds:
            run_file = runs_dir / f"{vkey}_seed{seed}.pt"
            if run_file.exists() and not args.overwrite:
                saved = torch.load(run_file, map_location="cpu", weights_only=False)
                run_results[vkey][seed] = saved
                tm = saved["test_metrics"]
                print(
                    f"  [RESUME] {vkey:14s} seed={seed:4d} | params={saved['n_params']:6,d} | "
                    f"Test AUC={tm['auroc_pool']*100:5.2f}% AP={tm['auprc_pool']*100:5.2f}% "
                    f"MCC={tm['mcc']:.4f} F1={tm['f1']:.4f} ECE={tm['ece']:.4f}"
                )
                continue

            t_s = time.perf_counter()
            oof_probs_map = {}
            test_fold_probs = []
            fold_logs = []
            n_params = 0

            for fi, vf in enumerate(train_folds):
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
                    lr=args.lr,
                    seed=seed + fi * 101,
                )
                n_params = res["n_params"]
                va_m = evaluate_predictions([it["y_c"] for it in va_items], res["val_probs"], 0.5)
                print(
                    f"  [{vkey:14s} s={seed:4d}] Val {vf} | ep={res['best_ep']:2d} | T={res['T']:.2f} | "
                    f"Val AUC={va_m['auroc_pool']*100:5.2f}% AP={va_m['auprc_pool']*100:5.2f}% | t={time.perf_counter()-tf:5.1f}s"
                )
                for p, pr in zip(va_pids, res["val_probs"]):
                    oof_probs_map[p] = pr
                test_fold_probs.append(res["test_probs"])
                fold_logs.append({
                    "fold": vf,
                    "best_ep": res["best_ep"],
                    "T": round(res["T"], 4),
                    "val_auroc": round(va_m["auroc_pool"] * 100, 2),
                    "val_auprc": round(va_m["auprc_pool"] * 100, 2),
                })

                # Export trained weights for our final locked model (used in Step 6b External Test & Step 7!)
                if vkey == "dynacrypt_full":
                    atomic_torch_save(res["checkpoint"], ckpt_dir / f"{vkey}_seed{seed}_{vf}.pt")

                del tr_items, va_items, te_items, res
                gc.collect()

            oof_probs_ordered = [oof_probs_map[p] for p in oof_pids_ordered]
            test_ens = [
                np.mean([test_fold_probs[k][i] for k in range(4)], axis=0).astype(np.float32)
                for i in range(len(test_pids))
            ]
            t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y_list), np.concatenate(oof_probs_ordered))
            oof_m = evaluate_predictions(oof_y_list, oof_probs_ordered, t_opt)
            te_m = evaluate_predictions(test_y_list, test_ens, t_opt)

            saved_obj = {
                "variant": vkey,
                "seed": seed,
                "n_params": n_params,
                "runtime_sec": round(time.perf_counter() - t_s, 1),
                "fold_logs": fold_logs,
                "oof_probs": oof_probs_ordered,
                "test_probs": test_ens,
                "oof_metrics": {k: v for k, v in oof_m.items() if not k.startswith("per_")},
                "test_metrics": {k: v for k, v in te_m.items() if not k.startswith("per_")},
            }
            atomic_torch_save(saved_obj, run_file)
            run_results[vkey][seed] = saved_obj
            print(
                f"  >>> [DONE {vkey} seed={seed}] Test AUC={te_m['auroc_pool']*100:5.2f}% "
                f"AP={te_m['auprc_pool']*100:5.2f}% MCC={te_m['mcc']:.4f} F1={te_m['f1']:.4f} "
                f"Brier={te_m['brier']:.4f} ECE={te_m['ece']:.4f} ({(time.perf_counter()-t_s)/60:.1f} min)"
            )

    # Free raw 1.36 GB float16 embeddings before final aggregation & pocket evaluation
    del esm_dict
    gc.collect()

    # ==========================================================================
    # Aggregate Multi-Seed Mean +/- Std + Multi-Seed Ensemble Predictions
    # ==========================================================================
    ens_preds = {}
    ens_metrics = {}
    seed_stats = {}
    pocket_stats = {}

    print("\n" + "=" * 112)
    print(f"[OFFICIAL 222-PDB TEST SUMMARY — ESM-2 650M] Multi-Seed Mean +/- Std & Full Ensemble (Seeds={args.seeds})")
    print("=" * 112)
    print(f"  {'Model':40s} | {'Params':>6s} | {'AUROC':>13s} {'AUPRC':>13s} {'MCC':>13s} {'F1':>7s} {'ECE':>7s}")
    print("  " + "-" * 108)

    for vkey, vlabel in variants:
        s_list = [run_results[vkey][s] for s in args.seeds]
        n_params = s_list[0]["n_params"]

        # Per-seed mean +/- std
        aucs = [d["test_metrics"]["auroc_pool"] * 100 for d in s_list]
        aps = [d["test_metrics"]["auprc_pool"] * 100 for d in s_list]
        mccs = [d["test_metrics"]["mcc"] for d in s_list]
        f1s = [d["test_metrics"]["f1"] for d in s_list]
        eces = [d["test_metrics"]["ece"] for d in s_list]
        briers = [d["test_metrics"]["brier"] for d in s_list]

        seed_stats[vkey] = {
            "label": vlabel,
            "n_params": n_params,
            "n_seeds": len(s_list),
            "auroc_mean": round(float(np.mean(aucs)), 3),
            "auroc_std": round(float(np.std(aucs)), 3),
            "auprc_mean": round(float(np.mean(aps)), 3),
            "auprc_std": round(float(np.std(aps)), 3),
            "mcc_mean": round(float(np.mean(mccs)), 4),
            "mcc_std": round(float(np.std(mccs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "brier_mean": round(float(np.mean(briers)), 5),
            "ece_mean": round(float(np.mean(eces)), 5),
        }

        # Multi-seed ensemble (average probabilities across seeds -> tune threshold strictly on OOF ensemble)
        oof_ens = [
            np.mean([d["oof_probs"][i] for d in s_list], axis=0).astype(np.float32)
            for i in range(len(oof_pids_ordered))
        ]
        te_ens = [
            np.mean([d["test_probs"][i] for d in s_list], axis=0).astype(np.float32)
            for i in range(len(test_pids))
        ]
        t_ens, _, _ = find_best_threshold_mcc(np.concatenate(oof_y_list), np.concatenate(oof_ens))
        te_ens_m = evaluate_predictions(test_y_list, te_ens, t_ens)
        oof_ens_m = evaluate_predictions(oof_y_list, oof_ens, t_ens)

        ens_preds[vkey] = te_ens
        ens_metrics[vkey] = {
            "oof": {k: v for k, v in oof_ens_m.items() if not k.startswith("per_")},
            "test": {k: v for k, v in te_ens_m.items() if not k.startswith("per_")},
            "per_prot_auroc": te_ens_m["per_prot_auroc"],
            "per_prot_auprc": te_ens_m["per_prot_auprc"],
        }

        # 3D Pocket-level localization (seed_thresh tuned strictly on OOF threshold!)
        pk_m = evaluate_3d_pocket_localization(test_pids, phys_records, te_ens, seed_thresh=t_ens)
        pocket_stats[vkey] = pk_m

        if len(s_list) > 1:
            auc_str = f"{np.mean(aucs):5.2f}+/-{np.std(aucs):.2f}%"
            ap_str = f"{np.mean(aps):5.2f}+/-{np.std(aps):.2f}%"
            mcc_str = f"{np.mean(mccs):.3f}+/-{np.std(mccs):.3f}"
        else:
            auc_str = f"{aucs[0]:12.2f}%"
            ap_str = f"{aps[0]:12.2f}%"
            mcc_str = f"{mccs[0]:13.4f}"

        print(f"  {vlabel:40s} | {n_params:6,d} | {auc_str:>13s} {ap_str:>13s} {mcc_str:>13s} {np.mean(f1s):7.4f} {np.mean(eces):7.4f}")
        if len(s_list) > 1:
            print(
                f"    -> {len(s_list)}-Seed Ensemble ({4*len(s_list):2d} models)          |        | "
                f"{te_ens_m['auroc_pool']*100:12.2f}% {te_ens_m['auprc_pool']*100:12.2f}% "
                f"{te_ens_m['mcc']:13.4f} {te_ens_m['f1']:7.4f} {te_ens_m['ece']:7.4f}"
            )

    # ==========================================================================
    # 3D Pocket-Level Localization Summary Table
    # ==========================================================================
    print("\n" + "=" * 112)
    print("[3D POCKET-LEVEL LOCALIZATION] Connected-Component Clustering (<= 8 A) on Official 222 Test PDBs")
    print("=" * 112)
    print(f"  {'Model':40s} | {'Top1 DCA<=4A':>12s} {'Top3 DCA<=4A':>12s} {'Top1 DCC<=4A':>12s} {'Top1 DCC<=6A':>12s} {'Med DCC':>8s} {'Top1 F1':>8s}")
    print("  " + "-" * 108)
    for vkey, vlabel in variants:
        pm = pocket_stats[vkey]
        print(
            f"  {vlabel:40s} | {pm['top1_dca4_pct']:11.2f}% {pm['top3_dca4_pct']:11.2f}% "
            f"{pm['top1_dcc4_pct']:11.2f}% {pm['top1_dcc6_pct']:11.2f}% "
            f"{pm['median_top1_dcc_A']:6.2f} A {pm['top1_pocket_f1']:8.4f}"
        )

    # ==========================================================================
    # Paired Wilcoxon + Holm-Bonferroni Multiple-Testing Correction
    # ==========================================================================
    print("\n" + "=" * 112)
    print("[STATISTICAL RIGOR] Paired Per-Protein Wilcoxon Tests + Holm-Bonferroni Correction (222 Test PDBs)")
    print("=" * 112)
    candidate_pairs = [
        ("dynacrypt_full", "plm650_only",  "DynaCrypt-EGNN vs PLM-Only (ESM2-650M)"),
        ("dynacrypt_full", "e2e650_nodym", "DynaCrypt-EGNN vs No-Dynamics EGNN"),
        ("e2e650_dyn",     "e2e650_nodym", "Global-Dyn EGNN vs No-Dynamics EGNN"),
        ("dynacrypt_full", "e2e650_dyn",   "DynaCrypt-EGNN (Full+Aux) vs Global-Dyn EGNN"),
    ]
    active_pairs = [(a, b, desc) for a, b, desc in candidate_pairs if a in ens_metrics and b in ens_metrics]
    wilc_rows = []
    for a, b, desc in active_pairs:
        aa = np.array(ens_metrics[a]["per_prot_auroc"])
        ab = np.array(ens_metrics[b]["per_prot_auroc"])
        pa = np.array(ens_metrics[a]["per_prot_auprc"])
        pb = np.array(ens_metrics[b]["per_prot_auprc"])
        _, p_auc = wilcoxon(aa, ab) if np.any(aa != ab) else (0.0, 1.0)
        _, p_ap = wilcoxon(pa, pb) if np.any(pa != pb) else (0.0, 1.0)
        wilc_rows.append({
            "pair": f"{a}_vs_{b}",
            "desc": desc,
            "d_auc_pct": round(float(np.mean(aa - ab) * 100), 3),
            "p_auc_raw": float(p_auc),
            "wins_auc": f"{int(np.sum(aa > ab))}/{len(aa)}",
            "d_ap_pct": round(float(np.mean(pa - pb) * 100), 3),
            "p_ap_raw": float(p_ap),
            "wins_ap": f"{int(np.sum(pa > pb))}/{len(pa)}",
        })

    if wilc_rows:
        adj_auc = holm_bonferroni([r["p_auc_raw"] for r in wilc_rows])
        adj_ap = holm_bonferroni([r["p_ap_raw"] for r in wilc_rows])
        for r, pa_h, pap_h in zip(wilc_rows, adj_auc, adj_ap):
            r["p_auc_holm"] = pa_h
            r["p_ap_holm"] = pap_h
            print(
                f"  {r['desc']:44s} | dAUC={r['d_auc_pct']:+6.2f}% (p_holm={pa_h:.2e}, {r['wins_auc']}) | "
                f"dAP={r['d_ap_pct']:+6.2f}% (p_holm={pap_h:.2e}, {r['wins_ap']})"
            )

    # ==========================================================================
    # Biophysical Mechanistic Audits (Cryptic vs Static, pRMSD, Loops, Multi-chain)
    # ==========================================================================
    print("\n" + "=" * 112)
    print("[BIOPHYSICAL MECHANISTIC AUDITS] Official 222-PDB Test Set")
    print("=" * 112)

    # Audit 1: Cryptic vs Static Non-Cryptic
    c_vs_s = {}
    print("  [1] Cryptic vs Non-Cryptic (Static Already-Open) Pocket Discrimination:")
    for vkey, _ in variants:
        pc, pn, po = [], [], []
        for i, pid in enumerate(test_pids):
            r = phys_records[pid]
            yc = r["y_cryptic"].astype(bool)
            yn = r["y_noncryptic"].astype(bool) & (~yc)
            yo = (~yc) & (~yn)
            if np.any(yn):
                pr = ens_preds[vkey][i]
                pc.append(pr[yc]); pn.append(pr[yn]); po.append(pr[yo])
        if pc:
            ac, an, ao = np.concatenate(pc), np.concatenate(pn), np.concatenate(po)
            auc_cs = fast_auroc(np.concatenate([np.ones(len(ac)), np.zeros(len(an))]), np.concatenate([ac, an]))
            c_vs_s[vkey] = {
                "auroc_pct": round(auc_cs * 100, 2),
                "mean_p_cryptic": round(float(ac.mean()), 4),
                "mean_p_static": round(float(an.mean()), 4),
                "mean_p_other": round(float(ao.mean()), 4),
            }
            print(
                f"      {vkey:16s} | AUROC(Cryptic vs Static)={auc_cs*100:5.2f}% | "
                f"P(Crypt)={ac.mean():.4f} vs P(Static)={an.mean():.4f} vs P(Other)={ao.mean():.4f}"
            )

    # Audit 2: pRMSD Opening-Magnitude Stratification
    prmsd_audit = {}
    print("\n  [2] Opening-Magnitude Stratification (pRMSD):")
    for rname, cond in [
        ("Moderate (<=3.0 A)", lambda x: x <= 3.0),
        ("Large (>3.0 A)",     lambda x: x > 3.0),
        ("Severe (>4.0 A)",    lambda x: x > 4.0),
    ]:
        idxs = [i for i, p in enumerate(test_pids) if not math.isnan(phys_records[p]["max_prmsd"]) and cond(phys_records[p]["max_prmsd"])]
        if not idxs:
            continue
        sub_y = np.concatenate([test_y_list[i] for i in idxs])
        res_r = {"n_pdbs": len(idxs)}
        line = f"      {rname:18s} (n={len(idxs):3d}) | "
        for vkey, _ in variants:
            sub_p = np.concatenate([ens_preds[vkey][i] for i in idxs])
            a = fast_auroc(sub_y, sub_p) * 100
            ap = fast_auprc(sub_y, sub_p) * 100
            res_r[vkey] = {"auroc": round(a, 2), "auprc": round(ap, 2)}
            line += f"{vkey.split('_')[-1]}: {a:.2f}/{ap:.2f} | "
        prmsd_audit[rname] = res_r
        print(line)

    # Audit 3: Flexible-Loop Trap
    loop_audit = {}
    print("\n  [3] Flexible-Loop Trap Audit (Non-cryptic high-MSF protruding loops: MSF>1.5 & concavity<0):")
    for vkey, _ in variants:
        t_opt = ens_metrics[vkey]["oof"]["thresh"]
        fp_l = n_l = 0
        pl_all = []
        for i, pid in enumerate(test_pids):
            r = phys_records[pid]
            xp = r["x_phys"]
            m = (r["y_cryptic"] == 0) & (xp[:, 0] > 1.5) & (xp[:, 25] < 0.0)
            if np.any(m):
                pr = ens_preds[vkey][i][m]
                pl_all.append(pr)
                fp_l += int(np.sum(pr >= t_opt))
                n_l += int(np.sum(m))
        fpr = 100.0 * fp_l / max(1, n_l)
        mpl = float(np.concatenate(pl_all).mean()) if pl_all else 0.0
        loop_audit[vkey] = {"n_res": n_l, "fpr_pct": round(fpr, 2), "mean_p": round(mpl, 4)}
        print(f"      {vkey:16s} | N_loops={n_l:,} | FPR={fpr:5.2f}% | Mean P={mpl:.4f}")

    # Audit 4: Single-Chain vs Multi-Chain Complexes
    chain_audit = {}
    print("\n  [4] Single-Chain vs Multi-Chain Complex Breakdown:")
    for cname, cond in [("Single-Chain", lambda n: n == 1), ("Multi-Chain", lambda n: n > 1)]:
        idxs = [i for i, p in enumerate(test_pids) if cond(len(phys_records[p]["chains"]))]
        if not idxs:
            continue
        sub_y = np.concatenate([test_y_list[i] for i in idxs])
        res_c = {"n_pdbs": len(idxs)}
        line = f"      {cname:14s} (n={len(idxs):3d}) | "
        for vkey, _ in variants:
            sub_p = np.concatenate([ens_preds[vkey][i] for i in idxs])
            a = fast_auroc(sub_y, sub_p) * 100
            ap = fast_auprc(sub_y, sub_p) * 100
            res_c[vkey] = {"auroc": round(a, 2), "auprc": round(ap, 2)}
            line += f"{vkey.split('_')[-1]}: {a:.2f}/{ap:.2f} | "
        chain_audit[cname] = res_c
        print(line)

    # Top PyMOL Case Study Candidates (where dynacrypt_full shines!)
    top_cases = []
    if "dynacrypt_full" in ens_metrics:
        full_ap = ens_metrics["dynacrypt_full"]["per_prot_auprc"]
        full_auc = ens_metrics["dynacrypt_full"]["per_prot_auroc"]
        nodym_ap = ens_metrics["e2e650_nodym"]["per_prot_auprc"] if "e2e650_nodym" in ens_metrics else [0.0] * len(test_pids)
        plm_ap = ens_metrics["plm650_only"]["per_prot_auprc"] if "plm650_only" in ens_metrics else [0.0] * len(test_pids)

        for i, pid in enumerate(test_pids):
            r = phys_records[pid]
            top_cases.append({
                "pdb_id": pid,
                "n_res": int(r["n_res"]),
                "n_pos": int(r["y_cryptic"].sum()),
                "chains": r["chains"],
                "max_prmsd": round(float(r["max_prmsd"]), 2),
                "full_auroc": round(full_auc[i] * 100, 2),
                "full_auprc": round(full_ap[i] * 100, 2),
                "delta_ap_vs_nodym": round((full_ap[i] - nodym_ap[i]) * 100, 2),
                "delta_ap_vs_plm": round((full_ap[i] - plm_ap[i]) * 100, 2),
            })
        top_cases.sort(key=lambda d: (d["delta_ap_vs_nodym"] + 0.5 * d["delta_ap_vs_plm"]), reverse=True)
        print("\n  [5] Top 10 PyMOL Case-Study Candidates (High Full AUPRC + Largest Dynamics/3D Gain):")
        for c in top_cases[:10]:
            print(
                f"      {c['pdb_id']} (N={c['n_res']:3d}, pos={c['n_pos']:2d}, pRMSD={c['max_prmsd']:4.2f}A) | "
                f"Full AUC={c['full_auroc']:5.1f}% AP={c['full_auprc']:5.1f}% | "
                f"dAP_vs_NoDyn={c['delta_ap_vs_nodym']:+5.1f}% | dAP_vs_PLM={c['delta_ap_vs_plm']:+5.1f}%"
            )

    # Save complete Q1 report + ensemble test predictions
    report = {
        "config": {
            "backbone": "facebook/esm2_t33_650M_UR50D (1280D, float16)",
            "seeds": args.seeds,
            "variants": [v[0] for v in variants],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers,
            "lr": args.lr,
            "total_runtime_min": round((time.perf_counter() - t_all) / 60.0, 2),
        },
        "seed_mean_std": seed_stats,
        "ensemble_metrics": {
            k: {"oof": v["oof"], "test": v["test"]} for k, v in ens_metrics.items()
        },
        "pocket_3d_localization": pocket_stats,
        "wilcoxon_holm_bonferroni": wilc_rows,
        "cryptic_vs_static_audit": c_vs_s,
        "prmsd_audit": prmsd_audit,
        "flexible_loop_audit": loop_audit,
        "chain_audit": chain_audit,
        "top_case_studies": top_cases[:25],
    }
    rep_file = out_path / "step6_650m_final_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    atomic_torch_save({"test_pids": test_pids, "ens_preds": ens_preds, "oof_pids": oof_pids_ordered}, out_path / "step6_650m_ens_preds.pt")

    print("\n" + "=" * 98)
    print(f"[DONE] Step 6 Completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")
    print(f"  Full JSON Report  : {rep_file}")
    print(f"  Ensemble Preds    : {out_path / 'step6_650m_ens_preds.pt'}")
    print(f"  Model Checkpoints : {ckpt_dir}")
    print("=" * 98)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--variants", type=str, nargs="+", default=[v[0] for v in ALL_VARIANTS])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args)
