r"""
DynaCrypt-EGNN — Step 8c: Symmetric 3-Seed / 12-Checkpoint Pure-Physics Controls
+ Dedicated Multi-Chain (n=38) Bootstrap 95% CIs & Paired Holm-Bonferroni Audit
+ Updated 3D Holo-Ligand Localization for 0-PLM Models.

Closes the final asymmetry in Table 1 & Table 3 so ALL SEVEN models share the exact same
3-seed x 4-fold = 12-checkpoint symmetric protocol (seeds {42, 1024, 2026}, identical AdamW,
2-epoch warmup + cosine schedule, EMA=0.97, and validation temperature scaling):
  1. `phys_static_3s` (26,865 params, 0 PLM): 26D static geo/bio + 9D edges (3 seeds / 12 ckpts)
  2. `phys_dyn_3s`    (27,617 params, 0 PLM): 41D full + 10D GNM C_ij edges (3 seeds / 12 ckpts)
  3. Loads all five existing 3-seed / 12-checkpoint PLM/Dual models from Step 6b & Step 8
     (`plm650_only_3s`, `dual_nodym`, `dual_nodym_aux`, `dual_full_noaux`, `dual_full_aux`).
  4. Runs 2,000-replicate paired protein-level bootstrap + Holm-Bonferroni across:
       - CB-full (222 PDBs)
       - CB-multi-chain (38 oligomeric complexes) — dedicated 95% CIs & paired tests!
       - CB-single-chain (184 monomers)
       - 3D Holo-ligand localization (220 CB-full / 183 single-chain)

Fast on CPU (~15-25 min total on Ryzen 7 because zero 1280D PLM layers!). Auto-resumes per seed.

Usage (PowerShell / Anaconda Prompt):
    python step8c_phys_3seed_multichain.py
"""

import argparse
import copy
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
from scipy.stats import rankdata

STATIC_IDX = list(range(15, 41))  # 26D static packing/concavity/biophysics

PHYS_VARIANTS = [
    ("phys_static_3s", "Phys-Only Static (0 PLM, 3s/12m)"),
    ("phys_dyn_3s",    "Phys-Only + GNM/ANM (0 PLM, 3s/12m)"),
]

EXISTING_3S_MODELS = [
    ("plm650_only_3s",  "PLM-Only MLP (650M, 3s/12m)",          "step8"),
    ("dual_nodym",      "(0,0) Dual No-Dyn, No-Aux (3s/12m)",   "dual"),
    ("dual_nodym_aux",  "(0,1) Dual No-Dyn + Aux (3s/12m)",     "step8"),
    ("dual_full_noaux", "(1,0) Dual Full-Dyn, No-Aux (3s/12m)", "step8"),
    ("dual_full_aux",   "(1,1) DynaCrypt-EGNN Dual (3s/12m)",   "dual"),
]


# ==============================================================================
# 1. Exact Metrics, Temperature Scaling, Holm-Bonferroni & Vectorized Bootstrap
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
    return {"mean": round(float(np.mean(arr)), digits), "ci95_lo": round(float(lo), digits), "ci95_hi": round(float(hi), digits)}


def paired_bootstrap_compare(dist_a: dict, dist_b: dict, point_a: dict, point_b: dict, metric_digits: list):
    out = {}
    for k, digits in metric_digits:
        d = dist_a[k] - dist_b[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_pos = float(np.mean(d >= 0.0))
        p_neg = float(np.mean(d <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "delta_point": round(float(point_a[k] - point_b[k]), digits),
            "delta_boot_mean": round(float(np.mean(d)), digits),
            "ci95_lo": round(float(lo), digits),
            "ci95_hi": round(float(hi), digits),
            "p_boot_2sided": float(p_two),
            "prob_a_gt_b": round(p_pos, 4),
        }
    return out


# ==============================================================================
# 2. Exact 0-PLM Pure-Physics Architecture (26,865 / 27,617 Params)
# ==============================================================================
class DynaBasisLayer(nn.Module):
    def __init__(self, hidden_dim: int = 48, edge_dim: int = 10, n_bases: int = 4, dropout: float = 0.25):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_bases = n_bases
        self.head_dim = hidden_dim // n_bases
        self.val_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_basis = nn.Sequential(nn.Linear(edge_dim, 16), nn.SiLU(), nn.Linear(16, n_bases))
        self.node_gate = nn.Linear(hidden_dim, n_bases)
        self.out_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, nbr_idx: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N, _ = nbr_idx.shape
        v = self.val_proj(h).view(N, self.n_bases, self.head_dim)
        ew = F.softmax(self.edge_basis(edge_attr), dim=1)
        ng = torch.sigmoid(self.node_gate(h)).unsqueeze(1) * 2.0
        w = ew * ng
        agg = torch.einsum("nkb,nkbd->nbd", w, v[nbr_idx]).reshape(N, self.hidden_dim)
        return self.norm(h + self.out_mlp(torch.cat([h, agg, h - agg], dim=-1)))


class PhysOnlyDynaCryptEGNN(nn.Module):
    """Exact 26,865-param (static) / 27,617-param (GNM/ANM) 0-PLM E(3)-invariant GNN."""
    def __init__(self, phys_dim: int, edge_dim: int, hidden_dim: int = 48, n_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(phys_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))
        nn.init.constant_(self.head[-1].bias, -2.86)

    def forward(self, x_phys: torch.Tensor, nbr_idx: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_phys)
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        return self.head(h).squeeze(-1)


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
# 3. Data Preparation & Symmetric Training Loop
# ==============================================================================
def build_phys_item(rec: dict, variant: str):
    N = rec["n_res"]
    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]
    if variant == "phys_static_3s":
        x_p = xp[:, STATIC_IDX].copy()
        ea = ea_full[:, :, :9].copy()
    elif variant == "phys_dyn_3s":
        x_p = xp.copy()
        ea = ea_full
    else:
        raise ValueError(variant)
    return {"x_phys": x_p, "nbr_idx": nbr_idx, "edge_attr": ea, "y_c": rec["y_cryptic"].astype(np.float32), "n": N}


def collate_phys(items):
    xps, nbrs, eas, ycs = [], [], [], []
    offset = 0
    for it in items:
        xps.append(it["x_phys"])
        nbrs.append(it["nbr_idx"] + offset)
        eas.append(it["edge_attr"])
        ycs.append(it["y_c"])
        offset += it["n"]
    return (
        torch.from_numpy(np.concatenate(xps, axis=0)),
        torch.from_numpy(np.concatenate(nbrs, axis=0)),
        torch.from_numpy(np.concatenate(eas, axis=0)),
        torch.from_numpy(np.concatenate(ycs, axis=0)),
    )


def train_one_fold_phys(train_items, val_items, test_items, epochs=24, batch_size=16, hidden_dim=48, n_layers=2, lr=1.8e-3, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xp_cat = np.concatenate([it["x_phys"] for it in train_items], axis=0)
    mu_p = xp_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd_p = (xp_cat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    del xp_cat

    def _norm(items):
        return [
            {
                "x_phys": np.clip((it["x_phys"] - mu_p) / sd_p, -8.0, 8.0).astype(np.float32),
                "nbr_idx": it["nbr_idx"], "edge_attr": it["edge_attr"], "y_c": it["y_c"], "n": it["n"],
            }
            for it in items
        ]

    tr_n, va_n, te_n = _norm(train_items), _norm(val_items), _norm(test_items)
    phys_dim = tr_n[0]["x_phys"].shape[1]
    edge_dim = tr_n[0]["edge_attr"].shape[2]

    model = PhysOnlyDynaCryptEGNN(phys_dim=phys_dim, edge_dim=edge_dim, hidden_dim=hidden_dim, n_layers=n_layers, dropout=0.25)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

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
                xp, nb, ea, _ = collate_phys(chunk)
                arr = net(xp, nb, ea).cpu().numpy()
                pos = 0
                for it in chunk:
                    out.append(arr[pos : pos + it["n"]])
                    pos += it["n"]
        return out

    best_ap, best_ep, best_state, best_val_lg = -1.0, 0, None, None
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_n))
        for st in range(0, len(order), batch_size):
            idx = order[st : st + batch_size]
            xp, nb, ea, yc = collate_phys([tr_n[i] for i in idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xp, nb, ea), yc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()

        eval_copy.load_state_dict(ema.shadow)
        va_lg = _eval(eval_copy, va_n)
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
    te_lg = _eval(eval_copy, te_n)
    te_probs = [sigmoid_np(lg / T_opt) for lg in te_lg]
    return {
        "n_params": n_params, "best_ep": best_ep, "T": T_opt,
        "val_probs": va_probs, "test_probs": te_probs,
        "checkpoint": {"state_dict": best_state, "mu_p": mu_p, "sd_p": sd_p, "T": T_opt, "phys_dim": phys_dim, "edge_dim": edge_dim},
    }


# ==============================================================================
# 4. Weighted Mean-Shift 3D Localization Helper
# ==============================================================================
def extract_pockets_meanshift_3d(ca_coords, probs, bandwidth=8.5, gamma=1.5, p_min=0.10, merge_radius=5.0, max_iter=20, top_seeds=25):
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


def evaluate_holo_per_protein_vectors(pids, phys_records, prob_list, holo_ligands):
    eval_pids, dca1_v, dca3_v, dcc1_v, f1_v = [], [], [], [], []
    for pid, pr in zip(pids, prob_list):
        ligs = holo_ligands.get(pid)
        if not ligs:
            continue
        rec = phys_records[pid]
        ti = np.where(rec["y_cryptic"].astype(bool))[0]
        if len(ti) == 0:
            continue
        pks = extract_pockets_meanshift_3d(rec["ca_coords"], pr)
        pred_set, true_set = set(pks[0]["res_idx"].tolist()), set(ti.tolist())
        f1 = (2.0 * len(pred_set & true_set)) / max(len(pred_set) + len(true_set), 1)
        all_atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
        all_cents = np.stack([lg["centroid"] for lg in ligs], axis=0)
        def _d(pk):
            c = pk["centroid"][None, :]
            return float(np.min(cdist(c, all_atoms))), float(np.min(cdist(c, all_cents)))
        d_ca1, d_cc1 = _d(pks[0])
        d_ca3 = min(_d(pk)[0] for pk in pks[:3])
        eval_pids.append(pid)
        dca1_v.append(d_ca1); dca3_v.append(d_ca3); dcc1_v.append(d_cc1); f1_v.append(f1)
    return {
        "pids": eval_pids,
        "dca1": np.array(dca1_v, dtype=np.float64),
        "dca3": np.array(dca3_v, dtype=np.float64),
        "dcc1": np.array(dcc1_v, dtype=np.float64),
        "f1":   np.array(f1_v, dtype=np.float64),
    }


def bootstrap_3d_localization(boot_idx: np.ndarray, vecs: dict):
    dca1, dca3, dcc1, f1 = vecs["dca1"][boot_idx], vecs["dca3"][boot_idx], vecs["dcc1"][boot_idx], vecs["f1"][boot_idx]
    return {
        "top1_dca4": np.mean(dca1 <= 4.0, axis=1) * 100.0,
        "top3_dca4": np.mean(dca3 <= 4.0, axis=1) * 100.0,
        "top1_dcc4": np.mean(dcc1 <= 4.0, axis=1) * 100.0,
        "top1_dcc6": np.mean(dcc1 <= 6.0, axis=1) * 100.0,
        "med_dca":   np.median(dca1, axis=1),
        "top1_f1":   np.mean(f1, axis=1),
    }


# ==============================================================================
# 5. Main Driver
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    t_all = time.perf_counter()

    cache_path = Path(args.cache_dir)
    step8_path = Path(args.step8_dir)
    dual_path = Path(args.dual_dir)
    runs_dir = step8_path / "runs"
    ckpt_dir = step8_path / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    phys_records = torch.load(cache_path / "cryptobench_physics_graphs.pt", map_location="cpu", weights_only=False)
    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    oof_pids = [p for f in train_folds for p in fold_to_pids[f]]
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    oof_y = [phys_records[p]["y_cryptic"] for p in oof_pids]
    test_y = [phys_records[p]["y_cryptic"] for p in test_pids]

    print("=" * 116)
    print("[STEP 8c] Symmetric 3-Seed Pure-Physics (0 PLM) Controls + Multi-Chain (n=38) Bootstrap Audit")
    print(f"  CPU threads : {torch.get_num_threads()} | Seeds : {args.seeds} | Epochs : {args.epochs}")
    print("=" * 116)

    # --------------------------------------------------------------------------
    # STAGE 1: Train / Auto-Resume Both 0-PLM Physics Models Across All 3 Seeds
    # --------------------------------------------------------------------------
    all_runs = {}

    for vkey, vlabel in PHYS_VARIANTS:
        print(f"\n--- [{vkey}] {vlabel} ---")
        all_runs[vkey] = {}
        for seed in args.seeds:
            run_file = runs_dir / f"{vkey}_seed{seed}.pt"
            if run_file.exists() and not args.overwrite:
                saved = torch.load(run_file, map_location="cpu", weights_only=False)
                all_runs[vkey][seed] = saved
                tm = saved["test_metrics"]
                print(
                    f"  [RESUME] {vkey:16s} s={seed:4d} | p={saved['n_params']:6,d} | "
                    f"Test AUC={tm['auroc_pool']*100:5.2f}% AP={tm['auprc_pool']*100:5.2f}% MCC={tm['mcc']:.4f} ECE={tm['ece']:.4f}"
                )
                continue

            t_s = time.perf_counter()
            oof_map, test_fold_probs, fold_logs = {}, [], []
            n_params = 0
            for fi, vf in enumerate(train_folds):
                tr_pids = [p for f in train_folds if f != vf for p in fold_to_pids[f]]
                va_pids = fold_to_pids[vf]
                tr_items = [build_phys_item(phys_records[p], vkey) for p in tr_pids]
                va_items = [build_phys_item(phys_records[p], vkey) for p in va_pids]
                te_items = [build_phys_item(phys_records[p], vkey) for p in test_pids]

                tf = time.perf_counter()
                res = train_one_fold_phys(
                    tr_items, va_items, te_items,
                    epochs=args.epochs, batch_size=args.batch_size,
                    hidden_dim=args.hidden_dim, n_layers=args.n_layers,
                    lr=args.lr_gnn, seed=seed + fi * 101,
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
                fold_logs.append({"fold": vf, "best_ep": res["best_ep"], "T": round(res["T"], 4), "val_auroc": va_m["auroc_pool"], "val_auprc": va_m["auprc_pool"]})
                atomic_torch_save(res["checkpoint"], ckpt_dir / f"{vkey}_seed{seed}_{vf}.pt")
                del tr_items, va_items, te_items, res
                gc.collect()

            oof_ord = [oof_map[p] for p in oof_pids]
            te_ens = [np.mean([test_fold_probs[k][i] for k in range(4)], axis=0).astype(np.float32) for i in range(len(test_pids))]
            t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_ord))
            oof_m = evaluate_subset(oof_y, oof_ord, t_opt)
            te_m = evaluate_subset(test_y, te_ens, t_opt)

            def _to_01(m):
                d = dict(m)
                for k_pct in ("auroc_pool", "auprc_pool", "auroc_prot_mean", "auprc_prot_mean"):
                    d[k_pct] = m[k_pct] / 100.0
                return d

            saved_obj = {
                "variant": vkey, "seed": seed, "n_params": n_params,
                "runtime_sec": round(time.perf_counter() - t_s, 1),
                "fold_logs": fold_logs, "oof_probs": oof_ord, "test_probs": te_ens,
                "oof_metrics": _to_01(oof_m), "test_metrics": _to_01(te_m),
            }
            atomic_torch_save(saved_obj, run_file)
            all_runs[vkey][seed] = saved_obj
            print(
                f"  >>> [DONE {vkey} s={seed}] Test AUC={te_m['auroc_pool']:5.2f}% AP={te_m['auprc_pool']:5.2f}% "
                f"MCC={te_m['mcc']:.4f} F1={te_m['f1']:.4f} Brier={te_m['brier']:.5f} ECE={te_m['ece']:.5f} ({(time.perf_counter()-t_s)/60:.1f} min)"
            )

    # --------------------------------------------------------------------------
    # STAGE 2: Load All 5 Existing 3-Seed Models for Complete 7-Model Symmetry
    # --------------------------------------------------------------------------
    model_order = [(k, lbl) for k, lbl in PHYS_VARIANTS] + [(k, lbl) for k, lbl, _ in EXISTING_3S_MODELS]
    for vkey, vlabel, src in EXISTING_3S_MODELS:
        src_dir = (runs_dir if src == "step8" else dual_path / "runs")
        all_runs[vkey] = {}
        for s in args.seeds:
            f = src_dir / f"{vkey}_seed{s}.pt"
            if f.exists():
                all_runs[vkey][s] = torch.load(f, map_location="cpu", weights_only=False)
        if len(all_runs[vkey]) != len(args.seeds):
            print(f"  [WARN] Found {len(all_runs[vkey])}/{len(args.seeds)} seeds for {vkey} in {src_dir}")

    # Build 12-model ensembles + 3-seed Mean +/- SD across CB-full, CB-single-chain, CB-multi-chain
    single_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) == 1]
    multi_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) > 1]
    all_idx = list(range(len(test_pids)))
    regimes = [("CB-full", all_idx), ("CB-single-chain", single_idx), ("CB-multi-chain", multi_idx)]

    models = {}
    seed_stats_by_regime = {rn: {} for rn, _ in regimes}
    ens_metrics_by_regime = {rn: {} for rn, _ in regimes}

    for vkey, vlabel in model_order:
        if len(all_runs.get(vkey, {})) == 0:
            continue
        s_list = [all_runs[vkey][s] for s in args.seeds if s in all_runs[vkey]]
        n_params = s_list[0]["n_params"]
        oof_e = [np.mean([d["oof_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(oof_pids))]
        te_e = [np.mean([d["test_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(test_pids))]
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_e))
        models[vkey] = {"label": vlabel, "n_params": n_params, "n_seeds": len(s_list), "oof_probs": oof_e, "test_probs": te_e, "thresh": t_opt}

        for rname, idxs in regimes:
            sub_y = [test_y[i] for i in idxs]
            # Per-seed metrics on this regime using each seed's own OOF threshold
            per_seed_r = []
            for s, d in zip(args.seeds, s_list):
                t_s_oof = d["oof_metrics"]["thresh"]
                m_r = evaluate_subset(sub_y, [d["test_probs"][i] for i in idxs], t_s_oof)
                per_seed_r.append({"seed": s, **m_r})
            ddof = 1 if len(per_seed_r) > 1 else 0
            seed_stats_by_regime[rname][vkey] = {
                "label": vlabel, "n_params": n_params, "n_seeds": len(per_seed_r),
                "per_seed": per_seed_r,
                "auroc_mean": round(float(np.mean([x["auroc_pool"] for x in per_seed_r])), 3),
                "auroc_std":  round(float(np.std([x["auroc_pool"] for x in per_seed_r], ddof=ddof)), 3),
                "auprc_mean": round(float(np.mean([x["auprc_pool"] for x in per_seed_r])), 3),
                "auprc_std":  round(float(np.std([x["auprc_pool"] for x in per_seed_r], ddof=ddof)), 3),
                "mcc_mean":   round(float(np.mean([x["mcc"] for x in per_seed_r])), 4),
                "mcc_std":    round(float(np.std([x["mcc"] for x in per_seed_r], ddof=ddof)), 4),
                "f1_mean":    round(float(np.mean([x["f1"] for x in per_seed_r])), 4),
                "f1_std":     round(float(np.std([x["f1"] for x in per_seed_r], ddof=ddof)), 4),
                "brier_mean": round(float(np.mean([x["brier"] for x in per_seed_r])), 5),
                "brier_std":  round(float(np.std([x["brier"] for x in per_seed_r], ddof=ddof)), 5),
                "ece_mean":   round(float(np.mean([x["ece"] for x in per_seed_r])), 5),
                "ece_std":    round(float(np.std([x["ece"] for x in per_seed_r], ddof=ddof)), 5),
            }
            ens_metrics_by_regime[rname][vkey] = evaluate_subset(sub_y, [te_e[i] for i in idxs], t_opt)

    # Print Full Symmetric 7-Model Tables for CB-full and CB-multi-chain!
    for rname in ["CB-full", "CB-single-chain", "CB-multi-chain"]:
        print("\n" + "=" * 124)
        print(f"[SYMMETRIC 3-SEED / 12-CHECKPOINT SUMMARY — {rname}]")
        print("=" * 124)
        print(f"  {'Model (All 3s/12m)':42s} | {'Params':>6s} | {'3s AUROC':>13s} | {'3s AUPRC':>13s} | {'Ens AUC':>7s} {'Ens AP':>7s} {'MCC':>7s} {'Brier':>8s} {'ECE':>7s}")
        print("  " + "-" * 120)
        for vkey, _ in model_order:
            if vkey not in models:
                continue
            ss = seed_stats_by_regime[rname][vkey]
            em = ens_metrics_by_regime[rname][vkey]
            print(
                f"  {ss['label'][:42]:42s} | {ss['n_params']:6,d} | "
                f"{ss['auroc_mean']:5.2f}+/-{ss['auroc_std']:4.2f} | {ss['auprc_mean']:5.2f}+/-{ss['auprc_std']:4.2f} | "
                f"{em['auroc_pool']:6.2f}% {em['auprc_pool']:6.2f}% {em['mcc']:7.4f} {em['brier']:8.5f} {em['ece']:7.5f}"
            )

    # --------------------------------------------------------------------------
    # STAGE 3: 2,000-Replicate Paired Bootstrap + Holm on CB-full & CB-multi-chain
    # --------------------------------------------------------------------------
    metric_digits = [("auroc", 3), ("auprc", 3), ("mcc", 4), ("f1", 4), ("brier", 5), ("ece", 5)]

    def _run_regime_bootstrap(rname, idxs, pair_specs):
        sub_y = [test_y[i] for i in idxs]
        n_sub = len(idxs)
        rng_b = np.random.default_rng(2026)
        b_idx = rng_b.integers(0, n_sub, size=(args.n_boot, n_sub))
        W = np.zeros((args.n_boot, n_sub), dtype=np.float64)
        for b in range(args.n_boot):
            W[b] = np.bincount(b_idx[b], minlength=n_sub)

        dists, abs_ci, points = {}, {}, {}
        for k, m in models.items():
            sub_p = [m["test_probs"][i] for i in idxs]
            st = _build_bootstrap_sufficient_stats(sub_y, sub_p, m["thresh"], n_bins=8000)
            dist = run_bootstrap_distribution(W, st)
            dists[k] = dist
            em = ens_metrics_by_regime[rname][k]
            points[k] = {"auroc": em["auroc_pool"], "auprc": em["auprc_pool"], "mcc": em["mcc"], "f1": em["f1"], "brier": em["brier"], "ece": em["ece"]}
            abs_ci[k] = {
                mk: {"point": points[k][mk], **summarize_ci(dist[mk], dg)}
                for mk, dg in metric_digits
            }

        pairs_out, valid_keys = {}, []
        for a, b, desc in pair_specs:
            if a in dists and b in dists:
                pk = f"{a}_vs_{b}"
                cmp = paired_bootstrap_compare(dists[a], dists[b], points[a], points[b], metric_digits)
                cmp["description"] = desc
                pairs_out[pk] = cmp
                valid_keys.append(pk)

        for mk, _ in metric_digits:
            adj = holm_bonferroni([pairs_out[pk][mk]["p_boot_2sided"] for pk in valid_keys])
            for pk, ap in zip(valid_keys, adj):
                pairs_out[pk][mk]["p_holm"] = round(ap, 5)
        return abs_ci, pairs_out, valid_keys

    cbfull_pairs_spec = [
        ("dual_full_aux",   "plm650_only_3s",  "DynaCrypt Dual vs PLM-Only (12m vs 12m)"),
        ("dual_full_noaux", "dual_nodym",      "Pure Dyn (No-Aux): (1,0) vs (0,0)"),
        ("dual_full_aux",   "dual_nodym_aux",  "Pure Dyn (+Aux): (1,1) vs (0,1)"),
        ("dual_nodym_aux",  "dual_nodym",      "Pure Aux (No-Dyn): (0,1) vs (0,0)"),
        ("dual_full_aux",   "dual_full_noaux", "Pure Aux (+Dyn): (1,1) vs (1,0)"),
        ("dual_full_aux",   "dual_nodym",      "Combined Dyn+Aux: (1,1) vs (0,0)"),
        ("phys_dyn_3s",     "phys_static_3s",  "0-PLM Pure GNM/ANM (12m vs 12m)"),
    ]
    multi_pairs_spec = [
        ("phys_dyn_3s",     "plm650_only_3s",  "Multi-Chain: Phys+GNM (12m) vs PLM-Only (12m)"),
        ("phys_dyn_3s",     "phys_static_3s",  "Multi-Chain: Phys+GNM (12m) vs Phys Static (12m)"),
        ("phys_dyn_3s",     "dual_full_aux",   "Multi-Chain: Phys+GNM (12m) vs DynaCrypt Dual (12m)"),
        ("dual_full_aux",   "plm650_only_3s",  "Multi-Chain: DynaCrypt Dual (12m) vs PLM-Only (12m)"),
        ("dual_full_noaux", "dual_nodym",      "Multi-Chain: Dual Full-Dyn (1,0) vs No-Dyn (0,0)"),
    ]

    boot_cbfull_abs, boot_cbfull_pairs, cb_keys = _run_regime_bootstrap("CB-full", all_idx, cbfull_pairs_spec)
    boot_multi_abs, boot_multi_pairs, mc_keys = _run_regime_bootstrap("CB-multi-chain", multi_idx, multi_pairs_spec)

    print("\n" + "=" * 124)
    print(f"[PAIRED BOOTSTRAP (B={args.n_boot:,d}) + HOLM — CB-FULL (0-PLM 12m vs 12m + Factorial)]")
    print("=" * 124)
    for pk in cb_keys:
        c = boot_cbfull_pairs[pk]
        print(
            f"  {c['description']:46s} | "
            f"dAUC={c['auroc']['delta_point']:+5.2f}% [{c['auroc']['ci95_lo']:+5.2f},{c['auroc']['ci95_hi']:+5.2f}] (p={c['auroc']['p_boot_2sided']:.4f}/ph={c['auroc']['p_holm']:.4f}) | "
            f"dAP={c['auprc']['delta_point']:+5.2f}% [{c['auprc']['ci95_lo']:+5.2f},{c['auprc']['ci95_hi']:+5.2f}] (p={c['auprc']['p_boot_2sided']:.4f}/ph={c['auprc']['p_holm']:.4f})"
        )

    print("\n" + "=" * 124)
    print(f"[DEDICATED MULTI-CHAIN AUDIT (n=38 OLIGOMERIC COMPLEXES) — 95% CIs & PAIRED HOLM TESTS]")
    print("=" * 124)
    for k, _ in model_order:
        if k not in boot_multi_abs:
            continue
        ba = boot_multi_abs[k]
        print(
            f"  {models[k]['label'][:42]:42s} | "
            f"AUROC={ba['auroc']['point']:5.2f}% [{ba['auroc']['ci95_lo']:5.2f}, {ba['auroc']['ci95_hi']:5.2f}] | "
            f"AUPRC={ba['auprc']['point']:5.2f}% [{ba['auprc']['ci95_lo']:5.2f}, {ba['auprc']['ci95_hi']:5.2f}] | "
            f"MCC={ba['mcc']['point']:.4f} [{ba['mcc']['ci95_lo']:.4f}, {ba['mcc']['ci95_hi']:.4f}]"
        )
    print("\n  [Multi-Chain Paired Differences (12m vs 12m)]:")
    for pk in mc_keys:
        c = boot_multi_pairs[pk]
        print(
            f"    {c['description']:52s} | "
            f"dAUC={c['auroc']['delta_point']:+5.2f}% [{c['auroc']['ci95_lo']:+5.2f},{c['auroc']['ci95_hi']:+5.2f}] (p={c['auroc']['p_boot_2sided']:.4f}/ph={c['auroc']['p_holm']:.4f}) | "
            f"dAP={c['auprc']['delta_point']:+5.2f}% [{c['auprc']['ci95_lo']:+5.2f},{c['auprc']['ci95_hi']:+5.2f}] (p={c['auprc']['p_boot_2sided']:.4f}/ph={c['auprc']['p_holm']:.4f})"
        )

    # --------------------------------------------------------------------------
    # STAGE 4: 3D Holo-Ligand Localization for 3-Seed 0-PLM Models (Table 3 Sync)
    # --------------------------------------------------------------------------
    holo_cache = Path(args.q1_dir) / "test_holo_ligands_aligned.pt"
    loc_phys_3s = {}
    if holo_cache.exists():
        holo_ligands = torch.load(holo_cache, map_location="cpu", weights_only=False)
        for sub_name, pid_sub, idx_sub in [("CB-full", test_pids, all_idx), ("CB-single-chain", [test_pids[i] for i in single_idx], single_idx)]:
            vecs_m = {k: evaluate_holo_per_protein_vectors(pid_sub, phys_records, [models[k]["test_probs"][i] for i in idx_sub], holo_ligands) for k in ("phys_static_3s", "phys_dyn_3s")}
            n_h = len(vecs_m["phys_dyn_3s"]["pids"])
            rng_l = np.random.default_rng(2026)
            b_idx_l = rng_l.integers(0, n_h, size=(args.n_boot, n_h))
            loc_phys_3s[sub_name] = {}
            print(f"\n  [3D Holo-Ligand Localization ({sub_name}, n={n_h}) — 0-PLM 3s/12m]:")
            for k in ("phys_static_3s", "phys_dyn_3s"):
                v = vecs_m[k]
                ld = bootstrap_3d_localization(b_idx_l, v)
                loc_phys_3s[sub_name][k] = {
                    "n_holo_pdbs": n_h,
                    "top1_dca4": {"point": round(float(np.mean(v["dca1"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top1_dca4"], 2)},
                    "top3_dca4": {"point": round(float(np.mean(v["dca3"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top3_dca4"], 2)},
                    "top1_dcc4": {"point": round(float(np.mean(v["dcc1"] <= 4.0) * 100.0), 2), **summarize_ci(ld["top1_dcc4"], 2)},
                    "top1_dcc6": {"point": round(float(np.mean(v["dcc1"] <= 6.0) * 100.0), 2), **summarize_ci(ld["top1_dcc6"], 2)},
                    "med_dca":   {"point": round(float(np.median(v["dca1"])), 2), **summarize_ci(ld["med_dca"], 2)},
                    "top1_f1":   {"point": round(float(np.mean(v["f1"])), 4), **summarize_ci(ld["top1_f1"], 4)},
                }
                la = loc_phys_3s[sub_name][k]
                print(
                    f"    {models[k]['label']:38s} | T1-DCA4={la['top1_dca4']['point']:5.2f}% [{la['top1_dca4']['ci95_lo']:5.2f},{la['top1_dca4']['ci95_hi']:5.2f}] | "
                    f"T3-DCA4={la['top3_dca4']['point']:5.2f}% | T1-DCC4={la['top1_dcc4']['point']:5.2f}% | T1-DCC6={la['top1_dcc6']['point']:5.2f}% | "
                    f"Med={la['med_dca']['point']:.2f}A [{la['med_dca']['ci95_lo']:.2f},{la['med_dca']['ci95_hi']:.2f}] | F1={la['top1_f1']['point']:.4f}"
                )

    report = {
        "config": {"seeds": args.seeds, "n_bootstrap": args.n_boot, "runtime_min": round((time.perf_counter() - t_all) / 60.0, 2)},
        "seed_mean_std_by_regime": seed_stats_by_regime,
        "ensemble_metrics_by_regime": ens_metrics_by_regime,
        "cb_full_bootstrap_95ci": boot_cbfull_abs,
        "cb_full_paired_bootstrap_holm": boot_cbfull_pairs,
        "multi_chain_bootstrap_95ci": boot_multi_abs,
        "multi_chain_paired_bootstrap_holm": boot_multi_pairs,
        "holo_3d_localization_phys_3s": loc_phys_3s,
    }
    rep_file = step8_path / "step8c_phys3s_multichain_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 116)
    print(f"[DONE] Step 8c Completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")
    print(f"  Full JSON Report : {rep_file}")
    print("=" * 116)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir",  type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--step8_dir",  type=str, default=r"D:\DynaCrypt_EGNN\results_step8_revision")
    parser.add_argument("--dual_dir",   type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--q1_dir",     type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--seeds",      type=int, nargs="+", default=[42, 1024, 2026])
    parser.add_argument("--epochs",     type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--n_layers",   type=int, default=2)
    parser.add_argument("--lr_gnn",     type=float, default=1.8e-3)
    parser.add_argument("--n_boot",     type=int, default=2000)
    parser.add_argument("--overwrite",  action="store_true")
    args = parser.parse_args()
    main(args)
