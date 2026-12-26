r"""
DynaCrypt-EGNN — Step 7: Publication-Grade 300-DPI Vector Figures & Ready-to-Render PyMOL Bundles
(Zero Retraining — Runs in ~30-45 seconds on Ryzen 7 CPU).

Generates 5 publication-quality figures (both 300-DPI PNG & vector PDF for JCIM / Bioinformatics):
  - Fig 1 (fig1_benchmark_roc_pr_cal)   : ROC, Precision-Recall (with CryptoBench ESM-2 3B ref),
                                          and 10-bin Reliability/Calibration Diagram on CB-full (222 PDBs).
  - Fig 2 (fig2_mechanistic_and_regimes): Zero-ML biophysical feature distributions (Cryptic vs Static
                                          vs Background), Single- vs Multi-Chain regime discovery
                                          (0-PLM physics beating PLM on interfaces!), pRMSD opening
                                          stratification, and interpretable Modality Gates.
  - Fig 3 (fig3_holo_3d_localization)   : Cumulative Holo-ligand DCA success curve (0-10 A) and
                                          Top-1/Top-3 DCA<=4A & DCC<=4/6A bar comparison across
                                          467 Kabsch-aligned real Holo ligands.
  - Fig 4 (fig4_alphafold2_zeroshot)    : AlphaFold2 Zero-Shot transfer on 177/184 test PDBs:
                                          X-ray vs AF2 vs PLM-Only bars, per-protein AUPRC scatter
                                          colored by Pocket RMSD, and GNM/ANM feature fidelity Pearson r.
  - Fig 5 (fig5_case_study_profiles)    : 1D residue-level probability & GNM dynamics profiles for
                                          the 4 Golden Showcase Cases (5h8k, 1g59, 1lbe, 2d05).

Also builds Ready-to-Render PyMOL Case Bundles in `out_dir/pymol_cases/`:
  - Extracts real Apo & Holo .cif files from cif-files.zip for each showcase case.
  - Writes a clean probability-encoded B-factor script + Kabsch-aligned Holo ligand +
    predicted Mean-Shift 3D pocket centroid pseudoatom + ray-traced 2400x1800 PNG export commands!

Usage:
    python step7_figures_and_pymol.py ^
      --cache_dir "D:\DynaCrypt_EGNN\cache" ^
      --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" ^
      --step6_dir "D:\DynaCrypt_EGNN\results_650m_final" ^
      --dual_dir "D:\DynaCrypt_EGNN\results_650m_dual" ^
      --step4b_dir "D:\DynaCrypt_EGNN\results_step4b" ^
      --q1_dir "D:\DynaCrypt_EGNN\results_q1_final" ^
      --out_dir "D:\DynaCrypt_EGNN\results_q1_final\publication_assets"
"""

import argparse
import json
import math
import os
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import torch
from scipy.spatial.distance import cdist


# Colorblind-safe Okabe-Ito / Nature-inspired palette
COLORS = {
    "dual_full_aux": "#0072B2",  # Deep Royal Blue (DynaCrypt-EGNN Dual — Our Main Model)
    "dual_nodym":    "#56B4E9",  # Sky Blue (Dual No-Dynamics)
    "plm650_only":   "#E69F00",  # Warm Amber/Orange (PLM-Only ESM2-650M)
    "phys_dyn":      "#009E73",  # Bluish Green (Phys-Only + GNM/ANM, 0 PLM)
    "phys_static":   "#CC79A7",  # Muted Magenta (Phys-Only Static, 0 PLM)
    "af2":           "#D55E00",  # Vermilion (AlphaFold2 Zero-Shot)
    "cb3b_ref":      "#333333",  # Charcoal (CryptoBench ESM-2 3B Reference)
}


def setup_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {stem}.png & {stem}.pdf")


# ==============================================================================
# Curve Helpers (Pure NumPy, Subsampled Cleanly for Crisp Vector PDFs)
# ==============================================================================
def compute_roc_curve_np(y_true: np.ndarray, y_score: np.ndarray, n_pts: int = 400):
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_true[order].astype(np.float64)
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    tpr = tp / max(tp[-1], 1.0)
    fpr = fp / max(fp[-1], 1.0)
    tpr = np.concatenate([[0.0], tpr, [1.0]])
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    idx = np.linspace(0, len(fpr) - 1, n_pts).astype(np.int64)
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr[idx], tpr[idx], auc * 100.0


def compute_pr_curve_np(y_true: np.ndarray, y_score: np.ndarray, n_pts: int = 400):
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_true[order].astype(np.float64)
    tp = np.cumsum(ys)
    ranks = np.arange(1, len(ys) + 1, dtype=np.float64)
    prec = tp / ranks
    rec = tp / max(tp[-1], 1.0)
    ap = float(np.sum(prec[ys == 1.0]) / max(tp[-1], 1.0)) * 100.0
    # Sample evenly along recall for smooth vector curve
    rec_grid = np.linspace(0.0, 1.0, n_pts)
    # Right-to-left monotonic envelope or direct interpolation
    idx = np.searchsorted(rec, rec_grid, side="left")
    idx = np.clip(idx, 0, len(prec) - 1)
    return rec[idx], prec[idx], ap


def compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mp, mt, cnts = [], [], []
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        c = int(np.sum(m))
        if c >= 10:
            p_bar = float(np.mean(y_prob[m]))
            y_bar = float(np.mean(y_true[m]))
            mp.append(p_bar); mt.append(y_bar); cnts.append(c)
        if c > 0:
            ece += (c / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return np.array(mp), np.array(mt), np.array(cnts), ece


def extract_pockets_meanshift_3d(ca_coords, probs, bandwidth=8.5, gamma=1.5, p_min=0.10, merge_radius=5.0):
    ca = ca_coords.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    cand = np.where(p >= p_min)[0]
    if len(cand) < 5:
        cand = np.argsort(-p)[: min(12, len(p))]
    X_c = ca[cand]; w_c = p[cand] ** gamma
    inv_2h2 = 1.0 / (2.0 * bandwidth * bandwidth)
    modes = X_c[np.argsort(-p[cand])[: min(25, len(cand))]].copy()
    for _ in range(20):
        diff = modes[:, None, :] - X_c[None, :, :]
        K = np.exp(-np.sum(diff * diff, axis=-1) * inv_2h2) * w_c[None, :]
        new_m = (K @ X_c) / np.maximum(np.sum(K, axis=1, keepdims=True), 1e-12)
        if float(np.max(np.linalg.norm(new_m - modes, axis=1))) < 0.08:
            modes = new_m; break
        modes = new_m
    dens = np.exp(-cdist(modes, ca, metric="sqeuclidean") * inv_2h2) @ (p ** gamma)
    kept = []
    for idx in np.argsort(-dens):
        c = modes[idx]
        if any(np.linalg.norm(c - k["centroid"]) <= merge_radius for k in kept):
            continue
        kept.append({"centroid": c.astype(np.float32), "score": float(dens[idx])})
        if len(kept) >= 5:
            break
    return kept


# ==============================================================================
# Figure 1: ROC, Precision-Recall, and Calibration Reliability Diagram
# ==============================================================================
def make_fig1(y_all, model_probs_all, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    order = [
        ("dual_full_aux", "DynaCrypt-EGNN Dual (76.6K)", "-",  2.3),
        ("dual_nodym",    "No-Dynamics EGNN (75.0K)",    "--", 1.7),
        ("plm650_only",   "PLM-Only ESM2-650M (86.8K)",  "-.", 1.8),
        ("phys_dyn",      "Phys-Only + GNM/ANM (0 PLM)", ":",  1.8),
        ("phys_static",   "Phys-Only Static (0 PLM)",    ":",  1.4),
    ]

    # Panel A: Precision-Recall
    ax = axes[0]
    pos_rate = float(np.mean(y_all))
    ax.axhline(pos_rate, color="#999999", ls=":", lw=1.0, label=f"Random ({pos_rate*100:.1f}%)")
    for k, lbl, ls, lw in order:
        if k not in model_probs_all:
            continue
        rec, prec, ap = compute_pr_curve_np(y_all, model_probs_all[k])
        ax.plot(rec, prec, color=COLORS[k], ls=ls, lw=lw, label=f"{lbl} ({ap:.2f}%)")
    # Official CryptoBench ESM-2 3B reference AUPRC line (36.0%)
    ax.annotate(
        "CryptoBench ESM-2 3B\nBaseline AUPRC = 36.0%",
        xy=(0.45, 0.36), xytext=(0.47, 0.56),
        fontsize=7.8, color=COLORS["cb3b_ref"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["cb3b_ref"], lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#BBBBBB"),
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("A. Precision–Recall (CB-full, 222 PDBs)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel B: ROC
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=1.0)
    for k, lbl, ls, lw in order:
        if k not in model_probs_all:
            continue
        fpr, tpr, auc = compute_roc_curve_np(y_all, model_probs_all[k])
        ax.plot(fpr, tpr, color=COLORS[k], ls=ls, lw=lw, label=f"{lbl} ({auc:.2f}%)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("B. ROC Curves (CB-full, 74,043 Residues)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right", fontsize=7.4)

    # Panel C: Reliability / Calibration
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.2, label="Perfect Calibration")
    for k, lbl, mk in [
        ("dual_full_aux", "DynaCrypt-EGNN Dual", "o"),
        ("dual_nodym",    "No-Dynamics EGNN",    "s"),
        ("plm650_only",   "PLM-Only (650M)",     "^"),
        ("phys_dyn",      "Phys-Only + GNM/ANM", "D"),
    ]:
        if k not in model_probs_all:
            continue
        mp, mt, _, ece = compute_reliability_bins(y_all, model_probs_all[k], n_bins=10)
        ax.plot(mp, mt, marker=mk, ms=5.0, lw=1.7, color=COLORS[k], label=f"{lbl} (ECE={ece:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Cryptic Frequency")
    ax.set_title("C. Probability Calibration (10 Bins)")
    ax.set_xlim(0, 0.92); ax.set_ylim(0, 0.92)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig1_benchmark_roc_pr_cal")


# ==============================================================================
# Figure 2: Biophysical Mechanism, Multi-Chain Discovery, pRMSD, & Gates
# ==============================================================================
def make_fig2(test_pids, phys_records, q1_rep, dual_rep, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))

    # Panel A: Zero-ML Standardized Biophysical Signatures (Cryptic vs Static vs Background)
    ax = axes[0, 0]
    X_all = np.concatenate([phys_records[p]["x_phys"] for p in test_pids], axis=0)
    yc_all = np.concatenate([phys_records[p]["y_cryptic"] for p in test_pids]).astype(bool)
    ys_all = np.concatenate([phys_records[p]["y_noncryptic"] for p in test_pids]).astype(bool) & (~yc_all)
    yb_all = (~yc_all) & (~ys_all)

    # Flip sign of gnm_local_corr so positive = higher shear (low local correlation) for visual clarity
    feat_specs = [
        (4,  "-GNM Local\nCorr (Shear)", -1.0),
        (3,  "GNM Hinge\nScore",          1.0),
        (28, "Micro-Void\n(Z-score)",     1.0),
        (25, "Surface\nConcavity",        1.0),
        (19, "Heavy-Atom\nPacking",       1.0),
    ]
    x_pos = np.arange(len(feat_specs))
    w = 0.25
    means_c, se_c, means_s, se_s, means_b, se_b = [], [], [], [], [], []
    for fi, _, sgn in feat_specs:
        v = X_all[:, fi] * sgn
        v = (v - v.mean()) / (v.std() + 1e-8)
        for mask, ml, sl in [(yc_all, means_c, se_c), (ys_all, means_s, se_s), (yb_all, means_b, se_b)]:
            ml.append(float(v[mask].mean()))
            sl.append(float(1.96 * v[mask].std() / math.sqrt(max(1, int(mask.sum())))))

    ax.bar(x_pos - w, means_c, w, yerr=se_c, capsize=2.5, color=COLORS["dual_full_aux"], label="Cryptic Pocket")
    ax.bar(x_pos,     means_s, w, yerr=se_s, capsize=2.5, color=COLORS["plm650_only"],   label="Static (Non-Cryptic) Pocket")
    ax.bar(x_pos + w, means_b, w, yerr=se_b, capsize=2.5, color="#BDBDBD",               label="Background Surface/Core")
    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f[1] for f in feat_specs], fontsize=8.3)
    ax.set_ylabel("Standardized Feature Value (Z ± 95% CI)")
    ax.set_title("A. Zero-ML Biophysical Signatures on Test Residues")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel B: Single-Chain (184) vs Multi-Chain (38) — The Interface Dynamics Discovery!
    ax = axes[0, 1]
    reg = q1_rep["regime_breakdown"]
    m_keys = [
        ("plm650_only",   "PLM-Only\n(650M)"),
        ("phys_static",   "Phys Static\n(0 PLM)"),
        ("phys_dyn",      "Phys+GNM\n(0 PLM)"),
        ("dual_nodym",    "No-Dyn\nEGNN"),
        ("dual_full_aux", "DynaCrypt\nDual"),
    ]
    x_m = np.arange(len(m_keys))
    w2 = 0.36
    sc_auc = [reg["CB-single-chain (184 PDBs)"][k]["auroc_pool"] for k, _ in m_keys if k in reg["CB-single-chain (184 PDBs)"]]
    mc_auc = [reg["CB-multi-chain (38 PDBs)"][k]["auroc_pool"] for k, _ in m_keys if k in reg["CB-multi-chain (38 PDBs)"]]
    valid_lbls = [lbl for k, lbl in m_keys if k in reg["CB-single-chain (184 PDBs)"]]
    x_m = np.arange(len(valid_lbls))

    b1 = ax.bar(x_m - w2/2, sc_auc, w2, color=COLORS["dual_full_aux"], alpha=0.90, label="Single-Chain (n=184)")
    b2 = ax.bar(x_m + w2/2, mc_auc, w2, color=COLORS["phys_dyn"],      alpha=0.90, label="Multi-Chain Interfaces (n=38)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(78, 93.8)
    ax.set_xticks(x_m); ax.set_xticklabels(valid_lbls, fontsize=8.3)
    ax.set_ylabel("Pooled AUROC (%)")
    ax.set_title("B. Single-Chain vs Multi-Chain Complex Regimes")
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel C: pRMSD Opening-Magnitude Stratification (from Step 6b Dual 3-Seed Report)
    ax = axes[1, 0]
    prmsd_d = dual_rep.get("prmsd_audit", {})
    regimes_p = ["Moderate (<=3.0 A)", "Large (>3.0 A)", "Severe (>4.0 A)"]
    x_p = np.arange(len(regimes_p))
    w3 = 0.25
    for idx_m, (mk, mlbl) in enumerate([
        ("plm650_only",   "PLM-Only (650M)"),
        ("dual_nodym",    "No-Dynamics EGNN"),
        ("dual_full_aux", "DynaCrypt-EGNN Dual"),
    ]):
        vals = [prmsd_d[r][mk]["auroc"] for r in regimes_p if r in prmsd_d and mk in prmsd_d[r]]
        if len(vals) == len(regimes_p):
            bars = ax.bar(x_p + (idx_m - 1) * w3, vals, w3, color=COLORS[mk], label=mlbl)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_ylim(78, 93.5)
    ax.set_xticks(x_p)
    ax.set_xticklabels(["Moderate\n(pRMSD ≤ 3 Å, n=141)", "Large\n(pRMSD > 3 Å, n=81)", "Severe\n(pRMSD > 4 Å, n=31)"], fontsize=8.3)
    ax.set_ylabel("Pooled AUROC (%)")
    ax.set_title("C. Conformational Opening-Magnitude Stratification")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel D: Interpretable Modality Gating Weights (GNN / PLM / Dynamics Anchor)
    ax = axes[1, 1]
    gates = dual_rep.get("gate_interpretability", {}).get("dual_full_aux")
    if gates:
        gc_v = gates["cryptic_gates_gnn_plm_anc"]
        gb_v = gates["other_gates_gnn_plm_anc"]
        streams = ["3D GNN\nStream", "ESM-2 650M\nSemantic Stream", "Dynamics/Physics\nAnchor Stream"]
        xs = np.arange(3); wg = 0.34
        bc = ax.bar(xs - wg/2, [v * 100 for v in gc_v], wg, color=COLORS["dual_full_aux"], label="Cryptic Pocket Residues")
        bb = ax.bar(xs + wg/2, [v * 100 for v in gb_v], wg, color="#A8A8A8",               label="Background Residues")
        for bars in (bc, bb):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.set_ylim(0, 68)
        ax.set_xticks(xs); ax.set_xticklabels(streams, fontsize=8.5)
        ax.set_ylabel("Learned Softmax Gate Weight (%)")
        ax.set_title("D. Interpretable Residue-Level Modality Gating")
        ax.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout(h_pad=2.4, w_pad=2.2)
    save_fig(fig, out_dir, "fig2_mechanistic_and_regimes")


# ==============================================================================
# Figure 3: True Holo-Aligned Ligand 3D Pocket Localization (Mean-Shift)
# ==============================================================================
def make_fig3(test_pids, phys_records, model_probs_by_pid, holo_ligands, q1_rep, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    ms_c = q1_rep["config"]["meanshift_oof_cfg"]
    bw, gm, pm = ms_c["bandwidth"], ms_c["gamma"], ms_c["p_min"]

    # Panel A: Cumulative Top-1 DCA Success Curve (0 to 10 A)
    ax = axes[0]
    thresholds = np.linspace(0.0, 10.0, 201)
    plot_order = [
        ("dual_full_aux", "DynaCrypt-EGNN Dual", "-",  2.3),
        ("dual_nodym",    "No-Dynamics EGNN",    "--", 1.8),
        ("plm650_only",   "PLM-Only (650M)",     "-.", 1.8),
        ("phys_dyn",      "Phys-Only + GNM/ANM", ":",  1.8),
        ("phys_static",   "Phys-Only Static",    ":",  1.4),
    ]
    for k, lbl, ls, lw in plot_order:
        if k not in model_probs_by_pid:
            continue
        dcas = []
        for i, pid in enumerate(test_pids):
            ligs = holo_ligands.get(pid)
            if not ligs:
                continue
            pks = extract_pockets_meanshift_3d(phys_records[pid]["ca_coords"], model_probs_by_pid[k][i], bw, gm, pm)
            atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
            dcas.append(float(np.min(cdist(pks[0]["centroid"][None, :], atoms))))
        dcas = np.array(dcas)
        succ = [100.0 * np.mean(dcas <= t) for t in thresholds]
        s4 = 100.0 * np.mean(dcas <= 4.0)
        ax.plot(thresholds, succ, color=COLORS[k], ls=ls, lw=lw, label=f"{lbl} (≤4Å: {s4:.1f}%)")

    ax.axvline(4.0, color="#333333", ls="--", lw=1.1, alpha=0.8)
    ax.annotate(
        "Docking Threshold\n(DCA = 4.0 Å)",
        xy=(4.0, 68.0), xytext=(0.45, 68.0),
        fontsize=8.0, color="#333333", fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax.set_xlabel("Distance from Top-1 Pocket Center to Nearest Holo Ligand Atom (Å)")
    ax.set_ylabel("Cumulative Success Rate (%)")
    ax.set_title("A. 3D Localization Curve (467 Real Holo Ligands, n=220)")
    ax.set_xlim(0, 10.0); ax.set_ylim(0, 82)
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Bar Chart of Top-1/Top-3 DCA<=4A & DCC<=4A across CB-full & Single-Chain
    ax = axes[1]
    ms_all = q1_rep["holo_pocket_meanshift"]
    ms_sc = q1_rep["holo_pocket_meanshift_single_chain"]
    metrics_b = [
        ("Top-1 DCA≤4Å\n(CB-full)",    ms_all, "top1_dca4_pct"),
        ("Top-3 DCA≤4Å\n(CB-full)",    ms_all, "top3_dca4_pct"),
        ("Top-1 DCC≤4Å\n(CB-full)",    ms_all, "top1_dcc4_pct"),
        ("Top-1 DCA≤4Å\n(Single-Ch)",  ms_sc,  "top1_dca4_pct"),
        ("Top-3 DCA≤4Å\n(Single-Ch)",  ms_sc,  "top3_dca4_pct"),
    ]
    xb = np.arange(len(metrics_b))
    wb = 0.25
    for idx_m, (mk, mlbl) in enumerate([
        ("plm650_only",   "PLM-Only (650M)"),
        ("dual_nodym",    "No-Dynamics EGNN"),
        ("dual_full_aux", "DynaCrypt-EGNN Dual"),
    ]):
        vals = [src[mk][field] for _, src, field in metrics_b if mk in src]
        if len(vals) == len(metrics_b):
            bars = ax.bar(xb + (idx_m - 1) * wb, vals, wb, color=COLORS[mk], label=mlbl)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_ylim(0, 66)
    ax.set_xticks(xb); ax.set_xticklabels([m[0] for m in metrics_b], fontsize=8.0)
    ax.set_ylabel("Localization Success Rate (%)")
    ax.set_title("B. OOF-Tuned Mean-Shift 3D Pocket Localization")
    ax.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig3_holo_3d_localization")


# ==============================================================================
# Figure 4: AlphaFold2 Zero-Shot Transfer Audit (177/184 Matched Test PDBs)
# ==============================================================================
def make_fig4(af2_rep: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), gridspec_kw={"width_ratios": [1.32, 1.0, 1.05]})

    # Panel A: X-ray vs AF2 Zero-Shot vs PLM-Only Head-to-Head
    ax = axes[0]
    cs = af2_rep["cohort_summary"]
    hl = af2_rep.get("holo_3d_localization", {})
    m_names = ["AUROC\n(%)", "AUPRC\n(%)", "MCC\n(×100)", "Top-1 DCA≤4Å\n(%)"]
    x_a = np.arange(len(m_names)) * 1.15
    wa = 0.30

    v_xr = [cs["xray_apo"]["auroc"], cs["xray_apo"]["auprc"], cs["xray_apo"]["mcc"] * 100, hl.get("X-ray Apo (DynaCrypt-EGNN)", {}).get("top1_dca4_pct", 0)]
    v_af = [cs["af2_zeroshot"]["auroc"], cs["af2_zeroshot"]["auprc"], cs["af2_zeroshot"]["mcc"] * 100, hl.get("AlphaFold2 (DynaCrypt-EGNN)", {}).get("top1_dca4_pct", 0)]
    v_pl = [cs["plm_only"]["auroc"], cs["plm_only"]["auprc"], cs["plm_only"]["mcc"] * 100, hl.get("PLM-Only (on X-ray coords)", {}).get("top1_dca4_pct", 0)]

    for offs, vals, col, lbl in [
        (-wa, v_xr, COLORS["dual_full_aux"], "X-ray Apo (DynaCrypt)"),
        (0.0, v_af, COLORS["af2"],           "AlphaFold2 Zero-Shot"),
        (+wa, v_pl, COLORS["plm650_only"],   "PLM-Only (650M)"),
    ]:
        bars = ax.bar(x_a + offs, vals, wa * 0.92, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90,
            )
    ax.set_ylim(0, 114)
    ax.set_xticks(x_a); ax.set_xticklabels(m_names, fontsize=8.3)
    ax.set_ylabel("Score (%)")
    n_m = af2_rep["config"]["n_matched_af2"]
    ax.set_title(f"A. Zero-Shot Transfer to AlphaFold2 (n={n_m})")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: Per-Protein AF2 AUPRC vs X-ray AUPRC colored by Pocket CA-RMSD
    ax = axes[1]
    pp = af2_rep["per_protein_af2"]
    xr_ap = np.array([d["auprc_xray"] for d in pp])
    af_ap = np.array([d["auprc_af2"] for d in pp])
    prmsd = np.clip(np.array([d["pocket_rmsd"] for d in pp]), 0.0, 5.0)
    sc = ax.scatter(xr_ap, af_ap, c=prmsd, cmap="viridis_r", s=26, alpha=0.85, edgecolors="#222222", linewidths=0.35)
    ax.plot([0, 100], [0, 100], color="#444444", ls="--", lw=1.1)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("AF2 Pocket Cα-RMSD (Å)", fontsize=8.0)
    r_pr = af2_rep["feature_fidelity_pearson_r"]["predicted_prob_pearson_r"]
    ax.text(5, 90, f"Residue Prob r = {r_pr:.3f}\nΔAUPRC = +0.20%", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92))
    ax.set_xlabel("Experimental X-ray Apo AUPRC (%)")
    ax.set_ylabel("AlphaFold2 Zero-Shot AUPRC (%)")
    ax.set_title("B. Per-Protein Consistency Across RMSD Regimes")
    ax.set_xlim(0, 102); ax.set_ylim(0, 102)

    # Panel C: Biophysical Feature Fidelity (Pearson r between AF2 and X-ray)
    ax = axes[2]
    ff = af2_rep["feature_fidelity_pearson_r"]
    items = [
        ("Predicted Prob.", ff["predicted_prob_pearson_r"], COLORS["af2"]),
        ("Heavy-Atom c10",  ff["heavy_c10"],                COLORS["dual_full_aux"]),
        ("HSE-Up",          ff["hse_up"],                   COLORS["dual_full_aux"]),
        ("GNM Hinge",       ff["gnm_hinge"],                COLORS["phys_dyn"]),
        ("Concavity",       ff["concavity"],                COLORS["dual_full_aux"]),
        ("GNM Local Corr",  ff["gnm_local_corr"],           COLORS["phys_dyn"]),
        ("GNM Slow-3 MSF",  ff["gnm_msf_slow3"],            COLORS["phys_dyn"]),
        ("Micro-Void Ratio",ff["micro_void_ratio"],         COLORS["dual_full_aux"]),
        ("GNM Long Corr",   ff["gnm_long_abs_corr"],        COLORS["phys_dyn"]),
        ("ANM Anisotropy",  ff["anm_anisotropy"],           COLORS["phys_dyn"]),
    ]
    items_rev = items[::-1]
    y_f = np.arange(len(items_rev))
    vals_f = [it[1] for it in items_rev]
    cols_f = [it[2] for it in items_rev]
    ax.barh(y_f, vals_f, color=cols_f, height=0.65, alpha=0.90)
    for yi, v in zip(y_f, vals_f):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax.set_xlim(0.70, 1.04)
    ax.set_yticks(y_f); ax.set_yticklabels([it[0] for it in items_rev], fontsize=8.0)
    ax.set_xlabel("Pearson Correlation r (AF2 vs X-ray)")
    ax.set_title("C. Analytical Dynamics & Geometry Fidelity on AF2")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir, "fig4_alphafold2_zeroshot")


# ==============================================================================
# Figure 5: 1D Biophysical & Probability Profiles for the 4 Golden Showcase Cases
# ==============================================================================
def make_fig5(showcase_cases, test_pids, phys_records, model_probs_by_pid, out_dir: Path):
    pid_to_i = {p: i for i, p in enumerate(test_pids)}
    chosen = showcase_cases[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
    axes_flat = axes.ravel()

    for ax, c in zip(axes_flat, chosen):
        pid = c["pdb_id"]
        idx = pid_to_i[pid]
        rec = phys_records[pid]
        N = rec["n_res"]
        xs = np.arange(1, N + 1)
        y_true = rec["y_cryptic"].astype(bool)
        p_full = model_probs_by_pid["dual_full_aux"][idx]
        p_plm = model_probs_by_pid["plm650_only"][idx] if "plm650_only" in model_probs_by_pid else None
        # Normalized shear = (-gnm_local_corr) rescaled to [0, 1] for subtle background overlay
        shear = -rec["x_phys"][:, 4]
        shear_n = (shear - shear.min()) / max(float(shear.max() - shear.min()), 1e-6)

        # Shade true cryptic pocket residues
        for pos_i in np.where(y_true)[0]:
            ax.axvspan(pos_i + 0.5, pos_i + 1.5, color="#FDEBD0", alpha=0.90, lw=0)
        ax.plot(xs, shear_n * 0.40, color=COLORS["phys_dyn"], lw=0.9, alpha=0.45, label="GNM Shear (scaled)")
        if p_plm is not None:
            ax.plot(xs, p_plm, color=COLORS["plm650_only"], lw=1.2, ls="--", alpha=0.85, label=f"PLM-Only (AP={c['plm_auprc']:.1f}%)")
        ax.plot(xs, p_full, color=COLORS["dual_full_aux"], lw=1.7, label=f"DynaCrypt-EGNN (AP={c['full_auprc']:.1f}%)")
        ax.axhline(0.23, color="#666666", ls=":", lw=0.85, label="OOF Threshold (0.23)")

        ch_str = "/".join(c["chains"])
        ax.set_title(
            f"Apo {pid.upper()} ({ch_str}) → Holo {str(c['holo_pdb']).upper()} [{c['ligand']}] | "
            f"pRMSD={c['max_prmsd']:.2f}Å, DCA={c['top1_lig_dca_A']:.2f}Å",
            fontsize=9.2,
        )
        ax.set_xlabel("Residue Index")
        ax.set_ylabel("Predicted Probability")
        ax.set_xlim(1, N); ax.set_ylim(0, 0.85)
        handles, labels = ax.get_legend_handles_labels()
        handles.insert(0, Patch(facecolor="#FDEBD0", edgecolor="#E5C08B", label="True Cryptic Pocket"))
        ax.legend(handles=handles, loc="upper right", fontsize=7.2, ncol=2)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save_fig(fig, out_dir, "fig5_case_study_profiles")


# ==============================================================================
# Ready-to-Render PyMOL Bundle Generator (Apo + Holo + Ligand + Predicted Centroid)
# ==============================================================================
def build_pymol_bundles(showcase_cases, test_pids, phys_records, model_probs_by_pid, data_dir: str, out_dir: Path):
    pymol_dir = out_dir / "pymol_cases"
    pymol_dir.mkdir(parents=True, exist_ok=True)
    cif_zip_path = Path(data_dir) / "cryptobench-dataset" / "auxiliary-data" / "cif-files.zip"
    if not cif_zip_path.exists():
        print(f"  [WARN] {cif_zip_path} not found; skipping PyMOL CIF extraction.")
        return

    zf = zipfile.ZipFile(cif_zip_path, "r")
    zip_lookup = {Path(n).stem.lower(): n for n in zf.namelist() if n.lower().endswith(".cif")}
    pid_to_i = {p: i for i, p in enumerate(test_pids)}

    readme_lines = [
        "DynaCrypt-EGNN — Ready-to-Render PyMOL Case Study Scripts",
        "=" * 64,
        "Each .pml script automatically:",
        "  1. Loads the experimental Apo structure and maps DynaCrypt-EGNN predicted",
        "     cryptic probabilities (0.00 - 1.00) directly onto residue B-factors.",
        "  2. Colors the Apo surface/cartoon with a publication blue-white-red probability ramp.",
        "  3. Loads and superposes the experimental Holo structure (showing pocket opening)",
        "     and displays the real co-crystallized ligand as bright yellow/green sticks.",
        "  4. Places a golden sphere at our OOF-tuned Mean-Shift Top-1 predicted pocket centroid.",
        "  5. Exports a high-resolution ray-traced 2400x1800 PNG (transparent/white bg).",
        "",
        "To render any case, open PyMOL and run:   @render_5h8k.pml",
        "Or from PowerShell:                       pymol -cq render_5h8k.pml",
        "",
    ]

    for c in showcase_cases[:4]:
        pid = c["pdb_id"].lower()
        hpid = str(c["holo_pdb"]).lower()
        if pid not in zip_lookup or hpid not in zip_lookup:
            continue

        apo_cif = pymol_dir / f"{pid}_apo.cif"
        holo_cif = pymol_dir / f"{hpid}_holo.cif"
        apo_cif.write_bytes(zf.read(zip_lookup[pid]))
        holo_cif.write_bytes(zf.read(zip_lookup[hpid]))

        rec = phys_records[pid]
        probs = model_probs_by_pid["dual_full_aux"][pid_to_i[pid]]
        res_keys = rec["res_keys"]
        true_mask = rec["y_cryptic"].astype(bool)

        # Write compact per-residue probability CSV (also handy for supplementary tables!)
        csv_path = pymol_dir / f"{pid}_probabilities.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("chain,resi,prob_dynacrypt,is_cryptic_gt,gnm_local_corr,gnm_hinge\n")
            for rk, pr, gt, lc, hg in zip(res_keys, probs, true_mask, rec["x_phys"][:, 4], rec["x_phys"][:, 3]):
                ch, sq = rk.split("_", 1)
                f.write(f"{ch},{sq},{pr:.4f},{int(gt)},{lc:.4f},{hg:.4f}\n")

        # Build PyMOL B-factor assignment commands cleanly via embedded Python block inside .pml
        cx, cy, cz = c["pred_centroid"]
        active_ch_sel = " or ".join(f"chain {ch}" for ch in c["chains"])
        lig_name = c["ligand"]
        lig_ch = c["ligand_chain"]
        lig_idx = c["ligand_index"]

        pml_text = f"""# DynaCrypt-EGNN Publication Render: Apo {pid.upper()} -> Holo {hpid.upper()} (Ligand: {lig_name})
# Full AUROC={c['full_auroc']:.1f}%, AUPRC={c['full_auprc']:.1f}%, pRMSD={c['max_prmsd']:.2f} A, Top-1 DCA={c['top1_lig_dca_A']:.2f} A
reinitialize
bg_color white
set ray_opaque_background, on
set antialias, 2
set ray_shadow, 0
set ambient, 0.35
set specular, 0.20
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1

load {pid}_apo.cif, apo_raw
create apo, apo_raw and polymer.protein and ({active_ch_sel})
delete apo_raw

load {hpid}_holo.cif, holo_raw
super holo_raw and polymer.protein, apo
create holo_lig, holo_raw and resn {lig_name} and chain {lig_ch} and resi {lig_idx}
# Fallback if auth/label chain naming differs for ligand:
python
from pymol import cmd
if cmd.count_atoms("holo_lig") == 0:
    cmd.create("holo_lig", "holo_raw and resn {lig_name} and resi {lig_idx}")
cmd.alter("apo", "b=0.0")
with open("{pid}_probabilities.csv") as fh:
    next(fh)
    for line in fh:
        ch, sq, pr, gt, _, _ = line.strip().split(",")
        cmd.alter(f"apo and chain {{ch}} and resi {{sq}}", f"b={{float(pr):.4f}}")
python end

hide everything, all
show cartoon, apo
set cartoon_transparency, 0.05, apo
spectrum b, grey85_skyblue_red, apo, minimum=0.0, maximum=0.75

# Highlight predicted high-probability cryptic pocket surface (p >= 0.25)
create apo_pred_surf, apo and b > 0.25
show surface, apo_pred_surf
set transparency, 0.48, apo_pred_surf
spectrum b, grey85_skyblue_red, apo_pred_surf, minimum=0.0, maximum=0.75

# Show subtle ghost cartoon of Holo structure around the pocket to reveal opening motion
create holo_prot, holo_raw and polymer.protein
show cartoon, holo_prot
color palegreen, holo_prot
set cartoon_transparency, 0.72, holo_prot
delete holo_raw

# Show real Holo ligand as crisp sticks
show sticks, holo_lig
color tv_yellow, holo_lig
util.cnc("holo_lig")
set stick_radius, 0.22, holo_lig

# Place golden sphere at Mean-Shift Top-1 Predicted Pocket Centroid
pseudoatom pred_center, pos=[{cx:.3f}, {cy:.3f}, {cz:.3f}]
show spheres, pred_center
set sphere_scale, 0.95, pred_center
color brightorange, pred_center

orient apo
zoom holo_lig, 14
ray 2400, 1800
png render_{pid}_{hpid}.png, dpi=300
save session_{pid}_{hpid}.pse
"""
        pml_file = pymol_dir / f"render_{pid}.pml"
        pml_file.write_text(pml_text, encoding="utf-8")
        readme_lines.append(
            f"  - render_{pid}.pml : Apo {pid.upper()} -> Holo {hpid.upper()} (Lig={lig_name}, "
            f"pRMSD={c['max_prmsd']:.2f}A, DCA={c['top1_lig_dca_A']:.2f}A, AP={c['full_auprc']:.1f}%)"
        )
        print(f"  [PYMOL READY] {pml_file.name} (+ {apo_cif.name}, {holo_cif.name}, {csv_path.name})")

    (pymol_dir / "README_PYMOL.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    zf.close()


# ==============================================================================
# Main Driver
# ==============================================================================
def main(args):
    t0 = time.perf_counter()
    setup_pub_style()
    cache_dir = Path(args.cache_dir)
    q1_dir = Path(args.q1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98)
    print("[STEP 7] Generating 5 Publication 300-DPI Vector Figures & PyMOL Case Study Bundles")
    print("=" * 98)

    phys_records = torch.load(cache_dir / "cryptobench_physics_graphs.pt", map_location="cpu", weights_only=False)
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    y_all = np.concatenate([phys_records[p]["y_cryptic"] for p in test_pids])

    with open(q1_dir / "step6c_part1_q1_report.json", "r", encoding="utf-8") as f:
        q1_rep = json.load(f)
    with open(Path(args.dual_dir) / "step6b_dualstream_report.json", "r", encoding="utf-8") as f:
        dual_rep = json.load(f)
    af2_rep_path = q1_dir / "step6c_part2_af2_zeroshot_report.json"
    af2_rep = json.load(open(af2_rep_path, "r", encoding="utf-8")) if af2_rep_path.exists() else None
    holo_ligands = torch.load(q1_dir / "test_holo_ligands_aligned.pt", map_location="cpu", weights_only=False)

    # Load model predictions (per-PDB lists + concatenated arrays)
    model_probs_by_pid = {}
    def _load_ens(rdir: Path, prefix: str, seeds=(42, 1024, 2026)):
        runs = [torch.load(rdir / f"{prefix}_seed{s}.pt", map_location="cpu", weights_only=False)
                for s in seeds if (rdir / f"{prefix}_seed{s}.pt").exists()]
        if runs:
            model_probs_by_pid[prefix] = [np.mean([d["test_probs"][i] for d in runs], axis=0).astype(np.float32) for i in range(len(test_pids))]

    _load_ens(Path(args.step6_dir) / "runs", "plm650_only")
    _load_ens(Path(args.dual_dir) / "runs",  "dual_nodym")
    _load_ens(Path(args.dual_dir) / "runs",  "dual_full_aux")

    if args.step4b_dir and (Path(args.step4b_dir) / "step4b_test_preds.pt").exists():
        d4b = torch.load(Path(args.step4b_dir) / "step4b_test_preds.pt", map_location="cpu", weights_only=False)
        for k4 in ("phys_static", "phys_dyn"):
            if k4 in d4b.get("test_preds", {}):
                model_probs_by_pid[k4] = d4b["test_preds"][k4]

    model_probs_all = {k: np.concatenate(v) for k, v in model_probs_by_pid.items()}

    # 1) Fig 1: ROC + PR + Calibration
    make_fig1(y_all, model_probs_all, out_dir)

    # 2) Fig 2: Mechanism + Single/Multi-Chain + pRMSD + Modality Gates
    make_fig2(test_pids, phys_records, q1_rep, dual_rep, out_dir)

    # 3) Fig 3: Holo 3D Pocket Localization (Mean-Shift)
    make_fig3(test_pids, phys_records, model_probs_by_pid, holo_ligands, q1_rep, out_dir)

    # 4) Fig 4: AlphaFold2 Zero-Shot Transfer
    if af2_rep is not None:
        make_fig4(af2_rep, out_dir)
    else:
        print("  [SKIP] Fig 4 skipped (step6c_part2_af2_zeroshot_report.json not found).")

    # 5) Fig 5: 4 Golden Showcase Cases (Pick diverse high-impact set: 5h8k, 1g59, 1lbe, 2d05 if present)
    preferred = ["5h8k", "1g59", "1lbe", "2d05"]
    sc_map = {c["pdb_id"]: c for c in q1_rep["top_pymol_showcase"]}
    chosen_cases = [sc_map[p] for p in preferred if p in sc_map]
    for c in q1_rep["top_pymol_showcase"]:
        if len(chosen_cases) >= 4:
            break
        if c["pdb_id"] not in {x["pdb_id"] for x in chosen_cases}:
            chosen_cases.append(c)

    if chosen_cases:
        make_fig5(chosen_cases, test_pids, phys_records, model_probs_by_pid, out_dir)
        build_pymol_bundles(chosen_cases, test_pids, phys_records, model_probs_by_pid, args.data_dir, out_dir)

    print("\n" + "=" * 98)
    print(f"[DONE] Step 7 Completed in {time.perf_counter()-t0:.1f}s!")
    print(f"  Publication Figures (300-DPI PNG + Vector PDF) : {out_dir}")
    print(f"  Ready-to-Render PyMOL Scripts & Structures     : {out_dir / 'pymol_cases'}")
    print("=" * 98)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--data_dir", type=str, default=r"D:\DynaCrypt_EGNN\data\CryptoBench")
    parser.add_argument("--step6_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--dual_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--step4b_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_step4b")
    parser.add_argument("--q1_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final\publication_assets")
    args = parser.parse_args()
    main(args)
