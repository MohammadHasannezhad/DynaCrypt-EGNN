r"""
DynaCrypt-EGNN — Step 8d: Cryptic vs. Static-Pocket Specificity Audit & Leak-Free OOF Model Selection.

Zero retraining (~5-10 seconds on CPU). Uses the locked 3-seed / 12-checkpoint predictions from
Step 6b, Step 8, and Step 8c across all seven symmetric models to answer two key reviewer checks:
  1. Cryptic vs. Static-Pocket Discrimination:
       Evaluates whether models genuinely distinguish dynamic cryptic pockets (`y_cryptic == 1`)
       from static / non-cryptic binding sites (`y_noncryptic == 1 & y_cryptic == 0`) rather than
       merely acting as generic ligand-binding-site detectors:
         - Pooled Cryptic vs. Static AUROC / AUPRC (all test PDBs with pocket annotations)
         - Strictly within-protein Cryptic vs. Static AUROC (test PDBs containing BOTH cryptic
           and static-only pockets on the same structure!)
         - Mean predicted probability on Cryptic vs. Static-only vs. Background residues
         - Recall on Cryptic vs. False-Positive Rate (FPR) on Static-only pockets at OOF t*
         - 2,000-replicate paired protein-level bootstrap + Holm-Bonferroni across all 7 comparisons
  2. Strict Training-OOF (885 PDBs) Model Selection Audit:
       Computes exact 12-checkpoint ensemble OOF AUROC, AUPRC, MCC, F1, Brier, and ECE across all
       7 models to verify leak-free flagship model selection without inspecting the test set.

Usage (PowerShell / Anaconda Prompt):
    python step8d_cryptic_vs_static_audit.py
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

MODELS_SPEC = [
    ("phys_static_3s",  "Phys Static (0 PLM, 3s/12m)",          "step8"),
    ("phys_dyn_3s",     "Phys + GNM/ANM (0 PLM, 3s/12m)",       "step8"),
    ("plm650_only_3s",  "PLM-Only MLP (650M, 3s/12m)",          "step8"),
    ("dual_nodym",      "(0,0) Dual No-Dyn, No-Aux (3s/12m)",   "dual"),
    ("dual_nodym_aux",  "(0,1) Dual No-Dyn + Aux (3s/12m)",     "step8"),
    ("dual_full_noaux", "(1,0) Dual Full-Dyn, No-Aux (3s/12m)", "step8"),
    ("dual_full_aux",   "(1,1) DynaCrypt-EGNN Dual (3s/12m)",   "dual"),
]

PLANNED_PAIRS = [
    ("dual_full_aux",   "plm650_only_3s",  "(1,1) Dual vs PLM-Only (12m)"),
    ("dual_full_noaux", "dual_nodym",      "Pure Dyn (No-Aux): (1,0)-(0,0)"),
    ("dual_full_aux",   "dual_nodym_aux",  "Pure Dyn (+Aux): (1,1)-(0,1)"),
    ("dual_nodym_aux",  "dual_nodym",      "Pure Aux (No-Dyn): (0,1)-(0,0)"),
    ("dual_full_aux",   "dual_full_noaux", "Pure Aux (+Dyn): (1,1)-(1,0)"),
    ("dual_full_aux",   "dual_nodym",      "Combined: (1,1)-(0,0)"),
    ("phys_dyn_3s",     "phys_static_3s",  "0-PLM Dyn: Phys+Dyn vs Stat."),
]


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


def holm_bonferroni(pvals: list) -> list:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, pvals[idx] * (m - rank))
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def load_3seed_ens(run_dir: Path, prefix: str, seeds=(42, 1024, 2026)):
    runs = []
    for s in seeds:
        f = run_dir / f"{prefix}_seed{s}.pt"
        if f.exists():
            runs.append(torch.load(f, map_location="cpu", weights_only=False))
    assert len(runs) == len(seeds), f"Expected {len(seeds)} seeds for {prefix} in {run_dir}, found {len(runs)}"
    n_oof = len(runs[0]["oof_probs"])
    n_te = len(runs[0]["test_probs"])
    oof_p = [np.mean([r["oof_probs"][i] for r in runs], axis=0).astype(np.float32) for i in range(n_oof)]
    te_p = [np.mean([r["test_probs"][i] for r in runs], axis=0).astype(np.float32) for i in range(n_te)]
    return oof_p, te_p, runs[0]["n_params"]


def _build_pocket_bootstrap_stats(yc_list, ys_list, p_list, thresh: float, n_bins: int = 8000):
    """
    Sufficient statistics per protein for Cryptic (yc==1) vs Static-only (ys==1 & yc==0)
    pooled AUROC, AUPRC, Static FPR, Cryptic TPR, and mean probabilities.
    """
    n_prot = len(yc_list)
    pos_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    neg_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    # [n_crypt, tp_crypt, sum_p_crypt, n_stat, fp_stat, sum_p_stat]
    counts = np.zeros((n_prot, 6), dtype=np.float64)
    for i, (yc_raw, ys_raw, yp_raw) in enumerate(zip(yc_list, ys_list, p_list)):
        yc = yc_raw.astype(bool)
        ys = ys_raw.astype(bool) & (~yc)
        yp = np.clip(yp_raw.astype(np.float64), 1e-7, 1.0 - 1e-7)
        b = np.clip((n_bins - 1) - np.floor(yp * n_bins).astype(np.int32), 0, n_bins - 1)
        if np.any(yc):
            pos_h[i] = np.bincount(b[yc], minlength=n_bins)
            counts[i, 0] = np.sum(yc)
            counts[i, 1] = np.sum(yp[yc] >= thresh)
            counts[i, 2] = np.sum(yp[yc])
        if np.any(ys):
            neg_h[i] = np.bincount(b[ys], minlength=n_bins)
            counts[i, 3] = np.sum(ys)
            counts[i, 4] = np.sum(yp[ys] >= thresh)
            counts[i, 5] = np.sum(yp[ys])
    return pos_h, neg_h, counts


def _eval_pocket_bootstrap(W: np.ndarray, stats):
    pos_h, neg_h, counts = stats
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
    C = W @ counts
    tpr_crypt = (C[:, 1] / np.maximum(C[:, 0], 1.0)) * 100.0
    fpr_stat = (C[:, 4] / np.maximum(C[:, 3], 1.0)) * 100.0
    p_ratio = (C[:, 2] / np.maximum(C[:, 0], 1.0)) / np.maximum(C[:, 5] / np.maximum(C[:, 3], 1.0), 1e-8)
    return {
        "auroc_cs": auroc,
        "auprc_cs": auprc,
        "tpr_crypt": tpr_crypt,
        "fpr_stat": fpr_stat,
        "prob_ratio": p_ratio,
    }


def main(args):
    t0 = time.perf_counter()
    cache_path = Path(args.cache_dir)
    step8_runs = Path(args.step8_dir) / "runs"
    dual_runs = Path(args.dual_dir) / "runs"

    phys_records = torch.load(cache_path / "cryptobench_physics_graphs.pt", map_location="cpu", weights_only=False)
    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    oof_pids = [p for f in train_folds for p in fold_to_pids[f]]
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])

    oof_yc = [phys_records[p]["y_cryptic"] for p in oof_pids]
    te_yc = [phys_records[p]["y_cryptic"] for p in test_pids]
    te_ys = [phys_records[p]["y_noncryptic"] for p in test_pids]

    yc_all = np.concatenate(te_yc).astype(bool)
    ys_only_all = np.concatenate(te_ys).astype(bool) & (~yc_all)
    bg_all = (~yc_all) & (~ys_only_all)

    # Identify test PDBs containing BOTH cryptic AND static-only pocket residues
    both_idx = [
        i for i in range(len(test_pids))
        if np.any(te_yc[i].astype(bool)) and np.any(te_ys[i].astype(bool) & (~te_yc[i].astype(bool)))
    ]
    n_pdbs_with_static = sum(1 for i in range(len(test_pids)) if np.any(te_ys[i].astype(bool) & (~te_yc[i].astype(bool))))

    print("=" * 124)
    print("[STEP 8d] Cryptic vs. Static-Pocket Specificity Audit + Strict Training-OOF Model Selection")
    print(
        f"  CB-full test residues ({len(yc_all):,d}): "
        f"Cryptic={int(yc_all.sum()):,d} ({yc_all.mean()*100:.2f}%) | "
        f"Static-Only={int(ys_only_all.sum()):,d} ({ys_only_all.mean()*100:.2f}%) | "
        f"Background={int(bg_all.sum()):,d}"
    )
    print(f"  Test PDBs with static-only pockets: {n_pdbs_with_static}/{len(test_pids)} | PDBs with BOTH cryptic & static-only: {len(both_idx)}")
    print("=" * 124)

    # Load all 7 symmetric 12-checkpoint ensembles
    models = {}
    oof_summary = {}
    cs_summary = {}
    per_prot_both_auroc = {}

    y_oof_all = np.concatenate(oof_yc)

    for key, label, src in MODELS_SPEC:
        rdir = step8_runs if src == "step8" else dual_runs
        oof_p, te_p, n_params = load_3seed_ens(rdir, key, seeds=tuple(args.seeds))
        p_oof_all = np.concatenate(oof_p)
        t_opt, oof_f1, oof_mcc = find_best_threshold_mcc(y_oof_all, p_oof_all)
        oof_auc = fast_auroc(y_oof_all, p_oof_all) * 100.0
        oof_ap = fast_auprc(y_oof_all, p_oof_all) * 100.0
        oof_brier, oof_ece = compute_brier_ece(y_oof_all, p_oof_all)
        oof_prot_ap = [fast_auprc(y, p) * 100.0 for y, p in zip(oof_yc, oof_p) if int(y.sum()) > 0]

        oof_summary[key] = {
            "label": label, "n_params": n_params, "thresh": round(t_opt, 3),
            "auroc": round(oof_auc, 3), "auprc": round(oof_ap, 3),
            "prot_ap": round(float(np.mean(oof_prot_ap)), 3),
            "mcc": round(oof_mcc, 4), "f1": round(oof_f1, 4),
            "brier": round(oof_brier, 5), "ece": round(oof_ece, 5),
        }

        # Cryptic vs Static-only on Test
        p_te_all = np.concatenate(te_p)
        pocket_mask = yc_all | ys_only_all
        y_cs = yc_all[pocket_mask].astype(np.int64)
        p_cs = p_te_all[pocket_mask]

        auc_cs_pool = fast_auroc(y_cs, p_cs) * 100.0
        ap_cs_pool = fast_auprc(y_cs, p_cs) * 100.0

        # Within-protein Cryptic vs Static-only AUROC on PDBs having BOTH
        both_aucs = []
        y_both_list, p_both_list = [], []
        for idx in both_idx:
            yc_i = te_yc[idx].astype(bool)
            ys_i = te_ys[idx].astype(bool) & (~yc_i)
            pm_i = yc_i | ys_i
            both_aucs.append(fast_auroc(yc_i[pm_i].astype(np.int64), te_p[idx][pm_i]) * 100.0)
            y_both_list.append(yc_i[pm_i].astype(np.int64))
            p_both_list.append(te_p[idx][pm_i])
        auc_cs_both_pool = fast_auroc(np.concatenate(y_both_list), np.concatenate(p_both_list)) * 100.0 if both_idx else float("nan")
        per_prot_both_auroc[key] = np.array(both_aucs, dtype=np.float64)

        mean_p_crypt = float(np.mean(p_te_all[yc_all]))
        mean_p_stat = float(np.mean(p_te_all[ys_only_all]))
        mean_p_bg = float(np.mean(p_te_all[bg_all]))
        tpr_crypt = float(np.mean(p_te_all[yc_all] >= t_opt) * 100.0)
        fpr_stat = float(np.mean(p_te_all[ys_only_all] >= t_opt) * 100.0)
        fpr_bg = float(np.mean(p_te_all[bg_all] >= t_opt) * 100.0)

        cs_summary[key] = {
            "label": label, "thresh": round(t_opt, 3),
            "auroc_cs_pool": round(auc_cs_pool, 3),
            "auprc_cs_pool": round(ap_cs_pool, 3),
            "auroc_cs_both_pool": round(auc_cs_both_pool, 3),
            "auroc_cs_within_prot_mean": round(float(np.mean(both_aucs)), 3) if both_aucs else float("nan"),
            "mean_p_cryptic": round(mean_p_crypt, 4),
            "mean_p_static": round(mean_p_stat, 4),
            "mean_p_bg": round(mean_p_bg, 4),
            "prob_ratio_crypt_over_stat": round(mean_p_crypt / max(mean_p_stat, 1e-8), 3),
            "tpr_cryptic_pct": round(tpr_crypt, 2),
            "fpr_static_pct": round(fpr_stat, 2),
            "fpr_bg_pct": round(fpr_bg, 2),
        }
        models[key] = {"te_p": te_p, "thresh": t_opt}

    # Print OOF Model Selection Table
    print("\n[1] STRICT TRAINING-OOF MODEL SELECTION AUDIT (885 Training PDBs, Zero Test Peeking)")
    print(f"  {'Model Variant (All 3s/12m)':40s} | {'t*':>4s} | {'OOF AUC':>7s} | {'OOF AP':>7s} | {'ProtAP':>7s} | {'MCC':>6s} | {'F1':>6s} | {'Brier':>7s} | {'ECE':>7s}")
    print("  " + "-" * 116)
    for key, _, _ in MODELS_SPEC:
        o = oof_summary[key]
        print(
            f"  {o['label'][:40]:40s} | {o['thresh']:4.2f} | {o['auroc']:6.2f}% | {o['auprc']:6.2f}% | "
            f"{o['prot_ap']:6.2f}% | {o['mcc']:6.4f} | {o['f1']:6.4f} | {o['brier']:7.5f} | {o['ece']:7.5f}"
        )

    # Print Cryptic vs Static-Only Specificity Table
    print(f"\n[2] CRYPTIC ({int(yc_all.sum()):,d} res) vs. STATIC-ONLY POCKET ({int(ys_only_all.sum()):,d} res) SPECIFICITY ON TEST")
    print(
        f"  {'Model Variant (All 3s/12m)':38s} | {'C-vs-S AUC':>10s} | {'Within-Prot':>11s} | "
        f"{'Mean P (C/S/BG)':>21s} | {'C/S Ratio':>9s} | {'TPR_C':>6s} | {'FPR_S':>6s} | {'FPR_BG':>6s}"
    )
    print("  " + "-" * 124)
    for key, _, _ in MODELS_SPEC:
        c = cs_summary[key]
        print(
            f"  {c['label'][:38]:38s} | {c['auroc_cs_pool']:9.2f}% | {c['auroc_cs_within_prot_mean']:10.2f}% | "
            f"{c['mean_p_cryptic']:.3f} / {c['mean_p_static']:.3f} / {c['mean_p_bg']:.3f} | "
            f"{c['prob_ratio_crypt_over_stat']:8.2f}x | {c['tpr_cryptic_pct']:5.1f}% | {c['fpr_static_pct']:5.1f}% | {c['fpr_bg_pct']:5.1f}%"
        )

    # 2,000-rep Paired Protein-Level Bootstrap + Holm-Bonferroni on Cryptic vs Static-only
    n_test = len(test_pids)
    rng_b = np.random.default_rng(2026)
    b_idx = rng_b.integers(0, n_test, size=(args.n_boot, n_test))
    W = np.zeros((args.n_boot, n_test), dtype=np.float64)
    for b in range(args.n_boot):
        W[b] = np.bincount(b_idx[b], minlength=n_test)

    # Also bootstrap within-protein AUROC across `both_idx`
    n_both = len(both_idx)
    rng_w = np.random.default_rng(2026)
    b_both = rng_w.integers(0, n_both, size=(args.n_boot, n_both)) if n_both > 0 else None

    dists = {}
    abs_ci = {}
    for key, _, _ in MODELS_SPEC:
        st = _build_pocket_bootstrap_stats(te_yc, te_ys, models[key]["te_p"], models[key]["thresh"])
        d = _eval_pocket_bootstrap(W, st)
        if n_both > 0:
            d["within_prot_auc"] = np.mean(per_prot_both_auroc[key][b_both], axis=1)
        dists[key] = d
        abs_ci[key] = {}
        for mk, pt, dg in [
            ("auroc_cs", cs_summary[key]["auroc_cs_pool"], 2),
            ("auprc_cs", cs_summary[key]["auprc_cs_pool"], 2),
            ("within_prot_auc", cs_summary[key]["auroc_cs_within_prot_mean"], 2),
            ("fpr_stat", cs_summary[key]["fpr_static_pct"], 2),
            ("prob_ratio", cs_summary[key]["prob_ratio_crypt_over_stat"], 2),
        ]:
            if mk in d:
                lo, hi = np.percentile(d[mk], [2.5, 97.5])
                abs_ci[key][mk] = {"point": round(pt, dg), "ci95_lo": round(float(lo), dg), "ci95_hi": round(float(hi), dg)}

    paired_out = {}
    pkeys = []
    metric_cfg = [
        ("auroc_cs", "auroc_cs_pool", 2),
        ("within_prot_auc", "auroc_cs_within_prot_mean", 2),
        ("fpr_stat", "fpr_static_pct", 2),
        ("prob_ratio", "prob_ratio_crypt_over_stat", 2),
    ]
    for a, b, desc in PLANNED_PAIRS:
        pk = f"{a}_vs_{b}"
        pkeys.append(pk)
        paired_out[pk] = {"description": desc}
        for mk, pt_k, dg in metric_cfg:
            if mk not in dists[a]:
                continue
            diff = dists[a][mk] - dists[b][mk]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_pos = float(np.mean(diff >= 0.0))
            p_neg = float(np.mean(diff <= 0.0))
            p_two = min(1.0, 2.0 * min(p_pos, p_neg))
            paired_out[pk][mk] = {
                "delta_point": round(float(cs_summary[a][pt_k] - cs_summary[b][pt_k]), dg),
                "ci95_lo": round(float(lo), dg),
                "ci95_hi": round(float(hi), dg),
                "p_boot_2sided": round(p_two, 4),
            }

    for mk, _, _ in metric_cfg:
        if mk not in paired_out[pkeys[0]]:
            continue
        adj = holm_bonferroni([paired_out[pk][mk]["p_boot_2sided"] for pk in pkeys])
        for pk, ap in zip(pkeys, adj):
            paired_out[pk][mk]["p_holm"] = round(ap, 4)

    print(f"\n[3] PAIRED BOOTSTRAP (B={args.n_boot:,d}) + HOLM — CRYPTIC vs. STATIC-ONLY DISCRIMINATION")
    for pk in pkeys:
        c = paired_out[pk]
        a1 = c["auroc_cs"]
        a2 = c["within_prot_auc"]
        fs = c["fpr_stat"]
        print(
            f"  {c['description']:34s} | "
            f"dPoolAUC={a1['delta_point']:+5.2f}% [{a1['ci95_lo']:+5.2f},{a1['ci95_hi']:+5.2f}] (p={a1['p_boot_2sided']:.3f}/pH={a1['p_holm']:.3f}) | "
            f"dWithinAUC={a2['delta_point']:+5.2f}% (p={a2['p_boot_2sided']:.3f}/pH={a2['p_holm']:.3f}) | "
            f"dFPR_S={fs['delta_point']:+5.2f}% (p={fs['p_boot_2sided']:.3f}/pH={fs['p_holm']:.3f})"
        )

    rep = {
        "cohort_stats": {
            "n_test_pdbs": len(test_pids),
            "n_pdbs_with_static_only": n_pdbs_with_static,
            "n_pdbs_with_both_cryptic_and_static": len(both_idx),
            "n_cryptic_res": int(yc_all.sum()),
            "n_static_only_res": int(ys_only_all.sum()),
            "n_background_res": int(bg_all.sum()),
        },
        "oof_model_selection_885_pdbs": oof_summary,
        "cryptic_vs_static_test": cs_summary,
        "cryptic_vs_static_95ci": abs_ci,
        "cryptic_vs_static_paired_holm": paired_out,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_file = Path(args.step8_dir) / "step8d_cryptic_vs_static_and_oof_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n[DONE] Saved report -> {out_file} ({rep['runtime_sec']} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--step8_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_step8_revision")
    parser.add_argument("--dual_dir",  type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--seeds",     type=int, nargs="+", default=[42, 1024, 2026])
    parser.add_argument("--n_boot",    type=int, default=2000)
    args = parser.parse_args()
    main(args)
