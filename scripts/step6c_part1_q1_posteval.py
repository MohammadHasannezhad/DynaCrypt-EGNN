r"""
DynaCrypt-EGNN — Step 6c (Part 1): Final Q1 Post-Evaluation Suite (Zero Retraining, < 2 min)
  1. Probability-Weighted Mean-Shift 3D Pocket Clustering (strictly OOF-tuned, zero test leakage)
     evaluated against real Kabsch-aligned Holo ligands (Top-1/Top-3 DCA <= 4A, DCC <= 4A/6A).
  2. 2,000-Replicate Paired Protein-Level Bootstrap 95% CIs & two-sided p-values across
     AUROC, AUPRC, MCC, F1, Brier, and ECE.
  3. Complete Literature-Aligned Regime Breakdown:
       - CB-full (222 PDBs)
       - CB-single-chain (184 PDBs — directly comparable to CB-PM / P2Rank / ACF / Seq2Pocket)
       - CB-multi-chain (38 PDBs)
       - pRMSD opening regimes (<= 3.0 A, > 3.0 A, > 4.0 A)
       - Cryptic vs Static Non-Cryptic & Flexible-Loop Trap
  4. Exports curated Top-15 PyMOL Case Study metadata (with real Holo PDB + Ligand + DCA).

Usage:
    python step6c_part1_q1_posteval.py ^
      --cache_dir "D:\DynaCrypt_EGNN\cache" ^
      --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" ^
      --step6_dir "D:\DynaCrypt_EGNN\results_650m_final" ^
      --dual_dir "D:\DynaCrypt_EGNN\results_650m_dual" ^
      --step4b_dir "D:\DynaCrypt_EGNN\results_step4b" ^
      --out_dir "D:\DynaCrypt_EGNN\results_q1_final"
"""

import argparse
import json
import math
import os
import shlex
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon


# ==============================================================================
# 1. Exact Metrics & Fast 2,000-Replicate Paired Protein-Level Bootstrap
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
        "auroc_pool": round(auc_p * 100, 3),
        "auprc_pool": round(ap_p * 100, 3),
        "auroc_prot_mean": round(float(np.mean(per_auc)) * 100, 3) if per_auc else float("nan"),
        "auprc_prot_mean": round(float(np.mean(per_ap)) * 100, 3) if per_ap else float("nan"),
        "mcc": round(mcc, 4),
        "f1": round(f1, 4),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "thresh": round(float(thresh), 4),
    }


def _build_bootstrap_sufficient_stats(y_list, p_list, thresh: float, n_bins: int = 8000):
    """Pre-aggregate per-protein histograms & confusion counts for exact ultra-fast bootstrap."""
    n_prot = len(y_list)
    pos_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    neg_h = np.zeros((n_prot, n_bins), dtype=np.float64)
    # Confusion & Brier: [TP, FP, FN, TN, sum_sq_err, n_res]
    conf = np.zeros((n_prot, 6), dtype=np.float64)
    # ECE 10-bin sufficient stats: [cnt, sum_y, sum_p] per bin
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
    """Evaluate all B bootstrap replicates simultaneously using BLAS matrix multiplications."""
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


def paired_bootstrap_compare(dist_a: dict, dist_b: dict):
    out = {}
    for k, digits in [("auroc", 3), ("auprc", 3), ("mcc", 4), ("f1", 4), ("brier", 5), ("ece", 5)]:
        d = dist_a[k] - dist_b[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # Two-sided bootstrap p-value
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
# 2. Exact Kabsch Holo->Apo Superposition & Real Holo Ligand Extraction
# ==============================================================================
def _split_cif_line(line: str):
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def _kabsch_transform(P: np.ndarray, Q: np.ndarray):
    c_p, c_q = P.mean(axis=0), Q.mean(axis=0)
    H = (P - c_p).T @ (Q - c_q)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = c_q - c_p @ R.T
    return R, t


def _parse_holo_ca_and_ligand(cif_text: str, holo_chains: set, lig_chain: str, lig_seq: str, lig_comp: str):
    lines = cif_text.splitlines()
    n_lines = len(lines)
    i = 0
    col_map = {}
    while i < n_lines:
        s = lines[i].strip()
        if s == "loop_":
            j = i + 1
            cols = []
            while j < n_lines and lines[j].lstrip().startswith("_"):
                cols.append(lines[j].strip().split()[0])
                j += 1
            if cols and cols[0].startswith("_atom_site."):
                for idx, c in enumerate(cols):
                    col_map[c] = idx
                i = j
                break
            i = j
        else:
            i += 1
    if not col_map:
        return {}, np.zeros((0, 3), dtype=np.float64)

    idx_atom = col_map.get("_atom_site.label_atom_id", col_map.get("_atom_site.auth_atom_id"))
    idx_alt = col_map.get("_atom_site.label_alt_id")
    idx_comp = col_map.get("_atom_site.auth_comp_id", col_map.get("_atom_site.label_comp_id"))
    idx_chain = col_map.get("_atom_site.auth_asym_id", col_map.get("_atom_site.label_asym_id"))
    idx_seq = col_map.get("_atom_site.auth_seq_id", col_map.get("_atom_site.label_seq_id"))
    idx_ins = col_map.get("_atom_site.pdbx_PDB_ins_code")
    idx_x = col_map.get("_atom_site.Cartn_x")
    idx_y = col_map.get("_atom_site.Cartn_y")
    idx_z = col_map.get("_atom_site.Cartn_z")
    idx_sym = col_map.get("_atom_site.type_symbol")
    idx_model = col_map.get("_atom_site.pdbx_PDB_model_num")
    if None in (idx_atom, idx_comp, idx_chain, idx_seq, idx_x, idx_y, idx_z):
        return {}, np.zeros((0, 3), dtype=np.float64)

    max_needed = max(x for x in [idx_atom, idx_alt, idx_comp, idx_chain, idx_seq, idx_ins, idx_x, idx_y, idx_z, idx_sym, idx_model] if x is not None)
    ca_map, lig_atoms, lig_fb = {}, [], []
    first_model = None
    lig_comp_u = str(lig_comp).upper().strip()
    lig_seq_s = str(lig_seq).strip()
    lig_chain_s = str(lig_chain).strip()

    while i < n_lines:
        s = lines[i].strip()
        i += 1
        if not s:
            continue
        if s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
            break
        toks = _split_cif_line(s)
        if len(toks) <= max_needed:
            continue
        if idx_model is not None:
            m = toks[idx_model]
            if first_model is None:
                first_model = m
            elif m != first_model:
                continue
        alt = toks[idx_alt] if idx_alt is not None else "."
        if alt not in (".", "?", "A", "1"):
            continue
        if idx_sym is not None and toks[idx_sym].upper() in ("H", "D"):
            continue

        ch, seq, comp = toks[idx_chain], toks[idx_seq], toks[idx_comp].upper()
        atom = toks[idx_atom].strip("\"'")
        ins = toks[idx_ins] if idx_ins is not None else ""
        if ins in (".", "?"):
            ins = ""

        if atom == "CA" and (not holo_chains or ch in holo_chains):
            k_ex = f"{ch}_{seq}{ins}"
            if k_ex not in ca_map:
                try:
                    ca_map[k_ex] = np.array([float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])], dtype=np.float64)
                except ValueError:
                    pass
        if comp == lig_comp_u and not atom.startswith("H"):
            try:
                xyz = [float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])]
                if ch == lig_chain_s and seq == lig_seq_s:
                    lig_atoms.append(xyz)
                elif seq == lig_seq_s:
                    lig_fb.append(xyz)
            except ValueError:
                pass
    chosen = lig_atoms if lig_atoms else lig_fb
    return ca_map, (np.array(chosen, dtype=np.float64) if chosen else np.zeros((0, 3), dtype=np.float64))


def extract_test_holo_ligands_in_apo_frame(data_dir: str, test_pids: list, phys_records: dict):
    root = Path(data_dir)
    ds_path = root / "cryptobench-dataset" / "dataset.json"
    cif_zip_path = root / "cryptobench-dataset" / "auxiliary-data" / "cif-files.zip"
    if not ds_path.exists() or not cif_zip_path.exists():
        print("  [WARN] dataset.json / cif-files.zip not found; skipping Holo ligand alignment.")
        return {}

    t0 = time.perf_counter()
    with open(ds_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    ds_low = {k.lower(): v for k, v in dataset.items()}

    zf = zipfile.ZipFile(cif_zip_path, "r")
    zip_lookup = {Path(n).stem.lower(): n for n in zf.namelist() if n.lower().endswith(".cif")}

    holo_ligands = {}
    rmsd_list = []
    n_total_ligs = 0

    for pid in test_pids:
        recs = ds_low.get(pid.lower(), [])
        if not recs:
            continue
        prec = phys_records[pid]
        apo_ca_map = {k: prec["ca_coords"][i].astype(np.float64) for i, k in enumerate(prec["res_keys"])}
        apo_ch_int = {}
        for k, xyz in apo_ca_map.items():
            if "_" in k:
                ch, sq = k.split("_", 1)
                try:
                    apo_ch_int[(ch, int(sq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")))] = xyz
                except ValueError:
                    pass

        recs_sorted = sorted(recs, key=lambda r: (not bool(r.get("is_main_holo_structure", False))))
        lig_list, seen = [], set()

        for hrec in recs_sorted:
            h_pid = str(hrec.get("holo_pdb_id", "")).lower()
            lig_name = str(hrec.get("ligand", ""))
            lig_idx = str(hrec.get("ligand_index", ""))
            lig_ch = str(hrec.get("ligand_chain", ""))
            lkey = (h_pid, lig_ch, lig_idx, lig_name)
            if lkey in seen:
                continue
            seen.add(lkey)
            cif_mem = zip_lookup.get(h_pid)
            if cif_mem is None:
                continue

            h_chains = set(c.strip() for c in str(hrec.get("holo_chain", "")).split("-") if c.strip())
            a_chains = [c.strip() for c in str(hrec.get("apo_chain", "")).split("-") if c.strip()]
            h_chains_ord = [c.strip() for c in str(hrec.get("holo_chain", "")).split("-") if c.strip()]
            cif_text = zf.read(cif_mem).decode("utf-8", errors="replace")
            holo_ca_map, lig_atoms = _parse_holo_ca_and_ligand(cif_text, h_chains, lig_ch, lig_idx, lig_name)
            if len(lig_atoms) == 0 or len(holo_ca_map) < 10:
                continue

            apo_sel = hrec.get("apo_pocket_selection", [])
            holo_sel = hrec.get("holo_pocket_selection", [])
            pocket_set_apo = set(apo_sel)
            chain_offsets = {}
            if len(apo_sel) == len(holo_sel):
                votes = {}
                for ak, hk in zip(apo_sel, holo_sel):
                    if "_" in ak and "_" in hk:
                        ac, asq = ak.split("_", 1)
                        hc, hsq = hk.split("_", 1)
                        try:
                            ai = int(asq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
                            hi = int(hsq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
                            votes.setdefault((ac, hc), []).append(hi - ai)
                        except ValueError:
                            pass
                for (ac, hc), diffs in votes.items():
                    chain_offsets[(ac, hc)] = int(round(float(np.median(diffs))))
            if not chain_offsets and len(a_chains) == len(h_chains_ord):
                for ac, hc in zip(a_chains, h_chains_ord):
                    chain_offsets[(ac, hc)] = 0

            holo_ch_int = {}
            for k, xyz in holo_ca_map.items():
                if "_" in k:
                    ch, sq = k.split("_", 1)
                    try:
                        holo_ch_int[(ch, int(sq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")))] = xyz
                    except ValueError:
                        pass

            P_body, Q_body = [], []
            for (ac, hc), off in chain_offsets.items():
                for (c_a, s_a), xyz_a in apo_ch_int.items():
                    if c_a != ac or f"{ac}_{s_a}" in pocket_set_apo:
                        continue
                    xyz_h = holo_ch_int.get((hc, s_a + off))
                    if xyz_h is not None:
                        P_body.append(xyz_h)
                        Q_body.append(xyz_a)
            if len(P_body) < 15 and len(apo_sel) == len(holo_sel):
                for ak, hk in zip(apo_sel, holo_sel):
                    if ak in apo_ca_map and hk in holo_ca_map:
                        P_body.append(holo_ca_map[hk])
                        Q_body.append(apo_ca_map[ak])
            if len(P_body) < 4:
                continue

            P_arr, Q_arr = np.stack(P_body), np.stack(Q_body)
            R, t = _kabsch_transform(P_arr, Q_arr)
            err = np.linalg.norm((P_arr @ R.T + t) - Q_arr, axis=1)
            inliers = err <= max(2.5, float(np.percentile(err, 75)))
            if int(inliers.sum()) >= 10:
                R, t = _kabsch_transform(P_arr[inliers], Q_arr[inliers])
                rmsd = float(np.sqrt(np.mean(np.sum(((P_arr[inliers] @ R.T + t) - Q_arr[inliers]) ** 2, axis=1))))
            else:
                rmsd = float(np.sqrt(np.mean(err ** 2)))

            lig_in_apo = (lig_atoms @ R.T + t).astype(np.float32)
            lig_list.append({
                "holo_pdb": h_pid,
                "holo_chain": str(hrec.get("holo_chain", "")),
                "apo_chain": str(hrec.get("apo_chain", "")),
                "ligand": lig_name,
                "ligand_chain": lig_ch,
                "ligand_index": lig_idx,
                "is_main": bool(hrec.get("is_main_holo_structure", False)),
                "atoms": lig_in_apo,
                "centroid": lig_in_apo.mean(axis=0).astype(np.float32),
                "body_rmsd": round(rmsd, 3),
            })
            rmsd_list.append(rmsd)
            n_total_ligs += 1
            if len(lig_list) >= 5:
                break

        if lig_list:
            holo_ligands[pid] = lig_list

    zf.close()
    print(
        f"  [HOLO ALIGNMENT OK] {len(holo_ligands)}/{len(test_pids)} test PDBs aligned "
        f"({n_total_ligs} Holo ligands, median body RMSD={np.median(rmsd_list):.2f} A) in {time.perf_counter()-t0:.1f}s."
    )
    return holo_ligands


# ==============================================================================
# 3. Probability-Weighted Mean-Shift 3D Pocket Clustering (OOF-Tuned!)
# ==============================================================================
def _connected_components_3d(coords: np.ndarray, radius: float = 8.0) -> list:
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


def extract_pockets_meanshift_3d(
    ca_coords: np.ndarray,
    probs: np.ndarray,
    bandwidth: float = 6.5,
    gamma: float = 2.0,
    p_min: float = 0.12,
    merge_radius: float = 5.0,
    max_iter: int = 20,
    top_seeds: int = 25,
):
    """
    Smooth, threshold-robust Probability-Weighted Gaussian Mean-Shift 3D Pocket Finder:
      - Eliminates brittle hard-threshold connected-component splits/merges.
      - Modes naturally converge toward the concave cavity center surrounded by high-prob walls.
      - Ranks candidate pockets by integrated Gaussian probability density.
    """
    ca = ca_coords.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    cand = np.where(p >= p_min)[0]
    if len(cand) < 5:
        cand = np.argsort(-p)[: min(12, len(p))]

    X_c = ca[cand]
    w_c = p[cand] ** gamma
    inv_2h2 = 1.0 / (2.0 * bandwidth * bandwidth)

    # Start mode seekers at the top-ranked candidate residues
    seed_local = np.argsort(-p[cand])[: min(top_seeds, len(cand))]
    modes = X_c[seed_local].copy()  # [M, 3]

    for _ in range(max_iter):
        diff = modes[:, None, :] - X_c[None, :, :]          # [M, C, 3]
        dist2 = np.sum(diff * diff, axis=-1)                # [M, C]
        K = np.exp(-dist2 * inv_2h2) * w_c[None, :]         # [M, C]
        denom = np.maximum(np.sum(K, axis=1, keepdims=True), 1e-12)
        new_modes = (K @ X_c) / denom
        shift = float(np.max(np.linalg.norm(new_modes - modes, axis=1)))
        modes = new_modes
        if shift < 0.08:
            break

    # Score every converged mode by continuous Gaussian-integrated probability density over ALL residues
    D2_all = cdist(modes, ca, metric="sqeuclidean")
    p_all_g = p ** gamma
    densities = np.exp(-D2_all * inv_2h2) @ p_all_g  # [M]

    # Greedy NMS merging of modes within merge_radius A
    order = np.argsort(-densities)
    kept = []
    for idx in order:
        c = modes[idx]
        if any(np.linalg.norm(c - k["centroid"]) <= merge_radius for k in kept):
            continue
        # Assign pocket member residues within 1.25 * bandwidth & prob >= p_min
        d_res = np.linalg.norm(ca - c[None, :], axis=1)
        members = np.where((d_res <= bandwidth * 1.35) & (p >= p_min))[0]
        if len(members) < 3:
            members = np.argsort(d_res)[: min(8, len(p))]
        kept.append({
            "centroid": c.astype(np.float32),
            "score": float(densities[idx]),
            "res_idx": members,
            "size": int(len(members)),
        })
        if len(kept) >= 5:
            break
    return kept


def tune_meanshift_strictly_on_oof(oof_pids, phys_records, oof_probs):
    """
    Tune (bandwidth, gamma, p_min) strictly on the 885 OOF training-fold Apo proteins
    by maximizing Apo pocket-centroid localization (Top-1 DCC<=4A + 0.5*Top-3 DCC<=4A).
    ZERO access to the 222 test PDBs or Holo ligands!
    """
    # Precompute ground-truth Apo pocket centroids for OOF proteins once
    gt_oof = {}
    for pid in oof_pids:
        rec = phys_records[pid]
        ca = rec["ca_coords"]
        ti = np.where(rec["y_cryptic"].astype(bool))[0]
        if len(ti) == 0:
            continue
        comps = _connected_components_3d(ca[ti], radius=10.0)
        gt_oof[pid] = np.stack([ca[ti[c]].mean(axis=0) for c in comps], axis=0)

    best_cfg = (6.5, 2.0, 0.12)
    best_obj = -1.0
    grid = [
        (bw, gm, pm)
        for bw in (5.5, 6.5, 7.5, 8.5)
        for gm in (1.5, 2.0, 2.5)
        for pm in (0.10, 0.15, 0.20)
    ]
    for bw, gm, pm in grid:
        t1 = t3 = n_ev = 0
        for pid, pr in zip(oof_pids, oof_probs):
            gt_c = gt_oof.get(pid)
            if gt_c is None:
                continue
            n_ev += 1
            pks = extract_pockets_meanshift_3d(phys_records[pid]["ca_coords"], pr, bandwidth=bw, gamma=gm, p_min=pm)
            d1 = float(np.min(cdist(pks[0]["centroid"][None, :], gt_c)))
            d3 = min(float(np.min(cdist(pk["centroid"][None, :], gt_c))) for pk in pks[:3])
            if d1 <= 4.0:
                t1 += 1
            if d3 <= 4.0:
                t3 += 1
        obj = (t1 + 0.5 * t3) / max(1, n_ev)
        if obj > best_obj:
            best_obj = obj
            best_cfg = (bw, gm, pm)
    return best_cfg, best_obj


def evaluate_pockets_holo(pids, phys_records, prob_list, holo_ligands, method: str, cfg):
    """Evaluate Top-1/Top-3 Holo-ligand DCA/DCC & Apo Pocket F1 for either 'meanshift' or 'cc'."""
    n_holo = n_apo = 0
    dca4_1 = dca4_3 = dcc4_1 = dcc6_1 = dcc4_3 = dcc6_3 = 0
    med_dca, med_dcc, f1s = [], [], []
    per_pdb_top1_dca = {}
    per_pdb_top1_cent = {}

    for pid, pr in zip(pids, prob_list):
        rec = phys_records[pid]
        ca = rec["ca_coords"]
        ti = np.where(rec["y_cryptic"].astype(bool))[0]
        if len(ti) == 0:
            continue
        n_apo += 1

        if method == "meanshift":
            bw, gm, pm = cfg
            pks = extract_pockets_meanshift_3d(ca, pr, bandwidth=bw, gamma=gm, p_min=pm)
        else:
            # Connected components baseline
            seed_t = cfg
            sel = np.where(pr >= seed_t)[0]
            if len(sel) < 3:
                sel = np.argsort(-pr)[: min(8, len(pr))]
            comps = _connected_components_3d(ca[sel], radius=8.0)
            pks = []
            for cl in comps:
                ri = sel[cl]
                if len(ri) < 3 and len(comps) > 1:
                    continue
                ps = pr[ri].astype(np.float64)
                w = ps / max(float(ps.sum()), 1e-8)
                pks.append({"res_idx": ri, "score": float(np.sum(ps ** 1.5)), "centroid": (ca[ri].astype(np.float64) * w[:, None]).sum(axis=0).astype(np.float32)})
            if not pks:
                ri = np.argsort(-pr)[: min(8, len(pr))]
                ps = pr[ri].astype(np.float64)
                w = ps / max(float(ps.sum()), 1e-8)
                pks.append({"res_idx": ri, "score": float(np.sum(ps ** 1.5)), "centroid": (ca[ri].astype(np.float64) * w[:, None]).sum(axis=0).astype(np.float32)})
            pks.sort(key=lambda d: d["score"], reverse=True)

        pred_set, true_set = set(pks[0]["res_idx"].tolist()), set(ti.tolist())
        inter = len(pred_set & true_set)
        f1s.append((2.0 * inter) / max(len(pred_set) + len(true_set), 1))
        per_pdb_top1_cent[pid] = pks[0]["centroid"]

        ligs = holo_ligands.get(pid)
        if not ligs:
            continue
        n_holo += 1
        all_atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
        all_cents = np.stack([lg["centroid"] for lg in ligs], axis=0)

        def _d(pk):
            c = pk["centroid"][None, :]
            return float(np.min(cdist(c, all_atoms))), float(np.min(cdist(c, all_cents)))

        d_ca1, d_cc1 = _d(pks[0])
        per_pdb_top1_dca[pid] = d_ca1
        med_dca.append(d_ca1); med_dcc.append(d_cc1)
        if d_ca1 <= 4.0: dca4_1 += 1
        if d_cc1 <= 4.0: dcc4_1 += 1
        if d_cc1 <= 6.0: dcc6_1 += 1

        top3 = pks[:3]
        d_ca3 = min(_d(pk)[0] for pk in top3)
        d_cc3 = min(_d(pk)[1] for pk in top3)
        if d_ca3 <= 4.0: dca4_3 += 1
        if d_cc3 <= 4.0: dcc4_3 += 1
        if d_cc3 <= 6.0: dcc6_3 += 1

    dh = max(1, n_holo)
    summary = {
        "n_holo_eval": n_holo,
        "top1_dca4_pct": round(100.0 * dca4_1 / dh, 2),
        "top3_dca4_pct": round(100.0 * dca4_3 / dh, 2),
        "top1_dcc4_pct": round(100.0 * dcc4_1 / dh, 2),
        "top1_dcc6_pct": round(100.0 * dcc6_1 / dh, 2),
        "top3_dcc4_pct": round(100.0 * dcc4_3 / dh, 2),
        "top3_dcc6_pct": round(100.0 * dcc6_3 / dh, 2),
        "median_dca_A": round(float(np.median(med_dca)), 2) if med_dca else float("nan"),
        "median_dcc_A": round(float(np.median(med_dcc)), 2) if med_dcc else float("nan"),
        "top1_pocket_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
    }
    return summary, per_pdb_top1_dca, per_pdb_top1_cent


# ==============================================================================
# 4. Main Driver
# ==============================================================================
def main(args):
    t_all = time.perf_counter()
    cache_path = Path(args.cache_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    assert phys_file.exists(), f"Missing {phys_file}"
    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)

    train_folds = ["train-0", "train-1", "train-2", "train-3"]
    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    oof_pids = [p for f in train_folds for p in fold_to_pids[f]]
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    oof_y = [phys_records[p]["y_cryptic"] for p in oof_pids]
    test_y = [phys_records[p]["y_cryptic"] for p in test_pids]

    print("=" * 112)
    print("[STEP 6c — PART 1] Final Q1 Post-Evaluation: Mean-Shift 3D Pockets + 2,000-Rep Bootstrap + Literature Splits")
    print("=" * 112)

    # Load all saved models cleanly
    models = {}  # key -> {"label", "n_params", "oof_probs", "test_probs", "thresh"}

    def _load_runs(run_dir: Path, prefix: str, seeds: list, label: str):
        loaded = []
        for s in seeds:
            f = run_dir / f"{prefix}_seed{s}.pt"
            if f.exists():
                loaded.append(torch.load(f, map_location="cpu", weights_only=False))
        if not loaded:
            return
        oof_e = [np.mean([d["oof_probs"][i] for d in loaded], axis=0).astype(np.float32) for i in range(len(oof_pids))]
        te_e = [np.mean([d["test_probs"][i] for d in loaded], axis=0).astype(np.float32) for i in range(len(test_pids))]
        t_opt, _, _ = find_best_threshold_mcc(np.concatenate(oof_y), np.concatenate(oof_e))
        models[prefix] = {
            "label": f"{label} ({len(loaded)}s/{4*len(loaded)}m)",
            "n_params": loaded[0]["n_params"],
            "n_seeds": len(loaded),
            "oof_probs": oof_e,
            "test_probs": te_e,
            "thresh": t_opt,
        }
        print(f"  [LOADED] {prefix:16s} | seeds={len(loaded)} | params={loaded[0]['n_params']:6,d} | OOF t_opt={t_opt:.2f}")

    s6_runs = Path(args.step6_dir) / "runs"
    dual_runs = Path(args.dual_dir) / "runs"
    _load_runs(s6_runs,   "plm650_only",   [42, 1024, 2026], "PLM-Only MLP (ESM2-650M)")
    _load_runs(dual_runs, "dual_nodym",    [42, 1024, 2026], "Dual No-Dynamics (650M+Static)")
    _load_runs(dual_runs, "dual_dyn",      [42, 1024, 2026], "Dual Global-Dyn (650M+GNM/ANM)")
    _load_runs(dual_runs, "dual_full_aux", [42, 1024, 2026], "DynaCrypt-EGNN Dual (Full+Aux)")
    assert "dual_full_aux" in models, "dual_full_aux runs not found in --dual_dir/runs!"

    # Also check optional Step 4b physics-only (0 PLM) predictions for full ablation completeness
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
                        "label": lbl4,
                        "n_params": r4b["neural_results"][k4]["n_params"],
                        "n_seeds": 1,
                        "oof_probs": None,
                        "test_probs": d4b["test_preds"][k4],
                        "thresh": r4b["neural_results"][k4]["oof"]["thresh"],
                    }
                    print(f"  [LOADED] {k4:16s} | Step 4b 0-PLM ref | params={models[k4]['n_params']:6,d}")

    # Align real Holo ligands
    holo_ligands = extract_test_holo_ligands_in_apo_frame(args.data_dir, test_pids, phys_records)

    # --------------------------------------------------------------------------
    # PART 1: Literature-Aligned Regime Breakdown (CB-full, CB-single, CB-multi)
    # --------------------------------------------------------------------------
    single_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) == 1]
    multi_idx = [i for i, p in enumerate(test_pids) if len(phys_records[p]["chains"]) > 1]
    all_idx = list(range(len(test_pids)))

    regime_results = {}
    for rname, idxs in [("CB-full (222 PDBs)", all_idx), ("CB-single-chain (184 PDBs)", single_idx), ("CB-multi-chain (38 PDBs)", multi_idx)]:
        print("\n" + "=" * 112)
        print(f"[LITERATURE SPLIT] {rname}")
        print("=" * 112)
        print(f"  {'Model':42s} | {'Params':>6s} | {'AUROC':>7s} {'AUPRC':>7s} {'ProtAUC':>8s} {'ProtAP':>7s} {'MCC':>7s} {'F1':>7s} {'ECE':>7s}")
        print("  " + "-" * 108)
        regime_results[rname] = {}
        sub_y = [test_y[i] for i in idxs]
        for k, m in models.items():
            sub_p = [m["test_probs"][i] for i in idxs]
            res = evaluate_subset(sub_y, sub_p, m["thresh"])
            regime_results[rname][k] = res
            print(
                f"  {m['label']:42s} | {m['n_params']:6,d} | "
                f"{res['auroc_pool']:6.2f}% {res['auprc_pool']:6.2f}% {res['auroc_prot_mean']:7.2f}% {res['auprc_prot_mean']:6.2f}% "
                f"{res['mcc']:7.4f} {res['f1']:7.4f} {res['ece']:7.4f}"
            )

    # --------------------------------------------------------------------------
    # PART 2: 2,000-Replicate Paired Protein-Level Bootstrap 95% CIs
    # --------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(f"[PAIRED PROTEIN-LEVEL BOOTSTRAP] B = {args.n_boot:,d} Replicates across 222 Official Test PDBs")
    print("=" * 112)
    rng_b = np.random.default_rng(2026)
    n_test = len(test_pids)
    boot_idx = rng_b.integers(0, n_test, size=(args.n_boot, n_test))
    W = np.zeros((args.n_boot, n_test), dtype=np.float64)
    for b in range(args.n_boot):
        W[b] = np.bincount(boot_idx[b], minlength=n_test)

    boot_dists = {}
    boot_abs = {}
    for k, m in models.items():
        st = _build_bootstrap_sufficient_stats(test_y, m["test_probs"], m["thresh"], n_bins=8000)
        dist = run_bootstrap_distribution(W, st)
        boot_dists[k] = dist
        boot_abs[k] = {
            "auroc": summarize_ci(dist["auroc"], 2),
            "auprc": summarize_ci(dist["auprc"], 2),
            "mcc": summarize_ci(dist["mcc"], 4),
            "f1": summarize_ci(dist["f1"], 4),
            "ece": summarize_ci(dist["ece"], 4),
        }
        ba = boot_abs[k]
        print(
            f"  {m['label']:42s} | "
            f"AUC={ba['auroc']['mean']:5.2f}% [{ba['auroc']['ci95_lo']:5.2f}, {ba['auroc']['ci95_hi']:5.2f}] | "
            f"AP={ba['auprc']['mean']:5.2f}% [{ba['auprc']['ci95_lo']:5.2f}, {ba['auprc']['ci95_hi']:5.2f}] | "
            f"MCC={ba['mcc']['mean']:.4f} [{ba['mcc']['ci95_lo']:.4f}, {ba['mcc']['ci95_hi']:.4f}]"
        )

    print("\n  [Paired Bootstrap Differences (Model A - Model B, 95% CI & Two-Sided p_boot)]:")
    boot_pairs = {}
    pair_defs = [
        ("dual_full_aux", "plm650_only", "DynaCrypt Dual vs PLM-Only (650M)"),
        ("dual_full_aux", "dual_nodym",  "DynaCrypt Dual vs Dual No-Dynamics"),
        ("phys_dyn",      "phys_static", "Phys-Only +GNM/ANM vs Phys-Only Static"),
    ]
    for a, b, desc in pair_defs:
        if a in boot_dists and b in boot_dists:
            cmp = paired_bootstrap_compare(boot_dists[a], boot_dists[b])
            boot_pairs[f"{a}_vs_{b}"] = cmp
            print(
                f"    {desc:40s} | "
                f"dAUC={cmp['auroc']['delta_mean']:+5.2f}% [{cmp['auroc']['ci95_lo']:+5.2f},{cmp['auroc']['ci95_hi']:+5.2f}] (p={cmp['auroc']['p_boot_2sided']:.4f}) | "
                f"dAP={cmp['auprc']['delta_mean']:+5.2f}% [{cmp['auprc']['ci95_lo']:+5.2f},{cmp['auprc']['ci95_hi']:+5.2f}] (p={cmp['auprc']['p_boot_2sided']:.4f}) | "
                f"dMCC={cmp['mcc']['delta_mean']:+.4f} (p={cmp['mcc']['p_boot_2sided']:.4f})"
            )

    # --------------------------------------------------------------------------
    # PART 3: OOF-Tuned Weighted Mean-Shift 3D Pocket Localization vs Real Holo Ligands
    # --------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("[OOF-TUNED WEIGHTED MEAN-SHIFT 3D POCKET LOCALIZATION] vs 467 Real Holo Ligands (220/222 Test PDBs)")
    print("=" * 112)
    t_ms = time.perf_counter()
    # Tune Mean-Shift strictly on OOF predictions of our primary model (zero test leakage!)
    ms_cfg, ms_oof_obj = tune_meanshift_strictly_on_oof(oof_pids, phys_records, models["dual_full_aux"]["oof_probs"])
    print(f"  [OOF-Tuned Mean-Shift Config] bandwidth={ms_cfg[0]} A, gamma={ms_cfg[1]}, p_min={ms_cfg[2]} (OOF score={ms_oof_obj:.4f}, {time.perf_counter()-t_ms:.1f}s)")
    print(f"  {'Model':42s} | {'Top1 DCA<=4A':>12s} {'Top3 DCA<=4A':>12s} {'Top1 DCC<=4A':>12s} {'Top1 DCC<=6A':>12s} {'Med DCA':>8s} {'Top1 F1':>8s}")
    print("  " + "-" * 110)

    pocket_ms_results = {}
    pocket_cc_results = {}
    top1_dca_by_model = {}
    top1_cent_by_model = {}

    for k, m in models.items():
        ms_res, dca_map, cent_map = evaluate_pockets_holo(test_pids, phys_records, m["test_probs"], holo_ligands, "meanshift", ms_cfg)
        cc_res, _, _ = evaluate_pockets_holo(test_pids, phys_records, m["test_probs"], holo_ligands, "cc", m["thresh"])
        pocket_ms_results[k] = ms_res
        pocket_cc_results[k] = cc_res
        top1_dca_by_model[k] = dca_map
        top1_cent_by_model[k] = cent_map
        print(
            f"  {m['label']:42s} | {ms_res['top1_dca4_pct']:11.2f}% {ms_res['top3_dca4_pct']:11.2f}% "
            f"{ms_res['top1_dcc4_pct']:11.2f}% {ms_res['top1_dcc6_pct']:11.2f}% "
            f"{ms_res['median_dca_A']:6.2f} A {ms_res['top1_pocket_f1']:8.4f}"
        )

    # Also evaluate single-chain Holo localization (184 PDBs) for direct comparison with Seq2Pocket (2026)!
    single_pids = [test_pids[i] for i in single_idx]
    pocket_ms_single = {}
    print("\n  [Single-Chain Subset (184 PDBs) — Direct Comparison Regime with Seq2Pocket/P2Rank]:")
    for k in ["plm650_only", "dual_nodym", "dual_full_aux"]:
        if k not in models:
            continue
        sub_p = [models[k]["test_probs"][i] for i in single_idx]
        ms_s, _, _ = evaluate_pockets_holo(single_pids, phys_records, sub_p, holo_ligands, "meanshift", ms_cfg)
        pocket_ms_single[k] = ms_s
        print(
            f"    {models[k]['label']:40s} | Top1 DCA<=4A={ms_s['top1_dca4_pct']:5.2f}% | "
            f"Top3 DCA<=4A={ms_s['top3_dca4_pct']:5.2f}% | Top1 DCC<=6A={ms_s['top1_dcc6_pct']:5.2f}% | Med DCA={ms_s['median_dca_A']:.2f} A"
        )

    # --------------------------------------------------------------------------
    # PART 4: Curated Top-15 PyMOL Case Studies (with Holo PDB + Ligand + DCA)
    # --------------------------------------------------------------------------
    cases = []
    for i, pid in enumerate(test_pids):
        r = phys_records[pid]
        yt = r["y_cryptic"]
        p_full = models["dual_full_aux"]["test_probs"][i]
        p_nod = models["dual_nodym"]["test_probs"][i] if "dual_nodym" in models else p_full
        p_plm = models["plm650_only"]["test_probs"][i] if "plm650_only" in models else p_full

        ap_f = fast_auprc(yt, p_full) * 100
        auc_f = fast_auroc(yt, p_full) * 100
        ap_n = fast_auprc(yt, p_nod) * 100
        ap_p = fast_auprc(yt, p_plm) * 100
        ligs = holo_ligands.get(pid, [])
        main_lig = ligs[0] if ligs else None
        dca_f = top1_dca_by_model["dual_full_aux"].get(pid, float("nan"))

        cases.append({
            "pdb_id": pid,
            "n_res": int(r["n_res"]),
            "n_pos": int(yt.sum()),
            "chains": r["chains"],
            "max_prmsd": round(float(r["max_prmsd"]), 2),
            "full_auroc": round(auc_f, 2),
            "full_auprc": round(ap_f, 2),
            "nodym_auprc": round(ap_n, 2),
            "plm_auprc": round(ap_p, 2),
            "delta_ap_vs_nodym": round(ap_f - ap_n, 2),
            "delta_ap_vs_plm": round(ap_f - ap_p, 2),
            "top1_lig_dca_A": round(float(dca_f), 2) if not math.isnan(dca_f) else None,
            "holo_pdb": main_lig["holo_pdb"] if main_lig else None,
            "ligand": main_lig["ligand"] if main_lig else None,
            "ligand_chain": main_lig["ligand_chain"] if main_lig else None,
            "ligand_index": main_lig["ligand_index"] if main_lig else None,
            "body_rmsd_A": main_lig["body_rmsd"] if main_lig else None,
            "pred_centroid": [round(float(x), 3) for x in top1_cent_by_model["dual_full_aux"][pid]],
        })

    # Rank showcase candidates: strong localization (DCA <= 3.5A) + high AUPRC + clear dynamics/3D gain
    showcase = [c for c in cases if c["top1_lig_dca_A"] is not None and c["top1_lig_dca_A"] <= 3.5 and c["full_auprc"] >= 50.0]
    showcase.sort(key=lambda d: (d["delta_ap_vs_nodym"] + 0.5 * d["delta_ap_vs_plm"] + 2.0 * d["max_prmsd"]), reverse=True)

    print("\n" + "=" * 112)
    print("[TOP 12 PYMOL SHOWCASE CANDIDATES] Accurate Holo Localization (DCA <= 3.5 A) + High AUPRC + Dynamics/3D Gain")
    print("=" * 112)
    for c in showcase[:12]:
        print(
            f"  Apo={c['pdb_id']} -> Holo={c['holo_pdb']} (Lig={c['ligand']:>3s}, pRMSD={c['max_prmsd']:4.2f}A, DCA={c['top1_lig_dca_A']:4.2f}A) | "
            f"AUC={c['full_auroc']:5.1f}% AP={c['full_auprc']:5.1f}% | dAP_NoDyn={c['delta_ap_vs_nodym']:+5.1f}% | dAP_PLM={c['delta_ap_vs_plm']:+5.1f}%"
        )

    # Save complete Q1 report
    report = {
        "config": {
            "n_bootstrap": args.n_boot,
            "meanshift_oof_cfg": {"bandwidth": ms_cfg[0], "gamma": ms_cfg[1], "p_min": ms_cfg[2]},
            "runtime_sec": round(time.perf_counter() - t_all, 2),
        },
        "regime_breakdown": regime_results,
        "bootstrap_95ci": boot_abs,
        "paired_bootstrap_diffs": boot_pairs,
        "holo_pocket_meanshift": pocket_ms_results,
        "holo_pocket_meanshift_single_chain": pocket_ms_single,
        "holo_pocket_connected_components": pocket_cc_results,
        "top_pymol_showcase": showcase[:20],
    }
    rep_file = out_path / "step6c_part1_q1_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Also save aligned Holo ligands cache so Step 7 (PyMOL & Figures) runs in < 5 seconds!
    torch.save(holo_ligands, out_path / "test_holo_ligands_aligned.pt")

    print("\n" + "=" * 112)
    print(f"[DONE] Step 6c Part 1 Completed in {time.perf_counter()-t_all:.1f}s!")
    print(f"  Q1 Report   : {rep_file}")
    print(f"  Holo Cache  : {out_path / 'test_holo_ligands_aligned.pt'}")
    print("=" * 112)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--data_dir", type=str, default=r"D:\DynaCrypt_EGNN\data\CryptoBench")
    parser.add_argument("--step6_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--dual_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--step4b_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_step4b")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    main(args)
