r"""
DynaCrypt-EGNN — Step 6b: Anti-Overfitting Decoupled Dual-Stream Architecture on ESM-2 650M
+ True Holo-Aligned Ligand DCA/DCC Localization + Interpretable Modality Gating.

Directly addresses the Epoch-7 overfitting bottleneck observed on ESM-2 650M in Step 6:
  1. Decoupled Dual-Stream Design:
       - Stream 1 (PLM Semantic Stream): LayerNorm(1280) -> Gaussian Noise (sigma=0.15)
         -> Dropout(0.55) -> Linear(1280, 32) [WD=0.25, lr=4e-4] -> LN -> SiLU -> Drop(0.35)
         with Direct Auxiliary Supervision (0.25 * BCE) so PLM converges smoothly to ~ep 18-22
         without memorizing training protein IDs!
       - Stream 2 (3D Geometric-Dynamical Basis GNN): 2-layer E(3)-invariant DynaBasisEGNN
         operating on [x_phys, dropped z_plm] with explicit local contrast (h - agg) and
         GNM C_ij dynamical cross-correlation edges.
       - Stream 3 (Non-Local Dynamics / Physics Anchor): Dedicated branch on 10D Global GNM/ANM
         (or 26D Static Geo in No-Dyn control) with direct auxiliary anchor loss (0.15 * BCE)
         so analytical dynamics cannot be drowned out by 1280D PLM channels.
       - Interpretable Gated Fusion: Residue-wise learned gates combining Stream 1, 2, and 3
         logits (logged on cryptic vs non-cryptic & large-pRMSD vs moderate-pRMSD!).
  2. Training Stability:
       - 2-epoch linear warmup + Cosine Annealing LR + Exponential Moving Average (EMA, decay=0.992).
  3. Textbook Holo-Aligned Ligand 3D Localization (DCA <= 4A, DCC <= 4A/6A):
       - Reads real Holo structures + ligand heavy atoms directly from `cif-files.zip` and
         `dataset.json`, performs global body Kabsch superposition (Holo -> Apo), and evaluates
         true predicted-pocket-center to Holo-ligand distance (DCA & DCC) on all 222 Test PDBs!

Controlled Ablation Variants (all sharing identical anti-overfitting recipe & EMA):
  - dual_nodym    : Dual-Stream + Static Geo/Bio (26D, 9D edges, 0 GNM/ANM)
  - dual_dyn      : Dual-Stream + Static Geo/Bio + 10D Global GNM/ANM + 10D dyn edges (C_ij)
  - dual_full_aux : Dual-Stream + Full 41D + 10D dyn edges + Global-Dyn anchor + Aux Any-Pocket Head
  (Optionally loads existing `plm650_only` predictions from Step 6 for direct comparison!)

Usage:
    1) Full 3-variant controlled benchmark on Seed 42 (~75-85 min on Ryzen 7):
       python step6b_dualstream_650m.py --cache_dir "D:\DynaCrypt_EGNN\cache" --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" --out_dir "D:\DynaCrypt_EGNN\results_650m_dual" --seeds 42
    2) Add seeds 1024 & 2026 later (auto-resumes seed 42 cleanly!):
       python step6b_dualstream_650m.py --cache_dir "D:\DynaCrypt_EGNN\cache" --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" --out_dir "D:\DynaCrypt_EGNN\results_650m_dual" --seeds 42 1024 2026
"""

import argparse
import copy
import gc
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon


# Non-local global GNM/ANM indices inside x_phys [N, 41]:
# 1: gnm_msf_slow3, 2: gnm_msf_slow10, 3: gnm_hinge, 5: gnm_long_abs_corr,
# 7: anm_msf_20, 8: anm_anisotropy, 9: anm_stiffness, 11: z_gnm_msf_slow3,
# 13: z_gnm_long_abs_corr, 14: z_anm_anisotropy
GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]
STATIC_IDX = list(range(15, 41))  # 26D static packing/concavity/biophysics

ALL_VARIANTS = [
    ("dual_nodym",    "Dual-Stream No-Dynamics (650M + Static)"),
    ("dual_dyn",      "Dual-Stream Global-Dyn (650M + GNM/ANM)"),
    ("dual_full_aux", "DynaCrypt-EGNN Dual (650M + Dyn + Aux)"),
]


# ==============================================================================
# 1. Pure-NumPy/SciPy Metrics & Holm-Bonferroni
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
# 2. Exact Kabsch Holo->Apo Superposition & True Holo Ligand Extractor
# ==============================================================================
def _split_cif_line(line: str):
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def _kabsch_transform(P: np.ndarray, Q: np.ndarray):
    """
    Find optimal rigid-body rotation R (det=+1) and translation t minimizing ||(P @ R.T + t) - Q||_F.
    P, Q: [M, 3] matched point sets (P=Holo, Q=Apo).
    """
    c_p = P.mean(axis=0)
    c_q = Q.mean(axis=0)
    P0 = P - c_p
    Q0 = Q - c_q
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = c_q - c_p @ R.T
    return R, t


def _parse_holo_ca_and_ligand(cif_text: str, holo_chains: set, lig_chain: str, lig_seq: str, lig_comp: str):
    """
    Fast parser extracting:
      - Holo CA coordinates keyed by (auth_asym_id, auth_seq_id, ins_code)
      - Real Holo ligand heavy-atom coordinates [M_lig, 3]
    """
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
    ca_map = {}
    lig_atoms = []
    lig_atoms_fallback = []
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

        ch = toks[idx_chain]
        seq = toks[idx_seq]
        comp = toks[idx_comp].upper()
        atom = toks[idx_atom].strip("\"'")
        ins = toks[idx_ins] if idx_ins is not None else ""
        if ins in (".", "?"):
            ins = ""

        # Check Holo protein CA
        if atom == "CA" and (not holo_chains or ch in holo_chains):
            k_ex = f"{ch}_{seq}{ins}"
            if k_ex not in ca_map:
                try:
                    ca_map[k_ex] = np.array([float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])], dtype=np.float64)
                except ValueError:
                    pass

        # Check Holo ligand heavy atoms
        if comp == lig_comp_u and not atom.startswith("H"):
            try:
                xyz = [float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])]
                if ch == lig_chain_s and seq == lig_seq_s:
                    lig_atoms.append(xyz)
                elif seq == lig_seq_s:
                    lig_atoms_fallback.append(xyz)
            except ValueError:
                pass

    chosen = lig_atoms if lig_atoms else lig_atoms_fallback
    return ca_map, (np.array(chosen, dtype=np.float64) if chosen else np.zeros((0, 3), dtype=np.float64))


def extract_test_holo_ligands_in_apo_frame(data_dir: str, test_pids: list, phys_records: dict):
    """
    For all 222 official test Apo PDBs, reads real Holo structures from cif-files.zip,
    computes global body Kabsch superposition (Holo -> Apo), and projects real Holo
    ligand heavy atoms into the Apo coordinate frame!
    Returns dict[pid] -> list of {"ligand": str, "atoms": np.ndarray [M, 3], "centroid": np.ndarray [3]}.
    """
    root = Path(data_dir)
    ds_path = root / "cryptobench-dataset" / "dataset.json"
    cif_zip_path = root / "cryptobench-dataset" / "auxiliary-data" / "cif-files.zip"
    if not ds_path.exists() or not cif_zip_path.exists():
        print("  [INFO] CryptoBench dataset.json / cif-files.zip not found; skipping Holo-ligand alignment.")
        return {}

    t0 = time.perf_counter()
    with open(ds_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    ds_low = {k.lower(): v for k, v in dataset.items()}

    zf = zipfile.ZipFile(cif_zip_path, "r")
    zip_lookup = {Path(n).stem.lower(): n for n in zf.namelist() if n.lower().endswith(".cif")}

    holo_ligands = {}
    n_aligned_pdbs = 0
    n_total_ligs = 0
    rmsd_list = []

    for pid in test_pids:
        recs = ds_low.get(pid.lower(), [])
        if not recs:
            continue
        prec = phys_records[pid]
        apo_ca_map = {k: prec["ca_coords"][i].astype(np.float64) for i, k in enumerate(prec["res_keys"])}
        # Also map (chain, int_seq) -> coord for global body matching
        apo_ch_int = {}
        for k, xyz in apo_ca_map.items():
            if "_" in k:
                ch, sq = k.split("_", 1)
                digits = sq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                try:
                    apo_ch_int[(ch, int(digits))] = xyz
                except ValueError:
                    pass

        # Prioritize main holo structures, plus any additional distinct ligand poses
        recs_sorted = sorted(recs, key=lambda r: (not bool(r.get("is_main_holo_structure", False))))
        lig_list = []
        seen_lig_keys = set()

        for hrec in recs_sorted:
            h_pid = str(hrec.get("holo_pdb_id", "")).lower()
            lig_name = str(hrec.get("ligand", ""))
            lig_idx = str(hrec.get("ligand_index", ""))
            lig_ch = str(hrec.get("ligand_chain", ""))
            lkey = (h_pid, lig_ch, lig_idx, lig_name)
            if lkey in seen_lig_keys:
                continue
            seen_lig_keys.add(lkey)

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

            # Determine exact per-chain sequence offset using paired pocket selections
            apo_sel = hrec.get("apo_pocket_selection", [])
            holo_sel = hrec.get("holo_pocket_selection", [])
            pocket_set_apo = set(apo_sel)

            chain_offsets = {}
            if len(apo_sel) == len(holo_sel):
                offset_votes = {}
                for ak, hk in zip(apo_sel, holo_sel):
                    if "_" in ak and "_" in hk:
                        ac, asq = ak.split("_", 1)
                        hc, hsq = hk.split("_", 1)
                        try:
                            ai = int(asq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
                            hi = int(hsq.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
                            offset_votes.setdefault((ac, hc), []).append(hi - ai)
                        except ValueError:
                            pass
                for (ac, hc), diffs in offset_votes.items():
                    chain_offsets[(ac, hc)] = int(round(float(np.median(diffs))))

            # Fallback chain pairing if offset_votes missed a chain
            if not chain_offsets and len(a_chains) == len(h_chains_ord):
                for ac, hc in zip(a_chains, h_chains_ord):
                    chain_offsets[(ac, hc)] = 0

            # Build global NON-POCKET CA correspondences (so conformational pocket opening doesn't bias superposition!)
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
                    if c_a != ac:
                        continue
                    if f"{ac}_{s_a}" in pocket_set_apo:
                        continue
                    xyz_h = holo_ch_int.get((hc, s_a + off))
                    if xyz_h is not None:
                        P_body.append(xyz_h)
                        Q_body.append(xyz_a)

            # Fallback to paired pocket residues if global body match had < 15 pairs
            if len(P_body) < 15 and len(apo_sel) == len(holo_sel):
                for ak, hk in zip(apo_sel, holo_sel):
                    if ak in apo_ca_map and hk in holo_ca_map:
                        P_body.append(holo_ca_map[hk])
                        Q_body.append(apo_ca_map[ak])

            if len(P_body) < 4:
                continue

            P_arr = np.stack(P_body, axis=0)
            Q_arr = np.stack(Q_body, axis=0)
            R, t = _kabsch_transform(P_arr, Q_arr)
            # Iterative outlier trimming (1 pass, removes flexible terminal loops from superposition!)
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
                "ligand": lig_name,
                "is_main": bool(hrec.get("is_main_holo_structure", False)),
                "atoms": lig_in_apo,
                "centroid": lig_in_apo.mean(axis=0).astype(np.float32),
                "body_rmsd": round(rmsd, 3),
            })
            rmsd_list.append(rmsd)
            n_total_ligs += 1
            # Keep up to 5 holo ligands per Apo PDB (all distinct sites / main poses)
            if len(lig_list) >= 5:
                break

        if lig_list:
            holo_ligands[pid] = lig_list
            n_aligned_pdbs += 1

    zf.close()
    med_rmsd = float(np.median(rmsd_list)) if rmsd_list else float("nan")
    print(
        f"  [HOLO ALIGNMENT OK] Aligned {n_aligned_pdbs}/{len(test_pids)} test PDBs "
        f"({n_total_ligs} real Holo ligands, median global body RMSD={med_rmsd:.2f} A) in {time.perf_counter()-t0:.1f}s."
    )
    return holo_ligands


# ==============================================================================
# 3. 3D Pocket Clustering & True Holo-Ligand DCA/DCC Evaluation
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


def extract_predicted_pockets_3d(ca_coords: np.ndarray, probs: np.ndarray, seed_thresh: float = 0.25, link_radius: float = 8.0, min_cluster_size: int = 3):
    sel = np.where(probs >= seed_thresh)[0]
    if len(sel) < min_cluster_size:
        sel = np.argsort(-probs)[: min(max(min_cluster_size, 8), len(probs))]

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
        pockets.append({"res_idx": res_idx, "score": score, "centroid": centroid.astype(np.float32), "size": int(len(res_idx))})

    if not pockets:
        res_idx = np.argsort(-probs)[: min(8, len(probs))]
        p_sub = probs[res_idx].astype(np.float64)
        w = p_sub / max(float(p_sub.sum()), 1e-8)
        centroid = (ca_coords[res_idx].astype(np.float64) * w[:, None]).sum(axis=0)
        pockets.append({"res_idx": res_idx, "score": float(np.sum(p_sub ** 1.5)), "centroid": centroid.astype(np.float32), "size": int(len(res_idx))})

    pockets.sort(key=lambda d: d["score"], reverse=True)
    return pockets


def evaluate_3d_pockets_with_holo_ligands(pids, phys_records, prob_list, seed_thresh: float, holo_ligands: dict):
    """
    Textbook docking-grade 3D pocket localization:
      - True Holo-Ligand DCA <= 4 A (predicted pocket centroid to nearest real Holo ligand heavy atom)
      - True Holo-Ligand DCC <= 4 A & <= 6 A (predicted pocket centroid to real Holo ligand centroid)
      - Plus Apo residue-cluster Top-1 F1 / IoU & Apo pocket-centroid DCC <= 4 A.
    """
    n_holo = n_apo = 0
    dca4_t1 = dca4_t3 = dcc4_t1 = dcc6_t1 = dcc4_t3 = 0
    apo_dcc4_t1 = 0
    med_dca_t1, med_dcc_t1, f1s = [], [], []

    for pid, probs in zip(pids, prob_list):
        rec = phys_records[pid]
        ca = rec["ca_coords"]
        true_idx = np.where(rec["y_cryptic"].astype(bool))[0]
        if len(true_idx) == 0:
            continue
        n_apo += 1

        pred_pockets = extract_predicted_pockets_3d(ca, probs, seed_thresh=seed_thresh, link_radius=8.0, min_cluster_size=3)

        # Apo residue overlap & Apo pocket centroid
        pred_set = set(pred_pockets[0]["res_idx"].tolist())
        true_set = set(true_idx.tolist())
        inter = len(pred_set & true_set)
        f1s.append((2.0 * inter) / max(len(pred_set) + len(true_set), 1))

        gt_comps = _connected_components_3d(ca[true_idx], radius=10.0)
        gt_apo_c = np.stack([ca[true_idx[c]].mean(axis=0) for c in gt_comps], axis=0)
        if float(np.min(cdist(pred_pockets[0]["centroid"][None, :], gt_apo_c))) <= 4.0:
            apo_dcc4_t1 += 1

        # True Holo-ligand DCA & DCC
        ligs = holo_ligands.get(pid)
        if not ligs:
            continue
        n_holo += 1

        all_lig_atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
        all_lig_cents = np.stack([lg["centroid"] for lg in ligs], axis=0)

        def _lig_dists(pk):
            c = pk["centroid"][None, :]
            dca = float(np.min(cdist(c, all_lig_atoms)))
            dcc = float(np.min(cdist(c, all_lig_cents)))
            return dca, dcc

        d_ca1, d_cc1 = _lig_dists(pred_pockets[0])
        med_dca_t1.append(d_ca1)
        med_dcc_t1.append(d_cc1)
        if d_ca1 <= 4.0:
            dca4_t1 += 1
        if d_cc1 <= 4.0:
            dcc4_t1 += 1
        if d_cc1 <= 6.0:
            dcc6_t1 += 1

        top3 = pred_pockets[:3]
        d_ca3 = min(_lig_dists(pk)[0] for pk in top3)
        d_cc3 = min(_lig_dists(pk)[1] for pk in top3)
        if d_ca3 <= 4.0:
            dca4_t3 += 1
        if d_cc3 <= 4.0:
            dcc4_t3 += 1

    dh = max(1, n_holo)
    da = max(1, n_apo)
    return {
        "n_holo_eval": n_holo,
        "top1_lig_dca4_pct": round(100.0 * dca4_t1 / dh, 2) if n_holo else float("nan"),
        "top3_lig_dca4_pct": round(100.0 * dca4_t3 / dh, 2) if n_holo else float("nan"),
        "top1_lig_dcc4_pct": round(100.0 * dcc4_t1 / dh, 2) if n_holo else float("nan"),
        "top1_lig_dcc6_pct": round(100.0 * dcc6_t1 / dh, 2) if n_holo else float("nan"),
        "top3_lig_dcc4_pct": round(100.0 * dcc4_t3 / dh, 2) if n_holo else float("nan"),
        "median_lig_dca_A": round(float(np.median(med_dca_t1)), 2) if med_dca_t1 else float("nan"),
        "median_lig_dcc_A": round(float(np.median(med_dcc_t1)), 2) if med_dcc_t1 else float("nan"),
        "top1_apo_dcc4_pct": round(100.0 * apo_dcc4_t1 / da, 2),
        "top1_pocket_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
    }


# ==============================================================================
# 4. Anti-Overfitting Decoupled Dual-Stream DynaCrypt-EGNN + Interpretable Gates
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


class DualStreamDynaCryptEGNN(nn.Module):
    """
    Anti-Overfitting Decoupled Dual-Stream E(3)-Invariant DynaCrypt-EGNN:
      - Stream 1 (PLM Semantic Stream): LN -> GaussNoise(0.15) -> Drop(0.55) -> Linear(1280, 32)
        -> LN -> SiLU -> Drop(0.35) -> direct semantic logit `logit_plm` (anchored by aux loss!).
      - Stream 2 (3D Geometric-Dynamical Basis GNN): takes [z_plm_bridge, x_phys] -> 2-layer
        DynaBasisEGNN -> `h_gnn` -> `logit_gnn`.
      - Stream 3 (Physics/Dynamics Anchor Stream): compact 2-layer MLP on `x_anchor`
        (10D non-local Global GNM/ANM for dyn/full, or 26D static for no-dyn control)
        -> `h_anc` -> `logit_anc` (anchored by aux loss so physics/dynamics never collapses!).
      - Interpretable Softmax/Residual Gate: predicts residue-level weights [w_gnn, w_plm, w_anc]
        summing to 1.0 over the three calibrated stream logits!
    """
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

        # Stream 1: Heavily regularized ESM-2 650M semantic adapter
        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
        self.plm_post = nn.Sequential(
            nn.LayerNorm(plm_proj_dim),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        self.head_plm = nn.Linear(plm_proj_dim, 1)

        # Compact bridge projecting PLM into 3D GNN (prevents raw 1280D memorization via 16-neighbor pooling!)
        self.plm_to_gnn = nn.Sequential(
            nn.Linear(plm_proj_dim, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.30),
        )

        # Stream 2: 3D Geometric-Dynamical Basis GNN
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

        # Stream 3: Physics / Global-Dynamics Anchor Branch
        self.anchor_net = nn.Sequential(
            nn.Linear(anchor_dim, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(24, 16),
            nn.SiLU(),
        )
        self.head_anc = nn.Linear(16, 1)

        # Interpretable Residue-Wise Modality Gate: [w_gnn, w_plm, w_anc]
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim + 16 + 16, 24),
            nn.SiLU(),
            nn.Linear(24, 3),
        )
        # Initialize output biases to empirical cryptic prior logit (~5.4% -> -2.86) for fast, calibrated convergence
        nn.init.constant_(self.head_plm.bias, -2.86)
        nn.init.constant_(self.head_gnn[-1].bias, -2.86)
        nn.init.constant_(self.head_anc.bias, -2.86)

        # Initialize gate slightly favoring GNN while keeping all 3 streams active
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
        # Stream 1: PLM Semantic Stream
        xp_f = self.plm_norm(x_plm.float())
        if self.training and self.plm_noise_std > 0.0:
            xp_f = xp_f + torch.randn_like(xp_f) * self.plm_noise_std
        z_plm = self.plm_post(self.plm_adapter(self.plm_drop(xp_f)))
        logit_plm = self.head_plm(z_plm).squeeze(-1)

        # Stream 2: 3D GNN Stream
        z_bridge = self.plm_to_gnn(z_plm)
        h = self.in_proj(torch.cat([z_bridge, x_phys], dim=-1))
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        logit_gnn = self.head_gnn(h).squeeze(-1)

        # Stream 3: Physics / Global-Dynamics Anchor Stream
        h_anc = self.anchor_net(x_anchor)
        logit_anc = self.head_anc(h_anc).squeeze(-1)

        # Interpretable Gated Fusion
        gates = F.softmax(self.gate_net(torch.cat([h, h_anc, z_bridge], dim=-1)), dim=-1)  # [N, 3]
        logit_fused = (
            gates[:, 0] * logit_gnn
            + gates[:, 1] * logit_plm
            + gates[:, 2] * logit_anc
        )

        logit_any = self.head_any_pocket(h).squeeze(-1) if self.use_aux_pocket else None
        if return_gates:
            return logit_fused, logit_plm, logit_anc, logit_any, gates
        return logit_fused, logit_plm, logit_anc, logit_any


# ==============================================================================
# 5. EMA Helper + Data Assembly + Anti-Overfitting Training Loop
# ==============================================================================
class ModelEMA:
    """Step-adaptive warmup EMA (timm formula): smooths mini-batch noise without lagging behind early epochs."""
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


def build_item(rec: dict, esm_fp16: np.ndarray, variant: str):
    N = rec["n_res"]
    ei = rec["edge_index"]
    k = ei.shape[1] // N
    nbr_idx = ei[1].reshape(N, k).astype(np.int64)
    ea_full = rec["edge_attr"].reshape(N, k, 10).astype(np.float32)
    xp = rec["x_phys"]

    if variant == "dual_nodym":
        x_p = xp[:, STATIC_IDX].copy()            # 26D static
        x_anc = xp[:, STATIC_IDX].copy()          # 26D static anchor (zero dynamics!)
        ea = ea_full[:, :, :9].copy()             # 9D static edges (no GNM C_ij)
    elif variant == "dual_dyn":
        x_p = np.concatenate([xp[:, GLOBAL_DYN_IDX], xp[:, STATIC_IDX]], axis=1).astype(np.float32)  # 36D
        x_anc = xp[:, GLOBAL_DYN_IDX].copy()      # 10D pure non-local Global GNM/ANM anchor!
        ea = ea_full                              # 10D dynamical edges (with C_ij)
    elif variant == "dual_full_aux":
        x_p = xp.copy()                           # 41D full physics/dynamics
        x_anc = np.concatenate([xp[:, GLOBAL_DYN_IDX], xp[:, [19, 20, 23, 25]]], axis=1).astype(np.float32)  # 10D Global Dyn + 4D key packing/concavity
        ea = ea_full                              # 10D dynamical edges
    else:
        raise ValueError(variant)

    yc = rec["y_cryptic"].astype(np.float32)
    ya = np.maximum(rec["y_cryptic"], rec["y_noncryptic"]).astype(np.float32)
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


def collate_items(items):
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


def train_one_fold(
    variant: str,
    train_items: list,
    val_items: list,
    test_items: list,
    epochs: int = 24,
    batch_size: int = 16,
    hidden_dim: int = 48,
    n_layers: int = 2,
    lr_gnn: float = 1.8e-3,
    lr_plm: float = 4.0e-4,
    seed: int = 42,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fit standardization strictly on train_items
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
                "x_plm": it["x_plm"],
                "nbr_idx": it["nbr_idx"],
                "edge_attr": it["edge_attr"],
                "y_c": it["y_c"],
                "y_a": it["y_a"],
                "n": it["n"],
            }
            for it in items
        ]

    tr_n, va_n, te_n = _norm(train_items), _norm(val_items), _norm(test_items)
    phys_dim = tr_n[0]["x_phys"].shape[1]
    anchor_dim = tr_n[0]["x_anchor"].shape[1]
    edge_dim = tr_n[0]["edge_attr"].shape[2]
    plm_dim = tr_n[0]["x_plm"].shape[1]
    use_aux = (variant == "dual_full_aux")

    model = DualStreamDynaCryptEGNN(
        phys_dim=phys_dim,
        anchor_dim=anchor_dim,
        edge_dim=edge_dim,
        plm_dim=plm_dim,
        plm_proj_dim=32,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=0.25,
        plm_dropout=0.55,
        plm_noise_std=0.15,
        use_aux_pocket=use_aux,
    )
    n_params = sum(p.numel() for p in model.parameters())

    # Decoupled learning rates & strong L2 regularization specifically on 1280D PLM adapter!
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
        # ep_idx is 0-based
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = (ep_idx - warmup_ep) / max(1, epochs - warmup_ep)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = ModelEMA(model, decay=0.97)

    def _eval_model(eval_net, items, want_gates=False):
        eval_net.eval()
        logits_out = []
        gates_out = [] if want_gates else None
        with torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                xp, xa, nb, ea, plm, _, _ = collate_items(chunk)
                if want_gates:
                    lf, _, _, _, gt = eval_net(xp, nb, ea, plm, xa, return_gates=True)
                    g_arr = gt.cpu().numpy()
                else:
                    lf, _, _, _ = eval_net(xp, nb, ea, plm, xa, return_gates=False)
                arr = lf.cpu().numpy()
                pos = 0
                for it in chunk:
                    logits_out.append(arr[pos : pos + it["n"]])
                    if want_gates:
                        gates_out.append(g_arr[pos : pos + it["n"]])
                    pos += it["n"]
        return (logits_out, gates_out) if want_gates else logits_out

    eval_copy = copy.deepcopy(model)
    best_ap = -1.0
    best_state = None
    best_val_lg = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_n))
        for st in range(0, len(order), batch_size):
            idx = order[st : st + batch_size]
            xp, xa, nb, ea, plm, yc, ya = collate_items([tr_n[i] for i in idx])
            opt.zero_grad(set_to_none=True)
            lf, lp, la_anc, la_any = model(xp, nb, ea, plm, xa, return_gates=False)

            # Primary fused loss + direct stream anchor supervision (prevents branch collapse / overfitting!)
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

        # Evaluate EMA weights on validation fold
        eval_copy.load_state_dict(ema.shadow)
        va_lg = _eval_model(eval_copy, va_n, want_gates=False)
        va_y_all = np.concatenate([it["y_c"] for it in va_n])
        va_p_all = sigmoid_np(np.concatenate(va_lg))
        va_ap = fast_auprc(va_y_all, va_p_all)
        if va_ap > best_ap:
            best_ap = va_ap
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
            best_val_lg = va_lg

    eval_copy.load_state_dict(best_state)
    va_y_all = np.concatenate([it["y_c"] for it in va_n])
    T_opt = fit_temperature(np.concatenate(best_val_lg), va_y_all)
    va_probs = [sigmoid_np(lg / T_opt) for lg in best_val_lg]
    te_lg, te_gates = _eval_model(eval_copy, te_n, want_gates=True)
    te_probs = [sigmoid_np(lg / T_opt) for lg in te_lg]

    return {
        "n_params": n_params,
        "best_ep": best_ep,
        "T": T_opt,
        "val_probs": va_probs,
        "test_probs": te_probs,
        "test_gates": te_gates,
        "checkpoint": {
            "state_dict": best_state,
            "mu_p": mu_p, "sd_p": sd_p,
            "mu_a": mu_a, "sd_a": sd_a,
            "T": T_opt,
            "phys_dim": phys_dim,
            "anchor_dim": anchor_dim,
            "edge_dim": edge_dim,
            "plm_dim": plm_dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "use_aux_pocket": use_aux,
        },
    }


# ==============================================================================
# 6. Main Resumable Runner + True Holo-Ligand DCA/DCC + Gating Interpretability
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
    print("=" * 102)
    print(f"[STEP 6b] Anti-Overfitting Decoupled Dual-Stream DynaCrypt-EGNN on ESM-2 650M")
    print(f"  CPU threads: {torch.get_num_threads()} | Variants: {[v[0] for v in variants]} | Seeds: {args.seeds}")
    print(f"  Epochs: {args.epochs} | lr_gnn={args.lr_gnn} | lr_plm={args.lr_plm} | PLM Drop=0.55, Noise=0.15, WD=0.25, EMA=0.97-warmup")
    print("=" * 102)

    phys_records = torch.load(phys_file, map_location="cpu", weights_only=False)
    esm_dict = torch.load(esm_file, map_location="cpu", weights_only=False)

    fold_to_pids = {f: sorted([p for p, r in phys_records.items() if r["fold"] == f]) for f in train_folds}
    test_pids = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    oof_pids_ordered = [p for f in train_folds for p in fold_to_pids[f]]
    oof_y_list = [phys_records[p]["y_cryptic"] for p in oof_pids_ordered]
    test_y_list = [phys_records[p]["y_cryptic"] for p in test_pids]

    # Align real Holo ligands into Apo frame once (~15s for 222 PDBs)
    holo_ligands = {}
    if args.data_dir:
        holo_ligands = extract_test_holo_ligands_in_apo_frame(args.data_dir, test_pids, phys_records)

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
            test_fold_gates = []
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
                    lr_gnn=args.lr_gnn,
                    lr_plm=args.lr_plm,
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
                test_fold_gates.append(res["test_gates"])
                fold_logs.append({
                    "fold": vf, "best_ep": res["best_ep"], "T": round(res["T"], 4),
                    "val_auroc": round(va_m["auroc_pool"] * 100, 2), "val_auprc": round(va_m["auprc_pool"] * 100, 2),
                })

                # Export checkpoints for both dyn & full_aux
                if vkey in ("dual_dyn", "dual_full_aux"):
                    atomic_torch_save(res["checkpoint"], ckpt_dir / f"{vkey}_seed{seed}_{vf}.pt")

                del tr_items, va_items, te_items, res
                gc.collect()

            oof_probs_ordered = [oof_probs_map[p] for p in oof_pids_ordered]
            test_ens = [
                np.mean([test_fold_probs[k][i] for k in range(4)], axis=0).astype(np.float32)
                for i in range(len(test_pids))
            ]
            test_gates_ens = [
                np.mean([test_fold_gates[k][i] for k in range(4)], axis=0).astype(np.float32)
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
                "test_gates": test_gates_ens,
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

    del esm_dict
    gc.collect()

    # Optionally load Step 6 `plm650_only` baseline for direct side-by-side comparison & Holo DCA/DCC!
    plm_ref_runs = []
    if args.step6_dir:
        s6_runs = Path(args.step6_dir) / "runs"
        for s in args.seeds:
            p_file = s6_runs / f"plm650_only_seed{s}.pt"
            if p_file.exists():
                plm_ref_runs.append(torch.load(p_file, map_location="cpu", weights_only=False))
        if not plm_ref_runs and (s6_runs / "plm650_only_seed42.pt").exists():
            plm_ref_runs.append(torch.load(s6_runs / "plm650_only_seed42.pt", map_location="cpu", weights_only=False))

    # ==========================================================================
    # Aggregate Multi-Seed Metrics + True Holo-Ligand 3D Localization
    # ==========================================================================
    display_order = []
    ens_preds, ens_gates, ens_metrics, seed_stats, pocket_stats = {}, {}, {}, {}, {}

    if plm_ref_runs:
        vkey, vlabel = "plm650_only", "PLM-Only MLP (ESM2-650M, Step 6 Ref)"
        display_order.append((vkey, vlabel))
        oof_e = [np.mean([d["oof_probs"][i] for d in plm_ref_runs], axis=0).astype(np.float32) for i in range(len(oof_pids_ordered))]
        te_e = [np.mean([d["test_probs"][i] for d in plm_ref_runs], axis=0).astype(np.float32) for i in range(len(test_pids))]
        t_e, _, _ = find_best_threshold_mcc(np.concatenate(oof_y_list), np.concatenate(oof_e))
        te_em = evaluate_predictions(test_y_list, te_e, t_e)
        oof_em = evaluate_predictions(oof_y_list, oof_e, t_e)
        ens_preds[vkey] = te_e
        ens_metrics[vkey] = {"oof": {k: v for k, v in oof_em.items() if not k.startswith("per_")}, "test": {k: v for k, v in te_em.items() if not k.startswith("per_")}, "per_prot_auroc": te_em["per_prot_auroc"], "per_prot_auprc": te_em["per_prot_auprc"]}
        seed_stats[vkey] = {"label": vlabel, "n_params": plm_ref_runs[0]["n_params"], "n_seeds": len(plm_ref_runs), "auroc_mean": round(te_em["auroc_pool"]*100, 3), "auroc_std": 0.0, "auprc_mean": round(te_em["auprc_pool"]*100, 3), "auprc_std": 0.0, "mcc_mean": round(te_em["mcc"], 4), "mcc_std": 0.0, "f1_mean": round(te_em["f1"], 4), "ece_mean": round(te_em["ece"], 5)}
        pocket_stats[vkey] = evaluate_3d_pockets_with_holo_ligands(test_pids, phys_records, te_e, t_e, holo_ligands)

    for vkey, vlabel in variants:
        display_order.append((vkey, vlabel))
        s_list = [run_results[vkey][s] for s in args.seeds]
        n_params = s_list[0]["n_params"]
        aucs = [d["test_metrics"]["auroc_pool"] * 100 for d in s_list]
        aps = [d["test_metrics"]["auprc_pool"] * 100 for d in s_list]
        mccs = [d["test_metrics"]["mcc"] for d in s_list]
        f1s = [d["test_metrics"]["f1"] for d in s_list]
        eces = [d["test_metrics"]["ece"] for d in s_list]
        briers = [d["test_metrics"]["brier"] for d in s_list]

        seed_stats[vkey] = {
            "label": vlabel, "n_params": n_params, "n_seeds": len(s_list),
            "auroc_mean": round(float(np.mean(aucs)), 3), "auroc_std": round(float(np.std(aucs)), 3),
            "auprc_mean": round(float(np.mean(aps)), 3),  "auprc_std": round(float(np.std(aps)), 3),
            "mcc_mean": round(float(np.mean(mccs)), 4),   "mcc_std": round(float(np.std(mccs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),     "brier_mean": round(float(np.mean(briers)), 5),
            "ece_mean": round(float(np.mean(eces)), 5),
        }

        oof_e = [np.mean([d["oof_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(oof_pids_ordered))]
        te_e = [np.mean([d["test_probs"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(test_pids))]
        te_g = [np.mean([d["test_gates"][i] for d in s_list], axis=0).astype(np.float32) for i in range(len(test_pids))]

        t_e, _, _ = find_best_threshold_mcc(np.concatenate(oof_y_list), np.concatenate(oof_e))
        te_em = evaluate_predictions(test_y_list, te_e, t_e)
        oof_em = evaluate_predictions(oof_y_list, oof_e, t_e)

        ens_preds[vkey] = te_e
        ens_gates[vkey] = te_g
        ens_metrics[vkey] = {
            "oof": {k: v for k, v in oof_em.items() if not k.startswith("per_")},
            "test": {k: v for k, v in te_em.items() if not k.startswith("per_")},
            "per_prot_auroc": te_em["per_prot_auroc"],
            "per_prot_auprc": te_em["per_prot_auprc"],
        }
        pocket_stats[vkey] = evaluate_3d_pockets_with_holo_ligands(test_pids, phys_records, te_e, t_e, holo_ligands)

    # Print Residue-Level Table
    print("\n" + "=" * 116)
    print(f"[OFFICIAL 222-PDB TEST SUMMARY — Dual-Stream ESM-2 650M] (Seeds={args.seeds})")
    print("=" * 116)
    print(f"  {'Model':42s} | {'Params':>6s} | {'AUROC':>13s} {'AUPRC':>13s} {'MCC':>13s} {'F1':>7s} {'Brier':>7s} {'ECE':>7s}")
    print("  " + "-" * 112)
    for vkey, vlabel in display_order:
        st = seed_stats[vkey]
        tm = ens_metrics[vkey]["test"]
        if st["n_seeds"] > 1:
            auc_s = f"{st['auroc_mean']:5.2f}+/-{st['auroc_std']:.2f}%"
            ap_s = f"{st['auprc_mean']:5.2f}+/-{st['auprc_std']:.2f}%"
            mcc_s = f"{st['mcc_mean']:.3f}+/-{st['mcc_std']:.3f}"
        else:
            auc_s = f"{tm['auroc_pool']*100:12.2f}%"
            ap_s = f"{tm['auprc_pool']*100:12.2f}%"
            mcc_s = f"{tm['mcc']:13.4f}"
        print(f"  {vlabel:42s} | {st['n_params']:6,d} | {auc_s:>13s} {ap_s:>13s} {mcc_s:>13s} {tm['f1']:7.4f} {tm['brier']:7.4f} {tm['ece']:7.4f}")
        if st["n_seeds"] > 1:
            print(
                f"    -> {st['n_seeds']}-Seed Ensemble ({4*st['n_seeds']:2d} models)            |        | "
                f"{tm['auroc_pool']*100:12.2f}% {tm['auprc_pool']*100:12.2f}% {tm['mcc']:13.4f} {tm['f1']:7.4f} {tm['brier']:7.4f} {tm['ece']:7.4f}"
            )

    # Print True Holo-Ligand 3D Localization Table
    print("\n" + "=" * 116)
    print("[TRUE HOLO-ALIGNED LIGAND 3D POCKET LOCALIZATION] Predicted Pocket Centroid vs Real Holo Ligand (222 Test PDBs)")
    print("=" * 116)
    print(f"  {'Model':42s} | {'Top1 DCA<=4A':>12s} {'Top3 DCA<=4A':>12s} {'Top1 DCC<=4A':>12s} {'Top1 DCC<=6A':>12s} {'Med DCA':>8s} {'Top1 F1':>8s}")
    print("  " + "-" * 112)
    for vkey, vlabel in display_order:
        pm = pocket_stats[vkey]
        print(
            f"  {vlabel:42s} | {pm['top1_lig_dca4_pct']:11.2f}% {pm['top3_lig_dca4_pct']:11.2f}% "
            f"{pm['top1_lig_dcc4_pct']:11.2f}% {pm['top1_lig_dcc6_pct']:11.2f}% "
            f"{pm['median_lig_dca_A']:6.2f} A {pm['top1_pocket_f1']:8.4f}"
        )

    # Print Paired Wilcoxon + Holm-Bonferroni
    print("\n" + "=" * 116)
    print("[STATISTICAL RIGOR] Paired Per-Protein Wilcoxon Tests + Holm-Bonferroni Correction (222 Test PDBs)")
    print("=" * 116)
    cand_pairs = [
        ("dual_full_aux", "plm650_only", "DynaCrypt Dual vs PLM-Only (650M)"),
        ("dual_dyn",      "plm650_only", "Dual Global-Dyn vs PLM-Only (650M)"),
        ("dual_full_aux", "dual_nodym",  "DynaCrypt Dual vs Dual No-Dynamics"),
        ("dual_dyn",      "dual_nodym",  "Dual Global-Dyn vs Dual No-Dynamics"),
        ("dual_full_aux", "dual_dyn",    "DynaCrypt Dual (Full+Aux) vs Dual Global-Dyn"),
    ]
    wilc_rows = []
    for a, b, desc in cand_pairs:
        if a not in ens_metrics or b not in ens_metrics:
            continue
        aa, ab = np.array(ens_metrics[a]["per_prot_auroc"]), np.array(ens_metrics[b]["per_prot_auroc"])
        pa, pb = np.array(ens_metrics[a]["per_prot_auprc"]), np.array(ens_metrics[b]["per_prot_auprc"])
        _, p_auc = wilcoxon(aa, ab) if np.any(aa != ab) else (0.0, 1.0)
        _, p_ap = wilcoxon(pa, pb) if np.any(pa != pb) else (0.0, 1.0)
        wilc_rows.append({
            "pair": f"{a}_vs_{b}", "desc": desc,
            "d_auc_pct": round(float(np.mean(aa - ab) * 100), 3), "p_auc_raw": float(p_auc), "wins_auc": f"{int(np.sum(aa > ab))}/{len(aa)}",
            "d_ap_pct": round(float(np.mean(pa - pb) * 100), 3),  "p_ap_raw": float(p_ap),   "wins_ap": f"{int(np.sum(pa > pb))}/{len(pa)}",
        })
    if wilc_rows:
        adj_auc = holm_bonferroni([r["p_auc_raw"] for r in wilc_rows])
        adj_ap = holm_bonferroni([r["p_ap_raw"] for r in wilc_rows])
        for r, pa_h, pap_h in zip(wilc_rows, adj_auc, adj_ap):
            r["p_auc_holm"], r["p_ap_holm"] = pa_h, pap_h
            print(
                f"  {r['desc']:45s} | dAUC={r['d_auc_pct']:+6.2f}% (p_holm={pa_h:.2e}, {r['wins_auc']}) | "
                f"dAP={r['d_ap_pct']:+6.2f}% (p_holm={pap_h:.2e}, {r['wins_ap']})"
            )

    # Interpretable Gate Analysis + Biophysical Audits
    print("\n" + "=" * 116)
    print("[INTERPRETABILITY & BIOPHYSICAL AUDITS] Modality Gates, Cryptic-vs-Static, pRMSD, Loops")
    print("=" * 116)
    gate_audit = {}
    for vkey in [v[0] for v in variants]:
        g_crypt, g_nonc, g_other = [], [], []
        for i, pid in enumerate(test_pids):
            r = phys_records[pid]
            yc = r["y_cryptic"].astype(bool)
            yn = r["y_noncryptic"].astype(bool) & (~yc)
            yo = (~yc) & (~yn)
            g = ens_gates[vkey][i]
            g_crypt.append(g[yc])
            if np.any(yn):
                g_nonc.append(g[yn])
            g_other.append(g[yo])
        mc = np.concatenate(g_crypt).mean(axis=0)
        mo = np.concatenate(g_other).mean(axis=0)
        gate_audit[vkey] = {
            "cryptic_gates_gnn_plm_anc": [round(float(x), 4) for x in mc],
            "other_gates_gnn_plm_anc":   [round(float(x), 4) for x in mo],
        }
        print(
            f"  [Gate {vkey:13s}] Cryptic (GNN/PLM/Anchor)=({mc[0]:.3f}, {mc[1]:.3f}, {mc[2]:.3f}) | "
            f"Background=({mo[0]:.3f}, {mo[1]:.3f}, {mo[2]:.3f})"
        )

    # Cryptic vs Static
    c_vs_s = {}
    print("\n  [1] Cryptic vs Non-Cryptic Static Pocket Discrimination:")
    for vkey, _ in display_order:
        pc, pn = [], []
        for i, pid in enumerate(test_pids):
            r = phys_records[pid]
            yc = r["y_cryptic"].astype(bool)
            yn = r["y_noncryptic"].astype(bool) & (~yc)
            if np.any(yn):
                pc.append(ens_preds[vkey][i][yc])
                pn.append(ens_preds[vkey][i][yn])
        if pc:
            ac, an = np.concatenate(pc), np.concatenate(pn)
            auc_cs = fast_auroc(np.concatenate([np.ones(len(ac)), np.zeros(len(an))]), np.concatenate([ac, an]))
            c_vs_s[vkey] = round(auc_cs * 100, 2)
            print(f"      {vkey:16s} | AUROC(Cryptic vs Static)={auc_cs*100:5.2f}% | P(Crypt)={ac.mean():.4f} vs P(Static)={an.mean():.4f}")

    # pRMSD Stratification
    prmsd_audit = {}
    print("\n  [2] Opening-Magnitude Stratification (pRMSD):")
    for rname, cond in [("Moderate (<=3.0 A)", lambda x: x <= 3.0), ("Large (>3.0 A)", lambda x: x > 3.0), ("Severe (>4.0 A)", lambda x: x > 4.0)]:
        idxs = [i for i, p in enumerate(test_pids) if not math.isnan(phys_records[p]["max_prmsd"]) and cond(phys_records[p]["max_prmsd"])]
        if not idxs:
            continue
        sub_y = np.concatenate([test_y_list[i] for i in idxs])
        res_r = {"n_pdbs": len(idxs)}
        line = f"      {rname:18s} (n={len(idxs):3d}) | "
        for vkey, _ in display_order:
            sub_p = np.concatenate([ens_preds[vkey][i] for i in idxs])
            a, ap = fast_auroc(sub_y, sub_p) * 100, fast_auprc(sub_y, sub_p) * 100
            res_r[vkey] = {"auroc": round(a, 2), "auprc": round(ap, 2)}
            line += f"{vkey.split('_')[-1]}: {a:.2f}/{ap:.2f} | "
        prmsd_audit[rname] = res_r
        print(line)

    # Flexible Loop Trap
    loop_audit = {}
    print("\n  [3] Flexible-Loop Trap Audit (Non-cryptic high-MSF protruding loops):")
    for vkey, _ in display_order:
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

    report = {
        "config": {
            "backbone": "facebook/esm2_t33_650M_UR50D (1280D, float16)",
            "architecture": "Decoupled Dual-Stream DynaCrypt-EGNN (Noise=0.15, Drop=0.55, WD=0.25, EMA=0.97-warmup)",
            "seeds": args.seeds, "variants": [v[0] for v in variants],
            "epochs": args.epochs, "lr_gnn": args.lr_gnn, "lr_plm": args.lr_plm,
            "runtime_min": round((time.perf_counter() - t_all) / 60.0, 2),
        },
        "seed_mean_std": seed_stats,
        "ensemble_metrics": {k: {"oof": v["oof"], "test": v["test"]} for k, v in ens_metrics.items()},
        "holo_ligand_3d_localization": pocket_stats,
        "wilcoxon_holm_bonferroni": wilc_rows,
        "gate_interpretability": gate_audit,
        "cryptic_vs_static_auroc": c_vs_s,
        "prmsd_audit": prmsd_audit,
        "flexible_loop_audit": loop_audit,
    }
    rep_file = out_path / "step6b_dualstream_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    atomic_torch_save({"test_pids": test_pids, "ens_preds": ens_preds, "ens_gates": ens_gates}, out_path / "step6b_dualstream_preds.pt")

    print("\n" + "=" * 102)
    print(f"[DONE] Step 6b Completed in {(time.perf_counter()-t_all)/60.0:.2f} min!")
    print(f"  Full JSON Report  : {rep_file}")
    print(f"  Predictions+Gates : {out_path / 'step6b_dualstream_preds.pt'}")
    print(f"  Model Checkpoints : {ckpt_dir}")
    print("=" * 102)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--data_dir", type=str, default=r"D:\DynaCrypt_EGNN\data\CryptoBench")
    parser.add_argument("--step6_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--variants", type=str, nargs="+", default=[v[0] for v in ALL_VARIANTS])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--lr_gnn", type=float, default=1.8e-3)
    parser.add_argument("--lr_plm", type=float, default=4.0e-4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args)
