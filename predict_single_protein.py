r"""
DynaCrypt-EGNN Dual — Standalone Single-Protein Inference & 3D Pocket Localization Script.

Bit-for-bit aligned with `step2_build_cryptobench_physics.py`, `step6b_dualstream_650m.py`,
and `step8c_phys_3seed_multichain.py` from the JCIM manuscript.

Predicts per-residue cryptic binding-site probabilities and 3D docking centers (via OOF-tuned
weighted mean-shift clustering) directly from any experimental apo or AlphaFold2 `.cif` / `.pdb`
structure on CPU or GPU — with zero MD simulations, zero MSAs, and zero Biopython dependency.

Supports two deployment modes using the released 12-checkpoint ensembles (3 seeds x 4 folds):
  1. `--mode dual` (Default, Flagship DynaCrypt-EGNN Dual, 76,639 trainable params + frozen ESM-2 650M):
       Best overall ranking, calibration, and single-chain accuracy (89.14% AUROC, 42.08% AUPRC).
       Use `--variant dual_full_noaux` (1,0) to maximize Top-1 DCA <= 4 A (50.45% / 54.64% single-chain).
  2. `--mode phys` (0-PLM Pure Physics + GNM/ANM, 27,617 params):
       Zero language-model download, sub-second CPU runtime, highest pooled multi-chain AUROC (88.88%).

Quickstart Examples:
  1) Flagship Dual-Stream inference on monomer 1G59 (chain A):
     python predict_single_protein.py --input examples/1g59.cif --chains A --ckpt_dir checkpoints --mode dual

  2) Ultra-fast 0-PLM Physics+GNM/ANM inference on multi-chain 5H8K (chains I, J) + E(3) self-test:
     python predict_single_protein.py --input examples/5h8k.cif --chains I J --ckpt_dir checkpoints --mode phys --verify_e3
"""

import argparse
import csv
import json
import math
import os
import shlex
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# ==============================================================================
# 1. Exact Biophysical Scales & Indices (Bit-Exact Parity with Step 2 & Step 6b)
# ==============================================================================
GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]
PACKING_KEY_IDX = [19, 20, 23, 25]  # heavy_c10, micro_void_ratio, hse_up, concavity

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K", "SEP": "S", "TPO": "T",
    "PTR": "Y", "CSO": "C", "CME": "C", "CSD": "C", "CSS": "C",
    "KCX": "K", "MLY": "K", "M3L": "K", "HYP": "P", "PCA": "E",
    "LLP": "K", "OCS": "C", "ALY": "K", "DAL": "A", "DVA": "V",
}

KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2, "X": 0.0,
}
WW_SCALE = {
    "W": 1.85, "F": 1.13, "Y": 0.94, "L": 0.56, "I": 0.31, "C": 0.24, "M": 0.23,
    "G": -0.01, "V": -0.07, "S": -0.13, "T": -0.14, "A": -0.17, "H": -0.17,
    "N": -0.42, "P": -0.45, "Q": -0.58, "R": -0.81, "K": -0.99, "D": -1.23, "E": -2.02, "X": 0.0,
}
CHARGE_SCALE = {"K": 1.0, "R": 1.0, "H": 0.25, "D": -1.0, "E": -1.0}
POLAR_SET = set("RNDEQHKSTY")
AROMATIC_SET = set("FWYH")
VOL_SCALE = {
    "G": 0.00, "A": 0.17, "S": 0.17, "C": 0.29, "D": 0.30, "P": 0.31, "N": 0.32,
    "T": 0.33, "E": 0.46, "V": 0.48, "Q": 0.50, "H": 0.55, "M": 0.61, "I": 0.63,
    "L": 0.63, "K": 0.64, "R": 0.68, "F": 0.77, "Y": 0.79, "W": 1.00, "X": 0.45,
}
FLEX_SCALE = {
    "K": 1.09, "S": 1.05, "G": 1.03, "P": 1.05, "D": 1.03, "E": 1.09, "Q": 1.04,
    "N": 1.05, "R": 1.01, "T": 1.00, "A": 0.98, "H": 0.95, "V": 0.93, "L": 0.94,
    "I": 0.93, "M": 0.95, "Y": 0.93, "F": 0.91, "W": 0.90, "C": 0.91, "X": 0.98,
}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


# ==============================================================================
# 2. Pure-Python mmCIF & PDB Parser (Exact Parity with Step 2)
# ==============================================================================
def _split_cif_line(line: str):
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def parse_mmcif_chains(cif_text: str, target_chains: set):
    lines = cif_text.splitlines()
    n_lines = len(lines)
    i = 0
    col_map = {}
    in_atom_site = False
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
                in_atom_site = True
                break
            i = j
        else:
            i += 1
    if not in_atom_site:
        return []

    idx_group = col_map.get("_atom_site.group_PDB")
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
        return []

    max_needed = max(x for x in [
        idx_group, idx_atom, idx_alt, idx_comp, idx_chain, idx_seq,
        idx_ins, idx_x, idx_y, idx_z, idx_sym, idx_model,
    ] if x is not None)

    res_order, res_data = [], {}
    first_model = None
    while i < n_lines:
        s = lines[i].strip()
        if not s or s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
            if s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
                break
            i += 1
            continue
        toks = _split_cif_line(s)
        i += 1
        if len(toks) <= max_needed:
            continue
        if idx_model is not None:
            m = toks[idx_model]
            if first_model is None:
                first_model = m
            elif m != first_model:
                continue
        chain = toks[idx_chain]
        if target_chains and chain not in target_chains:
            continue
        comp = toks[idx_comp].upper()
        aa1 = AA3_TO_1.get(comp)
        if aa1 is None:
            continue
        el = toks[idx_sym].upper() if idx_sym is not None else ""
        if el in ("H", "D"):
            continue
        atom_name = toks[idx_atom].strip("\"'")
        if atom_name.startswith("H"):
            continue
        alt = toks[idx_alt] if idx_alt is not None else "."
        if alt not in (".", "?", "A", "1"):
            continue
        seq_id = toks[idx_seq]
        ins = toks[idx_ins] if idx_ins is not None else "?"
        if ins in (".", "?"):
            ins = ""
        rkey = (chain, seq_id, ins)
        if rkey not in res_data:
            res_order.append(rkey)
            res_data[rkey] = {"chain": chain, "seq_id": seq_id, "ins_code": ins, "res_name": comp, "aa1": aa1, "atoms": {}, "elements": {}}
        if atom_name not in res_data[rkey]["atoms"]:
            try:
                res_data[rkey]["atoms"][atom_name] = (float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z]))
                res_data[rkey]["elements"][atom_name] = el or atom_name[0]
            except ValueError:
                continue

    return _finalize_residues(res_order, res_data)


def parse_pdb_chains(pdb_text: str, target_chains: set):
    res_order, res_data = [], {}
    seen_model = False
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec == "MODEL":
            if seen_model:
                break
            seen_model = True
            continue
        if rec == "ENDMDL" and seen_model:
            break
        if rec not in ("ATOM", "HETATM") or len(line) < 54:
            continue
        alt = line[16].strip()
        if alt not in ("", "A", "1"):
            continue
        chain = line[21].strip() or "A"
        if target_chains and chain not in target_chains:
            continue
        comp = line[17:20].strip().upper()
        aa1 = AA3_TO_1.get(comp)
        if aa1 is None:
            continue
        atom_name = line[12:16].strip()
        el = line[76:78].strip().upper() if len(line) >= 78 else atom_name[0].upper()
        if el in ("H", "D") or atom_name.upper().startswith("H"):
            continue
        seq_id = line[22:26].strip()
        ins = line[26].strip()
        rkey = (chain, seq_id, ins)
        if rkey not in res_data:
            res_order.append(rkey)
            res_data[rkey] = {"chain": chain, "seq_id": seq_id, "ins_code": ins, "res_name": comp, "aa1": aa1, "atoms": {}, "elements": {}}
        if atom_name not in res_data[rkey]["atoms"]:
            try:
                res_data[rkey]["atoms"][atom_name] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                res_data[rkey]["elements"][atom_name] = el or atom_name[0]
            except ValueError:
                continue
    return _finalize_residues(res_order, res_data)


def _finalize_residues(res_order, res_data):
    residues = []
    for rkey in res_order:
        rd = res_data[rkey]
        atoms = rd["atoms"]
        if "CA" not in atoms:
            continue
        ca = np.array(atoms["CA"], dtype=np.float64)
        heavy_arr = np.array(list(atoms.values()), dtype=np.float64)
        sc_list = [v for k, v in atoms.items() if k not in BACKBONE_ATOMS]
        sc_centroid = np.mean(np.array(sc_list, dtype=np.float64), axis=0) if sc_list else ca.copy()
        chain, seq_id, ins = rd["chain"], rd["seq_id"], rd["ins_code"]
        residues.append({
            "chain": chain,
            "seq_id": seq_id,
            "ins_code": ins,
            "res_name": rd["res_name"],
            "key_exact": f"{chain}_{seq_id}{ins}",
            "aa1": rd["aa1"],
            "ca": ca,
            "sc_centroid": sc_centroid,
            "heavy_atoms": heavy_arr,
            "atoms": atoms,
            "elements": rd["elements"],
        })
    return residues


def parse_structure_file(struct_path: Path, chains_filter: list = None):
    text = struct_path.read_text(encoding="utf-8", errors="replace")
    target = set(chains_filter) if chains_filter else set()
    ext = struct_path.suffix.lower()
    residues = parse_mmcif_chains(text, target) if ext in (".cif", ".mmcif") else parse_pdb_chains(text, target)
    if len(residues) < 17:
        raise ValueError(f"Structure {struct_path} yielded only {len(residues)} valid residues (chains={chains_filter}). Need >= 17.")
    return residues


# ==============================================================================
# 3. Exact Step 2 E(3)-Invariant Analytical Dynamics & Packing Engine (41D / 10D)
# ==============================================================================
def _zscore(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


def compute_gnm_and_corr(ca: np.ndarray, cutoff: float = 10.0):
    N = ca.shape[0]
    D = cdist(ca, ca, metric="euclidean").astype(np.float32)
    A = ((D <= cutoff) & (D > 1e-5)).astype(np.float32)
    deg = A.sum(axis=1)
    K = np.diag(deg) - A

    evals, evecs = eigh(K, driver="evd", overwrite_a=True, check_finite=False)
    nz = evals > 1e-5
    evals_nz = evals[nz].astype(np.float64)
    evecs_nz = evecs[:, nz].astype(np.float64)
    if len(evals_nz) == 0:
        return np.zeros((N, 7), dtype=np.float32), np.zeros((N, N), dtype=np.float32)

    inv_ev = 1.0 / evals_nz
    msf_all = (evecs_nz ** 2) @ inv_ev
    msf_all = msf_all / (msf_all.mean() + 1e-8)

    k3 = min(3, len(evals_nz))
    msf_s3 = (evecs_nz[:, :k3] ** 2) @ inv_ev[:k3]
    msf_s3 = msf_s3 / (msf_s3.mean() + 1e-8)

    k10 = min(10, len(evals_nz))
    msf_s10 = (evecs_nz[:, :k10] ** 2) @ inv_ev[:k10]
    msf_s10 = msf_s10 / (msf_s10.mean() + 1e-8)

    hinge = 1.0 / (msf_s3 + 0.15)
    hinge = (hinge - hinge.mean()) / (hinge.std() + 1e-8)

    W10 = evecs_nz[:, :k10] * np.sqrt(inv_ev[:k10])[None, :]
    C_raw = W10 @ W10.T
    diag_c = np.maximum(np.diag(C_raw), 1e-12)
    C_norm = (C_raw / np.sqrt(np.outer(diag_c, diag_c))).astype(np.float32)
    np.clip(C_norm, -1.0, 1.0, out=C_norm)

    local_mask = (D <= 12.0) & (D > 1e-5)
    long_mask = D > 15.0
    local_corr = np.where(local_mask.sum(axis=1) > 0, (C_norm * local_mask).sum(axis=1) / np.maximum(local_mask.sum(axis=1), 1.0), 0.0)
    long_abs_corr = np.where(long_mask.sum(axis=1) > 0, (np.abs(C_norm) * long_mask).sum(axis=1) / np.maximum(long_mask.sum(axis=1), 1.0), 0.0)

    feats = np.stack([
        np.clip(msf_all, 0.0, 10.0),
        np.clip(msf_s3, 0.0, 10.0),
        np.clip(msf_s10, 0.0, 10.0),
        np.clip(hinge, -5.0, 5.0),
        local_corr,
        long_abs_corr,
        deg / 20.0,
    ], axis=1).astype(np.float32)
    return feats, C_norm


def compute_anm_feats(ca: np.ndarray, cutoff: float = 15.0, n_modes: int = 20, max_exact_n: int = 1000) -> np.ndarray:
    N = ca.shape[0]
    if N < 10:
        return np.zeros((N, 3), dtype=np.float32)

    stride = 1
    if N > max_exact_n:
        stride = int(math.ceil(N / max_exact_n))
        ca_sub = ca[::stride]
    else:
        ca_sub = ca

    M_n = ca_sub.shape[0]
    diff = (ca_sub[:, None, :] - ca_sub[None, :, :]).astype(np.float32)
    dist2 = np.sum(diff ** 2, axis=-1)
    eff_cut = cutoff * (1.0 + 0.15 * (stride - 1))
    mask = (dist2 <= eff_cut ** 2) & (dist2 > 1e-6)
    inv_d2 = np.zeros_like(dist2)
    inv_d2[mask] = 1.0 / dist2[mask]

    H_blocks = -diff[:, :, :, None] * diff[:, :, None, :] * inv_d2[:, :, None, None]
    diag_blocks = -np.sum(H_blocks, axis=1)
    idx = np.arange(M_n)
    H_blocks[idx, idx] = diag_blocks
    H = H_blocks.transpose(0, 2, 1, 3).reshape(3 * M_n, 3 * M_n)
    del H_blocks, diff, dist2, inv_d2

    k_max = min(3 * M_n - 1, 6 + n_modes)
    evals, evecs = eigh(H, subset_by_index=[0, k_max], driver="evr", overwrite_a=True, check_finite=False)
    del H

    nz = evals > 1e-4
    evals_nz = evals[nz][:n_modes].astype(np.float64)
    evecs_nz = evecs[:, nz][:, :n_modes].astype(np.float64)
    if len(evals_nz) == 0:
        return np.zeros((N, 3), dtype=np.float32)

    V = evecs_nz.reshape(M_n, 3, len(evals_nz))
    Vw = V * np.sqrt(1.0 / evals_nz)[None, None, :]
    C3 = np.einsum("iam,ibm->iab", Vw, Vw)
    ceigs = np.maximum(np.linalg.eigvalsh(C3), 1e-12)

    msf = ceigs.sum(axis=1)
    msf_norm = msf / (msf.mean() + 1e-8)
    aniso = ceigs[:, 2] / (msf + 1e-12)
    stiff = 1.0 / (msf_norm + 0.15)
    stiff = (stiff - stiff.mean()) / (stiff.std() + 1e-8)

    sub_feats = np.stack([
        np.clip(msf_norm, 0.0, 10.0),
        np.clip(aniso, 0.33, 1.0),
        np.clip(stiff, -5.0, 5.0),
    ], axis=1).astype(np.float32)

    if stride == 1:
        return sub_feats
    src_pos = np.arange(M_n) * stride
    full_pos = np.arange(N)
    out = np.zeros((N, 3), dtype=np.float32)
    for col in range(3):
        out[:, col] = np.interp(full_pos, src_pos, sub_feats[:, col])
    return out


def compute_packing_concavity_and_vectors(ca: np.ndarray, sc: np.ndarray, all_heavy: np.ndarray, heavy_res_idx: np.ndarray):
    N = ca.shape[0]
    D = cdist(ca, ca, metric="euclidean").astype(np.float32)
    D_no_self = D.copy()
    np.fill_diagonal(D_no_self, 1e9)

    c6 = (D_no_self <= 6.5).sum(axis=1).astype(np.float32)
    c10 = (D_no_self <= 10.0).sum(axis=1).astype(np.float32)
    c14 = (D_no_self <= 14.0).sum(axis=1).astype(np.float32)
    c20 = (D_no_self <= 20.0).sum(axis=1).astype(np.float32)

    micro_void = (c14 - c6) / (c14 + 1.0)
    shell_grad = (c10 / 20.0) - (c20 / 80.0)
    k_nn = min(6, max(1, N - 1))
    d_6th = np.partition(D_no_self, k_nn - 1, axis=1)[:, k_nn - 1] / 12.0

    tree = cKDTree(all_heavy)
    neighbors_heavy = tree.query_ball_point(sc, r=10.0)
    heavy_c10 = np.zeros(N, dtype=np.float32)
    for idx_i, nbrs in enumerate(neighbors_heavy):
        if nbrs:
            heavy_c10[idx_i] = float(np.sum(heavy_res_idx[nbrs] != idx_i))
    heavy_c10_scaled = heavy_c10 / 120.0

    vec = sc - ca
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    u_hat = np.zeros((N, 3), dtype=np.float64)
    good = norms[:, 0] > 1e-4
    u_hat[good] = vec[good] / norms[good]
    for i in np.where(~good)[0]:
        m10 = D_no_self[i] <= 10.0
        if np.any(m10):
            away = ca[i] - ca[m10].mean(axis=0)
            n_a = np.linalg.norm(away)
            if n_a > 1e-5:
                u_hat[i] = away / n_a
                continue
        u_hat[i] = np.array([1.0, 0.0, 0.0])

    hse_up = np.zeros(N, dtype=np.float32)
    hse_down = np.zeros(N, dtype=np.float32)
    concavity = np.zeros(N, dtype=np.float32)
    planarity = np.zeros(N, dtype=np.float32)

    for i in range(N):
        m13 = D_no_self[i] <= 13.0
        if np.any(m13):
            dots = (ca[m13] - ca[i]) @ u_hat[i]
            hse_up[i] = float(np.sum(dots >= 0.0)) / 30.0
            hse_down[i] = float(np.sum(dots < 0.0)) / 30.0
        m12 = D_no_self[i] <= 12.0
        if np.any(m12):
            concavity[i] = float((ca[m12].mean(axis=0) - ca[i]) @ u_hat[i]) / 6.0
        m10 = D_no_self[i] <= 10.0
        if np.sum(m10) >= 4:
            pts = ca[m10] - ca[m10].mean(axis=0)
            cov = (pts.T @ pts) / pts.shape[0]
            eigs = np.maximum(np.linalg.eigvalsh(cov), 1e-8)
            planarity[i] = float(eigs[0] / (eigs.sum() + 1e-8))

    geo12 = np.stack([
        c6 / 10.0, c10 / 25.0, c14 / 50.0, c20 / 100.0,
        heavy_c10_scaled, micro_void, shell_grad, d_6th,
        hse_up, hse_down, concavity, planarity,
    ], axis=1).astype(np.float32)
    return geo12, u_hat.astype(np.float32), D


def build_single_structure_graph(residues: list, k_neighbors: int = 16):
    N = len(residues)
    ca = np.stack([r["ca"] for r in residues], axis=0)
    sc = np.stack([r["sc_centroid"] for r in residues], axis=0)
    all_heavy = np.concatenate([r["heavy_atoms"] for r in residues], axis=0)
    heavy_res_idx = np.concatenate([np.full(len(r["heavy_atoms"]), idx, dtype=np.int32) for idx, r in enumerate(residues)])

    # 1. Analytical Dynamics (15D)
    gnm7, C_norm = compute_gnm_and_corr(ca, cutoff=10.0)
    anm3 = compute_anm_feats(ca, cutoff=15.0, n_modes=20)
    dyn_z5 = np.stack([
        _zscore(gnm7[:, 0]), _zscore(gnm7[:, 1]), _zscore(gnm7[:, 4]),
        _zscore(gnm7[:, 5]), _zscore(anm3[:, 1]),
    ], axis=1)
    dyn15 = np.concatenate([gnm7, anm3, dyn_z5], axis=1)

    # 2. Sub-surface Packing & Concavity Geometry (17D)
    geo12, u_hat, D_ca = compute_packing_concavity_and_vectors(ca, sc, all_heavy, heavy_res_idx)
    geo_z5 = np.stack([
        _zscore(geo12[:, 4]), _zscore(geo12[:, 5]), _zscore(geo12[:, 8]),
        _zscore(geo12[:, 10]), _zscore(geo12[:, 7]),
    ], axis=1)
    geo17 = np.concatenate([geo12, geo_z5], axis=1)

    # 3. Biophysical + Sequence Context (9D)
    bio9 = np.zeros((N, 9), dtype=np.float32)
    chains = [r["chain"] for r in residues]
    chain_pos = defaultdict(list)
    for idx, ch in enumerate(chains):
        chain_pos[ch].append(idx)
    rel_pos = np.zeros(N, dtype=np.float32)
    for ch, idxs in chain_pos.items():
        L_ch = max(1, len(idxs) - 1)
        for rank, idx in enumerate(idxs):
            rel_pos[idx] = rank / L_ch

    log_n = math.log(max(N, 2)) / 6.0
    for i, r in enumerate(residues):
        aa = r["aa1"]
        bio9[i, 0] = KD_SCALE.get(aa, 0.0) / 4.5
        bio9[i, 1] = WW_SCALE.get(aa, 0.0) / 2.0
        bio9[i, 2] = CHARGE_SCALE.get(aa, 0.0)
        bio9[i, 3] = 1.0 if aa in POLAR_SET else 0.0
        bio9[i, 4] = 1.0 if aa in AROMATIC_SET else 0.0
        bio9[i, 5] = VOL_SCALE.get(aa, 0.45)
        bio9[i, 6] = (FLEX_SCALE.get(aa, 0.98) - 0.98) * 10.0
        bio9[i, 7] = rel_pos[i]
        bio9[i, 8] = log_n

    x_phys = np.concatenate([dyn15, geo17, bio9], axis=1).astype(np.float32)

    # 4. E(3)-Invariant kNN Graph + 10D Dynamical Edge Attributes
    k_eff = min(k_neighbors, max(1, N - 1))
    D_tmp = D_ca.copy()
    np.fill_diagonal(D_tmp, 1e9)
    nbr_idx = np.argpartition(D_tmp, k_eff - 1, axis=1)[:, :k_eff]

    src = np.repeat(np.arange(N, dtype=np.int32), k_eff)
    dst = nbr_idx.reshape(-1).astype(np.int32)

    diff_ca = ca[dst] - ca[src]
    d_ca_e = np.linalg.norm(diff_ca, axis=1).astype(np.float32)
    d_sc_e = np.linalg.norm(sc[dst] - sc[src], axis=1).astype(np.float32)
    e_hat = diff_ca / np.maximum(d_ca_e[:, None], 1e-6)

    rbf_centers = np.array([4.0, 7.0, 10.0, 14.0], dtype=np.float32)
    rbf = np.exp(-((d_ca_e[:, None] - rbf_centers[None, :]) ** 2) / (2.0 * 2.5 ** 2))
    cos_u_e = np.sum(u_hat[src] * e_hat, axis=1).astype(np.float32)
    cos_u_u = np.sum(u_hat[src] * u_hat[dst], axis=1).astype(np.float32)
    same_chain = np.array([chains[s] == chains[d] for s, d in zip(src, dst)], dtype=bool)
    seq_sep = np.where(same_chain, np.log1p(np.abs(dst - src)) / 5.0, 1.5).astype(np.float32)
    dyn_corr_e = C_norm[src, dst].astype(np.float32)

    edge_attr = np.concatenate([
        (d_ca_e / 15.0)[:, None],
        (d_sc_e / 15.0)[:, None],
        rbf,
        cos_u_e[:, None],
        cos_u_u[:, None],
        seq_sep[:, None],
        dyn_corr_e[:, None],
    ], axis=1).astype(np.float32)

    return {
        "x_phys": x_phys,
        "ca_coords": ca.astype(np.float32),
        "nbr_idx": nbr_idx.astype(np.int64),
        "edge_attr": edge_attr.reshape(N, k_eff, 10),
    }


def verify_e3_invariance(residues: list, graph_ref: dict):
    rng = np.random.default_rng(2026)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) > 0:
        Q[:, 0] *= -1.0  # improper orthogonal reflection (det Q = -1)
    t = np.array([123.4, -567.8, 891.2], dtype=np.float64)

    res_tr = [
        {
            **r,
            "ca": r["ca"] @ Q.T + t,
            "sc_centroid": r["sc_centroid"] @ Q.T + t,
            "heavy_atoms": r["heavy_atoms"] @ Q.T + t,
        }
        for r in residues
    ]
    g2 = build_single_structure_graph(res_tr, k_neighbors=graph_ref["nbr_idx"].shape[1])
    max_n = float(np.max(np.abs(g2["x_phys"] - graph_ref["x_phys"])))
    N, K = graph_ref["nbr_idx"].shape
    ea_map = {(i, int(graph_ref["nbr_idx"][i, j])): graph_ref["edge_attr"][i, j] for i in range(N) for j in range(K)}
    eb_map = {(i, int(g2["nbr_idx"][i, j])): g2["edge_attr"][i, j] for i in range(N) for j in range(K)}
    max_e = max(float(np.max(np.abs(ea_map[k] - eb_map[k]))) for k in ea_map if k in eb_map)
    print(f"  [E(3) SELF-TEST (det Q = -1)] max |delta node| = {max_n:.2e} | max |delta edge| = {max_e:.2e}")
    return max_n, max_e


# ==============================================================================
# 4. Frozen ESM-2 (650M) Per-Chain Extractor
# ==============================================================================
def extract_esm2_650m_embeddings(residues: list, model_name: str = "facebook/esm2_t33_650M_UR50D", device: str = "cpu"):
    from transformers import AutoModel, AutoTokenizer

    N = len(residues)
    emb_full = np.zeros((N, 1280), dtype=np.float16)
    chain_groups = defaultdict(list)
    for idx, r in enumerate(residues):
        chain_groups[r["chain"]].append((idx, r["aa1"]))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    esm_model = AutoModel.from_pretrained(model_name).to(device)
    esm_model.eval()

    max_win = 1022
    with torch.inference_mode():
        for _, res_list in chain_groups.items():
            idxs = [r_i for r_i, _ in res_list]
            seq = "".join(aa for _, aa in res_list)
            L = len(seq)
            if L <= max_win:
                toks = tokenizer(seq, return_tensors="pt", add_special_tokens=True).to(device)
                emb_full[idxs] = esm_model(**toks).last_hidden_state[0, 1 : L + 1].cpu().numpy().astype(np.float16)
            else:
                acc = np.zeros((L, 1280), dtype=np.float32)
                cnt = np.zeros((L, 1), dtype=np.float32)
                for st in range(0, L, 512):
                    en = min(L, st + max_win)
                    sub = seq[st:en]
                    toks = tokenizer(sub, return_tensors="pt", add_special_tokens=True).to(device)
                    acc[st:en] += esm_model(**toks).last_hidden_state[0, 1 : len(sub) + 1].cpu().numpy().astype(np.float32)
                    cnt[st:en] += 1.0
                    if en == L:
                        break
                emb_full[idxs] = (acc / np.maximum(cnt, 1.0)).astype(np.float16)
    return emb_full


# ==============================================================================
# 5. Model Definitions (Exact Checkpoint Compatibility with Step 6b & Step 8c)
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
        agg = torch.einsum("nkb,nkbd->nbd", ew * ng, v[nbr_idx]).reshape(N, self.hidden_dim)
        return self.norm(h + self.out_mlp(torch.cat([h, agg, h - agg], dim=-1)))


class DualStreamDynaCryptEGNN(nn.Module):
    def __init__(self, phys_dim=41, anchor_dim=14, edge_dim=10, plm_dim=1280, plm_proj_dim=32, hidden_dim=48, n_layers=2, dropout=0.25, plm_dropout=0.55, use_aux_pocket=True):
        super().__init__()
        self.use_aux_pocket = use_aux_pocket
        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
        self.plm_post = nn.Sequential(nn.LayerNorm(plm_proj_dim), nn.SiLU(), nn.Dropout(0.35))
        self.head_plm = nn.Linear(plm_proj_dim, 1)
        self.plm_to_gnn = nn.Sequential(nn.Linear(plm_proj_dim, 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(0.30))
        self.in_proj = nn.Sequential(nn.Linear(phys_dim + 16, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout) for _ in range(n_layers)])
        self.head_gnn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))
        self.anchor_net = nn.Sequential(nn.Linear(anchor_dim, 24), nn.LayerNorm(24), nn.SiLU(), nn.Dropout(0.20), nn.Linear(24, 16), nn.SiLU())
        self.head_anc = nn.Linear(16, 1)
        self.gate_net = nn.Sequential(nn.Linear(hidden_dim + 16 + 16, 24), nn.SiLU(), nn.Linear(24, 3))
        if self.use_aux_pocket:
            self.head_any_pocket = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm, x_anchor):
        z_plm = self.plm_post(self.plm_adapter(self.plm_drop(self.plm_norm(x_plm.float()))))
        logit_plm = self.head_plm(z_plm).squeeze(-1)
        z_br = self.plm_to_gnn(z_plm)
        h = self.in_proj(torch.cat([z_br, x_phys], dim=-1))
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        logit_gnn = self.head_gnn(h).squeeze(-1)
        h_anc = self.anchor_net(x_anchor)
        logit_anc = self.head_anc(h_anc).squeeze(-1)
        gates = F.softmax(self.gate_net(torch.cat([h, h_anc, z_br], dim=-1)), dim=-1)
        logit_fused = gates[:, 0] * logit_gnn + gates[:, 1] * logit_plm + gates[:, 2] * logit_anc
        return logit_fused, gates


class PhysOnlyDynaCryptEGNN(nn.Module):
    def __init__(self, phys_dim=41, edge_dim=10, hidden_dim=48, n_layers=2, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(phys_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([DynaBasisLayer(hidden_dim, edge_dim, n_bases=4, dropout=dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x_phys, nbr_idx, edge_attr):
        h = self.in_proj(x_phys)
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        return self.head(h).squeeze(-1)


# ==============================================================================
# 6. Weighted Mean-Shift 3D Pocket Finder & Pure-Python PyMOL B-Factor PDB Writer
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
        kept.append({"rank": len(kept) + 1, "centroid": c.astype(np.float32), "density_score": float(densities[idx]), "res_idx": members})
        if len(kept) >= 5:
            break
    return kept


def export_bfactor_pdb(residues: list, probs: np.ndarray, out_pdb: Path):
    lines = [
        "REMARK   DynaCrypt-EGNN Predicted Cryptic Probability stored in B-factor column",
        "REMARK   PyMOL: spectrum b, gray90_orange_red, minimum=0.05, maximum=0.65",
    ]
    serial = 1
    for r, pr in zip(residues, probs):
        ch = (r["chain"] or "A")[0]
        resn = r["res_name"][:3]
        try:
            seq_i = int(r["seq_id"])
        except ValueError:
            seq_i = 1
        ins = (r["ins_code"] or " ")[0]
        bf = float(np.clip(pr, 0.0, 1.0))
        for aname, xyz in r["atoms"].items():
            el = r["elements"].get(aname, aname[0])
            afmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
            lines.append(
                f"ATOM  {serial:5d} {afmt} {resn:>3s} {ch}{seq_i:4d}{ins}   "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{bf:6.2f}          {el:>2s}"
            )
            serial = 1 if serial >= 99999 else serial + 1
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# 7. Main Inference Pipeline
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    in_path = Path(args.input)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert in_path.exists(), f"Input structure not found: {in_path}"

    print("=" * 92)
    print(f"[DynaCrypt-EGNN Inference] Input: {in_path.name} | Mode: {args.mode} | Device: {args.device}")
    print("=" * 92)

    t0 = time.perf_counter()
    residues = parse_structure_file(in_path, chains_filter=args.chains)
    graph = build_single_structure_graph(residues, k_neighbors=16)
    x_phys, nbr_idx, edge_attr = graph["x_phys"], graph["nbr_idx"], graph["edge_attr"]
    t_feat_ms = (time.perf_counter() - t0) * 1000.0
    chains_found = sorted(set(r["chain"] for r in residues))
    print(f"  Parsed {len(residues)} residues across chains {chains_found} | GNM/ANM + Graph: {t_feat_ms:.1f} ms")

    if args.verify_e3:
        verify_e3_invariance(residues, graph)

    t_plm_ms = 0.0
    if args.mode == "dual":
        prefix = args.variant
        ckpt_paths = sorted(ckpt_dir.glob(f"{prefix}_seed*_train-*.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No checkpoints matching '{prefix}_seed*_train-*.pt' in {ckpt_dir}")

        if args.esm_pt:
            t_p0 = time.perf_counter()
            x_plm_np = torch.load(args.esm_pt, map_location="cpu", weights_only=False)
            if isinstance(x_plm_np, dict):
                x_plm_np = x_plm_np[in_path.stem.lower()]
            x_plm_np = np.asarray(x_plm_np, dtype=np.float16)
            t_plm_ms = (time.perf_counter() - t_p0) * 1000.0
        else:
            t_p0 = time.perf_counter()
            print(f"  Extracting frozen ESM-2 (650M) embeddings per chain on {args.device}...")
            x_plm_np = extract_esm2_650m_embeddings(residues, device=args.device)
            t_plm_ms = (time.perf_counter() - t_p0) * 1000.0
            print(f"  ESM-2 (650M) extraction complete: {t_plm_ms / 1000.0:.2f} s")

        if len(x_plm_np) != len(residues):
            raise ValueError(f"ESM-2 length ({len(x_plm_np)}) != parsed residues ({len(residues)}). Pass matching --chains!")

        x_anchor_raw = np.concatenate([x_phys[:, GLOBAL_DYN_IDX], x_phys[:, PACKING_KEY_IDX]], axis=1).astype(np.float32)
        nb_t, ea_t, plm_t = torch.from_numpy(nbr_idx), torch.from_numpy(edge_attr), torch.from_numpy(x_plm_np)

        t_inf0 = time.perf_counter()
        probs_all, gates_all = [], []
        with torch.inference_mode():
            for cp in ckpt_paths:
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                m = DualStreamDynaCryptEGNN(
                    phys_dim=ck["phys_dim"], anchor_dim=ck["anchor_dim"], edge_dim=ck["edge_dim"],
                    plm_dim=ck["plm_dim"], plm_proj_dim=32, hidden_dim=ck["hidden_dim"],
                    n_layers=ck["n_layers"], use_aux_pocket=ck["use_aux_pocket"],
                )
                m.load_state_dict(ck["state_dict"])
                m.eval()
                xp_n = torch.from_numpy(np.clip((x_phys - ck["mu_p"]) / ck["sd_p"], -8.0, 8.0).astype(np.float32))
                xa_n = torch.from_numpy(np.clip((x_anchor_raw - ck["mu_a"]) / ck["sd_a"], -8.0, 8.0).astype(np.float32))
                logits, gates = m(xp_n, nb_t, ea_t, plm_t, xa_n)
                probs_all.append(torch.sigmoid(logits / float(ck["T"])).cpu().numpy())
                gates_all.append(gates.cpu().numpy())
        t_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        mean_probs = np.mean(probs_all, axis=0).astype(np.float32)
        mean_gates = np.mean(gates_all, axis=0).astype(np.float32)
        oof_thresh = 0.23 if prefix == "dual_full_aux" else 0.22
    else:
        ckpt_paths = sorted(ckpt_dir.glob("phys_dyn_3s_seed*_train-*.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No 0-PLM checkpoints matching 'phys_dyn_3s_seed*_train-*.pt' in {ckpt_dir}")
        nb_t, ea_t = torch.from_numpy(nbr_idx), torch.from_numpy(edge_attr)
        t_inf0 = time.perf_counter()
        probs_all = []
        with torch.inference_mode():
            for cp in ckpt_paths:
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                m = PhysOnlyDynaCryptEGNN(phys_dim=ck["phys_dim"], edge_dim=ck["edge_dim"])
                m.load_state_dict(ck["state_dict"])
                m.eval()
                xp_n = torch.from_numpy(np.clip((x_phys - ck["mu_p"]) / ck["sd_p"], -8.0, 8.0).astype(np.float32))
                logits = m(xp_n, nb_t, ea_t)
                probs_all.append(torch.sigmoid(logits / float(ck["T"])).cpu().numpy())
        t_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        mean_probs = np.mean(probs_all, axis=0).astype(np.float32)
        mean_gates = None
        oof_thresh = 0.17

    t_ms0 = time.perf_counter()
    pockets = extract_pockets_meanshift_3d(graph["ca_coords"], mean_probs, bandwidth=8.5, gamma=1.5, p_min=0.10, merge_radius=5.0)
    t_ms_ms = (time.perf_counter() - t_ms0) * 1000.0

    stem = in_path.stem
    csv_path = out_dir / f"{stem}_residue_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "chain", "res_seq", "ins_code", "res_key", "res_name", "aa1",
            "cryptic_prob", f"is_cryptic_t{oof_thresh:.2f}",
            "gate_gnn", "gate_plm", "gate_anc",
            "gnm_hinge", "gnm_local_corr", "micro_void_ratio", "concavity",
        ])
        for i, r in enumerate(residues):
            g0, g1, g2 = (f"{mean_gates[i,0]:.4f}", f"{mean_gates[i,1]:.4f}", f"{mean_gates[i,2]:.4f}") if mean_gates is not None else ("", "", "")
            w.writerow([
                r["chain"], r["seq_id"], r["ins_code"], r["key_exact"], r["res_name"], r["aa1"],
                f"{mean_probs[i]:.5f}", int(mean_probs[i] >= oof_thresh),
                g0, g1, g2,
                f"{x_phys[i, 3]:.4f}", f"{x_phys[i, 4]:.4f}", f"{x_phys[i, 20]:.4f}", f"{x_phys[i, 25]:.4f}",
            ])

    pockets_json = {
        "input_file": str(in_path),
        "mode": args.mode,
        "variant": args.variant if args.mode == "dual" else "phys_dyn_3s",
        "n_checkpoints": len(ckpt_paths),
        "n_residues": len(residues),
        "chains": chains_found,
        "oof_threshold": oof_thresh,
        "n_predicted_cryptic_residues": int(np.sum(mean_probs >= oof_thresh)),
        "runtime_ms": {
            "parse_and_gnm_anm_graph": round(t_feat_ms, 2),
            "esm2_650m_encoding": round(t_plm_ms, 2),
            "ensemble_forward": round(t_inf_ms, 2),
            "meanshift_3d_clustering": round(t_ms_ms, 2),
            "total_non_plm_ms": round(t_feat_ms + t_inf_ms + t_ms_ms, 2),
        },
        "predicted_pockets_3d": [
            {
                "rank": pk["rank"],
                "centroid_xyz_A": [round(float(v), 3) for v in pk["centroid"]],
                "density_score": round(pk["density_score"], 4),
                "n_lining_residues": int(len(pk["res_idx"])),
                "lining_residues": [residues[int(idx)]["key_exact"] for idx in pk["res_idx"]],
                "mean_residue_prob": round(float(np.mean(mean_probs[pk["res_idx"]])), 4),
            }
            for pk in pockets
        ],
    }
    json_path = out_dir / f"{stem}_pockets.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(pockets_json, f, indent=2)

    pdb_path = out_dir / f"{stem}_bfactor_probs.pdb"
    export_bfactor_pdb(residues, mean_probs, pdb_path)

    print(f"  Ensemble ({len(ckpt_paths)} ckpts) Forward: {t_inf_ms:.1f} ms | Mean-Shift 3D: {t_ms_ms:.1f} ms | Non-PLM Total: {t_feat_ms + t_inf_ms + t_ms_ms:.1f} ms")
    print(f"  Predicted cryptic residues (p >= {oof_thresh:.2f}): {pockets_json['n_predicted_cryptic_residues']} / {len(residues)}")
    print("\n  [Top Predicted 3D Cryptic Pocket Centers (Weighted Mean-Shift, h=8.5 A, gamma=1.5)]")
    for pk in pockets_json["predicted_pockets_3d"][:3]:
        xyz = pk["centroid_xyz_A"]
        print(
            f"    Rank {pk['rank']}: Center = ({xyz[0]:7.2f}, {xyz[1]:7.2f}, {xyz[2]:7.2f}) A | "
            f"Density = {pk['density_score']:6.3f} | Mean P = {pk['mean_residue_prob']:.3f} | "
            f"Lining ({pk['n_lining_residues']}): {', '.join(pk['lining_residues'][:6])}..."
        )
    print(f"\n  [OUTPUTS]")
    print(f"    Residue CSV  : {csv_path}")
    print(f"    Pockets JSON : {json_path}")
    print(f"    PyMOL PDB    : {pdb_path}")
    print("=" * 92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DynaCrypt-EGNN Single-Protein Cryptic Pocket Predictor")
    parser.add_argument("--input",     type=str, required=True, help="Path to input .cif or .pdb structure")
    parser.add_argument("--ckpt_dir",  type=str, default="checkpoints", help="Directory containing 12 trained checkpoints")
    parser.add_argument("--out_dir",   type=str, default="predictions", help="Directory to write CSV, JSON, and PyMOL PDB")
    parser.add_argument("--mode",      type=str, choices=["dual", "phys"], default="dual", help="'dual' (ESM-2 + 3D + GNM/ANM) or 'phys' (0-PLM fast mode)")
    parser.add_argument("--variant",   type=str, default="dual_full_aux", choices=["dual_full_aux", "dual_full_noaux"], help="Dual variant: dual_full_aux (1,1) or dual_full_noaux (1,0)")
    parser.add_argument("--chains",    type=str, nargs="+", default=None, help="Optional chain IDs to retain (default: all chains)")
    parser.add_argument("--esm_pt",    type=str, default=None, help="Optional precomputed float16 ESM-2 embedding .pt file [N, 1280]")
    parser.add_argument("--device",    type=str, default="cpu", help="Device for ESM-2 encoding ('cpu' or 'cuda')")
    parser.add_argument("--verify_e3", action="store_true", help="Run E(3) improper reflection + translation invariance self-test")
    args = parser.parse_args()
    main(args)
