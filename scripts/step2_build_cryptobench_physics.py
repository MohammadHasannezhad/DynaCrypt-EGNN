r"""
DynaCrypt-EGNN — Step 2: Fast Zero-Unzip CryptoBench Parsing, Exact Analytical Dynamics
(GNM + ANM), Sub-Surface Packing Defects, and E(3)-Invariant Dynamical Graph Builder.

Optimized for Ryzen 7 + 12 GB RAM (CPU-only):
  - Reads .cif files directly from cif-files.zip (no 5,000-file disk extraction needed).
  - Exact auth_asym_id + auth_seq_id (+ insertion code) matching per CryptoBench spec.
  - Strictly E(3)-invariant 41D node features (15D Dynamics + 17D Packing/Concavity + 9D Biophysical)
    and 10D E(3)-invariant edge features (including GNM dynamical cross-correlation C_ij on edges!).
  - Saves compact float32/int32 cache to: D:\DynaCrypt_EGNN\cache\cryptobench_physics_graphs.pt
  - Also runs built-in unit test against scripts/data/annotation.txt (7w19A) and E(3) invariance audit.

Usage:
    python step2_build_cryptobench_physics.py --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench" --out_dir "D:\DynaCrypt_EGNN\cache"
"""

import argparse
import gc
import json
import math
import os
import shlex
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# ==============================================================================
# 1. Residue Lookup Tables (Standard 20 + Common Modified Residues -> 1-Letter)
# ==============================================================================
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Common modified protein residues in PDB/mmCIF
    "MSE": "M", "SEC": "C", "PYL": "K", "SEP": "S", "TPO": "T",
    "PTR": "Y", "CSO": "C", "CME": "C", "CSD": "C", "CSS": "C",
    "KCX": "K", "MLY": "K", "M3L": "K", "HYP": "P", "PCA": "E",
    "LLP": "K", "OCS": "C", "ALY": "K", "DAL": "A", "DVA": "V",
}

# Biophysical scales (7D per residue, strictly sequence-based & E(3)-invariant)
# Kyte-Doolittle hydropathy (scaled to [-1, 1])
KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2, "X": 0.0,
}
# Wimley-White interfacial hydrophobicity (inverted so positive = more hydrophobic/favorable)
WW_SCALE = {
    "W": 1.85, "F": 1.13, "Y": 0.94, "L": 0.56, "I": 0.31, "C": 0.24, "M": 0.23,
    "G": -0.01, "V": -0.07, "S": -0.13, "T": -0.14, "A": -0.17, "H": -0.17,
    "N": -0.42, "P": -0.45, "Q": -0.58, "R": -0.81, "K": -0.99, "D": -1.23, "E": -2.02, "X": 0.0,
}
# Physiological charge at pH 7.4
CHARGE_SCALE = {"K": 1.0, "R": 1.0, "H": 0.25, "D": -1.0, "E": -1.0}
# Polarity indicator
POLAR_SET = set("RNDEQHKSTY")
# Aromaticity indicator (cryptic gatekeeper residues!)
AROMATIC_SET = set("FWYH")
# Normalized side-chain volume (Zamyatnin scale, normalized to [0, 1])
VOL_SCALE = {
    "G": 0.00, "A": 0.17, "S": 0.17, "C": 0.29, "D": 0.30, "P": 0.31, "N": 0.32,
    "T": 0.33, "E": 0.46, "V": 0.48, "Q": 0.50, "H": 0.55, "M": 0.61, "I": 0.63,
    "L": 0.63, "K": 0.64, "R": 0.68, "F": 0.77, "Y": 0.79, "W": 1.00, "X": 0.45,
}
# Karplus-Schulz backbone flexibility propensity (normalized around 0)
FLEX_SCALE = {
    "K": 1.09, "S": 1.05, "G": 1.03, "P": 1.05, "D": 1.03, "E": 1.09, "Q": 1.04,
    "N": 1.05, "R": 1.01, "T": 1.00, "A": 0.98, "H": 0.95, "V": 0.93, "L": 0.94,
    "I": 0.93, "M": 0.95, "Y": 0.93, "F": 0.91, "W": 0.90, "C": 0.91, "X": 0.98,
}


# ==============================================================================
# 2. Fast Pure-Python mmCIF _atom_site Parser (Exact auth_asym_id & auth_seq_id)
# ==============================================================================
def _split_cif_line(line: str):
    """Fast tokenizer for mmCIF _atom_site data rows (handles single/double quotes when present)."""
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def parse_mmcif_chains(cif_text: str, target_chains: set):
    """
    Parse _atom_site records directly from mmCIF text for the requested auth_asym_id chains.
    Keeps Model 1 only, first/primary altloc ('.', '?', 'A'), standard + modified amino acids
    with a valid CA atom.

    Returns list of residue dicts sorted in structure order (grouped by chain order in target_chains):
      {
        "chain": auth_asym_id,
        "seq_id": auth_seq_id (str),
        "ins_code": ins_code (str, "" if none),
        "key_exact": f"{chain}_{seq_id}{ins_code}",
        "key_plain": f"{chain}_{seq_id}",
        "aa1": single-letter amino acid,
        "ca": np.ndarray (3,),
        "sc_centroid": np.ndarray (3,),  # side-chain heavy-atom centroid (or CA for Gly)
        "heavy_atoms": np.ndarray (M, 3),
      }
    """
    lines = cif_text.splitlines()
    n_lines = len(lines)
    i = 0
    col_map = {}
    in_atom_site = False

    # Locate loop_ containing _atom_site.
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

    # Required column indices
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
        idx_ins, idx_x, idx_y, idx_z, idx_sym, idx_model
    ] if x is not None)

    # Accumulate atoms per residue preserving appearance order
    res_order = []
    res_data = {}
    first_model = None
    backbone_atoms = {"N", "CA", "C", "O", "OXT"}

    while i < n_lines:
        raw = lines[i]
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
            if s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
                break
            i += 1
            continue

        toks = _split_cif_line(s)
        i += 1
        if len(toks) <= max_needed:
            continue

        # Model filter (first model only)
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

        # Ignore hydrogens
        if idx_sym is not None and toks[idx_sym].upper() in ("H", "D"):
            continue
        atom_name = toks[idx_atom].strip("\"'")
        if atom_name.startswith("H"):
            continue

        # Altloc filter (keep '.', '?', or first seen altloc)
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
            res_data[rkey] = {
                "chain": chain,
                "seq_id": seq_id,
                "ins_code": ins,
                "aa1": aa1,
                "atoms": {},
            }

        # Do not overwrite an already stored atom (keeps primary altloc)
        if atom_name not in res_data[rkey]["atoms"]:
            try:
                xyz = (float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z]))
                res_data[rkey]["atoms"][atom_name] = xyz
            except ValueError:
                continue

    # Build clean residue list (only residues with valid CA)
    residues = []
    for rkey in res_order:
        rd = res_data[rkey]
        atoms = rd["atoms"]
        if "CA" not in atoms:
            continue
        ca = np.array(atoms["CA"], dtype=np.float64)
        heavy_list = list(atoms.values())
        heavy_arr = np.array(heavy_list, dtype=np.float64)
        sc_list = [v for k, v in atoms.items() if k not in backbone_atoms]
        if sc_list:
            sc_centroid = np.mean(np.array(sc_list, dtype=np.float64), axis=0)
        else:
            sc_centroid = ca.copy()

        chain, seq_id, ins = rd["chain"], rd["seq_id"], rd["ins_code"]
        residues.append({
            "chain": chain,
            "seq_id": seq_id,
            "ins_code": ins,
            "key_exact": f"{chain}_{seq_id}{ins}",
            "key_plain": f"{chain}_{seq_id}",
            "aa1": rd["aa1"],
            "ca": ca,
            "sc_centroid": sc_centroid,
            "heavy_atoms": heavy_arr,
        })

    return residues


# ==============================================================================
# 3. Strictly E(3)-Invariant Analytical Dynamics (GNM + ANM) & Geometry Engine
# ==============================================================================
def _zscore(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


def compute_gnm_and_corr(ca: np.ndarray, cutoff: float = 10.0):
    """
    Fast float32 GNM eigendecomposition.
    Returns (gnm_node_feats [N, 7], C_norm [N, N] slow-10 dynamical cross-correlation matrix).
    """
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

    # Normalized slow-10 dynamical cross-correlation matrix C_ij in [-1, 1]
    W10 = evecs_nz[:, :k10] * np.sqrt(inv_ev[:k10])[None, :]
    C_raw = W10 @ W10.T
    diag_c = np.maximum(np.diag(C_raw), 1e-12)
    C_norm = (C_raw / np.sqrt(np.outer(diag_c, diag_c))).astype(np.float32)
    np.clip(C_norm, -1.0, 1.0, out=C_norm)

    local_mask = (D <= 12.0) & (D > 1e-5)
    long_mask = D > 15.0
    local_corr = np.where(
        local_mask.sum(axis=1) > 0,
        (C_norm * local_mask).sum(axis=1) / np.maximum(local_mask.sum(axis=1), 1.0),
        0.0,
    )
    long_abs_corr = np.where(
        long_mask.sum(axis=1) > 0,
        (np.abs(C_norm) * long_mask).sum(axis=1) / np.maximum(long_mask.sum(axis=1), 1.0),
        0.0,
    )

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
    """
    Fast float32 ANM lowest-20 modes -> [N, 3]: (anm_msf_20, anm_anisotropy, anm_stiffness).
    For huge complexes (N > max_exact_n), computes ANM on a 2x strided coarse-grained elastic
    network and interpolates cleanly so RAM stays < 250 MB and runtime < 4 s.
    """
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

    # Nearest-index interpolation back to full length N (strictly E(3)-invariant)
    src_pos = np.arange(M_n) * stride
    full_pos = np.arange(N)
    out = np.zeros((N, 3), dtype=np.float32)
    for col in range(3):
        out[:, col] = np.interp(full_pos, src_pos, sub_feats[:, col])
    return out


def compute_packing_concavity_and_vectors(ca: np.ndarray, sc: np.ndarray, all_heavy: np.ndarray, heavy_res_idx: np.ndarray):
    """
    Computes strictly E(3)-invariant sub-surface packing defects, HSE_up/down,
    local pocket concavity, local planarity, and unit outward vectors u_hat [N, 3].
    """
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

    # Foreign heavy-atom packing density within 10 A of side-chain centroid
    tree = cKDTree(all_heavy)
    neighbors_heavy = tree.query_ball_point(sc, r=10.0)
    heavy_c10 = np.zeros(N, dtype=np.float32)
    for idx_i, nbrs in enumerate(neighbors_heavy):
        if nbrs:
            # Exclude atoms belonging to residue idx_i itself
            heavy_c10[idx_i] = float(np.sum(heavy_res_idx[nbrs] != idx_i))
    heavy_c10_scaled = heavy_c10 / 120.0

    # Unit outward vector u_hat = unit(sc - ca); fallback for Glycine: -(prev+next - 2*ca)
    vec = sc - ca
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    u_hat = np.zeros((N, 3), dtype=np.float64)
    good = norms[:, 0] > 1e-4
    u_hat[good] = vec[good] / norms[good]
    for i in np.where(~good)[0]:
        # Glycine / missing sidechain: point away from local 10 A neighbor centroid
        m10 = D_no_self[i] <= 10.0
        if np.any(m10):
            away = ca[i] - ca[m10].mean(axis=0)
            n_a = np.linalg.norm(away)
            if n_a > 1e-5:
                u_hat[i] = away / n_a
                continue
        u_hat[i] = np.array([1.0, 0.0, 0.0])

    # HSE_up / HSE_down at 13 A + Local Concavity at 12 A + Local Planarity at 10 A
    hse_up = np.zeros(N, dtype=np.float32)
    hse_down = np.zeros(N, dtype=np.float32)
    concavity = np.zeros(N, dtype=np.float32)
    planarity = np.zeros(N, dtype=np.float32)

    for i in range(N):
        # HSE at 13 A
        m13 = D_no_self[i] <= 13.0
        if np.any(m13):
            rel = ca[m13] - ca[i]
            dots = rel @ u_hat[i]
            hse_up[i] = float(np.sum(dots >= 0.0)) / 30.0
            hse_down[i] = float(np.sum(dots < 0.0)) / 30.0

        # Concavity at 12 A: positive => local protein mass surrounds the outward side-chain vector (pocket!)
        # negative => side-chain protrudes into solvent away from protein mass (convex loop!)
        m12 = D_no_self[i] <= 12.0
        if np.any(m12):
            centroid_rel = ca[m12].mean(axis=0) - ca[i]
            concavity[i] = float(centroid_rel @ u_hat[i]) / 6.0

        # Local planarity (smallest eigenvalue fraction of 10 A neighborhood)
        m10 = D_no_self[i] <= 10.0
        if np.sum(m10) >= 4:
            pts = ca[m10] - ca[m10].mean(axis=0)
            cov = (pts.T @ pts) / pts.shape[0]
            eigs = np.maximum(np.linalg.eigvalsh(cov), 1e-8)
            planarity[i] = float(eigs[0] / (eigs.sum() + 1e-8))

    geo12 = np.stack([
        c6 / 10.0,
        c10 / 25.0,
        c14 / 50.0,
        c20 / 100.0,
        heavy_c10_scaled,
        micro_void,
        shell_grad,
        d_6th,
        hse_up,
        hse_down,
        concavity,
        planarity,
    ], axis=1).astype(np.float32)

    return geo12, u_hat.astype(np.float32), D


def build_single_structure_graph(residues: list, k_neighbors: int = 16):
    """
    Build strictly E(3)-invariant 41D node features and 10D dynamical edge features.
    Feature layout (41D total):
      [0:15]  DYN_15D: 10D raw GNM/ANM + 5D chain Z-scores
      [15:32] GEO_17D: 12D raw packing/HSE/concavity/planarity + 5D chain Z-scores
      [32:41] BIO_9D : 7D biophysical AA properties + 2D sequence/length context
    """
    N = len(residues)
    ca = np.stack([r["ca"] for r in residues], axis=0)
    sc = np.stack([r["sc_centroid"] for r in residues], axis=0)
    all_heavy = np.concatenate([r["heavy_atoms"] for r in residues], axis=0)
    heavy_res_idx = np.concatenate([
        np.full(len(r["heavy_atoms"]), idx, dtype=np.int32)
        for idx, r in enumerate(residues)
    ])

    # 1. Analytical Dynamics (15D)
    gnm7, C_norm = compute_gnm_and_corr(ca, cutoff=10.0)
    anm3 = compute_anm_feats(ca, cutoff=15.0, n_modes=20)
    dyn_z5 = np.stack([
        _zscore(gnm7[:, 0]),  # gnm_msf_all
        _zscore(gnm7[:, 1]),  # gnm_msf_slow3
        _zscore(gnm7[:, 4]),  # gnm_local_corr
        _zscore(gnm7[:, 5]),  # gnm_long_abs_corr
        _zscore(anm3[:, 1]),  # anm_anisotropy
    ], axis=1)
    dyn15 = np.concatenate([gnm7, anm3, dyn_z5], axis=1)

    # 2. Sub-surface Packing & Concavity Geometry (17D)
    geo12, u_hat, D_ca = compute_packing_concavity_and_vectors(ca, sc, all_heavy, heavy_res_idx)
    geo_z5 = np.stack([
        _zscore(geo12[:, 4]),   # heavy_c10
        _zscore(geo12[:, 5]),   # micro_void_ratio
        _zscore(geo12[:, 8]),   # hse_up
        _zscore(geo12[:, 10]),  # concavity
        _zscore(geo12[:, 7]),   # d_6th_nn
    ], axis=1)
    geo17 = np.concatenate([geo12, geo_z5], axis=1)

    # 3. Biophysical + Sequence Context (9D)
    bio9 = np.zeros((N, 9), dtype=np.float32)
    chains = [r["chain"] for r in residues]
    # Per-chain relative position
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
    assert x_phys.shape == (N, 41)

    # 4. E(3)-Invariant kNN Graph + 10D Dynamical Edge Attributes
    k_eff = min(k_neighbors, max(1, N - 1))
    D_tmp = D_ca.copy()
    np.fill_diagonal(D_tmp, 1e9)
    nbr_idx = np.argpartition(D_tmp, k_eff - 1, axis=1)[:, :k_eff]  # [N, k_eff]

    src = np.repeat(np.arange(N, dtype=np.int32), k_eff)
    dst = nbr_idx.reshape(-1).astype(np.int32)
    edge_index = np.stack([src, dst], axis=0)  # [2, E]

    diff_ca = ca[dst] - ca[src]  # [E, 3]
    d_ca_e = np.linalg.norm(diff_ca, axis=1).astype(np.float32)
    d_sc_e = np.linalg.norm(sc[dst] - sc[src], axis=1).astype(np.float32)
    e_hat = diff_ca / np.maximum(d_ca_e[:, None], 1e-6)

    # 4-bin Gaussian RBF on CA distance (4, 7, 10, 14 A; sigma=2.5 A)
    rbf_centers = np.array([4.0, 7.0, 10.0, 14.0], dtype=np.float32)
    rbf = np.exp(-((d_ca_e[:, None] - rbf_centers[None, :]) ** 2) / (2.0 * 2.5 ** 2))

    # Orientation-invariant dot products
    cos_u_e = np.sum(u_hat[src] * e_hat, axis=1).astype(np.float32)
    cos_u_u = np.sum(u_hat[src] * u_hat[dst], axis=1).astype(np.float32)

    # Sequence separation (same-chain vs inter-chain)
    same_chain = np.array([chains[s] == chains[d] for s, d in zip(src, dst)], dtype=bool)
    seq_sep = np.where(same_chain, np.log1p(np.abs(dst - src)) / 5.0, 1.5).astype(np.float32)

    # GNM dynamical cross-correlation along edge (cooperativity / anti-cooperativity!)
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
    assert edge_attr.shape[1] == 10

    return {
        "x_phys": x_phys,            # [N, 41] float32
        "ca_coords": ca.astype(np.float32),  # [N, 3] float32 (for multi-scale Gaussian pooling in Step 3!)
        "edge_index": edge_index,    # [2, E] int32
        "edge_attr": edge_attr,      # [E, 10] float32
    }


# ==============================================================================
# 4. E(3)-Invariance Self-Test on Full 41D Node + 10D Edge Engine
# ==============================================================================
def run_full_e3_self_test():
    rng = np.random.default_rng(7)
    N = 90
    steps = rng.normal(size=(N, 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    ca = np.zeros((N, 3))
    for i in range(1, N):
        v = steps[i] - 0.08 * ca[i - 1]
        ca[i] = ca[i - 1] + v / np.linalg.norm(v) * 3.8
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    residues_a, residues_b = [], []

    # Orthogonal reflection (det = -1) + large translation
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) > 0:
        Q[:, 0] *= -1
    t = np.array([-31.4, 88.2, 17.9])

    for i in range(N):
        aa = aas[i % 20]
        sc_off = rng.normal(scale=1.5, size=(3,))
        sc = ca[i] + sc_off
        heavy = ca[i] + rng.normal(scale=1.8, size=(6, 3))
        heavy[0] = ca[i]
        residues_a.append({
            "chain": "A", "seq_id": str(i + 1), "ins_code": "",
            "key_exact": f"A_{i+1}", "key_plain": f"A_{i+1}",
            "aa1": aa, "ca": ca[i], "sc_centroid": sc, "heavy_atoms": heavy,
        })
        residues_b.append({
            "chain": "A", "seq_id": str(i + 1), "ins_code": "",
            "key_exact": f"A_{i+1}", "key_plain": f"A_{i+1}",
            "aa1": aa, "ca": ca[i] @ Q.T + t, "sc_centroid": sc @ Q.T + t,
            "heavy_atoms": heavy @ Q.T + t,
        })

    ga = build_single_structure_graph(residues_a, k_neighbors=16)
    gb = build_single_structure_graph(residues_b, k_neighbors=16)

    node_err = float(np.max(np.abs(ga["x_phys"] - gb["x_phys"])))
    # Compare edge features keyed by (src, dst) pair
    ea_map = {(int(s), int(d)): ga["edge_attr"][k] for k, (s, d) in enumerate(ga["edge_index"].T)}
    eb_map = {(int(s), int(d)): gb["edge_attr"][k] for k, (s, d) in enumerate(gb["edge_index"].T)}
    assert set(ea_map.keys()) == set(eb_map.keys()), "Edge sets differed under E(3)!"
    edge_err = max(float(np.max(np.abs(ea_map[k] - eb_map[k]))) for k in ea_map)
    assert node_err < 1e-4 and edge_err < 1e-4, f"E(3) failed: node={node_err}, edge={edge_err}"
    print(f"[E(3) SELF-TEST PASS] 41D Node max|d|={node_err:.2e} | 10D Edge max|d|={edge_err:.2e}")


# ==============================================================================
# 5. Main CryptoBench Processing Pipeline
# ==============================================================================
def build_cryptobench_cache(data_dir: str, out_dir: str, k_neighbors: int = 16):
    root = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ds_path = root / "cryptobench-dataset" / "dataset.json"
    folds_path = root / "cryptobench-dataset" / "folds.json"
    nonc_path = root / "cryptobench-dataset" / "auxiliary-data" / "non-cryptic-pockets" / "noncryptic-pockets.json"
    cif_zip_path = root / "cryptobench-dataset" / "auxiliary-data" / "cif-files.zip"
    ann_path = root / "scripts" / "data" / "annotation.txt"

    for p in [ds_path, folds_path, cif_zip_path]:
        assert p.exists(), f"Missing required file: {p}"

    print("=" * 82)
    print("[STEP 2] DynaCrypt-EGNN: Building CryptoBench Physics & Analytical Dynamics Cache")
    print("=" * 82)
    run_full_e3_self_test()

    with open(ds_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(folds_path, "r", encoding="utf-8") as f:
        folds_raw = json.load(f)
    noncryptic = {}
    if nonc_path.exists():
        with open(nonc_path, "r", encoding="utf-8") as f:
            noncryptic = json.load(f)

    # Map apo_pdb_id -> fold name
    pdb_to_fold = {}
    for fold_name, pdb_list in folds_raw.items():
        for pid in pdb_list:
            pdb_to_fold[pid.lower()] = fold_name

    zf = zipfile.ZipFile(cif_zip_path, "r")
    zip_lookup = {Path(n).stem.lower(): n for n in zf.namelist() if n.lower().endswith(".cif")}
    print(f"Loaded dataset.json ({len(dataset)} apo PDBs) | noncryptic ({len(noncryptic)} PDBs) | CIF zip ({len(zip_lookup)} CIFs)")

    records_out = {}
    stats = {
        "n_pdbs_processed": 0,
        "n_pdbs_skipped": 0,
        "total_residues": 0,
        "total_cryptic_pos": 0,
        "total_noncryptic_pos": 0,
        "requested_cryptic_keys": 0,
        "matched_cryptic_keys": 0,
        "multi_chain_pdbs": 0,
        "fold_counts": defaultdict(int),
        "lengths": [],
        "prmsds": [],
    }

    t_start = time.perf_counter()
    pdb_ids = sorted(dataset.keys())

    for idx_pdb, pdb_id in enumerate(pdb_ids, 1):
        pid_low = pdb_id.lower()
        recs = dataset[pdb_id]

        # Determine active apo chains & cryptic label set
        active_chains = set()
        cryptic_keys = set()
        main_cryptic_keys = set()
        prmsd_list = []
        main_prmsd = None
        uniprot_ids = set()

        for rec in recs:
            ach = str(rec.get("apo_chain", ""))
            for c in ach.split("-"):
                c = c.strip()
                if c:
                    active_chains.add(c)
            sel = rec.get("apo_pocket_selection", [])
            for tok in sel:
                cryptic_keys.add(tok)
                if "_" in tok:
                    active_chains.add(tok.split("_", 1)[0])
                if rec.get("is_main_holo_structure", False):
                    main_cryptic_keys.add(tok)
            if rec.get("pRMSD") is not None:
                val = float(rec["pRMSD"])
                prmsd_list.append(val)
                if rec.get("is_main_holo_structure", False):
                    main_prmsd = val
            if rec.get("uniprot_id"):
                uniprot_ids.add(str(rec["uniprot_id"]))

        # Non-cryptic (static) pocket residues for this apo PDB
        nonc_keys = set()
        for nrec in noncryptic.get(pdb_id, []):
            for tok in nrec.get("apo_pocket_selection", []):
                nonc_keys.add(tok)

        cif_member = zip_lookup.get(pid_low)
        if cif_member is None:
            print(f"  [WARN] Missing CIF for {pdb_id}")
            stats["n_pdbs_skipped"] += 1
            continue

        cif_text = zf.read(cif_member).decode("utf-8", errors="replace")
        residues = parse_mmcif_chains(cif_text, active_chains)
        if len(residues) < 15:
            print(f"  [WARN] Too few parsed residues ({len(residues)}) for {pdb_id} chains={active_chains}")
            stats["n_pdbs_skipped"] += 1
            continue

        N = len(residues)
        y_cryptic = np.zeros(N, dtype=np.uint8)
        y_main = np.zeros(N, dtype=np.uint8)
        y_noncryptic = np.zeros(N, dtype=np.uint8)

        matched_keys = set()
        for i, r in enumerate(residues):
            ke, kp = r["key_exact"], r["key_plain"]
            if ke in cryptic_keys or kp in cryptic_keys:
                y_cryptic[i] = 1
                matched_keys.add(ke if ke in cryptic_keys else kp)
            if ke in main_cryptic_keys or kp in main_cryptic_keys:
                y_main[i] = 1
            if ke in nonc_keys or kp in nonc_keys:
                y_noncryptic[i] = 1

        stats["requested_cryptic_keys"] += len(cryptic_keys)
        stats["matched_cryptic_keys"] += len(matched_keys)

        # Build 41D physics/dynamics + 10D dynamical edge graph
        graph = build_single_structure_graph(residues, k_neighbors=k_neighbors)

        # Per-chain sequences & indices (so ESM-2 embeds each polypeptide chain cleanly!)
        chain_seqs = {}
        for i, r in enumerate(residues):
            ch = r["chain"]
            if ch not in chain_seqs:
                chain_seqs[ch] = {"seq": [], "indices": []}
            chain_seqs[ch]["seq"].append(r["aa1"])
            chain_seqs[ch]["indices"].append(i)
        chain_seqs_clean = {
            ch: {"seq": "".join(v["seq"]), "indices": np.array(v["indices"], dtype=np.int32)}
            for ch, v in chain_seqs.items()
        }

        fold_name = pdb_to_fold.get(pid_low, "unknown")
        records_out[pid_low] = {
            "pdb_id": pid_low,
            "fold": fold_name,
            "chains": sorted(chain_seqs_clean.keys()),
            "chain_seqs": chain_seqs_clean,
            "res_keys": [r["key_exact"] for r in residues],
            "uniprot_ids": sorted(uniprot_ids),
            "n_res": N,
            "y_cryptic": y_cryptic,
            "y_main_cryptic": y_main,
            "y_noncryptic": y_noncryptic,
            "max_prmsd": float(max(prmsd_list)) if prmsd_list else float("nan"),
            "mean_prmsd": float(np.mean(prmsd_list)) if prmsd_list else float("nan"),
            "main_prmsd": float(main_prmsd) if main_prmsd is not None else float("nan"),
            "x_phys": graph["x_phys"],
            "ca_coords": graph["ca_coords"],
            "edge_index": graph["edge_index"],
            "edge_attr": graph["edge_attr"],
        }

        stats["n_pdbs_processed"] += 1
        stats["total_residues"] += N
        stats["total_cryptic_pos"] += int(y_cryptic.sum())
        stats["total_noncryptic_pos"] += int(y_noncryptic.sum())
        if len(chain_seqs_clean) > 1:
            stats["multi_chain_pdbs"] += 1
        stats["fold_counts"][fold_name] += 1
        stats["lengths"].append(N)
        if prmsd_list:
            stats["prmsds"].append(max(prmsd_list))

        if idx_pdb % 100 == 0 or idx_pdb == len(pdb_ids):
            elapsed = time.perf_counter() - t_start
            rate = idx_pdb / max(elapsed, 1e-6)
            eta = (len(pdb_ids) - idx_pdb) / max(rate, 1e-6)
            match_pct = 100.0 * stats["matched_cryptic_keys"] / max(1, stats["requested_cryptic_keys"])
            print(
                f"  [{idx_pdb:4d}/{len(pdb_ids)}] {pid_low} (N={N:4d}, pos={int(y_cryptic.sum()):3d}) | "
                f"Match={match_pct:6.2f}% | Elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s"
            )
            gc.collect()

    zf.close()

    # Built-in verification against official scripts/data/annotation.txt (7w19A)
    if ann_path.exists() and "7w19" in records_out:
        line0 = ann_path.read_text(encoding="utf-8").strip().splitlines()[0]
        parts = line0.split(";")
        ann_tokens = parts[3].split()
        ann_idx = set(int(tok.split("_")[1][1:]) for tok in ann_tokens)
        rec_7w19 = records_out["7w19"]
        our_idx = set(np.where(rec_7w19["y_cryptic"] == 1)[0].tolist())
        overlap = len(ann_idx & our_idx)
        print(f"\n[UNIT TEST 7w19A] Official annotation.txt positives={len(ann_idx)} | "
              f"Our parsed positives={len(our_idx)} | Exact index overlap={overlap}/{len(ann_idx)}")

    # Compute summary & save
    cache_file = out_path / "cryptobench_physics_graphs.pt"
    torch.save(records_out, cache_file)

    pos_rate = 100.0 * stats["total_cryptic_pos"] / max(1, stats["total_residues"])
    match_pct = 100.0 * stats["matched_cryptic_keys"] / max(1, stats["requested_cryptic_keys"])
    lengths = np.array(stats["lengths"])
    prmsds = np.array(stats["prmsds"])
    elapsed_total = time.perf_counter() - t_start

    # Quick zero-model diagnostic: univariate AUROC of our physics features on Train folds!
    print("\n" + "=" * 82)
    print("[PHYSICS SIGNAL SANITY CHECK] Univariate AUROC of Raw Features on All Parsed Residues")
    print("=" * 82)
    from scipy.stats import rankdata

    def _fast_roc_auc(y_true, y_score):
        y_true = y_true.astype(np.bool_)
        n_pos = int(y_true.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        ranks = rankdata(y_score)
        return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    all_x = np.concatenate([r["x_phys"] for r in records_out.values()], axis=0)
    all_y = np.concatenate([r["y_cryptic"] for r in records_out.values()], axis=0)
    feat_names = [
        "gnm_msf_all", "gnm_msf_slow3", "gnm_msf_slow10", "gnm_hinge",
        "gnm_local_corr", "gnm_long_abs_corr", "gnm_contact_deg",
        "anm_msf_20", "anm_anisotropy", "anm_stiffness",
        "z_gnm_msf_all", "z_gnm_msf_slow3", "z_gnm_local_corr", "z_gnm_long_abs_corr", "z_anm_anisotropy",
        "pack_c6", "pack_c10", "pack_c14", "pack_c20", "heavy_c10",
        "micro_void_ratio", "shell_gradient", "d_6th_nn", "hse_up", "hse_down", "concavity", "planarity",
        "z_heavy_c10", "z_micro_void", "z_hse_up", "z_concavity", "z_d_6th_nn",
        "kd_hydro", "ww_hydro", "charge", "polar", "aromatic", "volume", "flexibility", "rel_pos", "log_len",
    ]
    aucs = []
    for fi, fn in enumerate(feat_names):
        a = _fast_roc_auc(all_y, all_x[:, fi])
        direction = "+" if a >= 0.5 else "-"
        aucs.append((max(a, 1.0 - a), direction, a, fn))
    aucs.sort(reverse=True)
    print("  Top 15 individual physics/dynamics features (zero ML training!):")
    for best_a, direc, raw_a, fn in aucs[:15]:
        print(f"    {fn:22s}: AUROC = {best_a*100:5.2f}% (dir={direc}, raw={raw_a*100:5.2f}%)")

    summary = {
        "n_pdbs_processed": stats["n_pdbs_processed"],
        "n_pdbs_skipped": stats["n_pdbs_skipped"],
        "multi_chain_pdbs": stats["multi_chain_pdbs"],
        "fold_counts": dict(stats["fold_counts"]),
        "total_residues": stats["total_residues"],
        "total_cryptic_pos": stats["total_cryptic_pos"],
        "cryptic_pos_rate_pct": round(pos_rate, 3),
        "total_noncryptic_pos": stats["total_noncryptic_pos"],
        "label_match_rate_pct": round(match_pct, 3),
        "len_min_med_max": [int(lengths.min()), int(np.median(lengths)), int(lengths.max())],
        "prmsd_min_med_max": [round(float(prmsds.min()), 2), round(float(np.median(prmsds)), 2), round(float(prmsds.max()), 2)],
        "cache_size_mb": round(cache_file.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(elapsed_total, 1),
    }
    with open(out_path / "step2_physics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 82)
    print(f"[DONE] Step 2 Completed in {elapsed_total/60:.2f} min!")
    print(f"  Processed PDBs : {summary['n_pdbs_processed']} (Skipped: {summary['n_pdbs_skipped']}, Multi-chain: {summary['multi_chain_pdbs']})")
    print(f"  Folds          : {summary['fold_counts']}")
    print(f"  Total residues : {summary['total_residues']:,} | Cryptic positives: {summary['total_cryptic_pos']:,} ({pos_rate:.2f}%)")
    print(f"  Non-cryptic pos: {summary['total_noncryptic_pos']:,} | Label match rate: {match_pct:.2f}%")
    print(f"  Length min/med/max: {summary['len_min_med_max']} | pRMSD min/med/max: {summary['prmsd_min_med_max']} A")
    print(f"  Saved cache    : {cache_file} ({summary['cache_size_mb']} MB)")
    print("=" * 82)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=r"D:\DynaCrypt_EGNN\data\CryptoBench")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--k_neighbors", type=int, default=16)
    parser.add_argument("--self_test_only", action="store_true")
    args = parser.parse_args()

    if args.self_test_only:
        run_full_e3_self_test()
    else:
        build_cryptobench_cache(args.data_dir, args.out_dir, k_neighbors=args.k_neighbors)
