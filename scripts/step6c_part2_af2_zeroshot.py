r"""
DynaCrypt-EGNN — Step 6c (Part 2): Zero-Shot Transfer Audit to AlphaFold2 Predicted Structures
(No Retraining! Uses the locked 12-model 3-Seed DynaCrypt-EGNN Dual checkpoints).

Scientific Protocol:
  1. Identifies all single-chain official CryptoBench test PDBs (184 PDBs) with a valid UniProt ID
     (falling back to EBI PDBe SIFTS mapping if UniProt ID is missing in dataset.json).
  2. Downloads AlphaFold2 predicted structures (.cif) via the official EBI AlphaFold DB API
     (auto-cached in `cache_dir/af2_cifs/` so re-runs are instant & crash-proof).
  3. Performs exact semi-global sequence alignment between each experimental Apo chain and its
     AlphaFold2 model, extracts per-residue pLDDT, computes Kabsch Global & Pocket CA-RMSD,
     and builds 100% AF2-derived 41D physics/dynamics (GNM/ANM + packing/concavity) and 10D
     dynamical edge graphs using the EXACT functions from `step2_build_cryptobench_physics.py`.
  4. Runs zero-shot inference with all 12 saved checkpoints of `DynaCrypt-EGNN Dual (dual_full_aux)`
     and evaluates:
       - Head-to-head comparison on the exact matched cohort:
           * Experimental X-ray Apo (DynaCrypt-EGNN Dual)
           * AlphaFold2 Zero-Shot   (DynaCrypt-EGNN Dual — zero X-ray coordinates!)
           * Sequence-Only Baseline (PLM-Only ESM2-650M)
       - 2,000-replicate paired protein-level bootstrap (AF2 vs X-ray retention & AF2 vs PLM-Only).
       - Holo-aligned 3D Pocket Localization (OOF-tuned Weighted Mean-Shift DCA/DCC).
       - Stratification by AF2 structural accuracy (CA-RMSD) and confidence (Pocket pLDDT).
       - Biophysical Feature Fidelity Audit: Pearson r between AF2 and X-ray GNM/ANM & geometry!

Usage:
    python step6c_part2_af2_zeroshot.py ^
      --cache_dir "D:\DynaCrypt_EGNN\cache" ^
      --dual_dir "D:\DynaCrypt_EGNN\results_650m_dual" ^
      --step6_dir "D:\DynaCrypt_EGNN\results_650m_final" ^
      --q1_dir "D:\DynaCrypt_EGNN\results_q1_final" ^
      --out_dir "D:\DynaCrypt_EGNN\results_q1_final"
"""

import argparse
import gc
import json
import math
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata, wilcoxon

# Import exact Step 2 physics/dynamics engine from the same directory (zero feature drift!)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from step2_build_cryptobench_physics import AA3_TO_1, build_single_structure_graph


GLOBAL_DYN_IDX = [1, 2, 3, 5, 7, 8, 9, 11, 13, 14]


# ==============================================================================
# 1. Exact Locked Model Architecture (Matches Step 6b Checkpoints 100%)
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

    def forward(self, h, nbr_idx, edge_attr):
        N, k = nbr_idx.shape
        v = self.val_proj(h).view(N, self.n_bases, self.head_dim)
        ew = F.softmax(self.edge_basis(edge_attr), dim=1)
        ng = torch.sigmoid(self.node_gate(h)).unsqueeze(1) * 2.0
        agg = torch.einsum("nkb,nkbd->nbd", ew * ng, v[nbr_idx]).reshape(N, self.hidden_dim)
        return self.norm(h + self.out_mlp(torch.cat([h, agg, h - agg], dim=-1)))


class DualStreamDynaCryptEGNN(nn.Module):
    def __init__(
        self, phys_dim, anchor_dim, edge_dim, plm_dim=1280, plm_proj_dim=32,
        hidden_dim=48, n_layers=2, dropout=0.25, plm_dropout=0.55,
        plm_noise_std=0.0, use_aux_pocket=True,
    ):
        super().__init__()
        self.use_aux_pocket = use_aux_pocket
        self.plm_noise_std = plm_noise_std
        self.plm_norm = nn.LayerNorm(plm_dim)
        self.plm_drop = nn.Dropout(plm_dropout)
        self.plm_adapter = nn.Linear(plm_dim, plm_proj_dim)
        self.plm_post = nn.Sequential(nn.LayerNorm(plm_proj_dim), nn.SiLU(), nn.Dropout(0.35))
        self.head_plm = nn.Linear(plm_proj_dim, 1)
        self.plm_to_gnn = nn.Sequential(nn.Linear(plm_proj_dim, 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(0.30))
        self.in_proj = nn.Sequential(nn.Linear(phys_dim + 16, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([DynaBasisLayer(hidden_dim, edge_dim, 4, dropout) for _ in range(n_layers)])
        self.head_gnn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)
        )
        self.anchor_net = nn.Sequential(
            nn.Linear(anchor_dim, 24), nn.LayerNorm(24), nn.SiLU(), nn.Dropout(0.20), nn.Linear(24, 16), nn.SiLU()
        )
        self.head_anc = nn.Linear(16, 1)
        self.gate_net = nn.Sequential(nn.Linear(hidden_dim + 16 + 16, 24), nn.SiLU(), nn.Linear(24, 3))
        if self.use_aux_pocket:
            self.head_any_pocket = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1)
            )

    def forward(self, x_phys, nbr_idx, edge_attr, x_plm, x_anchor):
        z_plm = self.plm_post(self.plm_adapter(self.plm_drop(self.plm_norm(x_plm.float()))))
        logit_plm = self.head_plm(z_plm).squeeze(-1)
        z_bridge = self.plm_to_gnn(z_plm)
        h = self.in_proj(torch.cat([z_bridge, x_phys], dim=-1))
        for layer in self.layers:
            h = layer(h, nbr_idx, edge_attr)
        logit_gnn = self.head_gnn(h).squeeze(-1)
        h_anc = self.anchor_net(x_anchor)
        logit_anc = self.head_anc(h_anc).squeeze(-1)
        gates = F.softmax(self.gate_net(torch.cat([h, h_anc, z_bridge], dim=-1)), dim=-1)
        return gates[:, 0] * logit_gnn + gates[:, 1] * logit_plm + gates[:, 2] * logit_anc


# ==============================================================================
# 2. AlphaFold DB Downloader + mmCIF Parser (with per-residue pLDDT!)
# ==============================================================================
def _http_get_bytes(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "DynaCrypt-EGNN-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def resolve_uniprot_via_pdbe(pdb_id: str, chain_id: str):
    """Fallback SIFTS UniProt lookup if dataset.json had no uniprot_id."""
    url = f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id.lower()}"
    try:
        data = json.loads(_http_get_bytes(url, timeout=15).decode("utf-8"))
        u_map = data.get(pdb_id.lower(), {}).get("UniProt", {})
        for uid, info in u_map.items():
            for seg in info.get("mappings", []):
                if seg.get("chain_id") == chain_id or seg.get("struct_asym_id") == chain_id:
                    return uid
        if u_map:
            return next(iter(u_map.keys()))
    except Exception:
        pass
    return None


def fetch_af2_cif(uniprot_id: str, af_dir: Path, allow_download: bool = True):
    """Download & cache AlphaFold2 mmCIF via official EBI AlphaFold DB API (supports v4/v6+)."""
    uid = uniprot_id.strip().upper().split("-")[0]
    cif_path = af_dir / f"{uid}.cif"
    miss_marker = af_dir / f"{uid}.missing"
    if cif_path.exists() and cif_path.stat().st_size > 1000:
        return cif_path
    if not allow_download or miss_marker.exists():
        return None

    # 1) Query official EBI AlphaFold API for exact latest cifUrl
    cif_urls = []
    try:
        api_bytes = _http_get_bytes(f"https://alphafold.ebi.ac.uk/api/prediction/{uid}", timeout=15)
        entries = json.loads(api_bytes.decode("utf-8"))
        if isinstance(entries, list) and entries:
            for e in entries:
                if e.get("cifUrl"):
                    cif_urls.append(e["cifUrl"])
                    break
    except Exception:
        pass

    # 2) Direct version fallbacks
    cif_urls.extend([
        f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.cif",
        f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v4.cif",
    ])

    for url in cif_urls:
        try:
            raw = _http_get_bytes(url, timeout=25)
            if len(raw) > 1000 and b"_atom_site." in raw:
                tmp = cif_path.with_suffix(".cif.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, cif_path)
                return cif_path
        except Exception:
            continue

    miss_marker.write_text("404", encoding="utf-8")
    return None


def parse_af2_mmcif(cif_text: str):
    """Parse AlphaFold2 mmCIF extracting CA, side-chain centroid, heavy atoms, and per-residue pLDDT."""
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
        return []

    idx_atom = col_map.get("_atom_site.label_atom_id", col_map.get("_atom_site.auth_atom_id"))
    idx_comp = col_map.get("_atom_site.label_comp_id", col_map.get("_atom_site.auth_comp_id"))
    idx_chain = col_map.get("_atom_site.auth_asym_id", col_map.get("_atom_site.label_asym_id"))
    idx_seq = col_map.get("_atom_site.label_seq_id", col_map.get("_atom_site.auth_seq_id"))
    idx_x = col_map.get("_atom_site.Cartn_x")
    idx_y = col_map.get("_atom_site.Cartn_y")
    idx_z = col_map.get("_atom_site.Cartn_z")
    idx_b = col_map.get("_atom_site.B_iso_or_equiv")
    idx_sym = col_map.get("_atom_site.type_symbol")
    if None in (idx_atom, idx_comp, idx_chain, idx_seq, idx_x, idx_y, idx_z):
        return []

    max_needed = max(x for x in [idx_atom, idx_comp, idx_chain, idx_seq, idx_x, idx_y, idx_z, idx_b, idx_sym] if x is not None)
    backbone = {"N", "CA", "C", "O", "OXT"}
    res_order, res_data = [], {}

    while i < n_lines:
        s = lines[i].strip()
        i += 1
        if not s:
            continue
        if s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
            break
        toks = s.split() if ("'" not in s and '"' not in s) else shlex.split(s)
        if len(toks) <= max_needed:
            continue
        if idx_sym is not None and toks[idx_sym].upper() in ("H", "D"):
            continue
        atom_name = toks[idx_atom].strip("\"'")
        if atom_name.startswith("H"):
            continue
        comp = toks[idx_comp].upper()
        aa1 = AA3_TO_1.get(comp)
        if aa1 is None:
            continue

        ch, seq_id = toks[idx_chain], toks[idx_seq]
        rkey = (ch, seq_id)
        if rkey not in res_data:
            res_order.append(rkey)
            res_data[rkey] = {"chain": ch, "seq_id": seq_id, "aa1": aa1, "atoms": {}, "plddt": 0.0}
        if atom_name not in res_data[rkey]["atoms"]:
            try:
                res_data[rkey]["atoms"][atom_name] = (float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z]))
                if atom_name == "CA" and idx_b is not None:
                    res_data[rkey]["plddt"] = float(toks[idx_b])
            except ValueError:
                pass

    residues = []
    for rkey in res_order:
        rd = res_data[rkey]
        atoms = rd["atoms"]
        if "CA" not in atoms:
            continue
        ca = np.array(atoms["CA"], dtype=np.float64)
        heavy = np.array(list(atoms.values()), dtype=np.float64)
        sc_list = [v for k, v in atoms.items() if k not in backbone]
        sc = np.mean(np.array(sc_list, dtype=np.float64), axis=0) if sc_list else ca.copy()
        residues.append({
            "chain": rd["chain"], "seq_id": rd["seq_id"], "ins_code": "",
            "key_exact": f"{rd['chain']}_{rd['seq_id']}", "key_plain": f"{rd['chain']}_{rd['seq_id']}",
            "aa1": rd["aa1"], "ca": ca, "sc_centroid": sc, "heavy_atoms": heavy,
            "plddt": float(rd["plddt"]),
        })
    return residues


# ==============================================================================
# 3. Exact Semi-Global Sequence Alignment (Apo X-ray <-> Full-Length AF2)
# ==============================================================================
def align_apo_to_af2(seq_apo: str, seq_af2: str):
    """
    Fast, exact mapping from Apo X-ray sequence indices -> AF2 sequence indices.
    1) Instant O(N) exact substring match if Apo is a contiguous exact substring of AF2.
    2) Otherwise exact semi-global DP (free leading/trailing gaps on AF2, match=+3,
       mismatch=-1, gap=-3) supporting point mutations & missing crystal loops!
    Returns (apo_to_af2_dict, seq_identity_frac, coverage_frac).
    """
    n, m = len(seq_apo), len(seq_af2)
    pos = seq_af2.find(seq_apo)
    if pos >= 0:
        return {i: pos + i for i in range(n)}, 1.0, 1.0

    # Semi-global Needleman-Wunsch (free end-gaps on seq_af2, penalized gaps in seq_apo)
    # Use Bio.Align if available for C-speed; otherwise clean NumPy/Python DP
    try:
        from Bio.Align import PairwiseAligner
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 3.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -4.0
        aligner.extend_gap_score = -0.5
        # Free terminal gaps on the longer AF2 target sequence
        aligner.target_end_gap_score = 0.0
        aligner.query_end_gap_score = -1.0
        aln = aligner.align(seq_af2, seq_apo)[0]
        mapping = {}
        matches = 0
        # aln.aligned returns (target_blocks, query_blocks)
        t_blocks, q_blocks = aln.aligned
        for (ts, te), (qs, qe) in zip(t_blocks, q_blocks):
            for offset in range(qe - qs):
                ai = int(qs + offset)
                fi = int(ts + offset)
                mapping[ai] = fi
                if seq_apo[ai] == seq_af2[fi]:
                    matches += 1
        cov = len(mapping) / max(1, n)
        ident = matches / max(1, len(mapping))
        return mapping, ident, cov
    except Exception:
        pass

    # Pure-Python fallback semi-global DP (match=+3, mismatch=-1, gap=-3)
    gap = -3
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    tb = np.zeros((n + 1, m + 1), dtype=np.uint8)  # 0=diag, 1=up(apo gap in af2), 2=left(af2 gap in apo)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap
        tb[i, 0] = 1
    # Row 0 stays 0 (free leading gap in AF2)
    for i in range(1, n + 1):
        ca_i = seq_apo[i - 1]
        prev = dp[i - 1]
        curr = dp[i]
        t_row = tb[i]
        for j in range(1, m + 1):
            sc = 3 if ca_i == seq_af2[j - 1] else -1
            v_diag = prev[j - 1] + sc
            v_up = prev[j] + gap
            v_left = curr[j - 1] + gap
            if v_diag >= v_up and v_diag >= v_left:
                curr[j] = v_diag; t_row[j] = 0
            elif v_up >= v_left:
                curr[j] = v_up; t_row[j] = 1
            else:
                curr[j] = v_left; t_row[j] = 2

    # Free trailing gap on AF2: start traceback at argmax in last row
    j = int(np.argmax(dp[n]))
    i = n
    mapping = {}
    matches = 0
    while i > 0 and j > 0:
        move = tb[i, j]
        if move == 0:
            mapping[i - 1] = j - 1
            if seq_apo[i - 1] == seq_af2[j - 1]:
                matches += 1
            i -= 1; j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    cov = len(mapping) / max(1, n)
    ident = matches / max(1, len(mapping))
    return mapping, ident, cov


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    """Rigid-body superposition mapping P (AF2) -> Q (Apo X-ray). Returns (R, t, rmsd)."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    t = cq - cp @ R.T
    P_aln = P @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((P_aln - Q) ** 2, axis=1))))
    return R, t, rmsd


# ==============================================================================
# 4. Metrics, Paired Bootstrap, & Mean-Shift 3D Pocket Localization
# ==============================================================================
def fast_auroc(y_true, y_score):
    yt = y_true.astype(np.bool_)
    np_ = int(yt.sum()); nn_ = len(yt) - np_
    if np_ == 0 or nn_ == 0:
        return float("nan")
    ranks = rankdata(y_score)
    return float((ranks[yt].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


def fast_auprc(y_true, y_score):
    yt = y_true.astype(np.int64)
    np_ = int(yt.sum())
    if np_ == 0 or np_ == len(yt):
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ys = yt[order]
    tp = np.cumsum(ys)
    return float(np.sum((tp / np.arange(1, len(yt) + 1, dtype=np.float64))[ys == 1]) / np_)


def compute_f1_mcc(y_true, y_prob, thresh):
    yt = y_true.astype(np.bool_)
    yp = y_prob >= thresh
    tp = float(np.sum(yt & yp)); fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp))); tn = float(np.sum((~yt) & (~yp)))
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12)
    mcc = (tp * tn - fp * fn) / math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return float(f1), float(mcc)


def compute_brier_ece(y_true, y_prob, n_bins=10):
    yt = y_true.astype(np.float64)
    yp = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        if np.any(m):
            ece += (np.sum(m) / len(yt)) * abs(float(np.mean(yt[m])) - float(np.mean(yp[m])))
    return brier, float(ece)


def eval_cohort(y_list, p_list, thresh):
    ya, pa = np.concatenate(y_list), np.concatenate(p_list)
    auc = fast_auroc(ya, pa) * 100
    ap = fast_auprc(ya, pa) * 100
    f1, mcc = compute_f1_mcc(ya, pa, thresh)
    brier, ece = compute_brier_ece(ya, pa)
    p_aucs = [fast_auroc(y, p) * 100 for y, p in zip(y_list, p_list) if not math.isnan(fast_auroc(y, p))]
    p_aps = [fast_auprc(y, p) * 100 for y, p in zip(y_list, p_list) if not math.isnan(fast_auprc(y, p))]
    return {
        "n_pdbs": len(y_list), "n_res": int(len(ya)),
        "auroc": round(auc, 2), "auprc": round(ap, 2),
        "prot_auroc": round(float(np.mean(p_aucs)), 2) if p_aucs else float("nan"),
        "prot_auprc": round(float(np.mean(p_aps)), 2) if p_aps else float("nan"),
        "mcc": round(mcc, 4), "f1": round(f1, 4),
        "brier": round(brier, 5), "ece": round(ece, 5),
    }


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


def paired_bootstrap_diff(y_list, p_a_list, p_b_list, thresh_a, thresh_b, n_boot=2000):
    n_prot = len(y_list)
    n_bins = 6000
    def _stats(pl, th):
        ph = np.zeros((n_prot, n_bins)); nh = np.zeros((n_prot, n_bins)); cf = np.zeros((n_prot, 4))
        for i, (yr, pr) in enumerate(zip(y_list, pl)):
            yt = yr.astype(np.int32); yp = np.clip(pr.astype(np.float64), 1e-7, 1.0 - 1e-7)
            b = np.clip((n_bins - 1) - np.floor(yp * n_bins).astype(np.int32), 0, n_bins - 1)
            ph[i] = np.bincount(b[yt == 1], minlength=n_bins)
            nh[i] = np.bincount(b[yt == 0], minlength=n_bins)
            yb, pd = yt.astype(bool), yp >= th
            cf[i] = [np.sum(yb & pd), np.sum((~yb) & pd), np.sum(yb & (~pd)), np.sum((~yb) & (~pd))]
        return ph, nh, cf

    def _eval_w(W, ph, nh, cf):
        P, N = W @ ph, W @ nh
        tp_c, fp_c = np.cumsum(P, axis=1), np.cumsum(N, axis=1)
        tp_p = np.concatenate([np.zeros((len(W), 1)), tp_c[:, :-1]], axis=1)
        fp_p = np.concatenate([np.zeros((len(W), 1)), fp_c[:, :-1]], axis=1)
        auc = np.sum(0.5 * ((tp_c + tp_p) / np.maximum(tp_c[:, -1:], 1.0)) * ((fp_c - fp_p) / np.maximum(fp_c[:, -1:], 1.0)), axis=1) * 100.0
        ap = (np.sum((tp_c / np.maximum(tp_c + fp_c, 1.0)) * P, axis=1) / np.maximum(tp_c[:, -1], 1.0)) * 100.0
        C = W @ cf
        tp, fp, fn, tn = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
        mcc = (tp * tn - fp * fn) / np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
        return auc, ap, mcc

    rng = np.random.default_rng(2026)
    idx = rng.integers(0, n_prot, size=(n_boot, n_prot))
    W = np.zeros((n_boot, n_prot), dtype=np.float64)
    for b in range(n_boot):
        W[b] = np.bincount(idx[b], minlength=n_prot)
    auc_a, ap_a, mcc_a = _eval_w(W, *_stats(p_a_list, thresh_a))
    auc_b, ap_b, mcc_b = _eval_w(W, *_stats(p_b_list, thresh_b))
    res = {}
    for name, d, dig in [("auroc", auc_a - auc_b, 2), ("auprc", ap_a - ap_b, 2), ("mcc", mcc_a - mcc_b, 4)]:
        lo, hi = np.percentile(d, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min(float(np.mean(d >= 0)), float(np.mean(d <= 0))))
        res[name] = {"delta": round(float(np.mean(d)), dig), "ci95": [round(float(lo), dig), round(float(hi), dig)], "p_boot": round(p2, 4)}
    return res


# ==============================================================================
# 5. Main Zero-Shot AlphaFold2 Transfer Benchmark
# ==============================================================================
def main(args):
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    t_all = time.perf_counter()

    cache_dir = Path(args.cache_dir)
    dual_dir = Path(args.dual_dir)
    step6_dir = Path(args.step6_dir)
    q1_dir = Path(args.q1_dir)
    out_dir = Path(args.out_dir)
    af_dir = cache_dir / "af2_cifs"
    af_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print("[STEP 6c — PART 2] Zero-Shot Transfer Audit to AlphaFold2 Predicted Structures (No Retraining!)")
    print("=" * 108)

    phys_records = torch.load(cache_dir / "cryptobench_physics_graphs.pt", map_location="cpu", weights_only=False)
    esm_dict = torch.load(cache_dir / "cryptobench_esm2_650m_fp16.pt", map_location="cpu", weights_only=False)

    # Load all 12 locked DynaCrypt-EGNN Dual checkpoints
    ckpt_dir = dual_dir / "checkpoints"
    ckpt_files = sorted(ckpt_dir.glob("dual_full_aux_seed*_train-*.pt"))
    assert len(ckpt_files) > 0, f"No dual_full_aux checkpoints found in {ckpt_dir}"
    loaded_models = []
    for cf in ckpt_files:
        ck = torch.load(cf, map_location="cpu", weights_only=False)
        m = DualStreamDynaCryptEGNN(
            phys_dim=ck["phys_dim"], anchor_dim=ck["anchor_dim"], edge_dim=ck["edge_dim"],
            plm_dim=ck["plm_dim"], hidden_dim=ck["hidden_dim"], n_layers=ck["n_layers"],
            use_aux_pocket=ck["use_aux_pocket"], plm_noise_std=0.0,
        )
        m.load_state_dict(ck["state_dict"])
        m.eval()
        loaded_models.append((m, ck))
    print(f"  [MODELS] Loaded {len(loaded_models)} locked DynaCrypt-EGNN Dual checkpoints from {ckpt_dir}")

    # Load X-ray reference predictions (3-Seed Dual Full + Step 6 PLM-Only) & Holo ligands
    test_pids_all = sorted([p for p, r in phys_records.items() if r["fold"] == "test"])
    pid_to_test_idx = {p: i for i, p in enumerate(test_pids_all)}

    dual_runs = [torch.load(dual_dir / "runs" / f"dual_full_aux_seed{s}.pt", map_location="cpu", weights_only=False)
                 for s in [42, 1024, 2026] if (dual_dir / "runs" / f"dual_full_aux_seed{s}.pt").exists()]
    xray_full_all = [np.mean([d["test_probs"][i] for d in dual_runs], axis=0).astype(np.float32) for i in range(len(test_pids_all))]

    plm_run = torch.load(step6_dir / "runs" / "plm650_only_seed42.pt", map_location="cpu", weights_only=False)
    plm_only_all = plm_run["test_probs"]

    # Read OOF-tuned thresholds & Mean-Shift config from Part 1 report if available
    t_full, t_plm = 0.23, 0.18
    ms_bw, ms_gm, ms_pm = 8.5, 1.5, 0.10
    p1_rep = q1_dir / "step6c_part1_q1_report.json"
    if p1_rep.exists():
        with open(p1_rep, "r", encoding="utf-8") as f:
            r1 = json.load(f)
        t_full = r1["regime_breakdown"]["CB-full (222 PDBs)"]["dual_full_aux"]["thresh"]
        t_plm = r1["regime_breakdown"]["CB-full (222 PDBs)"]["plm650_only"]["thresh"]
        ms_c = r1["config"]["meanshift_oof_cfg"]
        ms_bw, ms_gm, ms_pm = ms_c["bandwidth"], ms_c["gamma"], ms_c["p_min"]

    holo_file = q1_dir / "test_holo_ligands_aligned.pt"
    holo_ligands = torch.load(holo_file, map_location="cpu", weights_only=False) if holo_file.exists() else {}

    # Target single-chain test PDBs (184 PDBs)
    single_test_pids = [p for p in test_pids_all if len(phys_records[p]["chains"]) == 1]
    if args.max_pdbs > 0:
        single_test_pids = single_test_pids[: args.max_pdbs]
    print(f"  [TARGET] Single-chain official test PDBs: {len(single_test_pids)} (fetching/using cached AF2 models in {af_dir})")

    # Process each single-chain test PDB
    matched_records = []
    skipped_reasons = {"no_uniprot": 0, "no_afdb": 0, "low_align": 0, "parse_fail": 0}

    for idx_p, pid in enumerate(single_test_pids, 1):
        rec = phys_records[pid]
        ch = rec["chains"][0]
        seq_apo = rec["chain_seqs"][ch]["seq"]
        uids = [u for u in rec.get("uniprot_ids", []) if u and u.lower() != "none"]
        if not uids and not args.offline:
            fb_uid = resolve_uniprot_via_pdbe(pid, ch)
            if fb_uid:
                uids = [fb_uid]
        if not uids:
            skipped_reasons["no_uniprot"] += 1
            continue

        cif_path = None
        chosen_uid = None
        for uid in uids:
            cp = fetch_af2_cif(uid, af_dir, allow_download=(not args.offline))
            if cp is not None:
                cif_path = cp
                chosen_uid = uid.strip().upper().split("-")[0]
                break
        if cif_path is None:
            skipped_reasons["no_afdb"] += 1
            continue

        af_residues_full = parse_af2_mmcif(cif_path.read_text(encoding="utf-8", errors="replace"))
        if len(af_residues_full) < 15:
            skipped_reasons["parse_fail"] += 1
            continue

        seq_af2 = "".join(r["aa1"] for r in af_residues_full)
        mapping, seq_id, cov = align_apo_to_af2(seq_apo, seq_af2)
        if cov < 0.85 or seq_id < 0.85:
            skipped_reasons["low_align"] += 1
            continue

        # Build aligned AF2 domain structure strictly from AF2 coordinates!
        aligned_apo_idx = sorted(mapping.keys())
        af_sub_residues = [af_residues_full[mapping[i]] for i in aligned_apo_idx]
        af_plddt = np.array([r["plddt"] for r in af_sub_residues], dtype=np.float32)

        # Extract 100% AF2-derived 41D physics/dynamics + 10D dynamical edge graph via EXACT Step 2 engine!
        af_graph = build_single_structure_graph(af_sub_residues, k_neighbors=16)

        # Corresponding ground-truth labels, X-ray coords, X-ray features, and sequence ESM-2 embeddings
        apo_idx_arr = np.array(aligned_apo_idx, dtype=np.int64)
        y_sub = rec["y_cryptic"][apo_idx_arr]
        if int(y_sub.sum()) == 0:
            skipped_reasons["low_align"] += 1
            continue

        ca_xray_sub = rec["ca_coords"][apo_idx_arr].astype(np.float64)
        ca_af2_sub = af_graph["ca_coords"].astype(np.float64)
        R_af, t_af, global_rmsd = kabsch_align(ca_af2_sub, ca_xray_sub)
        ca_af2_in_apo = (ca_af2_sub @ R_af.T + t_af).astype(np.float32)

        pos_mask = y_sub.astype(bool)
        pocket_rmsd = float(np.sqrt(np.mean(np.sum((ca_af2_in_apo[pos_mask] - ca_xray_sub[pos_mask]) ** 2, axis=1))))
        mean_plddt = float(af_plddt.mean())
        pocket_plddt = float(af_plddt[pos_mask].mean())

        # Zero-Shot Inference through all 12 locked DynaCrypt-EGNN Dual checkpoints
        N_sub = len(aligned_apo_idx)
        ei = af_graph["edge_index"]
        k_eff = ei.shape[1] // N_sub
        nbr_t = torch.from_numpy(ei[1].reshape(N_sub, k_eff).astype(np.int64))
        ea_t = torch.from_numpy(af_graph["edge_attr"].reshape(N_sub, k_eff, 10).astype(np.float32))
        xp_raw = af_graph["x_phys"]
        xanc_raw = np.concatenate([xp_raw[:, GLOBAL_DYN_IDX], xp_raw[:, [19, 20, 23, 25]]], axis=1).astype(np.float32)
        plm_t = torch.from_numpy(esm_dict[pid][apo_idx_arr])

        probs_12 = []
        with torch.inference_mode():
            for model, ck in loaded_models:
                xp_n = torch.from_numpy(np.clip((xp_raw - ck["mu_p"]) / ck["sd_p"], -8.0, 8.0).astype(np.float32))
                xa_n = torch.from_numpy(np.clip((xanc_raw - ck["mu_a"]) / ck["sd_a"], -8.0, 8.0).astype(np.float32))
                logits = model(xp_n, nbr_t, ea_t, plm_t, xa_n).cpu().numpy()
                z = np.clip(logits.astype(np.float64) / ck["T"], -30.0, 30.0)
                probs_12.append((1.0 / (1.0 + np.exp(-z))).astype(np.float32))
        p_af2 = np.mean(probs_12, axis=0).astype(np.float32)

        tidx = pid_to_test_idx[pid]
        p_xray = xray_full_all[tidx][apo_idx_arr]
        p_plm = plm_only_all[tidx][apo_idx_arr]

        matched_records.append({
            "pdb_id": pid,
            "uniprot_id": chosen_uid,
            "n_res": N_sub,
            "seq_id": round(seq_id, 4),
            "cov": round(cov, 4),
            "global_rmsd": round(global_rmsd, 3),
            "pocket_rmsd": round(pocket_rmsd, 3),
            "mean_plddt": round(mean_plddt, 2),
            "pocket_plddt": round(pocket_plddt, 2),
            "y": y_sub,
            "p_af2": p_af2,
            "p_xray": p_xray,
            "p_plm": p_plm,
            "ca_af2_in_apo": ca_af2_in_apo,
            "ca_xray": ca_xray_sub.astype(np.float32),
            "x_phys_af2": xp_raw,
            "x_phys_xray": rec["x_phys"][apo_idx_arr],
        })

        if idx_p % 25 == 0 or idx_p == len(single_test_pids):
            print(
                f"  [{idx_p:3d}/{len(single_test_pids)}] Matched={len(matched_records):3d} | "
                f"Last={pid} ({chosen_uid}, RMSD={global_rmsd:.2f}A, pLDDT={pocket_plddt:.1f}) | "
                f"Elapsed={time.perf_counter()-t_all:.1f}s"
            )

    del esm_dict
    gc.collect()
    assert len(matched_records) > 0, f"No AF2 structures matched! Skipped={skipped_reasons}"

    # ==========================================================================
    # Summary Tables & Biophysical Fidelity Audits
    # ==========================================================================
    y_l = [m["y"] for m in matched_records]
    p_af_l = [m["p_af2"] for m in matched_records]
    p_xr_l = [m["p_xray"] for m in matched_records]
    p_pl_l = [m["p_plm"] for m in matched_records]

    m_xray = eval_cohort(y_l, p_xr_l, t_full)
    m_af2 = eval_cohort(y_l, p_af_l, t_full)
    m_plm = eval_cohort(y_l, p_pl_l, t_plm)

    g_rmsds = np.array([m["global_rmsd"] for m in matched_records])
    p_rmsds = np.array([m["pocket_rmsd"] for m in matched_records])
    p_plddts = np.array([m["pocket_plddt"] for m in matched_records])

    print("\n" + "=" * 108)
    print(f"[ALPHAFOLD2 ZERO-SHOT TRANSFER SUMMARY] Matched Cohort: {len(matched_records)}/{len(single_test_pids)} Single-Chain Test PDBs")
    print(f"  Skipped: {skipped_reasons} | Median Global CA-RMSD={np.median(g_rmsds):.2f} A | Median Pocket CA-RMSD={np.median(p_rmsds):.2f} A | Median Pocket pLDDT={np.median(p_plddts):.1f}")
    print("=" * 108)
    print(f"  {'Evaluation Setting (Exact Matched Cohort)':44s} | {'AUROC':>7s} {'AUPRC':>7s} {'ProtAUC':>8s} {'ProtAP':>7s} {'MCC':>7s} {'F1':>7s} {'ECE':>7s}")
    print("  " + "-" * 104)
    for lbl, mm in [
        ("Experimental X-ray Apo (DynaCrypt-EGNN 12m)", m_xray),
        ("AlphaFold2 Zero-Shot   (DynaCrypt-EGNN 12m)", m_af2),
        ("Sequence-Only Baseline (PLM-Only ESM2-650M)", m_plm),
    ]:
        print(
            f"  {lbl:44s} | {mm['auroc']:6.2f}% {mm['auprc']:6.2f}% {mm['prot_auroc']:7.2f}% "
            f"{mm['prot_auprc']:6.2f}% {mm['mcc']:7.4f} {mm['f1']:7.4f} {mm['ece']:7.4f}"
        )

    # Paired Bootstrap (AF2 vs X-ray retention & AF2 vs PLM-Only gain)
    boot_af_vs_xr = paired_bootstrap_diff(y_l, p_af_l, p_xr_l, t_full, t_full, n_boot=args.n_boot)
    boot_af_vs_plm = paired_bootstrap_diff(y_l, p_af_l, p_pl_l, t_full, t_plm, n_boot=args.n_boot)
    print("\n  [Paired Protein-Level Bootstrap (B=2,000)]:")
    print(
        f"    AF2 Zero-Shot vs X-ray Apo   | dAUC={boot_af_vs_xr['auroc']['delta']:+5.2f}% {boot_af_vs_xr['auroc']['ci95']} | "
        f"dAP={boot_af_vs_xr['auprc']['delta']:+5.2f}% {boot_af_vs_xr['auprc']['ci95']} | dMCC={boot_af_vs_xr['mcc']['delta']:+.4f}"
    )
    print(
        f"    AF2 Zero-Shot vs PLM-Only    | dAUC={boot_af_vs_plm['auroc']['delta']:+5.2f}% {boot_af_vs_plm['auroc']['ci95']} (p={boot_af_vs_plm['auroc']['p_boot']:.4f}) | "
        f"dAP={boot_af_vs_plm['auprc']['delta']:+5.2f}% {boot_af_vs_plm['auprc']['ci95']} (p={boot_af_vs_plm['auprc']['p_boot']:.4f}) | dMCC={boot_af_vs_plm['mcc']['delta']:+.4f} (p={boot_af_vs_plm['mcc']['p_boot']:.4f})"
    )

    # 3D Pocket Localization on AF2 vs X-ray vs PLM (in Apo/Holo Ligand Frame!)
    holo_loc = {}
    if holo_ligands:
        print("\n  [3D Pocket Localization vs Real Holo Ligands (OOF-Tuned Mean-Shift)]:")
        for key, c_field, p_field in [
            ("X-ray Apo (DynaCrypt-EGNN)", "ca_xray", "p_xray"),
            ("AlphaFold2 (DynaCrypt-EGNN)", "ca_af2_in_apo", "p_af2"),
            ("PLM-Only (on X-ray coords)", "ca_xray", "p_plm"),
        ]:
            nh = d1 = d3 = cc4 = cc6 = 0
            dcas = []
            for m in matched_records:
                ligs = holo_ligands.get(m["pdb_id"])
                if not ligs:
                    continue
                nh += 1
                pks = extract_pockets_meanshift_3d(m[c_field], m[p_field], bandwidth=ms_bw, gamma=ms_gm, p_min=ms_pm)
                atoms = np.concatenate([lg["atoms"] for lg in ligs], axis=0)
                cents = np.stack([lg["centroid"] for lg in ligs], axis=0)
                ca1 = float(np.min(cdist(pks[0]["centroid"][None, :], atoms)))
                cc1 = float(np.min(cdist(pks[0]["centroid"][None, :], cents)))
                ca3 = min(float(np.min(cdist(pk["centroid"][None, :], atoms))) for pk in pks[:3])
                dcas.append(ca1)
                if ca1 <= 4.0: d1 += 1
                if ca3 <= 4.0: d3 += 1
                if cc1 <= 4.0: cc4 += 1
                if cc1 <= 6.0: cc6 += 1
            dh = max(1, nh)
            holo_loc[key] = {
                "n_holo": nh, "top1_dca4_pct": round(100.0 * d1 / dh, 2), "top3_dca4_pct": round(100.0 * d3 / dh, 2),
                "top1_dcc4_pct": round(100.0 * cc4 / dh, 2), "top1_dcc6_pct": round(100.0 * cc6 / dh, 2),
                "median_dca_A": round(float(np.median(dcas)), 2) if dcas else float("nan"),
            }
            hl = holo_loc[key]
            print(
                f"    {key:30s} (n={nh:3d}) | Top1 DCA<=4A={hl['top1_dca4_pct']:5.2f}% | "
                f"Top3 DCA<=4A={hl['top3_dca4_pct']:5.2f}% | Top1 DCC<=6A={hl['top1_dcc6_pct']:5.2f}% | Med DCA={hl['median_dca_A']:.2f} A"
            )

    # Stratification by Pocket CA-RMSD & Pocket pLDDT
    rmsd_bins = {}
    print("\n  [Stratification by AF2 Pocket CA-RMSD (AF2 vs Experimental Apo)]:")
    for bname, cond in [
        ("High Accuracy (<=1.0 A)", lambda r: r <= 1.0),
        ("Moderate (1.0 - 2.5 A)",  lambda r: 1.0 < r <= 2.5),
        ("Divergent (>2.5 A)",      lambda r: r > 2.5),
    ]:
        sub = [m for m in matched_records if cond(m["pocket_rmsd"])]
        if not sub:
            continue
        sx = eval_cohort([m["y"] for m in sub], [m["p_xray"] for m in sub], t_full)
        sa = eval_cohort([m["y"] for m in sub], [m["p_af2"] for m in sub], t_full)
        sp = eval_cohort([m["y"] for m in sub], [m["p_plm"] for m in sub], t_plm)
        rmsd_bins[bname] = {"n": len(sub), "xray": sx, "af2": sa, "plm": sp}
        print(
            f"    {bname:25s} (n={len(sub):3d}) | X-ray={sx['auroc']:5.2f}/{sx['auprc']:5.2f} | "
            f"AF2={sa['auroc']:5.2f}/{sa['auprc']:5.2f} | PLM={sp['auroc']:5.2f}/{sp['auprc']:5.2f}"
        )

    plddt_bins = {}
    print("\n  [Stratification by AF2 Pocket Confidence (Mean Pocket pLDDT)]:")
    for bname, cond in [
        ("Very High (pLDDT >= 90)", lambda v: v >= 90.0),
        ("Confident (70 - 90)",     lambda v: 70.0 <= v < 90.0),
        ("Low Confidence (< 70)",   lambda v: v < 70.0),
    ]:
        sub = [m for m in matched_records if cond(m["pocket_plddt"])]
        if not sub:
            continue
        sx = eval_cohort([m["y"] for m in sub], [m["p_xray"] for m in sub], t_full)
        sa = eval_cohort([m["y"] for m in sub], [m["p_af2"] for m in sub], t_full)
        sp = eval_cohort([m["y"] for m in sub], [m["p_plm"] for m in sub], t_plm)
        plddt_bins[bname] = {"n": len(sub), "xray": sx, "af2": sa, "plm": sp}
        print(
            f"    {bname:25s} (n={len(sub):3d}) | X-ray={sx['auroc']:5.2f}/{sx['auprc']:5.2f} | "
            f"AF2={sa['auroc']:5.2f}/{sa['auprc']:5.2f} | PLM={sp['auroc']:5.2f}/{sp['auprc']:5.2f}"
        )

    # Biophysical Feature Fidelity Audit: AF2 vs X-ray correlation of GNM/ANM & Geometry!
    all_xp_af = np.concatenate([m["x_phys_af2"] for m in matched_records], axis=0)
    all_xp_xr = np.concatenate([m["x_phys_xray"] for m in matched_records], axis=0)
    all_p_af = np.concatenate(p_af_l)
    all_p_xr = np.concatenate(p_xr_l)
    pred_r = float(pearsonr(all_p_af, all_p_xr)[0])

    key_feats = [
        (0, "gnm_msf_all"), (1, "gnm_msf_slow3"), (3, "gnm_hinge"),
        (4, "gnm_local_corr"), (5, "gnm_long_abs_corr"), (8, "anm_anisotropy"),
        (19, "heavy_c10"), (20, "micro_void_ratio"), (23, "hse_up"), (25, "concavity"),
    ]
    feat_fidelity = {"predicted_prob_pearson_r": round(pred_r, 4)}
    print(f"\n  [BIOPHYSICAL FEATURE FIDELITY ON AF2 vs X-RAY] Overall Predicted Probability Pearson r = {pred_r:.4f}")
    for fi, fname in key_feats:
        r_val = float(pearsonr(all_xp_af[:, fi], all_xp_xr[:, fi])[0])
        feat_fidelity[fname] = round(r_val, 4)
        print(f"    {fname:20s} : Pearson r(AF2, X-ray) = {r_val:.4f}")

    # Save complete AF2 Zero-Shot report + lightweight per-protein summary (for Step 7 plots!)
    per_prot_out = [
        {
            "pdb_id": m["pdb_id"], "uniprot_id": m["uniprot_id"], "n_res": m["n_res"],
            "global_rmsd": m["global_rmsd"], "pocket_rmsd": m["pocket_rmsd"],
            "mean_plddt": m["mean_plddt"], "pocket_plddt": m["pocket_plddt"],
            "auroc_xray": round(fast_auroc(m["y"], m["p_xray"]) * 100, 2),
            "auroc_af2": round(fast_auroc(m["y"], m["p_af2"]) * 100, 2),
            "auprc_xray": round(fast_auprc(m["y"], m["p_xray"]) * 100, 2),
            "auprc_af2": round(fast_auprc(m["y"], m["p_af2"]) * 100, 2),
        }
        for m in matched_records
    ]

    report = {
        "config": {
            "n_single_chain_test": len(single_test_pids),
            "n_matched_af2": len(matched_records),
            "skipped_reasons": skipped_reasons,
            "n_checkpoints": len(loaded_models),
            "median_global_rmsd_A": round(float(np.median(g_rmsds)), 3),
            "median_pocket_rmsd_A": round(float(np.median(p_rmsds)), 3),
            "median_pocket_plddt": round(float(np.median(p_plddts)), 2),
            "runtime_sec": round(time.perf_counter() - t_all, 1),
        },
        "cohort_summary": {"xray_apo": m_xray, "af2_zeroshot": m_af2, "plm_only": m_plm},
        "paired_bootstrap": {"af2_vs_xray": boot_af_vs_xr, "af2_vs_plm": boot_af_vs_plm},
        "holo_3d_localization": holo_loc,
        "rmsd_stratification": rmsd_bins,
        "plddt_stratification": plddt_bins,
        "feature_fidelity_pearson_r": feat_fidelity,
        "per_protein_af2": per_prot_out,
    }
    rep_file = out_dir / "step6c_part2_af2_zeroshot_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 108)
    print(f"[DONE] Step 6c Part 2 (AlphaFold2 Zero-Shot Audit) Completed in {time.perf_counter()-t_all:.1f}s!")
    print(f"  Report saved -> {rep_file}")
    print("=" * 108)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--dual_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_dual")
    parser.add_argument("--step6_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_650m_final")
    parser.add_argument("--q1_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--out_dir", type=str, default=r"D:\DynaCrypt_EGNN\results_q1_final")
    parser.add_argument("--max_pdbs", type=int, default=0, help="Set >0 (e.g. 10) for a quick test")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--offline", action="store_true", help="Only use already-cached AF2 CIFs")
    args = parser.parse_args()
    main(args)
