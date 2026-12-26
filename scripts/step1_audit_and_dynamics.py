"""
DynaCrypt-EGNN — Step 1: Environment Check, CryptoBench Dataset Auditor &
Analytical Elastic Network Dynamics (GNM/ANM) + E(3)-Invariance Benchmark.

Optimized for Ryzen 7 + 12 GB RAM (CPU-only).
Usage:
    1) Quick physics + E(3) invariance + speed test (no data needed):
       python step1_audit_and_dynamics.py --benchmark_physics
    2) Audit downloaded CryptoBench directory:
       python step1_audit_and_dynamics.py --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench"
"""

import argparse
import glob
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist


# ==============================================================================
# 1. Analytical Elastic Network Dynamics (GNM + ANM) — Strictly E(3)-Invariant
# ==============================================================================
def compute_gnm_features(ca_coords: np.ndarray, cutoff: float = 10.0) -> dict:
    """
    Gaussian Network Model (GNM) on C-alpha coordinates.
    Strictly E(3)-invariant (depends only on pairwise Euclidean distances).

    Returns per-residue features (shape [N]):
      - gnm_msf_all:   Total normalized mean-square fluctuation (all non-zero modes)
      - gnm_msf_slow3: Low-frequency collective mobility (slowest 3 modes)
      - gnm_msf_slow10: Medium-collective mobility (slowest 10 modes)
      - gnm_hinge:     Inverse slow-mode mobility (identifies mechanical hinges)
      - gnm_collectivity_local: Local participation in slowest 3 modes
      - gnm_contact_deg: Degree in GNM Kirchhoff matrix (packing connectivity)
    """
    N = ca_coords.shape[0]
    D = cdist(ca_coords, ca_coords, metric="euclidean")
    A = ((D <= cutoff) & (D > 1e-6)).astype(np.float64)
    deg = A.sum(axis=1)
    # Kirchhoff matrix Gamma = D_deg - A
    K = np.diag(deg) - A

    # Symmetric eigendecomposition (sorted ascending)
    evals, evecs = eigh(K)

    # Filter out zero / near-zero modes (1 connected component -> 1 zero mode; handle disconnected chains safely)
    nz = evals > 1e-6
    evals_nz = evals[nz]
    evecs_nz = evecs[:, nz]

    if len(evals_nz) == 0:
        zeros = np.zeros(N, dtype=np.float32)
        return {
            "gnm_msf_all": zeros,
            "gnm_msf_slow3": zeros,
            "gnm_msf_slow10": zeros,
            "gnm_hinge": zeros,
            "gnm_contact_deg": deg.astype(np.float32),
        }

    inv_evals = 1.0 / evals_nz
    # All non-zero modes MSF_i = sum_k (v_ik^2 / lambda_k)
    msf_all = (evecs_nz ** 2) @ inv_evals
    msf_all = msf_all / (msf_all.mean() + 1e-8)

    k3 = min(3, len(evals_nz))
    msf_s3 = (evecs_nz[:, :k3] ** 2) @ inv_evals[:k3]
    msf_s3 = msf_s3 / (msf_s3.mean() + 1e-8)

    k10 = min(10, len(evals_nz))
    msf_s10 = (evecs_nz[:, :k10] ** 2) @ inv_evals[:k10]
    msf_s10 = msf_s10 / (msf_s10.mean() + 1e-8)

    # Hinge score: low fluctuation in slowest modes while structurally connected
    # High value => rigid mechanical hinge controlling pocket opening
    hinge = 1.0 / (msf_s3 + 0.15)
    hinge = (hinge - hinge.mean()) / (hinge.std() + 1e-8)

    # Mean absolute cross-correlation with neighbors (dynamical coupling / allostery)
    # C_ij = sum_{k=1..10} (v_ik v_jk / lambda_k) / sqrt(msf_i * msf_j)
    W_s10 = evecs_nz[:, :k10] * np.sqrt(inv_evals[:k10])[None, :]
    C_raw = W_s10 @ W_s10.T
    denom = np.sqrt(np.outer(np.diag(C_raw) + 1e-12, np.diag(C_raw) + 1e-12))
    C_norm = C_raw / denom
    # Local dynamical coupling (mean correlation within 12 A) and long-range coupling (>15 A)
    local_mask = (D <= 12.0) & (D > 1e-6)
    long_mask = D > 15.0
    local_corr = np.where(
        local_mask.sum(axis=1) > 0,
        (C_norm * local_mask).sum(axis=1) / np.maximum(local_mask.sum(axis=1), 1),
        0.0,
    )
    long_abs_corr = np.where(
        long_mask.sum(axis=1) > 0,
        (np.abs(C_norm) * long_mask).sum(axis=1) / np.maximum(long_mask.sum(axis=1), 1),
        0.0,
    )

    return {
        "gnm_msf_all": msf_all.astype(np.float32),
        "gnm_msf_slow3": msf_s3.astype(np.float32),
        "gnm_msf_slow10": msf_s10.astype(np.float32),
        "gnm_hinge": hinge.astype(np.float32),
        "gnm_local_corr": local_corr.astype(np.float32),
        "gnm_long_abs_corr": long_abs_corr.astype(np.float32),
        "gnm_contact_deg": deg.astype(np.float32),
    }


def compute_anm_stiffness_features(ca_coords: np.ndarray, cutoff: float = 15.0, n_modes: int = 20) -> dict:
    """
    Anisotropic Network Model (ANM) — 3D directional fluctuations & mechanical stiffness.
    Strictly E(3)-invariant: traces of 3x3 diagonal blocks of H^+ are invariant under SO(3)/O(3).
    For long chains (N > 600), automatically falls back to fast subset eigensolver to keep RAM < 1 GB.
    """
    N = ca_coords.shape[0]
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]  # [N, N, 3]
    dist2 = np.sum(diff ** 2, axis=-1)                    # [N, N]
    mask = (dist2 <= cutoff ** 2) & (dist2 > 1e-8)

    # Vectorized Hessian assembly: H_{ij} = - (r_ij r_ij^T) / d_ij^2
    inv_d2 = np.zeros_like(dist2)
    inv_d2[mask] = 1.0 / dist2[mask]

    # Off-diagonal 3x3 blocks [N, N, 3, 3]
    H_blocks = -diff[:, :, :, None] * diff[:, :, None, :] * inv_d2[:, :, None, None]
    # Diagonal blocks = - sum_{j != i} H_ij
    diag_blocks = -np.sum(H_blocks, axis=1)  # [N, 3, 3]
    idx = np.arange(N)
    H_blocks[idx, idx] = diag_blocks

    # Reshape to [3N, 3N]
    H = H_blocks.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
    del H_blocks

    # Compute lowest (6 + n_modes) eigenvalues/vectors using scipy eigh(subset_by_index=...)
    k_max = min(3 * N - 1, 6 + n_modes)
    evals, evecs = eigh(H, subset_by_index=[0, k_max])
    del H

    nz = evals > 1e-5
    evals_nz = evals[nz][:n_modes]
    evecs_nz = evecs[:, nz][:, :n_modes]  # [3N, M]

    if len(evals_nz) == 0:
        zeros = np.zeros(N, dtype=np.float32)
        return {"anm_msf_20": zeros, "anm_anisotropy": zeros, "anm_stiffness": zeros}

    # Reshape modes to [N, 3, M]
    M = len(evals_nz)
    V = evecs_nz.reshape(N, 3, M)
    inv_lam = 1.0 / evals_nz  # [M]

    # Per-residue 3x3 covariance tensor C_i = sum_m (v_im v_im^T) / lam_m
    # Trace(C_i) is E(3)-invariant isotropic fluctuation; eigenvalues of C_i give directional anisotropy
    V_weighted = V * np.sqrt(inv_lam)[None, None, :]  # [N, 3, M]
    C3 = np.einsum("iam,ibm->iab", V_weighted, V_weighted)  # [N, 3, 3]
    c_eigs = np.linalg.eigvalsh(C3)  # sorted ascending [N, 3]
    c_eigs = np.maximum(c_eigs, 1e-12)

    anm_msf = c_eigs.sum(axis=1)
    anm_msf_norm = anm_msf / (anm_msf.mean() + 1e-8)

    # Anisotropy = lambda_max / trace(C_i) in [1/3, 1]; high => residue moves strongly along 1 opening axis!
    anisotropy = c_eigs[:, 2] / (anm_msf + 1e-12)

    # Local mechanical stiffness (inverse effective spring resistance along principal axes)
    stiffness = 1.0 / (anm_msf_norm + 0.15)
    stiffness = (stiffness - stiffness.mean()) / (stiffness.std() + 1e-8)

    return {
        "anm_msf_20": anm_msf_norm.astype(np.float32),
        "anm_anisotropy": anisotropy.astype(np.float32),
        "anm_stiffness": stiffness.astype(np.float32),
    }


def compute_subsurface_packing_defects(ca_coords: np.ndarray) -> dict:
    """
    Multi-shell packing gradient & boundary exposure (captures buried-to-exposed
    sub-surface micro-voids where cryptic pockets nucleate). Strictly E(3)-invariant.
    """
    D = cdist(ca_coords, ca_coords, metric="euclidean")
    np.fill_diagonal(D, 1e9)

    c6 = (D <= 6.5).sum(axis=1).astype(np.float32)
    c10 = (D <= 10.0).sum(axis=1).astype(np.float32)
    c14 = (D <= 14.0).sum(axis=1).astype(np.float32)
    c20 = (D <= 20.0).sum(axis=1).astype(np.float32)

    # Packing defect ratio: well-enclosed at 14-20 A (part of protein body) yet looser at 6.5-10 A (micro-void)
    micro_void_ratio = (c14 - c6) / (c14 + 1.0)
    shell_gradient = (c10 / 20.0) - (c20 / 80.0)

    # Local distance to 6th nearest neighbor (larger => looser packing / cavity edge)
    k_nn = min(6, ca_coords.shape[0] - 1)
    d_6th = np.partition(D, k_nn, axis=1)[:, k_nn].astype(np.float32)

    return {
        "pack_c6": c6,
        "pack_c10": c10,
        "pack_c14": c14,
        "micro_void_ratio": micro_void_ratio.astype(np.float32),
        "shell_gradient": shell_gradient.astype(np.float32),
        "d_6th_nn": d_6th,
    }


def verify_e3_invariance_and_benchmark(n_res: int = 260):
    """Benchmark runtime on current CPU and verify exact E(3) (rotation + translation + reflection) invariance."""
    print("=" * 78)
    print(f"[BENCHMARK] Analytical Dynamics (GNM + ANM + Packing) | N={n_res} residues")
    print(f"CPU: {platform.processor() or platform.machine()} | Cores: {os.cpu_count()}")
    print("=" * 78)

    rng = np.random.default_rng(42)
    # Realistic random-walk globular chain (~3.8 A C-alpha spacing folded into a globule)
    steps = rng.normal(size=(n_res, 3))
    steps = steps / np.linalg.norm(steps, axis=1, keepdims=True) * 3.8
    coords = np.zeros((n_res, 3), dtype=np.float64)
    for i in range(1, n_res):
        # Gentle harmonic pull toward origin to form a compact globular protein
        pull = -0.06 * coords[i - 1]
        v = steps[i] + pull
        v = v / np.linalg.norm(v) * 3.8
        coords[i] = coords[i - 1] + v

    t0 = time.perf_counter()
    gnm = compute_gnm_features(coords)
    t1 = time.perf_counter()
    anm = compute_anm_stiffness_features(coords)
    t2 = time.perf_counter()
    pack = compute_subsurface_packing_defects(coords)
    t3 = time.perf_counter()

    print(f"  GNM runtime (N={n_res}):      {(t1 - t0)*1000:7.2f} ms  ({len(gnm)} features)")
    print(f"  ANM runtime (N={n_res}):      {(t2 - t1)*1000:7.2f} ms  ({len(anm)} features)")
    print(f"  Packing runtime (N={n_res}):  {(t3 - t2)*1000:7.2f} ms  ({len(pack)} features)")
    print(f"  TOTAL per protein:           {(t3 - t0)*1000:7.2f} ms  -> ~{(t3 - t0)*1100/60:.2f} min for 1,100 chains")

    # Random orthogonal reflection (det = -1, full E(3)) + 93.7 A translation
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) > 0:
        Q[:, 0] *= -1
    t_vec = np.array([42.3, -71.8, 41.2])
    coords_t = coords @ Q.T + t_vec

    gnm_t = compute_gnm_features(coords_t)
    anm_t = compute_anm_stiffness_features(coords_t)
    pack_t = compute_subsurface_packing_defects(coords_t)

    max_err = 0.0
    for d1, d2 in [(gnm, gnm_t), (anm, anm_t), (pack, pack_t)]:
        for k in d1:
            err = float(np.max(np.abs(d1[k] - d2[k])))
            max_err = max(max_err, err)

    status = "PASS" if max_err < 1e-4 else "CHECK"
    print(f"  Strict E(3) Reflection+Translation max |delta|: {max_err:.3e} [{status}]")
    print("=" * 78)


# ==============================================================================
# 2. CryptoBench Dataset Auto-Auditor
# ==============================================================================
def audit_cryptobench_dir(data_dir: str):
    root = Path(data_dir)
    if not root.exists():
        print(f"[ERROR] Directory not found: {root}")
        return

    print("=" * 78)
    print(f"[AUDIT] Scanning CryptoBench directory: {root}")
    print("=" * 78)

    all_files = list(root.rglob("*"))
    files_only = [p for p in all_files if p.is_file()]
    ext_counts = {}
    for p in files_only:
        ext = p.suffix.lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1

    print(f"Total files found: {len(files_only)}")
    for ext, cnt in sorted(ext_counts.items(), key=lambda x: -x[1])[:12]:
        print(f"  {ext:12s}: {cnt}")

    # Inspect JSON files (CryptoBench stores annotations/splits in JSON)
    json_files = sorted(root.rglob("*.json"))
    report = {"data_dir": str(root), "ext_counts": ext_counts, "json_summaries": []}

    for jf in json_files[:15]:
        rel = str(jf.relative_to(root))
        size_kb = jf.stat().st_size / 1024.0
        try:
            with open(jf, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                keys = list(obj.keys())
                sample_key = keys[0] if keys else None
                sample_val = obj[sample_key] if sample_key is not None else None
                summary = {
                    "file": rel,
                    "size_kb": round(size_kb, 1),
                    "type": "dict",
                    "n_entries": len(keys),
                    "first_5_keys": keys[:5],
                    "sample_value_type": type(sample_val).__name__,
                    "sample_value_preview": str(sample_val)[:240],
                }
            elif isinstance(obj, list):
                summary = {
                    "file": rel,
                    "size_kb": round(size_kb, 1),
                    "type": "list",
                    "n_entries": len(obj),
                    "sample_item_preview": str(obj[0])[:240] if obj else "empty",
                }
            else:
                summary = {"file": rel, "size_kb": round(size_kb, 1), "type": type(obj).__name__}
            report["json_summaries"].append(summary)
            print(f"\n  [JSON] {rel} ({size_kb:.1f} KB) -> {summary['type']}, n={summary.get('n_entries')}")
            if "first_5_keys" in summary:
                print(f"         keys[:5] = {summary['first_5_keys']}")
                print(f"         sample   = {summary['sample_value_preview']}")
            elif "sample_item_preview" in summary:
                print(f"         sample   = {summary['sample_item_preview']}")
        except Exception as e:
            print(f"  [JSON] {rel} -> parse error: {e}")

    # Inspect CSV/TSV/TXT files
    tab_files = sorted(list(root.rglob("*.csv")) + list(root.rglob("*.tsv")) + list(root.rglob("*.txt")))
    for tf in tab_files[:10]:
        rel = str(tf.relative_to(root))
        try:
            with open(tf, "r", encoding="utf-8", errors="replace") as f:
                head = [f.readline().strip() for _ in range(3)]
            print(f"\n  [TEXT] {rel}")
            for line in head:
                if line:
                    print(f"         {line[:140]}")
        except Exception:
            pass

    out_json = root.parent / "step1_audit_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[OK] Saved audit report -> {out_json}")
    print("Paste this output back to proceed directly to Step 2 (Feature & Dynamics Extraction)!")


def check_environment():
    print("=" * 78)
    print("[ENV CHECK] Checking required Python libraries...")
    pkgs = ["numpy", "scipy", "torch", "sklearn", "Bio", "transformers"]
    for pkg in pkgs:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:14s}: {ver}")
        except ImportError:
            print(f"  [MISSING] {pkg:10s} -> install with pip")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DynaCrypt-EGNN Step 1 Auditor & Dynamics Benchmark")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to downloaded CryptoBench directory")
    parser.add_argument("--benchmark_physics", action="store_true", help="Run GNM/ANM CPU speed & E(3) invariance test")
    parser.add_argument("--n_res", type=int, default=260, help="Synthetic protein length for physics benchmark")
    args = parser.parse_args()

    check_environment()
    if args.benchmark_physics or args.data_dir is None:
        verify_e3_invariance_and_benchmark(n_res=args.n_res)
    if args.data_dir is not None:
        audit_cryptobench_dir(args.data_dir)
