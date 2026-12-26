r"""
DynaCrypt-EGNN — Step 5: Resumable, Low-RAM CPU Extraction of ESM-2 650M (1280D, float16)
Embeddings for All 1,107 CryptoBench Apo Structures.

Optimized specifically for Ryzen 7 + 12 GB RAM (CPU-only):
  - Peak RAM strictly < 3.8 GB:
      * Processes 1 polypeptide chain at a time under torch.inference_mode().
      * Smooth triangular-blended sliding windows for the 5 chains > 1022 aa.
      * Skips redundant homodimer chains within each PDB.
      * Frees the 2.6 GB ESM-2 650M model from RAM *before* merging final shards.
  - Crash-proof resumability:
      * Saves atomic checkpoints every 25 PDBs (~3 min per shard -> 45 shards total).
      * Writes to .tmp and renames atomically so Ctrl+C / sleep / power loss never corrupts a shard.
      * Re-running the exact same command resumes seamlessly from the last finished shard.
  - Final output: D:\DynaCrypt_EGNN\cache\cryptobench_esm2_650m_fp16.pt (~1.0-1.3 GB).

Usage:
    1) Quick ~45-second sanity check on 5 PDBs (downloads model once & prints exact ETA):
       python step5_extract_esm2_650m.py --cache_dir "D:\DynaCrypt_EGNN\cache" --max_pdbs 5
    2) Full 1,107-PDB extraction (auto-resumes if interrupted):
       python step5_extract_esm2_650m.py --cache_dir "D:\DynaCrypt_EGNN\cache"
"""

import argparse
import gc
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch


def _embed_single_window(seq: str, tokenizer, model) -> np.ndarray:
    """Run ESM-2 650M on a single sequence chunk (len <= 1022). Returns [L, D] float32."""
    enc = tokenizer(
        seq,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )
    with torch.inference_mode():
        out = model(**enc)
        # Strip <cls> (index 0) and <eos> (index L+1)
        h = out.last_hidden_state[0, 1 : 1 + len(seq), :].detach().cpu().numpy().astype(np.float32)
    del enc, out
    assert h.shape[0] == len(seq), f"Token length mismatch: got {h.shape[0]} vs seq len {len(seq)}"
    return h


def embed_chain_sequence(seq: str, tokenizer, model, max_len: int = 1022, stride: int = 512) -> np.ndarray:
    """
    Embed a polypeptide chain of arbitrary length.
    Exact single pass for L <= max_len; smooth triangular-blended overlapping windows for L > max_len.
    Returns [L, D] float16.
    """
    L = len(seq)
    if L <= max_len:
        return _embed_single_window(seq, tokenizer, model).astype(np.float16)

    starts = list(range(0, L - max_len, stride))
    if not starts or starts[-1] + max_len < L:
        starts.append(L - max_len)

    emb_sum = None
    w_sum = np.zeros((L, 1), dtype=np.float32)

    for w_idx, st in enumerate(starts):
        en = min(st + max_len, L)
        chunk = seq[st:en]
        h = _embed_single_window(chunk, tokenizer, model)
        if emb_sum is None:
            emb_sum = np.zeros((L, h.shape[1]), dtype=np.float32)

        clen = en - st
        w = np.ones((clen, 1), dtype=np.float32)
        ramp = min(128, clen // 4)
        if w_idx > 0 and ramp > 0:
            w[:ramp, 0] = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
        if w_idx < len(starts) - 1 and ramp > 0:
            w[-ramp:, 0] = np.linspace(1.0, 0.05, ramp, dtype=np.float32)

        emb_sum[st:en] += h * w
        w_sum[st:en] += w
        del h

    emb_avg = emb_sum / np.maximum(w_sum, 1e-6)
    return emb_avg.astype(np.float16)


def _atomic_torch_save(obj, target_path: Path):
    """Write to temporary file first, then atomically replace target_path."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _check_shard_valid(shard_file: Path, expected_pids: list, seq_table: dict, emb_dim: int) -> bool:
    if not shard_file.exists():
        return False
    try:
        existing = torch.load(shard_file, map_location="cpu", weights_only=False)
        if not isinstance(existing, dict) or set(existing.keys()) != set(expected_pids):
            del existing
            return False
        for p in expected_pids:
            arr = existing[p]
            if not isinstance(arr, np.ndarray) or arr.dtype != np.float16:
                del existing
                return False
            if arr.shape != (seq_table[p]["n_res"], emb_dim):
                del existing
                return False
        del existing
        return True
    except Exception:
        return False


def extract_esm2_650m_cache(
    cache_dir: str,
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    shard_size: int = 25,
    max_pdbs: int = 0,
    num_threads: int = 0,
    keep_shards: bool = False,
):
    from transformers import AutoModel, AutoTokenizer

    cache_path = Path(cache_dir)
    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    assert phys_file.exists(), f"Physics cache not found: {phys_file}"

    if num_threads > 0:
        torch.set_num_threads(num_threads)
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 8))

    print("=" * 84)
    print(f"[STEP 5] DynaCrypt-EGNN: Resumable ESM-2 650M Extractor ({model_name})")
    print(f"  PyTorch CPU threads: {torch.get_num_threads()} | Shard size: {shard_size} PDBs")
    print("=" * 84)

    print(f"Loading lightweight sequence table from {phys_file} ...")
    records = torch.load(phys_file, map_location="cpu", weights_only=False)
    pdb_ids = sorted(records.keys())
    if max_pdbs > 0:
        pdb_ids = pdb_ids[:max_pdbs]
        print(f"[SANITY MODE] Limiting run to first {len(pdb_ids)} PDBs (no final merge).")

    seq_table = {}
    for pid in pdb_ids:
        r = records[pid]
        seq_table[pid] = {
            "n_res": int(r["n_res"]),
            "chain_seqs": {
                ch: {"seq": v["seq"], "indices": np.asarray(v["indices"], dtype=np.int32)}
                for ch, v in r["chain_seqs"].items()
            },
        }
    del records
    gc.collect()

    total_res = sum(v["n_res"] for v in seq_table.values())
    total_chains = sum(len(v["chain_seqs"]) for v in seq_table.values())
    long_chains = sum(1 for v in seq_table.values() for c in v["chain_seqs"].values() if len(c["seq"]) > 1022)
    print(f"Target structures: {len(pdb_ids)} PDBs | {total_chains} chains ({long_chains} > 1022 aa) | {total_res:,} residues")

    tag = "esm2_650m" if "650M" in model_name else model_name.split("/")[-1].lower()
    shard_dir = cache_path / f"{tag}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_path / f"cryptobench_{tag}_fp16.pt"

    if max_pdbs == 0 and out_file.exists():
        print(f"[INFO] Final cache already exists: {out_file} ({out_file.stat().st_size / (1024*1024):.1f} MB)")
        print("       Delete or rename it if you want to regenerate from scratch.")
        return

    # Determine which shards still need work BEFORE loading the 2.6 GB model
    n_shards = int(math.ceil(len(pdb_ids) / shard_size))
    expected_emb_dim = 1280 if "650M" in model_name else None
    pending_shards = []
    if max_pdbs == 0 and expected_emb_dim is not None:
        for s_idx in range(n_shards):
            s_pids = pdb_ids[s_idx * shard_size : (s_idx + 1) * shard_size]
            sf = shard_dir / f"shard_{s_idx:03d}.pt"
            if not _check_shard_valid(sf, s_pids, seq_table, expected_emb_dim):
                pending_shards.append(s_idx)
        done_shards = n_shards - len(pending_shards)
        if done_shards > 0:
            print(f"[RESUME] Found {done_shards}/{n_shards} already-verified shards; {len(pending_shards)} remaining.")
    else:
        pending_shards = list(range(n_shards))

    t_overall = time.perf_counter()
    emb_dim = expected_emb_dim

    if pending_shards:
        t_load = time.perf_counter()
        print(f"Loading tokenizer & model '{model_name}' (first run downloads ~2.5 GB from HuggingFace)...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModel.from_pretrained(model_name, low_cpu_mem_usage=True)
        except Exception:
            model = AutoModel.from_pretrained(model_name)
        model.eval()
        emb_dim = int(model.config.hidden_size)
        print(f"[OK] Model loaded in {time.perf_counter() - t_load:.1f}s | Embedding dim = {emb_dim}")

        t_start = time.perf_counter()
        res_done_this_run = 0
        pdbs_done_total = sum(
            len(pdb_ids[i * shard_size : (i + 1) * shard_size])
            for i in range(n_shards) if i not in pending_shards
        )

        # Precompute remaining residue count dynamically for accurate ETA
        remaining_set = set(pending_shards)

        for s_idx in range(n_shards):
            if s_idx not in remaining_set:
                continue
            s_pids = pdb_ids[s_idx * shard_size : (s_idx + 1) * shard_size]
            shard_file = shard_dir / f"shard_{s_idx:03d}.pt"

            # Re-verify if model_name wasn't 650M default
            if max_pdbs == 0 and expected_emb_dim is None and _check_shard_valid(shard_file, s_pids, seq_table, emb_dim):
                pdbs_done_total += len(s_pids)
                remaining_set.remove(s_idx)
                print(f"  [SKIP] Shard {s_idx+1:02d}/{n_shards:02d} already complete ({pdbs_done_total}/{len(pdb_ids)} PDBs)")
                continue

            shard_data = {}
            for pid in s_pids:
                info = seq_table[pid]
                N = info["n_res"]
                full_emb = np.zeros((N, emb_dim), dtype=np.float16)
                local_seq_cache = {}

                for ch, cinfo in info["chain_seqs"].items():
                    seq = cinfo["seq"]
                    idxs = cinfo["indices"]
                    if seq in local_seq_cache:
                        c_emb = local_seq_cache[seq]
                    else:
                        c_emb = embed_chain_sequence(seq, tokenizer, model, max_len=1022, stride=512)
                        local_seq_cache[seq] = c_emb
                    full_emb[idxs] = c_emb

                if not np.isfinite(full_emb).all():
                    raise ValueError(f"Non-finite (NaN/Inf) value detected in ESM-2 650M embeddings for {pid}!")
                shard_data[pid] = full_emb
                res_done_this_run += N
                pdbs_done_total += 1

            if max_pdbs == 0:
                _atomic_torch_save(shard_data, shard_file)

            remaining_set.remove(s_idx)
            elapsed = time.perf_counter() - t_start
            res_per_sec = res_done_this_run / max(elapsed, 1e-6)
            rem_res = sum(
                seq_table[p]["n_res"]
                for r_idx in remaining_set
                for p in pdb_ids[r_idx * shard_size : (r_idx + 1) * shard_size]
            )
            eta_min = (rem_res / max(res_per_sec, 1e-6)) / 60.0
            print(
                f"  [SHARD {s_idx+1:02d}/{n_shards:02d}] {pdbs_done_total:4d}/{len(pdb_ids)} PDBs | "
                f"Speed={res_per_sec:5.1f} res/s | Elapsed={elapsed/60:6.2f} min | ETA={eta_min:6.2f} min"
            )
            del shard_data
            gc.collect()

        # CRITICAL for 12 GB RAM: completely unload the 2.6 GB model BEFORE merging shards!
        del model, tokenizer
        gc.collect()

        if max_pdbs > 0:
            est_min = (374407.0 / max(res_done_this_run / max(time.perf_counter() - t_start, 1e-6), 1e-6)) / 60.0
            print(f"\n[SANITY PASS] Embedded {len(pdb_ids)} PDBs cleanly (dim={emb_dim}, float16, zero NaNs)!")
            print(f"Estimated full 1,107-PDB runtime on your Ryzen 7: ~{est_min:.1f} min (~{est_min/60:.2f} hours).")
            print("Re-run without --max_pdbs to extract & merge all 1,107 PDBs (auto-resumes every 25 PDBs).")
            return

    # Merge all verified shards into single compact float16 cache file (peak RAM ~1.8 GB)
    print("\nModel unloaded from RAM. Merging all 45 verified shards into final cache file...")
    merged = {}
    for s_idx in range(n_shards):
        shard_file = shard_dir / f"shard_{s_idx:03d}.pt"
        part = torch.load(shard_file, map_location="cpu", weights_only=False)
        merged.update(part)
        del part

    assert len(merged) == len(pdb_ids), f"Count mismatch: {len(merged)} vs {len(pdb_ids)}"
    for pid in pdb_ids:
        arr = merged[pid]
        assert arr.shape == (seq_table[pid]["n_res"], emb_dim), f"Bad shape for {pid}: {arr.shape}"
        assert arr.dtype == np.float16, f"Bad dtype for {pid}: {arr.dtype}"

    _atomic_torch_save(merged, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    total_min = (time.perf_counter() - t_overall) / 60.0
    del merged
    gc.collect()

    print("=" * 84)
    print(f"[DONE] Step 5 Completed in {total_min:.2f} min ({total_min/60:.2f} hours)!")
    print(f"  Verified PDBs : {len(pdb_ids)}/{len(pdb_ids)} | Embedding dim: {emb_dim} (float16)")
    print(f"  Saved cache   : {out_file} ({size_mb:.2f} MB)")
    if not keep_shards:
        print(f"  Tip: Once verified, you can delete '{shard_dir}' to reclaim ~{size_mb:.0f} MB disk space.")
    print("=" * 84)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--model_name", type=str, default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--shard_size", type=int, default=25)
    parser.add_argument("--max_pdbs", type=int, default=0, help="Set >0 (e.g., 5) for a quick sanity test")
    parser.add_argument("--num_threads", type=int, default=0, help="Override PyTorch CPU threads (0=auto)")
    args = parser.parse_args()

    extract_esm2_650m_cache(
        cache_dir=args.cache_dir,
        model_name=args.model_name,
        shard_size=args.shard_size,
        max_pdbs=args.max_pdbs,
        num_threads=args.num_threads,
    )
