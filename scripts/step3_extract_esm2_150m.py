r"""
DynaCrypt-EGNN — Step 3: Resumable, Low-RAM CPU Extraction of ESM-2 150M (640D, float16)
Embeddings for All 1,107 CryptoBench Apo Structures.

Optimized for Ryzen 7 + 12 GB RAM (CPU-only):
  - Peak RAM < 2.2 GB (processes 1 chain at a time, frees tensors immediately).
  - Exact per-chain embedding (handles all 162 multi-chain complexes cleanly + skips duplicate homodimer chains).
  - Smooth triangular-blended sliding window for long chains (> 1022 residues) to avoid O(L^2) RAM spikes.
  - Auto-resumable: saves progress in 50-PDB shards so Ctrl+C / reboot never loses work.
  - Final output: D:\DynaCrypt_EGNN\cache\cryptobench_esm2_150m_fp16.pt (~480 MB).

Usage:
    1) Optional 15-second sanity test on 5 PDBs:
       python step3_extract_esm2_150m.py --cache_dir "D:\DynaCrypt_EGNN\cache" --max_pdbs 5
    2) Full 1,107-PDB extraction (auto-resumes if interrupted):
       python step3_extract_esm2_150m.py --cache_dir "D:\DynaCrypt_EGNN\cache"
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
    """Run ESM-2 on a single sequence chunk (len <= 1022). Returns [L, D] float32."""
    enc = tokenizer(
        seq,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )
    with torch.inference_mode():
        out = model(**enc)
        # Strip <cls> at index 0 and <eos> at index L+1
        h = out.last_hidden_state[0, 1 : 1 + len(seq), :].detach().cpu().numpy().astype(np.float32)
    assert h.shape[0] == len(seq), f"Token length mismatch: got {h.shape[0]} vs seq len {len(seq)}"
    return h


def embed_chain_sequence(seq: str, tokenizer, model, max_len: int = 1022, stride: int = 512) -> np.ndarray:
    """
    Embed a single polypeptide chain of arbitrary length.
    Uses exact single forward pass for L <= max_len, and smooth triangular-weighted
    overlapping windows for L > max_len (avoids O(L^2) attention blowup on CPU).
    Returns [L, D] float16.
    """
    L = len(seq)
    if L <= max_len:
        return _embed_single_window(seq, tokenizer, model).astype(np.float16)

    # Build overlapping start positions covering [0, L)
    starts = list(range(0, L - max_len, stride))
    if not starts or starts[-1] + max_len < L:
        starts.append(L - max_len)

    emb_sum = None
    w_sum = np.zeros((L, 1), dtype=np.float32)

    for w_idx, st in enumerate(starts):
        en = min(st + max_len, L)
        chunk = seq[st:en]
        h = _embed_single_window(chunk, tokenizer, model)  # [chunk_len, D]
        if emb_sum is None:
            emb_sum = np.zeros((L, h.shape[1]), dtype=np.float32)

        clen = en - st
        # Smooth triangular interior weights (1.0 in center, ramps down on overlapped edges only)
        w = np.ones((clen, 1), dtype=np.float32)
        ramp = min(128, clen // 4)
        if w_idx > 0 and ramp > 0:
            w[:ramp, 0] = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
        if w_idx < len(starts) - 1 and ramp > 0:
            w[-ramp:, 0] = np.linspace(1.0, 0.05, ramp, dtype=np.float32)

        emb_sum[st:en] += h * w
        w_sum[st:en] += w

    emb_avg = emb_sum / np.maximum(w_sum, 1e-6)
    return emb_avg.astype(np.float16)


def extract_esm2_cache(
    cache_dir: str,
    model_name: str = "facebook/esm2_t30_150M_UR50D",
    shard_size: int = 50,
    max_pdbs: int = 0,
    num_threads: int = 0,
):
    from transformers import AutoModel, AutoTokenizer

    cache_path = Path(cache_dir)
    phys_file = cache_path / "cryptobench_physics_graphs.pt"
    assert phys_file.exists(), f"Physics cache not found: {phys_file}"

    if num_threads > 0:
        torch.set_num_threads(num_threads)
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 8))

    print("=" * 82)
    print(f"[STEP 3] DynaCrypt-EGNN: Resumable ESM-2 Embedding Extractor ({model_name})")
    print(f"  PyTorch CPU threads: {torch.get_num_threads()}")
    print("=" * 82)

    print(f"Loading physics cache metadata from {phys_file} ...")
    records = torch.load(phys_file, map_location="cpu", weights_only=False)
    pdb_ids = sorted(records.keys())
    if max_pdbs > 0:
        pdb_ids = pdb_ids[:max_pdbs]
        print(f"[SANITY MODE] Limiting run to first {len(pdb_ids)} PDBs (will NOT overwrite final merged file).")

    # Extract lightweight sequence table and release heavy physics tensors from RAM immediately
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

    # Shard directory (auto-resumable)
    tag = "esm2_150m" if "150M" in model_name else model_name.split("/")[-1].lower()
    shard_dir = cache_path / f"{tag}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Load model once
    t_load = time.perf_counter()
    print(f"Loading tokenizer & model '{model_name}' (first run downloads ~600 MB from HuggingFace)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    emb_dim = int(model.config.hidden_size)
    print(f"[OK] Model loaded in {time.perf_counter() - t_load:.1f}s | Embedding dim = {emb_dim}")

    # Partition into fixed shards
    n_shards = int(math.ceil(len(pdb_ids) / shard_size))
    t_start = time.perf_counter()
    res_done_this_run = 0
    pdbs_done_total = 0

    for s_idx in range(n_shards):
        s_pids = pdb_ids[s_idx * shard_size : (s_idx + 1) * shard_size]
        shard_file = shard_dir / f"shard_{s_idx:03d}.pt"

        # Check if shard already exists & is complete
        if max_pdbs == 0 and shard_file.exists():
            try:
                existing = torch.load(shard_file, map_location="cpu", weights_only=False)
                if isinstance(existing, dict) and set(existing.keys()) == set(s_pids):
                    ok = all(existing[p].shape == (seq_table[p]["n_res"], emb_dim) for p in s_pids)
                    if ok:
                        pdbs_done_total += len(s_pids)
                        print(f"  [SKIP] Shard {s_idx+1:02d}/{n_shards:02d} already complete ({pdbs_done_total}/{len(pdb_ids)} PDBs)")
                        del existing
                        continue
                del existing
            except Exception:
                pass

        shard_data = {}
        for pid in s_pids:
            info = seq_table[pid]
            N = info["n_res"]
            full_emb = np.zeros((N, emb_dim), dtype=np.float16)
            local_seq_cache = {}  # Skips redundant homodimer chains in same PDB!

            for ch, cinfo in info["chain_seqs"].items():
                seq = cinfo["seq"]
                idxs = cinfo["indices"]
                if seq in local_seq_cache:
                    c_emb = local_seq_cache[seq]
                else:
                    c_emb = embed_chain_sequence(seq, tokenizer, model, max_len=1022, stride=512)
                    local_seq_cache[seq] = c_emb
                full_emb[idxs] = c_emb

            assert not np.isnan(full_emb).any(), f"NaN detected in embeddings for {pid}!"
            shard_data[pid] = full_emb
            res_done_this_run += N
            pdbs_done_total += 1

        if max_pdbs == 0:
            torch.save(shard_data, shard_file)

        elapsed = time.perf_counter() - t_start
        res_per_sec = res_done_this_run / max(elapsed, 1e-6)
        rem_res = sum(seq_table[p]["n_res"] for p in pdb_ids[pdbs_done_total:])
        eta_min = (rem_res / max(res_per_sec, 1e-6)) / 60.0
        print(
            f"  [SHARD {s_idx+1:02d}/{n_shards:02d}] {pdbs_done_total:4d}/{len(pdb_ids)} PDBs | "
            f"Speed={res_per_sec:6.1f} res/s | Elapsed={elapsed/60:5.2f} min | ETA={eta_min:5.2f} min"
        )
        del shard_data
        gc.collect()

    if max_pdbs > 0:
        print(f"\n[SANITY PASS] Embedded {len(pdb_ids)} PDBs cleanly! "
              f"Estimated full 1,107-PDB runtime on your Ryzen 7: "
              f"~{(374407 / max(res_done_this_run / max(time.perf_counter() - t_start, 1e-6), 1e-6)) / 60.0:.1f} min.")
        print("Re-run without --max_pdbs to extract & merge all 1,107 PDBs.")
        return

    # Merge all shards into a single clean float16 cache file
    print("\nMerging all shards into final cache file...")
    merged = {}
    for s_idx in range(n_shards):
        shard_file = shard_dir / f"shard_{s_idx:03d}.pt"
        part = torch.load(shard_file, map_location="cpu", weights_only=False)
        merged.update(part)
        del part

    assert len(merged) == len(pdb_ids), f"Count mismatch: {len(merged)} vs {len(pdb_ids)}"
    for pid in pdb_ids:
        assert merged[pid].shape == (seq_table[pid]["n_res"], emb_dim)
        assert merged[pid].dtype == np.float16

    out_file = cache_path / f"cryptobench_{tag}_fp16.pt"
    torch.save(merged, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    total_min = (time.perf_counter() - t_start) / 60.0

    print("=" * 82)
    print(f"[DONE] Step 3 Completed in {total_min:.2f} min!")
    print(f"  Verified PDBs : {len(merged)}/{len(pdb_ids)} | Embedding dim: {emb_dim} (float16)")
    print(f"  Saved cache   : {out_file} ({size_mb:.2f} MB)")
    print("  (You may safely delete the temporary shards folder once verified.)")
    print("=" * 82)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=r"D:\DynaCrypt_EGNN\cache")
    parser.add_argument("--model_name", type=str, default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--shard_size", type=int, default=50)
    parser.add_argument("--max_pdbs", type=int, default=0, help="Set >0 for a quick sanity test")
    parser.add_argument("--num_threads", type=int, default=0, help="Override PyTorch CPU threads (0=auto)")
    args = parser.parse_args()

    extract_esm2_cache(
        cache_dir=args.cache_dir,
        model_name=args.model_name,
        shard_size=args.shard_size,
        max_pdbs=args.max_pdbs,
        num_threads=args.num_threads,
    )
