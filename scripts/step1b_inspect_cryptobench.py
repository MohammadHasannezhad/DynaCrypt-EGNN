"""
DynaCrypt-EGNN — Step 1b: Deep Schema Inspector for CryptoBench
(Zero heavy imports -> instant 2-second run, no NumPy/pandas warnings.)

Usage:
    python step1b_inspect_cryptobench.py --data_dir "D:\DynaCrypt_EGNN\data\CryptoBench"
"""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


def inspect_cryptobench(data_dir: str):
    root = Path(data_dir)
    assert root.exists(), f"Directory not found: {root}"

    print("=" * 80)
    print(f"[1] COMPLETE FILE TREE ({root})")
    print("=" * 80)
    files = sorted([p for p in root.rglob("*") if p.is_file()])
    for p in files:
        rel = str(p.relative_to(root))
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  {size_mb:8.2f} MB | {rel}")

    print("\n" + "=" * 80)
    print("[2] ZIP ARCHIVES PEEK (contents without extracting)")
    print("=" * 80)
    for zp in sorted(root.rglob("*.zip")):
        rel = str(zp.relative_to(root))
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            exts = Counter(Path(n).suffix.lower() for n in names if not n.endswith("/"))
            print(f"  [ZIP] {rel}: {len(names)} entries | exts={dict(exts)}")
            print(f"        first 5: {names[:5]}")

    print("\n" + "=" * 80)
    print("[3] DATASET.JSON SCHEMA & CHAIN/LABEL STATISTICS")
    print("=" * 80)
    ds_path = next(root.rglob("dataset.json"), None)
    if ds_path:
        with open(ds_path, "r", encoding="utf-8") as f:
            ds = json.load(f)
        print(f"  File: {ds_path.relative_to(root)} | Total apo PDB IDs: {len(ds)}")

        all_entry_keys = Counter()
        n_total_records = 0
        single_chain_pdbs = 0
        multi_chain_pdbs = 0
        apo_chains_per_pdb = Counter()
        sample_single = None
        sample_multi = None

        for pdb_id, records in ds.items():
            n_total_records += len(records)
            chains_seen = set()
            for rec in records:
                for k in rec.keys():
                    all_entry_keys[k] += 1
                ch = str(rec.get("apo_chain", ""))
                chains_seen.add(ch)
                if "-" in ch and sample_multi is None:
                    sample_multi = (pdb_id, rec)
                elif "-" not in ch and sample_single is None:
                    sample_single = (pdb_id, rec)
            if any("-" in c for c in chains_seen) or len(chains_seen) > 1:
                multi_chain_pdbs += 1
            else:
                single_chain_pdbs += 1
            apo_chains_per_pdb[len(chains_seen)] += 1

        print(f"  Total holo-pocket records across {len(ds)} apo PDBs: {n_total_records}")
        print(f"  Single-chain apo PDBs: {single_chain_pdbs} | Multi-chain / multi-record-chain PDBs: {multi_chain_pdbs}")
        print(f"  Distinct apo_chain strings per PDB: {dict(apo_chains_per_pdb)}")
        print(f"  Record keys (counts): {dict(all_entry_keys)}")
        if sample_single:
            print(f"\n  Sample single-chain ({sample_single[0]}):")
            for k, v in sample_single[1].items():
                vs = str(v)
                print(f"    {k:26s}: {vs[:120]}")
        if sample_multi:
            print(f"\n  Sample multi-chain ({sample_multi[0]}):")
            for k, v in sample_multi[1].items():
                vs = str(v)
                print(f"    {k:26s}: {vs[:120]}")

    print("\n" + "=" * 80)
    print("[4] OFFICIAL FOLDS & ANNOTATION.TXT CHECK")
    print("=" * 80)
    folds_path = next(root.rglob("folds.json"), None)
    if folds_path:
        with open(folds_path, "r", encoding="utf-8") as f:
            folds = json.load(f)
        for k, v in folds.items():
            print(f"  Fold '{k:8s}': {len(v)} apo PDBs")

    ann_path = next(root.rglob("annotation.txt"), None)
    if ann_path:
        with open(ann_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        print(f"  annotation.txt: {len(lines)} lines")
        print(f"    line 0: {lines[0][:140]}")
        print(f"    line 1: {lines[1][:140]}" if len(lines) > 1 else "")

    print("\n" + "=" * 80)
    print("[5] README & OFFICIAL .PY SCRIPTS PREVIEW")
    print("=" * 80)
    for mp in sorted(list(root.rglob("*.md")) + list(root.rglob("*.py"))):
        rel = str(mp.relative_to(root))
        txt = mp.read_text(encoding="utf-8", errors="replace")
        print(f"\n--- {rel} ({len(txt)} chars) ---")
        print(txt[:1200])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    args = parser.parse_args()
    inspect_cryptobench(args.data_dir)