# DynaCrypt-EGNN Dual

**Regularized Dual-Stream E(3)-Invariant Geometric Graph Networks with Analytical Elastic Dynamics for MD-Free Cryptic Pocket Prioritization**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-orange.svg)](https://pytorch.org/)

**DynaCrypt-EGNN Dual** is a compact (**76,639 trainable parameters** per checkpoint), strictly **E(3)-invariant** geometric deep learning framework for rapid, MD-free **cryptic pocket prioritization** and 3D binding-center localization directly from single *apo* crystal structures or AlphaFold2 models—requiring **zero molecular dynamics (MD)** and **zero multiple sequence alignments (MSAs)**, with **307 ms/protein** non-PLM execution on a commodity CPU.

---

## Verified Symmetric Benchmark Results (`CryptoBench`, 222 Test PDBs / 74,043 Residues)

All seven controlled models are evaluated identically as **3-seed × 4-fold (12-checkpoint)** ensembles (seeds `{42, 1024, 2026}`).

| Model Variant (All 3s/12m) | Trainable Params | 3-Seed AUPRC (Mean ± SD) | CB-full AUROC | CB-full AUPRC | CB-full MCC | Brier / ECE | Multi-Chain AUROC (n=38) | Top-1 DCA ≤ 4 Å (n=220) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phys Static` (0 PLM) | 26,865 | 30.04 ± 0.26% | 85.89% | 30.20% | 0.3352 | 0.04324 / **0.0031** | 88.73% | 33.18% |
| `Phys + GNM/ANM` (0 PLM) | 27,617 | 31.10 ± 0.17% | 86.23% | 31.30% | 0.3399 | 0.04293 / 0.0035 | **88.88%** | 36.82% |
| `PLM-Only MLP` (ESM-2 650M) | 86,849 | 34.07 ± 0.12% | 86.09% | 34.13% | 0.3652 | 0.04212 / 0.0062 | 81.84% | 43.18% |
| `(0,0) Dual No-Dyn, No-Aux` | 74,974 | 41.34 ± 0.21% | 89.00% | 41.53% | 0.4166 | 0.03932 / 0.0069 | 87.38% | 50.00% |
| `(0,1) Dual No-Dyn + Aux` | 76,175 | 41.25 ± 0.19% | 89.00% | 41.46% | 0.4189 | 0.03930 / 0.0059 | 87.10% | 49.55% |
| `(1,0) Dual Full-Dyn, No-Aux` | 75,438 | 41.85 ± 0.31% | 89.12% | 42.06% | 0.4187 | 0.03909 / 0.0058 | 87.95% | **50.45%** |
| **`(1,1) DynaCrypt-EGNN Dual`** | **76,639** | **41.88 ± 0.06%** | **89.14%** | **42.08%** | **0.4227** | **0.03905** / 0.0057 | 87.56% | 49.09% *(53.01% single-ch)* |

* **Symmetric 12-Model Gain vs. PLM-Only:** `+3.05%` AUROC, `+7.96%` AUPRC, `+0.0575` MCC, `-0.00307` Brier ($p_{\mathrm{Holm}} < 0.001$ over 2,000 paired protein-level bootstrap replicates), and `+5.91%` Top-1 $\mathrm{DCA} \le 4\text{ \AA}$ (nominal $p = 0.020$, $p_{\mathrm{Holm}} = 0.120$).
* **Standalone 0-PLM Elastic Dynamics Gain (12m vs. 12m):** `+1.10%` AUPRC ($p_{\mathrm{Holm}} = 0.048$), `+0.0096` F1 ($p_{\mathrm{Holm}} = 0.042$), and `+3.64%` Top-1 $\mathrm{DCA} \le 4\text{ \AA}$.
* **Multi-Chain Complexes ($n = 38$, 12m vs. 12m):** Single-chain `ESM-2` drops to `81.84%` AUROC (`[74.79, 87.68]`), whereas `Phys+GNM/ANM` reaches `88.88%` (`+7.04%`, $p_{\mathrm{Holm}} = 0.032$) and `DynaCrypt-EGNN Dual` reaches `87.56%` (`+5.72%`, $p_{\mathrm{Holm}} < 0.001$; `+5.50%` AUPRC, $p_{\mathrm{Holm}} = 0.045$).
* **Cryptic vs. Static-Only Pocket Specificity (CB-full, 4,000 cryptic vs. 2,064 static-only residues; 119 dual-pocket PDBs):** `DynaCrypt-EGNN Dual` achieves `70.99%` pooled Cryptic-vs.-Static AUROC (`+2.90%` vs. `PLM-Only`, $p_{\mathrm{Holm}} = 0.035$) and `64.42%` mean within-protein AUROC (`1.94x` mean probability ratio: `0.290` cryptic vs. `0.149` static vs. `0.043` background).
* **Zero-Shot AlphaFold2 Coordinate-Source Transfer ($n = 177$, no retraining):** `89.62%` AUROC, `46.55%` AUPRC, `0.4610` MCC, `57.63%` Top-1 $\mathrm{DCA} \le 4\text{ \AA}$ (median `3.23 Å`), residue-probability Pearson $r = 0.9734$ (recommended threshold: $\mathrm{pLDDT} \ge 70$).
* **Measured CPU-Only Latency (8-thread AMD Ryzen 7, zero GPU):** GNM+ANM eigendecomposition `178.1 ms`, 1-checkpoint forward `10.5 ms` (`126.7 ms` for 12-model ensemble), weighted mean-shift 3D clustering `2.2 ms` — **307.0 ms/protein** non-PLM overhead (excluding one-time frozen `ESM-2 650M` encoding: ~6 s/chain on CPU, <50 ms on GPU).

---

## Installation

```bash
git clone https://github.com/MohammadHasannezhad/DynaCrypt-EGNN.git
cd DynaCrypt-EGNN
conda create -n dynacrypt python=3.10 -y
conda activate dynacrypt
pip install torch numpy scipy biopython matplotlib transformers
```

## Quickstart: Predict Cryptic Pockets on Any Single Protein (`.cif` or `.pdb`)

Run the standalone zero-Biopython inference script directly on any experimental *apo* structure or AlphaFold2 model using the released 12-checkpoint ensembles in `checkpoints/`:

```bash
# 1. Flagship DynaCrypt-EGNN Dual (frozen ESM-2 650M + 3D EGNN + GNM/ANM, best overall calibration & monomers)
python predict_single_protein.py \
  --input examples/1g59.cif \
  --chains A \
  --ckpt_dir checkpoints \
  --out_dir predictions \
  --mode dual

# 2. Dual Full-Dyn without Auxiliary Head (1,0) — maximizes Top-1 DCA <= 4 A docking hit rate (50.45% / 54.64% single-chain)
python predict_single_protein.py \
  --input examples/1g59.cif \
  --chains A \
  --ckpt_dir checkpoints \
  --out_dir predictions \
  --mode dual \
  --variant dual_full_noaux

# 3. Ultra-fast 0-PLM Physics + GNM/ANM mode (offline, zero ESM-2 download, < 0.3 s on CPU, ideal for multi-chain complexes)
python predict_single_protein.py \
  --input examples/5h8k.cif \
  --chains I J \
  --ckpt_dir checkpoints \
  --out_dir predictions \
  --mode phys \
  --verify_e3
```

Each run writes three artifacts to `--out_dir`:
* `<stem>_residue_predictions.csv` — per-residue calibrated probabilities, binary calls, modality gate weights (`GNN / PLM / Anchor`), and biophysical/GNM descriptors.
* `<stem>_pockets.json` — Top-5 weighted mean-shift 3D pocket centroids `(x, y, z)`, kernel density scores, lining residues, and wall-clock runtime breakdown.
* `<stem>_bfactor_probs.pdb` — structure with predicted cryptic probabilities stored in the B-factor column for one-click PyMOL visualization (`spectrum b, gray90_orange_red, minimum=0.05, maximum=0.65`).

## Dataset Preparation

Download the official `CryptoBench` archive (`dataset.json`, `folds.json`, `noncryptic-pockets.json`, and `auxiliary-data/cif-files.zip`) from the [CryptoBench repository](https://github.com/skrhakv/CryptoBench/) / [OSF](https://osf.io/pz4a9/) and place it under `data/CryptoBench/cryptobench-dataset/`.

## Reproducing All Manuscript Results

1. **Build E(3)-Invariant Analytical Dynamics & Packing Graphs (41D nodes, 10D edges with GNM $C_{ij}$):**
   ```bash
   python step2_build_cryptobench_physics.py --data_dir data/CryptoBench --cache_dir cache
   ```
2. **Extract Frozen Single-Sequence `ESM-2` (650M) Embeddings (`float16`):**
   ```bash
   python step5_extract_esm2_650m.py --cache_dir cache
   ```
3. **Train Flagship Dual-Stream Models (3 Seeds × 4 Folds = 12 Checkpoints):**
   ```bash
   python step6b_dualstream_650m.py --cache_dir cache --data_dir data/CryptoBench --out_dir results_650m_dual --seeds 42 1024 2026
   ```
4. **Run Symmetric 3-Seed `PLM-Only` Baseline, Complete $2 \times 2$ Factorial Ablation, 3D Holo-Ligand Bootstrap (B=2,000, Holm–Bonferroni), and CPU Runtime Audit:**
   ```bash
   python step8_factorial_3seed_and_runtime.py --cache_dir cache --data_dir data/CryptoBench --dual_dir results_650m_dual --q1_dir results_q1_final --out_dir results_step8_revision --seeds 42 1024 2026
   ```
5. **Run Symmetric 3-Seed Pure-Physics (0 PLM) Controls & Dedicated Multi-Chain ($n = 38$) Bootstrap Audit:**
   ```bash
   python step8c_phys_3seed_multichain.py --cache_dir cache --step8_dir results_step8_revision --dual_dir results_650m_dual --q1_dir results_q1_final --seeds 42 1024 2026
   ```
6. **Zero-Shot AlphaFold2 Coordinate-Source Transfer Audit ($n = 177$) & Synchronized 300-DPI Figure Generation:**
   ```bash
   python step6c_part2_af2_zeroshot.py --cache_dir cache --dual_dir results_650m_dual --out_dir results_q1_final
   python step8b_update_figs_1_2_3_v2.py --cache_dir cache --step8_dir results_step8_revision --dual_dir results_650m_dual --q1_dir results_q1_final --out_dir figures_final_synced
   ```

## Citation

```bibtex
@article{hasannezhad2026dynacrypt,
  author  = {Hasannezhad Soufyani, Mohammad},
  title   = {{DynaCrypt-EGNN}: Regularized Dual-Stream {E(3)}-Invariant Geometric Graph Networks with Analytical Elastic Dynamics for {MD}-Free Cryptic Pocket Prioritization},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the **MIT License**.
