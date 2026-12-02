# ThermoAb-Gate-3D (`thermoab_gate_3d`)

Open-source, MIT-licensed antibody developability model combining **1D sequence + 3D structural Fv biophysics** (`thermoab>=0.1.0`) with frozen **AbLang2-paired** region-pooled embeddings via a strictly fold-internal nested-CV **Physics Gate**.

## Method Overview

1. **1D Sequence Fv Biophysics (116 features, zero external deps):** Pure-Python AHo/IMGT CDR segmentation, Henderson–Hasselbalch pH-resolved charge and isoelectric point, CALVADOS-2 CDR stickiness, Wimley–White/Black–Mould hydrophobic patches, and zero-shot physical potentials.
2. **3D Structural Electrostatics & Hydrophobicity (115 features):** Computed directly from the repository's official AntiBodyBuilder3 structures (`data/structures/AntiBodyBuilder3/{GDPa1,heldout_test}/`), including Shrake–Rupley SASA, Eisenberg–McLachlan Atomic Solvation Parameters (ASP), Spatial Aggregation Propensity (`SAP3D`), Debye–Hückel screened surface electrostatics (`ESP3D`), and the signed framework-to-CDR 3D axial dipole projection ($\vec{\mu}_{7.4} \cdot \hat{u}_{\mathrm{FR}\to\mathrm{CDR}}$). Missing structures fall back cleanly to training-only median imputation and 1D sequence zero-shot calibration (zero test leakage).
3. **Strictly Fold-Internal Nested-CV Physics Gate:** Pairs a regularized physics expert with frozen `AbLang2-paired` region-pooled embeddings (`[seq, VH, VL, CDR]`, 1,920D). Ridge regularization ($\alpha$), surface zero-shot anchor weight ($w_{\text{zs}}$), and convex gate weight ($g_{\text{phys}} \in [0, 1]$) are tuned strictly inside each training fold using `hierarchical_cluster_IgG_isotype_stratified_fold` (falling back to deterministic `KFold` when fold assignments are absent).
4. **Strictly Fv-Only Input Contract (Track A):** Does not use `hc_subtype` or `lc_subtype`, because the 80-antibody heldout set consists exclusively of IgG1 molecules where constant-domain `hc_subtype` has zero variance.

## GDPa1 5-Fold Hierarchical Cluster CV Results

Verified directly via `abdev_core.evaluation_metrics.evaluate_model` on `data/GDPa1_v1.2_20250814.csv` (`hierarchical_cluster_IgG_isotype_stratified_fold`):

| Metric | AC-SINS_pH7.4 | HIC | PR_CHO | Titer | Tm2 | **Mean-5** |
|---|---:|---:|---:|---:|---:|---:|
| **Spearman ρ (`fold == "average"`, official)** | **0.633** | **0.665** | **0.490** | **0.303** | **0.118** | **0.442** |
| **Spearman ρ (`fold == "aggregated"`)** | 0.661 | 0.674 | 0.560 | 0.307 | 0.072 | 0.455 |
| Top 10% Recall (`fold == "average"`) | 0.190 | 0.330 | 0.117 | 0.250 | 0.050 | 0.187 |

*(For the full 3-LM preprint ablation adding ESM-2 650M and AntiBERTa2—Track A `0.437 / 0.456` and Track B Full-IgG `0.470 / 0.494`—see [ChimdinduDenalexOrakwue/thermoab](https://github.com/ChimdinduDenalexOrakwue/thermoab). This standalone Pixi implementation uses `AbLang2-paired` as its single frozen pLM expert so `test_baseline_contract.py` runs cleanly on CPU in ~1 minute without a multi-gigabyte model download, while achieving `0.442` Mean-5 fold-average Spearman.)*

## Requirements & Licensing

- **Model & `thermoab` package:** MIT License (`thermoab>=0.1.0` on PyPI)
- **Embeddings:** `ablang2` (`ablang2-paired`, BSD-3-Clause; weights auto-downloaded on first run)
- **Structures:** Uses the repository's existing `data/structures/AntiBodyBuilder3/` PDB files (optional `THERMOAB_PDB_DIR` environment override; graceful sequence-only fallback when structures are absent)

## Installation

```bash
cd models/thermoab_gate_3d
pixi install
```

## Usage

### Train

```bash
pixi run python -m thermoab_gate_3d train \
  --data ../../data/GDPa1_v1.2_20250814.csv \
  --run-dir ./outputs/run_001 \
  --seed 42
```

### Predict

```bash
# On training data
pixi run python -m thermoab_gate_3d predict \
  --data ../../data/GDPa1_v1.2_20250814.csv \
  --run-dir ./outputs/run_001 \
  --out-dir ./outputs/predictions_train

# On heldout test set (80/80 AntiBodyBuilder3 structures automatically matched)
pixi run python -m thermoab_gate_3d predict \
  --data ../../data/heldout-set-sequences.csv \
  --run-dir ./outputs/run_001 \
  --out-dir ./outputs/predictions_heldout
```

### Contract Verification

```bash
# From repository root
python tests/test_baseline_contract.py --baseline thermoab_gate_3d --model-dir models
```

## Reference

- Repository: https://github.com/ChimdinduDenalexOrakwue/thermoab
- Web Scorer: https://thermoab.dev
- Preprint: Chimdindu Denalex Orakwue (2026). *Signed 3D Axial Electrostatics and Physics-Gated Language Model Fusion for Therapeutic Antibody Developability*. Zenodo. https://doi.org/10.5281/zenodo.24727881
