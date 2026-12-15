# Spatially Resolved Stromal–Vascular Exclusion Stratifies CD8-High Lung Adenocarcinoma and Enables H&E Proteomic–Prognostic Inference

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shx1001986-cell/luad-spatial-exclusion-pure-uni2h/blob/main/notebooks/00_Colab_OneClick_Verify.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943741.svg)](https://doi.org/10.5281/zenodo.24943741)
[![Reporting Standards: TRIPOD+AI & CLAIM](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%202024%20%7C%20CLAIM%202024-green.svg)](source_data/checklists/TRIPOD_AI_Checklist.xlsx)

> **Authors:** Hongxin Su*, Juanjuan Guo*, Yuan Pan, Yongbin Lu, Fei Su (Correspondence: `sufei19881216@163.com`)  
> **Zenodo Permanent Archive DOI (v1.0.1):** [https://doi.org/10.5281/zenodo.24943741](https://doi.org/10.5281/zenodo.24943741)  
> **GitHub Repository:** [https://github.com/shx1001986-cell/luad-spatial-exclusion-pure-uni2h](https://github.com/shx1001986-cell/luad-spatial-exclusion-pure-uni2h)  
> **Note:** Main branch includes cross-platform LF/path compatibility and one-click verification script; scientific data and archived release remain locked at v1.0.1 (DOI: 10.5281/zenodo.24943741).

## Overview

This repository contains the cross-platform reproducible code, one-click Google Colab verification notebook, GPU foundation-model MIL notebooks, TRIPOD+AI (2024) & CLAIM (2024) checklists, de-identified patient-level model predictions, 5-seed 256-tile ICC sampling audits, figure source data, and all main and supplementary tables supporting our study on spatially resolved stromal–vascular immune exclusion and cross-hospital H&E foundation-model inference in lung adenocarcinoma (LUAD).

All scripts use pure `pathlib.Path` via `scripts/_repo_paths.py`, run identically on **Linux, macOS, Windows, and Google Colab**, and write reproduced artifacts to `./reproduced_outputs/` (or `$LUAD_OUT_DIR`) so trial runs never modify archived files in `source_data/` or invalidate `MANIFEST_SHA256.txt`.

---

## Three-Tier Reproducibility Workflow

### Tier 1 — 15-Second One-Click Online Verification (Zero External Downloads)

Ideal for editors and peer reviewers: verify SHA-256 integrity and independently recompute every core locked CPTAC-3 *EGFR* WES AUC, blind RNA Spearman correlation, multivariable Cox OS & genotype interaction model, 207-slide 5-seed ICC(2,1), and 44/44 Schoenfeld PH audit directly from the bundled `source_data/`.

- **Option A — Browser (Google Colab, zero local setup):** Click the **Open in Colab** badge at the top of this page (opens `notebooks/00_Colab_OneClick_Verify.ipynb`) and select *Runtime → Run all*.
- **Option B — Local CLI (Linux / macOS / Windows, Python 3.10–3.13, ~15 s):**

```bash
git clone https://github.com/shx1001986-cell/luad-spatial-exclusion-pure-uni2h.git
cd luad-spatial-exclusion-pure-uni2h
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt  # ~20-40 s on CPU

# 1. Verify cryptographic integrity + all 6 independent statistical recomputation checks (<15 s)
python scripts/00_reproduce_and_verify_online.py

# 2. Optional: regenerate Tier 1 calibration/DCA, 5-seed ICC, Supp Figs S1-S2, Table 1/2 & Supp Tables S1-S8
python scripts/03_tripod_ai_calibration_dca_and_seed_script.py
python scripts/06_verify_phase2d_5seed_icc.py
python scripts/07_build_supplementary_figures_S1_S2.py
python scripts/08_build_revised_table1_and_new_table2.py
python scripts/11_build_revised_supplementary_tables_S1_S8.py
```

<details>
<summary>Expected output summary from <code>python scripts/00_reproduce_and_verify_online.py</code></summary>

```text
[Check 1/6] Cross-Platform Binary SHA-256 Integrity (MANIFEST_SHA256.txt)
  Verified 63/63 files (failed=0)
[Check 2/6] Independent 5-Seed 256-Tile ICC(2,1) Recomputation (All 207 & >=5,000-Tile n=98)
  Range All-207: 0.9907-0.9948 | Range >=5,000-tile (n=98): 0.9858-0.9923 | max_diff=4.90e-05
[Check 3/6] Independent Blind CPTAC-3 EGFR WES ROC-AUC Recomputation
  Full-207 GDC WES       (n=207, 65 mut): AUC = 0.8065 (Table 2A / text = 0.807)
  Wave-2 Held-Out GDC    (n=108, 33 mut): AUC = 0.8044 (Table 2A = 0.804)
  Wave-1 GDC WES         (n=99, 32 mut):  AUC = 0.8092
  Wave-1 Gillette/cBio   (n=99, 34 mut):  AUC = 0.8122 (Table 2A Wave-1 = 0.812)
[Check 4/6] Independent CPTAC-3 Full-207 & Wave-2 Blind RNA Spearman Recomputation
  9/9 Primary + Secondary targets match Table 2A within < 0.001
[Check 5/6] Independent CPTAC-3 Multivariable Cox OS & Genotype Interaction Recomputation
  CPTAC-3 Full OS          (n=205, deaths=55): HR = 1.4143, P = 0.01018
  CPTAC-3 EGFR-WT OS       (n=141, deaths=38): HR = 1.6791, P = 0.00225
  CPTAC-3 EGFR-Mut OS      (n= 64, deaths=17): HR = 0.9079, P = 0.68979
  ECM-CAF x EGFR-WT Int    (n=205, deaths=55): HR = 1.7938, P = 0.02683
[Check 6/6] 44/44 Core Cox Schoenfeld PH Tests & Bundled Table Integrity
  Core Cox Schoenfeld PH: 44/44 models pass Global PH P >= 0.05 (range 0.1119-0.9985)
  Supplementary Workbook OK: 52/52 non-empty sheets verified
ALL VERIFICATION CHECKS PASSED (6/6 checks)
```

</details>

---

### Tier 2 — Full 14-Cohort Public-Data Statistical & Main-Figure Re-Run

To regenerate every upstream cohort table (GEO/SU2C-MARK bulk ICB, Sorin IMC same-endpoint audit, CPTAC Wave-1 TMT mass-spectrometry incremental $\Delta R^2$, TCGA 5-fold CV Late-Fusion ablation, and Main Figures 1–6) from the 14 public human datasets:

1. Download the public cohorts listed in [`DATA_SOURCES.md`](DATA_SOURCES.md) into a local directory.
2. Point the scripts to your downloaded data root (and optional archive/output overrides):

```bash
export LUAD_DATA_ROOT="/path/to/downloaded_public_data"
export LUAD_ARCHIVE_ROOT="/path/to/raw_archives"         # Optional (for Sorin Excel / Xena TSV / GSE93157)
export LUAD_OUT_DIR="./reproduced_outputs"               # Optional (default: ./reproduced_outputs)

python scripts/01_unified_pure_uni2h_and_fdr_split.py
python scripts/02_confounding_cox_egfrwt_and_ph_tests.py
python scripts/03_tripod_ai_calibration_dca_and_seed_script.py
python scripts/04_sorin_imc_same_endpoint_audit.py
python scripts/05_compile_master_tables.py
python scripts/06_verify_phase2d_5seed_icc.py
python scripts/07_build_supplementary_figures_S1_S2.py
python scripts/08_build_revised_table1_and_new_table2.py
python scripts/10_build_main_figures_1to6.py --use_gpu_results
python scripts/11_build_revised_supplementary_tables_S1_S8.py
```

---

### Tier 3 — End-to-End GPU WSI Encoding & 5-Seed MIL Re-Training

To re-extract `1,536`-dimensional tile embeddings from raw 40× TCGA-LUAD (`n = 462`) and 20× CPTAC-3 (`n = 207`) FFPE whole-slide images (`171,037` QC-passing tiles across `669` slides, `USE_MACENKO = False`) and re-run 5-fold Gated-Attention MIL training and 5-seed random sampling:

1. Request non-commercial academic access to [`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h) on HuggingFace and provide `HF_TOKEN` via environment variable or Colab Secrets.
2. Set `LUAD_WORK_DIR` (defaults to Google Drive `LUAD_UNI2h_Workspace/` on Colab or `./uni2h_workspace/` locally).
3. Run on a CUDA GPU (NVIDIA L4/A100, 16–40 GB VRAM):
   - `notebooks/01_phase2c_pure_uni2h_unified_export.ipynb` (5-fold TCGA CV + locked blind CPTAC-3 inference)
   - `notebooks/02_phase2d_256tile_5seed_icc_sensitivity.ipynb` or `scripts/09_colab_256tile_5seed_icc_sensitivity.py` (all-207-slide 5-seed 256-tile ICC sensitivity, ~18–25 min on A100)

---

## Script & Notebook → Manuscript Mapping

| File | Tier | External Data Needed? | Manuscript Figures / Tables Reproduced |
| --- | --- | --- | --- |
| `scripts/_repo_paths.py` | Core | No | Cross-platform `pathlib` input/output resolver (read-only `source_data/` guard) |
| `scripts/00_reproduce_and_verify_online.py` | **Tier 1** | **No** | End-to-end verification of `MANIFEST_SHA256.txt`, Table 2A–2C, 5-seed ICC, *EGFR* AUC, blind RNA $\rho$, Cox OS & 44/44 PH |
| `notebooks/00_Colab_OneClick_Verify.ipynb` | **Tier 1** | **No** | One-click Google Colab wrapper for Tier 1 verification + Table 1/2 rebuild |
| `scripts/03_tripod_ai_calibration_dca_and_seed_script.py` | **Tier 1** | **No** | `04a`–`04d` CSVs; Table 2C (OS calibration), Supp. Fig. S1, Supp. Tables S8y–S8z |
| `scripts/06_verify_phase2d_5seed_icc.py` | **Tier 1 / 2** | **Core: No** *(MS sub-check: Tier 2)* | `04e`–`04g` CSVs; Table 2C (5-seed ICC & HR stability), Supp. Fig. S2c, Supp. Tables S8aa–S8ab |
| `scripts/07_build_supplementary_figures_S1_S2.py` | **Tier 1** | **No** | Supplementary Figures S1 & S2 (PDF/SVG/PNG/600-DPI TIFF) + `SourceData_Supplementary_Figures_S1_S2.xlsx` |
| `scripts/08_build_revised_table1_and_new_table2.py` | **Tier 1 / 2** | **Core: No** *(raw ICB refresh: Tier 2)* | Revised Table 1 & Table 2A–2C (CSV, Markdown, XLSX, DOCX) |
| `scripts/11_build_revised_supplementary_tables_S1_S8.py` | **Tier 1 / 2** | **Core: No** *(legacy rebuild: Tier 2)* | 52-sheet `Supplementary_Tables_S1_to_S8_Revised.xlsx` + zero-stale-string QA |
| `scripts/01_unified_pure_uni2h_and_fdr_split.py` | Tier 2 | Yes (`DATA_SOURCES.md`) | `01a`, `02a`–`02c` CSVs; Table 2A (CV ablation, Wave-1 MS, Wave-2 RNA, $\Delta R^2$), Supp. Tables S8s–S8u |
| `scripts/02_confounding_cox_egfrwt_and_ph_tests.py` | Tier 2 | Yes (`DATA_SOURCES.md`) | `03a`–`03d` CSVs; Table 2B (confounding Cox & 44/44 PH), Supp. Tables S8v, S8x, S8ac |
| `scripts/04_sorin_imc_same_endpoint_audit.py` | Tier 2 | Yes (`DATA_SOURCES.md`) | `05a`–`05b` CSVs; Sorin IMC matched-endpoint Progression vs. OS audit, Supp. Table S3c |
| `scripts/05_compile_master_tables.py` | Tier 2 | Yes (`DATA_SOURCES.md`) | `01b`, `02c` (N=92 GDC-Stage $\Delta R^2$), `03e` (genotype-stratified OS & interaction), Supp. Tables S8r, S8w |
| `scripts/10_build_main_figures_1to6.py` | Tier 2 | Yes (`DATA_SOURCES.md`) | Main Figures 1–6 (PDF/SVG/PNG/600-DPI TIFF) + `SourceData_Revised_MainFigures.xlsx` |
| `scripts/09_colab_256tile_5seed_icc_sensitivity.py` | Tier 3 | GPU + `UNI2-h` + IDC WSI | Standalone Python twin of Phase II-D 5-seed WSI re-streaming & ICC |
| `notebooks/01_phase2c_pure_uni2h_unified_export.ipynb` | Tier 3 | GPU + `UNI2-h` + WSI | Locked Pure UNI2-h 5-fold TCGA CV + blind CPTAC-3 207-slide inference |
| `notebooks/02_phase2d_256tile_5seed_icc_sensitivity.ipynb` | Tier 3 | GPU + `UNI2-h` + IDC WSI | All-207-slide 5-seed 256-tile random-sampling ICC sensitivity |

---

## Repository Structure

```text
luad-spatial-exclusion-pure-uni2h/
├── README.md
├── DATA_SOURCES.md                          # Official accessions & URLs for all 14 public cohorts + gated UNI2-h
├── CITATION.cff                             # Machine-readable citation metadata
├── LICENSE                                  # MIT (code); derived tables/source data CC-BY-4.0
├── .gitattributes                           # Cross-platform LF line endings for deterministic SHA-256
├── requirements.txt                         # Cross-platform Python 3.10-3.13 & Colab dependencies
├── MANIFEST_SHA256.txt                      # Binary SHA-256 integrity manifest for all tracked files
├── notebooks/
│   ├── 00_Colab_OneClick_Verify.ipynb       # Tier 1 one-click Colab verification (CPU, ~15 s)
│   ├── 01_phase2c_pure_uni2h_unified_export.ipynb
│   └── 02_phase2d_256tile_5seed_icc_sensitivity.ipynb
├── scripts/
│   ├── _repo_paths.py                       # Cross-platform pathlib input/output resolver
│   ├── 00_reproduce_and_verify_online.py    # Tier 1 zero-download 6-check verification suite
│   ├── 01_unified_pure_uni2h_and_fdr_split.py
│   ├── 02_confounding_cox_egfrwt_and_ph_tests.py
│   ├── 03_tripod_ai_calibration_dca_and_seed_script.py
│   ├── 04_sorin_imc_same_endpoint_audit.py
│   ├── 05_compile_master_tables.py
│   ├── 06_verify_phase2d_5seed_icc.py
│   ├── 07_build_supplementary_figures_S1_S2.py
│   ├── 08_build_revised_table1_and_new_table2.py
│   ├── 09_colab_256tile_5seed_icc_sensitivity.py
│   ├── 10_build_main_figures_1to6.py
│   └── 11_build_revised_supplementary_tables_S1_S8.py
└── source_data/
    ├── checklists/                          # TRIPOD+AI (2024) & CLAIM (2024) checklist
    ├── tables/                              # Revised Table 1, Table 2A-C, 52-sheet Supplementary Tables S1-S8
    ├── figure_source_data/                  # Source data workbooks for Main Figs 1-6 & Supp Figs S1-S2
    ├── model_predictions/                   # De-identified patient-level Pure UNI2-h predictions (TCGA 462 & CPTAC-3 207)
    ├── phase2d_5seed_icc/                   # Per-slide 5-seed predictions, tile Jaccard overlap & ICC summary
    └── statistical_audits/                  # Derived statistical audit CSVs (01a-05b)
```

---

## System Requirements & Licensing

- **Tier 1 / Tier 2 (CPU):** Standard workstation or Google Colab CPU runtime; Python 3.10–3.13; ~4 GB RAM; dependency install ~30 s; Tier 1 full verification <15 s.
- **Tier 3 (GPU):** NVIDIA GPU with ≥16 GB VRAM (tested on Colab L4 24 GB and A100 40 GB, CUDA 12.x); gated HuggingFace token (`HF_TOKEN`) for `MahmoodLab/UNI2-h`.
- **Code (`scripts/`, `notebooks/`)**: MIT License (see [`LICENSE`](LICENSE)).
- **Derived Tables, Predictions & Source Data (`source_data/`)**: Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Pretrained Backbone Weights (`MahmoodLab/UNI2-h`)**: Governed separately by the non-commercial academic HuggingFace license of MahmoodLab ([https://huggingface.co/MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h)); weights are not bundled in this repository or Zenodo archive.
