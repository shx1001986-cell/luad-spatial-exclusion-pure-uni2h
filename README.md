# Spatially Resolved Stromal–Vascular Exclusion Stratifies CD8-High Lung Adenocarcinoma and Enables H&E Proteomic–Prognostic Inference

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943741.svg)](https://doi.org/10.5281/zenodo.24943741)
[![Reporting Standards: TRIPOD+AI & CLAIM](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%202024%20%7C%20CLAIM%202024-green.svg)](source_data/checklists/TRIPOD_AI_Checklist.xlsx)

> **Zenodo Permanent Archive DOI (v1.0.1):** [https://doi.org/10.5281/zenodo.24943741](https://doi.org/10.5281/zenodo.24943741)  
> **GitHub Repository:** [https://github.com/shx1001986-cell/luad-spatial-exclusion-pure-uni2h](https://github.com/shx1001986-cell/luad-spatial-exclusion-pure-uni2h)

## Overview

This repository provides the complete reproducible code, Colab GPU training/evaluation notebooks, TRIPOD+AI (2024) & CLAIM (2024) checklists, de-identified patient-level model predictions, 5-seed 256-tile ICC sampling audits, figure source data, and all revised main and supplementary tables supporting our study on spatially resolved stromal–vascular immune exclusion and cross-hospital H&E foundation-model inference in lung adenocarcinoma (LUAD).

### Key Components
1. **Locked Pure UNI2-h Gated-Attention MIL (`notebooks/01_phase2c_pure_uni2h_unified_export.ipynb`)**:
   - Trained under patient-level 5-fold cross-validation on TCGA-LUAD FFPE DX1 whole-slide images (`n = 462` Pure UNI2-h encoded from `463` RNA-paired / `466` QC-passed slides, predominantly 40×, `0.227–0.253 μm/px`, `256×256 px`, bicubic-resized to `224×224 px`, ImageNet normalization, `USE_MACENKO = False`).
   - Deployed without recalibration across hospitals and an unplanned ~2× magnification shift onto blind surgical CPTAC-3 FFPE slides (`n = 207`: Wave-1 `n = 99` + held-out Wave-2 `n = 108`, 100% 20×, `0.494 μm/px`, `240×240 px`; `171,037` QC-passing native tiles across `669` slides).
2. **All-207-Slide 5-Seed 256-Tile Random-Sampling Reliability (`notebooks/02_phase2d_256tile_5seed_icc_sensitivity.ipynb`)**:
   - Independent re-streaming across 5 random seeds (`[42, 101, 202, 303, 404]`) demonstrating Shrout–Fleiss `ICC(2,1) = 0.9907–0.9948` overall (`0.9858–0.9923` across 98 ultra-large slides `>=5,000` candidates sharing median `1.05%` Jaccard tile overlap) and 5/5-seed downstream HR stability.
3. **Downstream Multi-Omic, Survival, Confounding, Calibration & Figure/Table Pipelines (`scripts/01`–`11`)**:
   - Paired-bootstrap internal CV ablation (`Pure UNI2-h` vs. 93-physics Late-Fusion), split Benjamini–Hochberg FDR (`Primary 1:1 Heads` vs. `Secondary Constituents`), official NCI GDC WES driver mutation retrieval (`EGFR/KRAS/STK11`), `EGFR`-WT–specific OS stratification (`HR = 1.68, P = 0.0023`) and formal `ECM-CAF × EGFR-WT` interaction (`HR = 1.79, P = 0.027`), 38/38 Table 2B H&E models and 44/44 cross-cohort core Schoenfeld PH tests (`33` primary H&E + `11` Sorin IMC; `Global PH P = 0.077–0.999`), TRIPOD+AI calibration & DCA, Sorin IMC matched-endpoint progression vs. OS audit, and figure/table builders.

## Repository Structure

```text
luad-spatial-exclusion-pure-uni2h/
├── README.md
├── DATA_SOURCES.md                          # Accessions & URLs for all 14 public cohorts + gated UNI2-h
├── CITATION.cff                             # Machine-readable citation metadata
├── LICENSE                                  # MIT (code); derived tables/source data CC-BY-4.0
├── requirements.txt                         # Python 3.12 environment specification
├── MANIFEST_SHA256.txt                      # SHA-256 integrity manifest for this release
├── notebooks/
│   ├── 01_phase2c_pure_uni2h_unified_export.ipynb
│   └── 02_phase2d_256tile_5seed_icc_sensitivity.ipynb
├── scripts/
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

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Point scripts to your local data directory containing downloaded public datasets (see DATA_SOURCES.md):
export LUAD_DATA_ROOT="/path/to/luad_data"

python scripts/01_unified_pure_uni2h_and_fdr_split.py
python scripts/02_confounding_cox_egfrwt_and_ph_tests.py
python scripts/03_tripod_ai_calibration_dca_and_seed_script.py
python scripts/04_sorin_imc_same_endpoint_audit.py
python scripts/05_compile_master_tables.py
python scripts/06_verify_phase2d_5seed_icc.py
```

For GPU WSI feature extraction and MIL training (`notebooks/`), request academic access to frozen weights [`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h) on HuggingFace and pass `HF_TOKEN` via environment variable or Google Colab Secrets. Raw third-party datasets and gated foundation-model weights are **not** redistributed in this archive (see `DATA_SOURCES.md`).

## Licensing & Access Terms
- **Code (`scripts/`, `notebooks/`)**: MIT License (see `LICENSE`).
- **Derived Tables, Predictions & Source Data (`source_data/`)**: Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Pretrained Backbone Weights (`MahmoodLab/UNI2-h`)**: Governed separately by the non-commercial academic HuggingFace license of MahmoodLab ([https://huggingface.co/MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h)); weights are not bundled in this repository or Zenodo archive.
