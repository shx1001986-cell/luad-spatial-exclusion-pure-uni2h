#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_build_revised_supplementary_tables_S1_S8.py
==============================================
Builds the complete, revision-synchronized Supplementary_Tables_S1_to_S8_Revised.xlsx
directly from the legacy verified 38-sheet workbook + repaired Table 1 + all new
Round-2..Round-7 verified analysis outputs:
  - FIX-01: Live 20,000-resample paired bootstrap row for GEO_All3_n67 CD8 vs PD-L1
            added to TableS8h_Paired_Tests (AUC 0.823 vs 0.637, paired P=0.011).
  - FIX-04/05/08: TableS1b_Baseline_T1 synchronized with live-repaired Table 1
            (GEO 46/67 RNA NR, SU2C Age 64.0 [57.0-71.0], TCGA EGFR 61/457 [13.3%; 5 missing]).
  - FIX-09: TableS3c_IMC_SameEndpt explicitly labels core-level aggregation order vs S3b (0.793).
  - FIX-10: Zero '10-Gene' / 'n209' / 'tLung' / '9-protein' / '45/67' / '71.2' across all 52 sheets.
  - OPT-01: Transparent footnote on TableS8v_Confound_Cox disclosing the 2 null TCGA EGFR-WT
            sensitivity models (n=372, Cox P=0.85) with Global PH P=0.031/0.047.
  - OPT-04: Explicit Adjustment_Model column added to TableS8n_CPTAC205_OS.

Outputs:
  revision_workspace/07_submission_package/tables/Supplementary_Tables_S1_to_S8_Revised.xlsx
"""

import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

OUT_DIR = resolve_output_dir("07_submission_package/tables")
OUT_XLSX = OUT_DIR / "Supplementary_Tables_S1_to_S8_Revised.xlsx"

HDR_FILL = PatternFill("solid", fgColor="0F4D92")
ALT_FILL = PatternFill("solid", fgColor="F5F8FC")
NOTE_FILL = PatternFill("solid", fgColor="FFF8E6")
THIN = Side(style="thin", color="D0D7DE")
BDR = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def style_sheet(ws):
    ws.freeze_panes = "A2"
    max_col = ws.max_column
    for r_i, row in enumerate(ws.iter_rows(min_row=1, max_row=ws.max_row, min_col=1, max_col=max_col), 1):
        for cell in row:
            cell.border = BDR
            if r_i == 1:
                cell.fill = HDR_FILL
                cell.font = Font(name="Arial", size=9.5, bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.font = Font(name="Arial", size=9.0, color="1F2328")
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                if r_i % 2 == 1:
                    cell.fill = ALT_FILL
    for c_i in range(1, max_col + 1):
        col_letter = openpyxl.utils.get_column_letter(c_i)
        max_len = 10
        for r_i in range(1, min(ws.max_row + 1, 80)):
            val = ws.cell(r_i, c_i).value
            if val is not None:
                max_len = max(max_len, min(len(str(val)), 44))
        ws.column_dimensions[col_letter].width = max_len + 3


def append_footnote(ws, note_text):
    """Append a cleanly merged, lightly shaded footnote row below the data table."""
    r_idx = ws.max_row + 2
    max_col = ws.max_column
    ws.cell(r_idx, 1, note_text)
    if max_col > 1:
        ws.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=max_col)
    c = ws.cell(r_idx, 1)
    c.font = Font(name="Arial", size=8.8, italic=True, color="333333")
    c.fill = NOTE_FILL
    c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[r_idx].height = 38


def write_df_sheet(wb, name, df):
    if name in wb.sheetnames:
        idx = wb.sheetnames.index(name)
        del wb[name]
        ws = wb.create_sheet(title=name, index=idx)
    else:
        ws = wb.create_sheet(title=name)
    for row in dataframe_to_rows(df, index=False, header=True):
        ws.append(row)
    style_sheet(ws)
    return ws


def compute_geo_n67_paired_row(geo_path):
    """FIX-01: Live 20,000-resample paired bootstrap for pooled all-3 GEO RNA-seq (n=67) CD8 vs CD274."""
    geo = pd.read_csv(geo_path).dropna(subset=["Response", "CD8_Effector_CTL", "CD274"])
    y = geo["Response"].astype(int).values
    s1 = geo["CD8_Effector_CTL"].astype(float).values
    s2 = geo["CD274"].astype(float).values
    a1 = float(roc_auc_score(y, s1))
    a2 = float(roc_auc_score(y, s2))
    obs = a1 - a2
    rng = np.random.default_rng(20261206)
    diffs = []
    n = len(y)
    for _ in range(20000):
        ix = rng.integers(0, n, n)
        if len(np.unique(y[ix])) < 2:
            continue
        diffs.append(roc_auc_score(y[ix], s1[ix]) - roc_auc_score(y[ix], s2[ix]))
    diffs = np.asarray(diffs, dtype=float)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "Comparison": "GEO_All3_RNAseq_n67: CD8_CTL vs PD-L1 (CD274, 20k paired boot)",
        "Metric": "AUC_Resp",
        "Model1": round(a1, 3),
        "Model2": round(a2, 3),
        "Delta": round(obs, 3),
        "CI_Lo": round(float(lo), 3),
        "CI_Hi": round(float(hi), 3),
        "Paired_P": p_two,
    }


def _load_ana(name):
    return resolve_input(
        [f"revision_workspace/02_new_analyses/{name}", name],
        description=name,
        prefer_output_subdir="02_new_analyses",
    )


def main():
    base_xlsx = resolve_input(
        ["manuscript_package/Supplementary_Tables_S1_to_S8.xlsx",
         "tables/Supplementary_Tables_S1_to_S8_Revised.xlsx",
         "Supplementary_Tables_S1_to_S8_Revised.xlsx"],
        description="Base Supplementary Tables S1-S8 workbook",
    )
    wb = openpyxl.load_workbook(base_xlsx)

    # 1a. TableS1a_Cohorts: remove raw 'tLung' annotation
    ws_s1a = wb["TableS1a_Cohorts"]
    for row in ws_s1a.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and "tLung" in cell.value:
                cell.value = re.sub(r"\s*\btLung\b", "", cell.value)

    # 1b. TableS1b_Baseline_T1: replace completely with live-repaired Table 1 (FIX-04, FIX-05, FIX-08)
    t1_path = resolve_input(
        ["revision_workspace/03_figures_tables/Table1_Clinical_Pathological_Baseline_Cohorts_Revised.csv",
         "tables/Table1_Clinical_Pathological_Baseline_Cohorts_Revised.csv",
         "Table1_Clinical_Pathological_Baseline_Cohorts_Revised.csv"],
        description="Revised Table 1 CSV",
        prefer_output_subdir="03_figures_tables",
    )
    df_t1 = pd.read_csv(t1_path)
    df_t1.columns = [c.replace("_", " ") for c in df_t1.columns]
    write_df_sheet(wb, "TableS1b_Baseline_T1", df_t1)

    # 1c. TableS4d_MS_StgAdj_OS: fix '9-protein' -> '8-protein; 8/9 MS detected'
    ws_s4d = wb["TableS4d_MS_StgAdj_OS"]
    for row in ws_s4d.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and "9-protein" in cell.value:
                cell.value = cell.value.replace("9-protein", "8-protein; 8/9 MS detected")

    # 1d. FIX-10: TableS8i_Cox_95CI_FDR: replace stale cohort string 'n209' -> 'n208' (N column is 208)
    ws_s8i = wb["TableS8i_Cox_95CI_FDR"]
    for row in ws_s8i.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and "n209" in cell.value:
                cell.value = cell.value.replace("n209", "n208")

    # 1e. FIX-01: TableS8h_Paired_Tests: add live-computed GEO_All3_RNAseq_n67 paired bootstrap row
    ws_s8h = wb["TableS8h_Paired_Tests"]
    s8h_rows = list(ws_s8h.iter_rows(values_only=True))
    df_s8h = pd.DataFrame(s8h_rows[1:], columns=s8h_rows[0])
    geo_master = resolve_input(
        ["results_GEO_ICB/GEO_All3_NSCLC_ICB_Samples_Master.csv", "GEO_All3_NSCLC_ICB_Samples_Master.csv"],
        description="Optional GEO all-3 ICB samples master",
        required=False,
    )
    has_geo67 = df_s8h["Comparison"].astype(str).str.contains("GEO_All3_RNAseq_n67", na=False).any()
    if geo_master is not None:
        geo67_row = compute_geo_n67_paired_row(geo_master)
        df_s8h = df_s8h[~df_s8h["Comparison"].astype(str).str.contains("GEO_All3_RNAseq_n67", na=False)].reset_index(drop=True)
        df_s8h = pd.concat([df_s8h.iloc[:3], pd.DataFrame([geo67_row]), df_s8h.iloc[3:]], ignore_index=True)
        write_df_sheet(wb, "TableS8h_Paired_Tests", df_s8h)
        print(f"  [FIX-01] Live-recomputed GEO n=67 paired bootstrap in TableS8h: AUC {geo67_row['Model1']} vs {geo67_row['Model2']}, dAUC={geo67_row['Delta']} ({geo67_row['CI_Lo']}-{geo67_row['CI_Hi']}), P={geo67_row['Paired_P']:.4f}")
    elif has_geo67:
        print("  [FIX-01] Preserved verified GEO_All3_RNAseq_n67 paired bootstrap row in TableS8h (external GEO master not mounted).")
    else:
        raise FileNotFoundError("GEO_All3_NSCLC_ICB_Samples_Master.csv is required when building from legacy Supplementary_Tables_S1_to_S8.xlsx")

    # 1f. OPT-04: TableS8n_CPTAC205_OS: add explicit Adjustment_Model column right after Head
    ws_s8n = wb["TableS8n_CPTAC205_OS"]
    s8n_rows = list(ws_s8n.iter_rows(values_only=True))
    df_s8n = pd.DataFrame(s8n_rows[1:], columns=s8n_rows[0])
    if "Adjustment_Model" not in df_s8n.columns:
        adj_col = [
            "Age+Sex" if "StageI_II" in str(st) else "Stage+Age+Sex"
            for st in df_s8n["Stratum"]
        ]
        df_s8n.insert(2, "Adjustment_Model", adj_col)
    write_df_sheet(wb, "TableS8n_CPTAC205_OS", df_s8n)

    # 2. Insert/refresh TableS1c_48Gene_Panel right after TableS1b_Baseline_T1
    panel_rows = [
        ("ECM-CAF", 9, "8/9 MS detected", "FAP, POSTN, COL11A1, COL10A1, LOXL2, CTHRC1, THY1, ACTA2, TNFAIP6", "TNFAIP6 (0/110 MS; observational RNA)"),
        ("Pericyte-Vascular CAF", 8, "6/8 MS detected", "PDGFB, RGS5, MYH11, MYL9, PDGFRB, COL4A1, COL4A2, NOTCH3", "PDGFB, RGS5 (0/110 MS; HPA IHC verified for PDGFB)"),
        ("SEF-5", 5, "2/5 MS detected (1/5 NanoString)", "TNFAIP6, PDGFB, MMP1, HAS2, SPP1", "MS quantifies MMP1 + SPP1; GSE93157 NanoString covers SPP1"),
        ("CD8 Effector CTL", 9, "5/9 MS detected", "CD8A, CD8B, GZMA, GZMB, PRF1, IFNG, NKG7, CXCL9, CXCL10", "MS quantifies CD8A, GZMA, GZMB, PRF1, CXCL10"),
        ("B-Cell TLS", 6, "2/6 MS detected", "MS4A1, CD19, CD79A, CCR7, IL7R, TCF7", "MS quantifies MS4A1, IL7R"),
        ("M2 / SPP1 Macrophage", 7, "6/7 MS detected", "SPP1, CD163, MRC1, TREM2, MSR1, C1QA, C1QB", "TREM2 (0/110 MS)"),
        ("Epithelial CD44v-DDR1", 5, "5/5 MS detected", "ESRP1, RBM47, DDR1 (positive); QKI, ZEB1 (negative)", "Formula: z(ESRP1+RBM47+DDR1) - z(QKI+ZEB1)"),
        ("Immune Checkpoint / TLS Auxiliary", 2, "Included in 48-gene panel", "CD274, CXCL13", "Brings 46 unique core genes to exact 48-gene panel"),
        ("Splicing Target (Fig. 3a)", 1, "TCGA Exon v8-10 PSI + MS", "CD44", "Figure 3a displays 18 panel/splicing genes with matched TMT MS"),
    ]
    df_s1c = pd.DataFrame(
        panel_rows,
        columns=["Signature", "Gene Count", "CPTAC MS Coverage", "Constituent Genes", "Detection / Formula Note"],
    )
    if "TableS1c_48Gene_Panel" in wb.sheetnames:
        del wb["TableS1c_48Gene_Panel"]
    idx_s1c = wb.sheetnames.index("TableS1b_Baseline_T1") + 1
    ws_s1c = wb.create_sheet(title="TableS1c_48Gene_Panel", index=idx_s1c)
    for r in dataframe_to_rows(df_s1c, index=False, header=True):
        ws_s1c.append(r)
    style_sheet(ws_s1c)

    # 3. Insert/refresh TableS3c_IMC_SameEndpt right after TableS3b_Sorin_Transp (FIX-09)
    df_s3c = pd.read_csv(_load_ana("05a_Sorin_IMC_SameEndpoint_Progression_and_OS_Audit.csv"))
    df_s3c["Spatial_Metric"] = df_s3c["Spatial_Metric"].replace({
        "Biology-Anchored 2-Metric SEI20 Idx":
            "Biology-Anchored 2-Metric SEI20 Idx (core-level Disc-Std then patient-averaged; patient-level aggregation = 0.793 in S3b)"
    })
    if "TableS3c_IMC_SameEndpt" in wb.sheetnames:
        del wb["TableS3c_IMC_SameEndpt"]
    idx_s3c = wb.sheetnames.index("TableS3b_Sorin_Transp") + 1
    ws_s3c = wb.create_sheet(title="TableS3c_IMC_SameEndpt", index=idx_s3c)
    for r in dataframe_to_rows(df_s3c, index=False, header=True):
        ws_s3c.append(r)
    style_sheet(ws_s3c)
    append_footnote(
        ws_s3c,
        "Aggregation Note (FIX-09): In Table S3c, the 2-metric SEI20 index was standardized using Discovery (n=416) mean/SD at the individual core level (120 cores) before patient averaging (Val60 AUC=0.7763, P=0.0015). "
        "In Table S3b, Figure 2f, and main text, core metrics were averaged per patient first (n=60) before applying Discovery mean/SD standardization (Val60 AUC=0.7926 [0.793], P=0.0008; paired vs. inverted CD8 P=0.0050).",
    )

    # 4. Refresh Round-2..Round-7 locked Pure UNI2-h, Confounding Cox, 44/44 PH, TRIPOD Calibration/DCA, and 5-Seed ICC tabs
    new_tabs = [
        ("TableS8r_PureUNI2h_All", _load_ana("01b_PureUNI2h_Full_Summary_Across_All_Cohorts.csv")),
        ("TableS8s_Split_FDR_W1", _load_ana("02a_Wave1_CPTAC_Primary_vs_Secondary_FDR.csv")),
        ("TableS8t_Split_FDR_W2", _load_ana("02b_Wave2_and_Full207_RNA_Primary_vs_Secondary_FDR.csv")),
        ("TableS8u_DeltaR2_FDR", _load_ana("02c_Wave1_Incremental_DeltaR2_Primary_vs_Secondary_FDR.csv")),
        ("TableS8v_Confound_Cox", _load_ana("03c_Multivariable_Mutation_Histology_Therapy_Cox_All.csv")),
        ("TableS8w_EGFRWT_Int", _load_ana("03e_CPTAC3_Genotype_Stratified_and_EGFRxExclusion_Interaction.csv")),
        ("TableS8x_44Cox_PH", _load_ana("03d_All_Core_Cox_Schoenfeld_PH_Tests.csv")),
        ("TableS8y_TRIPOD_Cal", _load_ana("04a_EGFR_Calibration_Summary.csv")),
        ("TableS8z_OS_Cal_IPCW", _load_ana("04c_CPTAC3_OS_Calibration_IPCW_Brier.csv")),
        ("TableS8aa_5Seed_ICC", _load_ana("04e_Phase2D_5Seed_ICC_Verified_Summary.csv")),
        ("TableS8ab_5Seed_HR", _load_ana("04f_Phase2D_5Seed_Extended_Downstream_Stability.csv")),
        ("TableS8ac_GDC_WES207", _load_ana("03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")),
    ]
    for tab_name, csv_path in new_tabs:
        df = pd.read_csv(csv_path)
        # Ensure zero residual 'MS 10-Gene CD8 CTL' even if upstream CSV was stale
        df = df.replace({"MS 10-Gene CD8 CTL": "MS 9-Gene CD8 CTL (5/9 MS)"})
        ws_new = write_df_sheet(wb, tab_name, df)
        if tab_name == "TableS8v_Confound_Cox":
            # OPT-01: Transparent disclosure of the 2 null TCGA EGFR-WT-only sensitivity models with PH < 0.05
            append_footnote(
                ws_new,
                "Transparency Note (OPT-01): Across all 169 extended sensitivity models reported in this sheet, only 2 exploratory TCGA EGFR-WT-only models "
                "(ECM-CAF Exclusion and CD8 Effector CTL control, n=372; both null with Cox P=0.851 and P=0.852) exhibited Global Schoenfeld PH P < 0.05 (0.0307 and 0.0467). "
                "All 38 H&E multivariable Cox models in Table 2B and all 44 cross-cohort core PH audit models in Supplementary Table S8x satisfied Global PH P >= 0.05 (range 0.077-0.999).",
            )

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)

    # Verify ZERO stale strings across ALL 52 sheets
    wb_chk = openpyxl.load_workbook(OUT_XLSX, read_only=True)
    stale_hits = []
    for sn in wb_chk.sheetnames:
        ws = wb_chk[sn]
        for row in ws.iter_rows(values_only=True):
            txt = " ".join(str(x) for x in row if x is not None)
            for pat in [r"\btLung\b", r"9-protein", r"10-[Gg]ene", r"\bn209\b", r"45/67", r"71\.2", r"61/463"]:
                if re.search(pat, txt):
                    stale_hits.append((sn, pat, txt[:95]))
    wb_chk.close()
    assert len(stale_hits) == 0, f"Stale hits remained in S1-S8: {stale_hits}"
    print(f"[OK] Saved {OUT_XLSX} ({len(wb_chk.sheetnames)} sheets, {OUT_XLSX.stat().st_size:,} B, 0 stale strings)")


if __name__ == "__main__":
    main()
