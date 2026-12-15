#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_unified_pure_uni2h_and_fdr_split.py
======================================
Revision Analyses Tasks 1 & 2:
  1. Unified Locked Pure UNI2-h across TCGA 5-fold CV (n=462), CPTAC Wave-1 (n=99),
     Wave-2 (n=108), and Expanded CPTAC-3 (n=207 / 205 OS).
     Late-Fusion demoted STRICTLY to TCGA internal 5-fold CV ablation with paired
     2,000-bootstrap Delta-rho and Delta-AUC tests (no external test-set peeking).
  2. Split BH-FDR recalculation separating:
       - Primary endpoints (1:1 trained model heads vs direct molecular counterparts)
       - Secondary constituent protein / single-gene fidelity checks
     computed across Wave-1 MS Proteomics (n=99), Wave-1 Incremental Delta-R2
     (3-Histology n=99 & 7-Covariate n=68), Wave-2 Unseen RNA (n=108), and Full 207 RNA.
"""

import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")


def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)


def boot_auc_ci(y_bin, score, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y_bin = np.asarray(y_bin, dtype=int)
    score = np.asarray(score, dtype=float)
    base = float(roc_auc_score(y_bin, score))
    vals = []
    n = len(y_bin)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        if yb.min() == yb.max():
            continue
        vals.append(roc_auc_score(yb, score[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi)


def paired_boot_rho(y, s1, s2, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, s1, s2 = np.asarray(y, float), np.asarray(s1, float), np.asarray(s2, float)
    r1 = float(stats.spearmanr(y, s1).statistic)
    r2 = float(stats.spearmanr(y, s2).statistic)
    diff = r1 - r2
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = stats.spearmanr(y[idx], s1[idx]).statistic - stats.spearmanr(y[idx], s2[idx]).statistic
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return r1, r2, diff, float(lo), float(hi), min(p_two, 1.0)


def paired_boot_auc(y_bin, s1, s2, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_bin, s1, s2 = np.asarray(y_bin, int), np.asarray(s1, float), np.asarray(s2, float)
    a1 = float(roc_auc_score(y_bin, s1))
    a2 = float(roc_auc_score(y_bin, s2))
    diff = a1 - a2
    n = len(y_bin)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, s1[idx]) - roc_auc_score(yb, s2[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return a1, a2, diff, float(lo), float(hi), min(p_two, 1.0)


def run_task1_tcga_internal_ablation():
    print("\n=== TASK 1: TCGA Internal 5-Fold CV Ablation (Pure UNI2-h vs Late-Fusion; Zero External Peeking) ===")
    pu_oof = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv", "TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv"],
        description="TCGA Pure UNI2-h 5-fold CV OOF predictions",
    ))
    lf_oof = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/latefusion_ablation_archive/TCGA_LateFusion_OOF_Predictions_PerPatient.csv",
         "latefusion_ablation_archive/TCGA_LateFusion_OOF_Predictions_PerPatient.csv",
         "TCGA_LateFusion_OOF_Predictions_PerPatient.csv"],
        description="TCGA Late-Fusion 5-fold CV ablation OOF predictions",
    ))
    id_lf = lf_oof.columns[0]
    lf_oof = lf_oof.rename(columns={id_lf: "patientId"})
    m = pu_oof.merge(lf_oof, on="patientId", suffixes=("", "_LF"))

    targets = [
        ("TIDE_Exclusion", "OOF_PureUNI2h_TIDE_Exclusion", "OOF_GPU40x_TIDE_Exclusion", "continuous"),
        ("CD8_Effector_CTL", "OOF_PureUNI2h_CD8_Effector_CTL", "OOF_GPU40x_CD8_Effector_CTL", "continuous"),
        ("Exclusion_ECM_CAF", "OOF_PureUNI2h_Exclusion_ECM_CAF", "OOF_GPU40x_Exclusion_ECM_CAF", "continuous"),
        ("HIR_CAF_RiskScore", "OOF_PureUNI2h_HIR_CAF_RiskScore", "OOF_GPU40x_HIR_CAF_RiskScore", "continuous"),
        ("Grout_MYH11_CAF", "OOF_PureUNI2h_Grout_MYH11_CAF", "OOF_GPU40x_Grout_MYH11_CAF", "continuous"),
        ("Exon_v8_10_Inclusion", "OOF_PureUNI2h_Exon_v8_10_Inclusion", "OOF_GPU40x_Exon_v8_10_Inclusion", "continuous"),
        ("Epi_CD44v_Surrogate", "OOF_PureUNI2h_Epi_CD44v_Surrogate", "OOF_GPU40x_Epi_CD44v_Surrogate", "continuous"),
        ("Mut_EGFR", "OOF_PureUNI2h_Prob_Mut_EGFR", "OOF_GPU40x_Prob_Mut_EGFR", "binary"),
    ]

    rows = []
    for t_col, p_pu, p_lf, kind in targets:
        sub = m[[t_col, p_pu, p_lf]].dropna()
        if kind == "continuous":
            r_pu, r_lf, dr, dr_lo, dr_hi, p_dr = paired_boot_rho(sub[t_col], sub[p_pu], sub[p_lf])
            y_bin = (sub[t_col] >= sub[t_col].median()).astype(int)
            a_pu, a_lf, da, da_lo, da_hi, p_da = paired_boot_auc(y_bin, sub[p_pu], sub[p_lf])
            p_pu_spear = float(stats.spearmanr(sub[t_col], sub[p_pu]).pvalue)
            p_lf_spear = float(stats.spearmanr(sub[t_col], sub[p_lf]).pvalue)
        else:
            r_pu = r_lf = dr = dr_lo = dr_hi = p_dr = p_pu_spear = p_lf_spear = np.nan
            y_bin = sub[t_col].astype(int)
            a_pu, a_lf, da, da_lo, da_hi, p_da = paired_boot_auc(y_bin, sub[p_pu], sub[p_lf])
        winner = "Pure_UNI2h" if ((dr > 0) if kind == "continuous" else (da > 0)) else "LateFusion"
        rows.append({
            "Target": t_col, "Type": kind, "TCGA_N": len(sub),
            "PureUNI2h_rho": round(r_pu, 4) if pd.notna(r_pu) else np.nan,
            "PureUNI2h_rho_P": p_pu_spear,
            "LateFusion_rho": round(r_lf, 4) if pd.notna(r_lf) else np.nan,
            "Delta_rho_Pure_minus_LF": round(dr, 4) if pd.notna(dr) else np.nan,
            "Delta_rho_CI_Lo": round(dr_lo, 4) if pd.notna(dr_lo) else np.nan,
            "Delta_rho_CI_Hi": round(dr_hi, 4) if pd.notna(dr_hi) else np.nan,
            "Paired_Boot_Delta_rho_P": p_dr,
            "PureUNI2h_AUC": round(a_pu, 4),
            "LateFusion_AUC": round(a_lf, 4),
            "Delta_AUC_Pure_minus_LF": round(da, 4),
            "Delta_AUC_CI_Lo": round(da_lo, 4),
            "Delta_AUC_CI_Hi": round(da_hi, 4),
            "Paired_Boot_Delta_AUC_P": p_da,
            "Internal_CV_Winner": winner,
        })
    df_ab = pd.DataFrame(rows)
    out_p = OUT_DIR / "01a_TCGA_5FoldCV_PureUNI2h_vs_LateFusion_Ablation.csv"
    df_ab.to_csv(out_p, index=False)
    print(df_ab[["Target", "TCGA_N", "PureUNI2h_rho", "LateFusion_rho", "Delta_rho_Pure_minus_LF", "Paired_Boot_Delta_rho_P", "PureUNI2h_AUC", "LateFusion_AUC", "Paired_Boot_Delta_AUC_P", "Internal_CV_Winner"]].to_string(index=False))
    return df_ab


def run_task2_split_fdr():
    print("\n=== TASK 2A: CPTAC Wave-1 (n=99) Primary 1:1 Trained Heads vs Secondary Constituent Proteins (Split BH-FDR) ===")
    w1 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC_GPU40x_Blind_Predictions_PerPatient.csv", "CPTAC_GPU40x_Blind_Predictions_PerPatient.csv"],
        description="CPTAC Wave-1 blind predictions",
    ))
    cp110 = pd.read_csv(resolve_input(
        ["results_CPTAC_Proteogenomics/CPTAC_LUAD_110_Proteogenomics_Master.csv", "CPTAC_LUAD_110_Proteogenomics_Master.csv"],
        description="CPTAC-LUAD 110 proteogenomics master table",
    ))
    # Add Prot_HIR_CAF_5Gene (2-protein MS SEF-5: MMP1+SPP1) for exact 1:1 SEF-5 primary check!
    w1 = w1.merge(cp110[["patientId", "Prot_HIR_CAF_5Gene", "STAGE", "SMOKING_STATUS", "REGION_OF_ORIGIN", "TSNET PURITY"]], on="patientId", how="left")

    # Define Primary (1:1 trained head -> matched proteomic/genomic endpoint) vs Secondary (single-protein constituent fidelity)
    specs = [
        # --- PRIMARY 1:1 TRAINED HEADS (6 exact matched endpoints) ---
        ("Primary_1to1_Head", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "MS 8-Protein ECM-CAF", "Prot_Exclusion_ECM_CAF", "continuous"),
        ("Primary_1to1_Head", "CD8_Effector_CTL", "PureUNI2h_CD8_Effector_CTL", "MS 9-Gene CD8 CTL (5/9 MS)", "Prot_CD8_Effector_CTL", "continuous"),
        ("Primary_1to1_Head", "Grout_MYH11_CAF", "PureUNI2h_Grout_MYH11_CAF", "MS 6-Protein Pericyte CAF", "Prot_Pericyte_Vascular_CAF", "continuous"),
        ("Primary_1to1_Head", "Epi_CD44v_Surrogate", "PureUNI2h_Epi_CD44v_Surrogate", "MS Epithelial CD44v-DDR1", "Prot_Epi_CD44v_Surrogate", "continuous"),
        ("Primary_1to1_Head", "HIR_CAF_RiskScore (SEF-5)", "PureUNI2h_HIR_CAF_RiskScore", "MS 2-Protein SEF-5 (MMP1+SPP1)", "Prot_HIR_CAF_5Gene", "continuous"),
        ("Primary_1to1_Head", "Mut_EGFR", "PureUNI2h_Prob_Mut_EGFR", "Binary Mut_EGFR (WES)", "Mut_EGFR", "binary"),
        # --- CROSS-MODAL EXON SURROGATE (no exon-level MS counterpart) ---
        ("CrossModal_Exon_Surrogate", "Exon_v8_10_Inclusion", "PureUNI2h_Exon_v8_10_Inclusion", "MS Epithelial CD44v-DDR1 (Surrogate)", "Prot_Epi_CD44v_Surrogate", "continuous"),
        # --- SECONDARY CONSTITUENT SINGLE-PROTEIN FIDELITY CHECKS (6 checks) ---
        ("Secondary_Constituent_Protein", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "MS LOXL2 (ECM-CAF constituent)", "Prot_LOXL2", "continuous"),
        ("Secondary_Constituent_Protein", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "MS FAP (ECM-CAF constituent)", "Prot_FAP", "continuous"),
        ("Secondary_Constituent_Protein", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "MS COL11A1 (ECM-CAF constituent)", "Prot_COL11A1", "continuous"),
        ("Secondary_Constituent_Protein", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "MS POSTN (ECM-CAF constituent)", "Prot_POSTN", "continuous"),
        ("Secondary_Constituent_Protein", "CD8_Effector_CTL", "PureUNI2h_CD8_Effector_CTL", "MS CD8A (CD8 constituent)", "Prot_CD8A", "continuous"),
        ("Secondary_Constituent_Protein", "HIR_CAF_RiskScore (SEF-5)", "PureUNI2h_HIR_CAF_RiskScore", "MS LOXL2 (cross-axis stromal check)", "Prot_LOXL2", "continuous"),
    ]

    rows = []
    for fam, head, pcol, truth_lbl, tcol, kind in specs:
        sub = w1[[pcol, tcol]].dropna()
        if kind == "continuous":
            rho, pval = stats.spearmanr(sub[pcol], sub[tcol])
            y_med = (sub[tcol] >= sub[tcol].median()).astype(int)
            auc_m, m_lo, m_hi = boot_auc_ci(y_med, sub[pcol], n_boot=1000, seed=42)
            q33, q67 = np.percentile(sub[tcol], [33.33, 66.67])
            mt = (sub[tcol] <= q33) | (sub[tcol] >= q67)
            y_t3 = (sub.loc[mt, tcol] >= q67).astype(int)
            auc_t3, t_lo, t_hi = boot_auc_ci(y_t3, sub.loc[mt, pcol], n_boot=1000, seed=42)
        else:
            rho = np.nan
            y_bin = sub[tcol].astype(int)
            _, pval = stats.mannwhitneyu(sub.loc[y_bin == 1, pcol], sub.loc[y_bin == 0, pcol], alternative="two-sided")
            auc_m, m_lo, m_hi = boot_auc_ci(y_bin, sub[pcol], n_boot=1000, seed=42)
            auc_t3, t_lo, t_hi = auc_m, m_lo, m_hi
        rows.append({
            "Endpoint_Family": fam, "Trained_Head": head, "CPTAC_Truth": truth_lbl, "N": len(sub),
            "Spearman_rho": round(float(rho), 4) if pd.notna(rho) else np.nan,
            "Raw_P": float(pval),
            "Med_AUC": round(auc_m, 4), "Med_AUC_CI_Lo": round(m_lo, 4), "Med_AUC_CI_Hi": round(m_hi, 4),
            "T3_AUC": round(auc_t3, 4), "T3_AUC_CI_Lo": round(t_lo, 4), "T3_AUC_CI_Hi": round(t_hi, 4),
        })
    df_w1 = pd.DataFrame(rows)
    df_w1["Family_BH_FDR_q"] = np.nan
    for fam in df_w1["Endpoint_Family"].unique():
        mask = df_w1["Endpoint_Family"] == fam
        df_w1.loc[mask, "Family_BH_FDR_q"] = multipletests(df_w1.loc[mask, "Raw_P"], method="fdr_bh")[1]
    # Also compute 7-test Primary+Exon sensitivity FDR
    mask_p7 = df_w1["Endpoint_Family"].isin(["Primary_1to1_Head", "CrossModal_Exon_Surrogate"])
    df_w1["PrimaryPlusExon_7Test_FDR_q"] = np.nan
    df_w1.loc[mask_p7, "PrimaryPlusExon_7Test_FDR_q"] = multipletests(df_w1.loc[mask_p7, "Raw_P"], method="fdr_bh")[1]
    # Also compute 5-test Primary (excluding 2/5 TMT-covered MS SEF-5)
    mask_p5 = (df_w1["Endpoint_Family"] == "Primary_1to1_Head") & (~df_w1["Trained_Head"].str.contains("SEF-5"))
    df_w1["Primary5_FullCov_FDR_q"] = np.nan
    df_w1.loc[mask_p5, "Primary5_FullCov_FDR_q"] = multipletests(df_w1.loc[mask_p5, "Raw_P"], method="fdr_bh")[1]

    df_w1.to_csv(OUT_DIR / "02a_Wave1_CPTAC_Primary_vs_Secondary_FDR.csv", index=False)
    print(df_w1[["Endpoint_Family", "Trained_Head", "CPTAC_Truth", "Spearman_rho", "Raw_P", "Family_BH_FDR_q", "Med_AUC", "T3_AUC"]].to_string(index=False))

    # --- TASK 2B: Wave-2 Unseen RNA (n=108) & Full CPTAC-3 (n=207) Primary vs Secondary Split BH-FDR ---
    print("\n=== TASK 2B: CPTAC-3 Wave-2 (n=108) & Full (n=207) RNA Primary vs Secondary Split BH-FDR ===")
    cp207 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv", "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 Pure UNI2-h per-patient predictions",
    ))
    w2 = cp207[cp207["cptac3_wave"].str.contains("Wave2")].copy()
    rna_specs = [
        ("Primary_1to1_RNA_Head", "CD8_Effector_CTL", "PureUNI2h_CD8_Effector_CTL", "GDC RNA CD8 Effector CTL", "GDC_CD8_Effector_CTL"),
        ("Primary_1to1_RNA_Head", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "GDC RNA ECM-CAF", "GDC_Exclusion_ECM_CAF"),
        ("Primary_1to1_RNA_Head", "Epi_CD44v_Surrogate", "PureUNI2h_Epi_CD44v_Surrogate", "GDC RNA Epi-CD44v-DDR1", "GDC_Epi_CD44v_Surrogate"),
        ("Primary_1to1_RNA_Head", "HIR_CAF_RiskScore (SEF-5)", "PureUNI2h_HIR_CAF_RiskScore", "GDC RNA SEF-5", "GDC_HIR_CAF_5Gene"),
        ("Primary_1to1_RNA_Head", "Grout_MYH11_CAF", "PureUNI2h_Grout_MYH11_CAF", "GDC RNA Pericyte-Vascular CAF", "GDC_Pericyte_Vascular_CAF"),
        ("Secondary_Constituent_Gene", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "GDC RNA POSTN", "GDC_POSTN"),
        ("Secondary_Constituent_Gene", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "GDC RNA COL11A1", "GDC_COL11A1"),
        ("Secondary_Constituent_Gene", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "GDC RNA FAP", "GDC_FAP"),
        ("Secondary_Constituent_Gene", "Exclusion_ECM_CAF", "PureUNI2h_Exclusion_ECM_CAF", "GDC RNA LOXL2", "GDC_LOXL2"),
    ]
    rna_rows = []
    for coh_lbl, df_c in [("CPTAC3_Wave2_Unseen_n108", w2), ("CPTAC3_Full_All_n207", cp207)]:
        for fam, head, pcol, tlbl, tcol in rna_specs:
            sub = df_c[[pcol, tcol]].dropna()
            rho, pval = stats.spearmanr(sub[pcol], sub[tcol])
            y_med = (sub[tcol] >= sub[tcol].median()).astype(int)
            auc_m, m_lo, m_hi = boot_auc_ci(y_med, sub[pcol], n_boot=1000, seed=42)
            rna_rows.append({
                "Cohort": coh_lbl, "Endpoint_Family": fam, "Trained_Head": head, "GDC_RNA_Target": tlbl,
                "N": len(sub), "Spearman_rho": round(float(rho), 4), "Raw_P": float(pval),
                "Med_AUC": round(auc_m, 4), "Med_AUC_CI_Lo": round(m_lo, 4), "Med_AUC_CI_Hi": round(m_hi, 4),
            })
    df_rna = pd.DataFrame(rna_rows)
    df_rna["Family_BH_FDR_q"] = np.nan
    for (coh_lbl, fam), grp in df_rna.groupby(["Cohort", "Endpoint_Family"]):
        df_rna.loc[grp.index, "Family_BH_FDR_q"] = multipletests(grp["Raw_P"], method="fdr_bh")[1]
    df_rna.to_csv(OUT_DIR / "02b_Wave2_and_Full207_RNA_Primary_vs_Secondary_FDR.csv", index=False)
    print(df_rna[["Cohort", "Endpoint_Family", "GDC_RNA_Target", "N", "Spearman_rho", "Raw_P", "Family_BH_FDR_q", "Med_AUC"]].to_string(index=False))

    # --- TASK 2C: Wave-1 Incremental Delta-R2 (3-Histology n=99 & 7-Covariate n=68) Split Primary vs Secondary FDR ---
    print("\n=== TASK 2C: Wave-1 Incremental Delta-R2 Primary vs Secondary Split BH-FDR ===")
    w1["Hist_Acinar"] = (w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "acinar").astype(float)
    w1["Hist_Solid"] = (w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "solid").astype(float)
    w1["Hist_Papillary"] = (w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "papillary").astype(float)
    w1["Purity"] = pd.to_numeric(w1["TSNET PURITY"], errors="coerce")
    w1["Stage_Hi"] = w1["STAGE"].astype(str).str.upper().str.contains(r"\b3|\b4|III|IV", regex=True).astype(float)
    w1.loc[w1["STAGE"].isna() | (w1["STAGE"].astype(str).str.upper() == "NAN"), "Stage_Hi"] = np.nan
    w1["Smoker_Bin"] = w1["SMOKING_STATUS"].fillna("").astype(str).str.lower().apply(
        lambda s: 0.0 if ("non" in s or "never" in s) else (1.0 if ("smok" in s or "curr" in s or "form" in s) else np.nan))
    w1["Asian_Bin"] = w1["REGION_OF_ORIGIN"].fillna("").astype(str).str.lower().apply(
        lambda s: 1.0 if any(k in s for k in ["asia", "china", "taiwan", "vietnam", "korea", "japan"]) else (0.0 if s not in ("nan", "") else np.nan))

    cov3 = ["Hist_Acinar", "Hist_Solid", "Hist_Papillary"]
    cov7 = cov3 + ["Purity", "Stage_Hi", "Smoker_Bin", "Asian_Bin"]

    dr2_rows = []
    for fam, head, pcol, truth_lbl, tcol, kind in specs:
        if kind != "continuous":
            continue
        # 3-histology model
        s3 = w1[[tcol, pcol] + cov3].dropna().copy()
        y3 = zscore(s3[tcol]); x3 = zscore(s3[pcol])
        m0_3 = sm.OLS(y3, sm.add_constant(s3[cov3])).fit()
        m1_3 = sm.OLS(y3, sm.add_constant(pd.concat([s3[cov3], x3.rename("pred")], axis=1))).fit()
        # 7-covariate model
        s7 = w1[[tcol, pcol] + cov7].dropna().copy()
        y7 = zscore(s7[tcol]); x7 = zscore(s7[pcol])
        m0_7 = sm.OLS(y7, sm.add_constant(s7[cov7])).fit()
        m1_7 = sm.OLS(y7, sm.add_constant(pd.concat([s7[cov7], x7.rename("pred")], axis=1))).fit()
        dr2_rows.append({
            "Endpoint_Family": fam, "Trained_Head": head, "CPTAC_Truth": truth_lbl,
            "Hist3_N": len(s3), "Hist3_BaseR2": round(m0_3.rsquared, 4), "Hist3_FullR2": round(m1_3.rsquared, 4),
            "Hist3_DeltaR2": round(m1_3.rsquared - m0_3.rsquared, 4), "Hist3_P": float(m1_3.pvalues["pred"]),
            "Full7_N": len(s7), "Full7_BaseR2": round(m0_7.rsquared, 4), "Full7_FullR2": round(m1_7.rsquared, 4),
            "Full7_DeltaR2": round(m1_7.rsquared - m0_7.rsquared, 4), "Full7_P": float(m1_7.pvalues["pred"]),
        })
    df_dr2 = pd.DataFrame(dr2_rows)
    for pcol_n, qcol_n in [("Hist3_P", "Hist3_Family_FDR_q"), ("Full7_P", "Full7_Family_FDR_q")]:
        df_dr2[qcol_n] = np.nan
        for fam, grp in df_dr2.groupby("Endpoint_Family"):
            df_dr2.loc[grp.index, qcol_n] = multipletests(grp[pcol_n], method="fdr_bh")[1]
    df_dr2.to_csv(OUT_DIR / "02c_Wave1_Incremental_DeltaR2_Primary_vs_Secondary_FDR.csv", index=False)
    print(df_dr2[["Endpoint_Family", "CPTAC_Truth", "Hist3_DeltaR2", "Hist3_Family_FDR_q", "Full7_BaseR2", "Full7_FullR2", "Full7_DeltaR2", "Full7_Family_FDR_q"]].to_string(index=False))


if __name__ == "__main__":
    run_task1_tcga_internal_ablation()
    run_task2_split_fdr()
    print(f"\n[DONE 01] Saved all Task 1 & Task 2 tables to: {OUT_DIR}")
