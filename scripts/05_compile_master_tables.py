#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_compile_master_tables_01b_02c_03e.py
=======================================
Complements Scripts 01-04 by exporting:
  - 01b_PureUNI2h_Full_Summary_Across_All_Cohorts.csv (Unified Pure UNI2-h master table)
  - 02c_Wave1_Incremental_DeltaR2_Primary_vs_Secondary_FDR.csv (adds 100%-GDC-Stage 7-cov N=92 alongside cBioStage N=63)
  - 03e_CPTAC3_Genotype_Stratified_and_EGFRxExclusion_Interaction.csv (EGFR-WT n=141 vs EGFR-Mut n=64 & Exclusion x EGFR-WT interaction + PH tests)
"""

import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")


def _load_ana(name):
    return pd.read_csv(resolve_input(
        [f"revision_workspace/02_new_analyses/{name}", name],
        description=name,
        prefer_output_subdir="02_new_analyses",
    ))


def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)


def main():
    # 1. Export 01b_PureUNI2h_Full_Summary_Across_All_Cohorts.csv
    cv = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/TCGA_PureUNI2h_5FoldCV.csv", "TCGA_PureUNI2h_5FoldCV.csv"],
        description="TCGA Pure UNI2-h 5-fold CV summary",
    ))
    w1 = _load_ana("02a_Wave1_CPTAC_Primary_vs_Secondary_FDR.csv")
    rna = _load_ana("02b_Wave2_and_Full207_RNA_Primary_vs_Secondary_FDR.csv")
    eg_cal = _load_ana("04a_EGFR_Calibration_Summary.csv")
    os_c = _load_ana("03c_Multivariable_Mutation_Histology_Therapy_Cox_All.csv")

    rows = []
    for _, r in cv.iterrows():
        pm = f"rho={r.CV_rho:.4f}" if pd.notna(r.CV_rho) else f"AUC={r.CV_AUC:.4f}"
        rows.append({
            "Stage": "1_TCGA_5Fold_InternalCV", "Cohort_N": int(r.TCGA_N), "Endpoint_Family": "Internal_CV_8Heads",
            "Target": r.Target, "Primary_Metric": pm, "AUC_or_HR": round(float(r.CV_AUC), 4),
            "CI_95": f"{r.CV_AUC_CI_Lo:.3f}-{r.CV_AUC_CI_Hi:.3f}", "P_Value": r.CV_P, "FDR_q": np.nan,
        })
    for _, r in w1.iterrows():
        pm = f"rho={r.Spearman_rho:.4f}" if pd.notna(r.Spearman_rho) else f"AUC={r.Med_AUC:.4f}"
        rows.append({
            "Stage": "2_CPTAC_Wave1_MS_and_EGFR", "Cohort_N": int(r.N), "Endpoint_Family": r.Endpoint_Family,
            "Target": r.CPTAC_Truth, "Primary_Metric": pm, "AUC_or_HR": round(float(r.Med_AUC), 4),
            "CI_95": f"{r.Med_AUC_CI_Lo:.3f}-{r.Med_AUC_CI_Hi:.3f}", "P_Value": r.Raw_P, "FDR_q": r.Family_BH_FDR_q,
        })
    for _, r in rna.iterrows():
        st = "3_CPTAC_Wave2_Unseen_RNA" if "Wave2" in r.Cohort else "4_CPTAC3_Full207_RNA"
        rows.append({
            "Stage": st, "Cohort_N": int(r.N), "Endpoint_Family": r.Endpoint_Family,
            "Target": r.GDC_RNA_Target, "Primary_Metric": f"rho={r.Spearman_rho:.4f}", "AUC_or_HR": round(float(r.Med_AUC), 4),
            "CI_95": f"{r.Med_AUC_CI_Lo:.3f}-{r.Med_AUC_CI_Hi:.3f}", "P_Value": r.Raw_P, "FDR_q": r.Family_BH_FDR_q,
        })
    for _, r in eg_cal[eg_cal["Cohort_Model"].str.contains("Wave2|Full_Blind")].iterrows():
        rows.append({
            "Stage": "3b_CPTAC3_Blind_GDC_WES_EGFR", "Cohort_N": int(r.N), "Endpoint_Family": "Primary_1to1_Head",
            "Target": r.Cohort_Model, "Primary_Metric": f"AUC={r.AUC:.4f} (Brier={r.Brier_Score:.4f})",
            "AUC_or_HR": round(float(r.AUC), 4), "CI_95": f"{r.AUC_CI_Lo:.3f}-{r.AUC_CI_Hi:.3f}",
            "P_Value": np.nan, "FDR_q": np.nan,
        })
    for _, r in os_c[(os_c["Cohort"] == "CPTAC3_Expanded") & (os_c["HR_Scale"] == "Per 1-SD (continuous Z)") & (os_c["Model_Adjustment"].isin(["M1: Stage+Age+Sex", "M1: Age+Sex", "M2: Stage+Age+Sex+EGFR+KRAS"]))].iterrows():
        rows.append({
            "Stage": f"5_CPTAC3_OS_{r.Stratum}_{r.Model_Adjustment}", "Cohort_N": int(r.N),
            "Endpoint_Family": f"OS_Events={int(r.Events)}", "Target": r.Predictor,
            "Primary_Metric": f"HR={r.HR:.4f} (per 1-SD)", "AUC_or_HR": round(float(r.HR), 4),
            "CI_95": f"{r.CI_Lo:.3f}-{r.CI_Hi:.3f}", "P_Value": r.Cox_P, "FDR_q": np.nan,
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "01b_PureUNI2h_Full_Summary_Across_All_Cohorts.csv", index=False)
    print(f"[SAVED] 01b_PureUNI2h_Full_Summary_Across_All_Cohorts.csv ({len(rows)} rows)")

    # 2. Enrich 02c with 100%-complete GDC Stage_High (N=92) alongside cBioPortal Stage (N=63)
    w1_p = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC_GPU40x_Blind_Predictions_PerPatient.csv", "CPTAC_GPU40x_Blind_Predictions_PerPatient.csv"],
        description="CPTAC Wave-1 blind predictions",
    ))
    cp110 = pd.read_csv(resolve_input(
        ["results_CPTAC_Proteogenomics/CPTAC_LUAD_110_Proteogenomics_Master.csv", "CPTAC_LUAD_110_Proteogenomics_Master.csv"],
        description="CPTAC-LUAD 110 proteogenomics master table",
    ))
    cp207 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv", "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 Pure UNI2-h per-patient predictions",
    ))
    w1_m = w1_p.merge(cp110[["patientId", "Prot_HIR_CAF_5Gene", "STAGE", "SMOKING_STATUS", "REGION_OF_ORIGIN", "TSNET PURITY"]], on="patientId", how="left")
    w1_m = w1_m.merge(cp207[["patientId", "Stage_High"]].rename(columns={"Stage_High": "GDC_Stage_High"}), on="patientId", how="left")
    w1_m["Hist_Acinar"] = (w1_m["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "acinar").astype(float)
    w1_m["Hist_Solid"] = (w1_m["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "solid").astype(float)
    w1_m["Hist_Papillary"] = (w1_m["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "papillary").astype(float)
    w1_m["Purity"] = pd.to_numeric(w1_m["TSNET PURITY"], errors="coerce")
    w1_m["Smoker_Bin"] = w1_m["SMOKING_STATUS"].fillna("").astype(str).str.lower().apply(
        lambda s: 0.0 if ("non" in s or "never" in s) else (1.0 if ("smok" in s or "curr" in s or "form" in s) else np.nan))
    w1_m["Asian_Bin"] = w1_m["REGION_OF_ORIGIN"].fillna("").astype(str).str.lower().apply(
        lambda s: 1.0 if any(k in s for k in ["asia", "china", "taiwan", "vietnam", "korea", "japan"]) else (0.0 if s not in ("nan", "") else np.nan))
    cov7_gdc = ["Hist_Acinar", "Hist_Solid", "Hist_Papillary", "Purity", "GDC_Stage_High", "Smoker_Bin", "Asian_Bin"]

    d2c = _load_ana("02c_Wave1_Incremental_DeltaR2_Primary_vs_Secondary_FDR.csv")
    tmap = {
        "MS 8-Protein ECM-CAF": ("PureUNI2h_Exclusion_ECM_CAF", "Prot_Exclusion_ECM_CAF"),
        "MS 9-Gene CD8 CTL (5/9 MS)": ("PureUNI2h_CD8_Effector_CTL", "Prot_CD8_Effector_CTL"),
        "MS 6-Protein Pericyte CAF": ("PureUNI2h_Grout_MYH11_CAF", "Prot_Pericyte_Vascular_CAF"),
        "MS Epithelial CD44v-DDR1": ("PureUNI2h_Epi_CD44v_Surrogate", "Prot_Epi_CD44v_Surrogate"),
        "MS 2-Protein SEF-5 (MMP1+SPP1)": ("PureUNI2h_HIR_CAF_RiskScore", "Prot_HIR_CAF_5Gene"),
        "MS Epithelial CD44v-DDR1 (Surrogate)": ("PureUNI2h_Exon_v8_10_Inclusion", "Prot_Epi_CD44v_Surrogate"),
        "MS LOXL2 (ECM-CAF constituent)": ("PureUNI2h_Exclusion_ECM_CAF", "Prot_LOXL2"),
        "MS FAP (ECM-CAF constituent)": ("PureUNI2h_Exclusion_ECM_CAF", "Prot_FAP"),
        "MS COL11A1 (ECM-CAF constituent)": ("PureUNI2h_Exclusion_ECM_CAF", "Prot_COL11A1"),
        "MS POSTN (ECM-CAF constituent)": ("PureUNI2h_Exclusion_ECM_CAF", "Prot_POSTN"),
        "MS CD8A (CD8 constituent)": ("PureUNI2h_CD8_Effector_CTL", "Prot_CD8A"),
        "MS LOXL2 (cross-axis stromal check)": ("PureUNI2h_HIR_CAF_RiskScore", "Prot_LOXL2"),
    }
    n92, b92, f92, dr92, p92 = [], [], [], [], []
    for _, r in d2c.iterrows():
        pc, tc = tmap[r["CPTAC_Truth"]]
        s = w1_m[[tc, pc] + cov7_gdc].dropna().copy()
        y = zscore(s[tc]); x = zscore(s[pc])
        m0 = sm.OLS(y, sm.add_constant(s[cov7_gdc])).fit()
        m1 = sm.OLS(y, sm.add_constant(pd.concat([s[cov7_gdc], x.rename("pred")], axis=1))).fit()
        n92.append(len(s)); b92.append(round(m0.rsquared, 4)); f92.append(round(m1.rsquared, 4))
        dr92.append(round(m1.rsquared - m0.rsquared, 4)); p92.append(float(m1.pvalues["pred"]))
    d2c["Full7GDC_N"] = n92; d2c["Full7GDC_BaseR2"] = b92; d2c["Full7GDC_FullR2"] = f92
    d2c["Full7GDC_DeltaR2"] = dr92; d2c["Full7GDC_P"] = p92
    d2c["Full7GDC_Family_FDR_q"] = np.nan
    for fam, grp in d2c.groupby("Endpoint_Family"):
        d2c.loc[grp.index, "Full7GDC_Family_FDR_q"] = multipletests(grp["Full7GDC_P"], method="fdr_bh")[1]
    d2c.to_csv(OUT_DIR / "02c_Wave1_Incremental_DeltaR2_Primary_vs_Secondary_FDR.csv", index=False)
    print("\n=== 02c Updated with 100%-GDC-Stage 7-Covariate (N=92) ===")
    print(d2c[["Endpoint_Family", "CPTAC_Truth", "Full7GDC_N", "Full7GDC_BaseR2", "Full7GDC_FullR2", "Full7GDC_DeltaR2", "Full7GDC_Family_FDR_q"]].to_string(index=False))

    # 3. Export 03e_CPTAC3_Genotype_Stratified_and_EGFRxExclusion_Interaction.csv
    gm = _load_ana("03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")
    m = cp207[cp207["OS_years"] > 0].merge(gm[["patientId", "GDC_Mut_EGFR", "GDC_Mut_KRAS"]], on="patientId", how="left")
    m["EGFR_WT"] = (m["GDC_Mut_EGFR"] == 0).astype(float)
    m["Age_z"] = zscore(m["Age_num"])
    g_rows = []
    for h_nm, hc in [("ECM-CAF Exclusion", "PureUNI2h_Exclusion_ECM_CAF"), ("TIDE Exclusion", "PureUNI2h_TIDE_Exclusion"), ("SEF-5 Signature", "PureUNI2h_HIR_CAF_RiskScore")]:
        for sub_nm, df_s in [("EGFR_WT_All (n=141)", m[m["GDC_Mut_EGFR"] == 0]), ("EGFR_Mut_All (n=64)", m[m["GDC_Mut_EGFR"] == 1])]:
            d = df_s[["OS_years", "OS_event", hc, "Stage_High", "Age_z", "Male"]].dropna().copy()
            d["x"] = zscore(d[hc])
            cph = CoxPHFitter(penalizer=0.01).fit(d[["OS_years", "OS_event", "x", "Stage_High", "Age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
            ph = proportional_hazard_test(cph, d[["OS_years", "OS_event", "x", "Stage_High", "Age_z", "Male"]], time_transform="km").summary
            g_rows.append({
                "Analysis": sub_nm, "Predictor": h_nm, "HR_Scale": "Per 1-SD (continuous Z)",
                "N": len(d), "Deaths": int(d["OS_event"].sum()),
                "Adj_HR": round(float(np.exp(cph.params_.loc["x"])), 4),
                "CI_Lo": round(float(np.exp(cph.confidence_intervals_.loc["x"].iloc[0])), 4),
                "CI_Hi": round(float(np.exp(cph.confidence_intervals_.loc["x"].iloc[1])), 4),
                "Cox_P": float(cph.summary.loc["x", "p"]),
                "PH_Global_P": float(stats.chi2.sf(ph["test_statistic"].sum(), len(ph))),
            })
        di = m[["OS_years", "OS_event", hc, "EGFR_WT", "Stage_High", "Age_z", "Male"]].dropna().copy()
        di["x"] = zscore(di[hc]); di["Int_WT"] = di["x"] * di["EGFR_WT"]
        cph = CoxPHFitter(penalizer=0.01).fit(di[["OS_years", "OS_event", "x", "EGFR_WT", "Int_WT", "Stage_High", "Age_z", "Male"]], duration_col="OS_years", event_col="OS_event")
        ph = proportional_hazard_test(cph, di[["OS_years", "OS_event", "x", "EGFR_WT", "Int_WT", "Stage_High", "Age_z", "Male"]], time_transform="km").summary
        g_rows.append({
            "Analysis": "Interaction_Exclusion_x_EGFR_WT (n=205)", "Predictor": f"{h_nm} x EGFR-WT",
            "HR_Scale": "Per 1-SD x Binary EGFR-WT", "N": len(di), "Deaths": int(di["OS_event"].sum()),
            "Adj_HR": round(float(np.exp(cph.params_.loc["Int_WT"])), 4),
            "CI_Lo": round(float(np.exp(cph.confidence_intervals_.loc["Int_WT"].iloc[0])), 4),
            "CI_Hi": round(float(np.exp(cph.confidence_intervals_.loc["Int_WT"].iloc[1])), 4),
            "Cox_P": float(cph.summary.loc["Int_WT", "p"]),
            "PH_Global_P": float(stats.chi2.sf(ph["test_statistic"].sum(), len(ph))),
        })
    df_g = pd.DataFrame(g_rows)
    df_g.to_csv(OUT_DIR / "03e_CPTAC3_Genotype_Stratified_and_EGFRxExclusion_Interaction.csv", index=False)
    print("\n=== 03e Genotype-Stratified OS & Exclusion x EGFR-WT Interaction ===")
    print(df_g.to_string(index=False))


if __name__ == "__main__":
    main()
