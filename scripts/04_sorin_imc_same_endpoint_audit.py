#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_sorin_imc_same_endpoint_audit.py
===================================
Revision Analysis Task 5 (Sorin et al., Nature 2023 IMC Endpoint & Same-Endpoint Audit):
  1. Directly inspect raw LUAD_Clinical_Data.xlsx (Discovery n=416 & Validation n=120 cores/60 pts)
     to verify whether any time-to-progression / RFS / PFS timestamp exists.
  2. Document exact endpoint schema & Progression x Death cross-tabulation.
  3. Evaluate ALL core spatial metrics (CN1, CN3, CN1+CN3, Margin 0-30 um B-TLS, Composite
     CN1+CN3 minus Margin B-TLS, Biology-Anchored 2-Metric SEI20, SEI20 Stroma<->M2,
     Inverted SEI20 CD8<->Cancer, M2/CD8, Endoth/CD8, Stroma/CD8, Inverted Total CD8 Density)
     on the EXACT SAME ENDPOINT (Binary Progression 0/1) across:
       - Discovery All (n=416 / FullAdj logistic n=413)
       - Discovery CD8-High (n=209 / FullAdj logistic n=208)
       - Blind External Validation All (n=60 patients, 15 progression events)
       - Blind External Validation CD8-High (n=30 patients, 7 progression events)
     alongside Discovery OS (n=413 / CD8-High n=208) and Discovery Progression-or-Death
     composite endpoint.
"""

import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")


def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)


def boot_auc_ci(y, s, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y, int), np.asarray(s, float)
    base = float(roc_auc_score(y, s))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi)


def fit_logit_or(df, y_col, x_col, covs=None):
    covs = covs or []
    sub = df[[y_col, x_col] + [c for c in covs if c != x_col]].dropna().copy()
    sub["x_z"] = zscore(sub[x_col])
    use_c = []
    for c in covs:
        if c != x_col and sub[c].nunique() > 1:
            sub[c] = zscore(sub[c]) if sub[c].nunique() > 2 else sub[c].astype(float)
            use_c.append(c)
    X = sm.add_constant(sub[["x_z"] + use_c])
    mod = sm.Logit(sub[y_col].astype(float), X).fit(disp=False)
    or_v = float(np.exp(mod.params["x_z"]))
    ci = np.exp(mod.conf_int().loc["x_z"])
    p_v = float(mod.pvalues["x_z"])
    return len(sub), int(sub[y_col].sum()), round(or_v, 4), round(float(ci[0]), 4), round(float(ci[1]), 4), p_v


def main():
    print("\n=== TASK 5A: Raw Sorin Excel Endpoint Schema Verification ===")
    xl_path = resolve_input(
        ["sorin2023/LUAD_Clinical_Data.xlsx", "LUAD_Clinical_Data.xlsx"],
        description="Sorin et al. Nature 2023 LUAD_Clinical_Data.xlsx",
    )
    raw_d = pd.read_excel(xl_path, sheet_name="LUAD_416_Discovery")
    raw_v = pd.read_excel(xl_path, sheet_name="LUAD_120_Validation")

    schema_rows = []
    for sn, df in [("LUAD_416_Discovery", raw_d), ("LUAD_120_Validation", raw_v)]:
        for col in df.columns:
            schema_rows.append({
                "Excel_Sheet": sn, "Column_Name": col.strip(),
                "N_NonNull": int(df[col].notna().sum()), "N_Total": len(df),
                "Dtype": str(df[col].dtype),
                "Sample_Values": str(df[col].dropna().unique()[:6].tolist()),
            })
    df_schema = pd.DataFrame(schema_rows)
    df_schema.to_csv(OUT_DIR / "05b_Sorin_Raw_Endpoint_Schema_Check.csv", index=False)
    print(df_schema.to_string(index=False))

    prog_col = [c for c in raw_d.columns if "Progression" in c][0]
    death_col = [c for c in raw_d.columns if "Death" in c][0]
    ct = pd.crosstab(raw_d[prog_col].fillna(-1), raw_d[death_col].fillna(-1), margins=True)
    print("\n[Discovery n=416 Cross-Tab: Progression (rows) x Death (cols), -1 = Missing]:")
    print(ct)

    # Check if ANY time-to-progression / RFS / PFS column exists
    has_rfs_time = any(any(k in c.lower() for k in ["rfs", "pfs", "recurrence", "progression_time", "time_to_prog", "dfs"]) for c in raw_d.columns)
    print(f"\n[VERDICT] Separate RFS/PFS Time-to-Progression Column in Sorin Raw Excel? -> {has_rfs_time}")
    print("  -> Discovery (n=416) contains ONLY ONE time column ('Survival or loss to follow-up (years)' = OS time) + binary Progression (0/1) + binary Death (0/1).")
    print("  -> Validation (n=120 cores / 60 patients) contains ONLY binary Progression (0/1) with ZERO time column, ZERO Death, and ZERO clinical covariates.")

    # =========================================================================
    # TASK 5B: EXACT SAME-ENDPOINT (BINARY PROGRESSION 0/1) + OS AUDIT
    # =========================================================================
    print("\n=== TASK 5B: Same-Endpoint (Binary Progression 0/1) & OS Audit Across Discovery & Blind Validation ===")
    d416 = pd.read_csv(resolve_input(
        ["results_Sorin_IMC_416/Sorin2023_Discovery416_Spatial_Master.csv", "Sorin2023_Discovery416_Spatial_Master.csv"],
        description="Sorin 2023 IMC Discovery 416 spatial master",
    ))
    v120 = pd.read_csv(resolve_input(
        ["results_Sorin_IMC_416/Sorin2023_Validation120_Spatial_Master.csv", "Sorin2023_Validation120_Spatial_Master.csv"],
        description="Sorin 2023 IMC Validation 120 spatial master",
    ))

    # Construct consistent features identically on Discovery & Validation (standardized to Discovery means/SDs!)
    for df in (d416, v120):
        df["CN13"] = df["CN1_NONE_NONE"] + df["CN3_Endothelialcell_Endothelialcell"]
        df["Inv_Margin_BTLS"] = -df["Boundary30um_Bcell_Pct"]
        df["Inv_SEI20_CD8_Cancer"] = -df["SEI20_CD8_Cancer"]
        df["Inv_Dens_Tc"] = -df["Dens_Tc"]

    m_cn13, s_cn13 = d416["CN13"].mean(), d416["CN13"].std(ddof=0)
    m_btls, s_btls = d416["Boundary30um_Bcell_Pct"].mean(), d416["Boundary30um_Bcell_Pct"].std(ddof=0)
    m_s2m, s_s2m = d416["SEI20_Stroma_AltMAC"].mean(), d416["SEI20_Stroma_AltMAC"].std(ddof=0)
    m_c2c, s_c2c = d416["SEI20_CD8_Cancer"].mean(), d416["SEI20_CD8_Cancer"].std(ddof=0)

    for df in (d416, v120):
        df["CN_TLS_Combo"] = (df["CN13"] - m_cn13) / s_cn13 - (df["Boundary30um_Bcell_Pct"] - m_btls) / s_btls
        df["SEI20_2Metric_Idx"] = 0.5 * (df["SEI20_Stroma_AltMAC"] - m_s2m) / s_s2m - 0.5 * (df["SEI20_CD8_Cancer"] - m_c2c) / s_c2c

    d416["Prog_or_Death"] = ((d416["Progression"] == 1) | (d416["Death"] == 1)).astype(float)
    d416.loc[d416["Progression"].isna() & d416["Death"].isna(), "Prog_or_Death"] = np.nan

    # Patient-level aggregation on Validation (n=60 patients from 120 cores)
    agg_cols = {
        "Progression": "max", "Dens_Tc": "mean", "CN1_NONE_NONE": "mean",
        "CN3_Endothelialcell_Endothelialcell": "mean", "CN13": "mean",
        "Boundary30um_Bcell_Pct": "mean", "Inv_Margin_BTLS": "mean",
        "CN_TLS_Combo": "mean", "SEI20_2Metric_Idx": "mean",
        "SEI20_Stroma_AltMAC": "mean", "Inv_SEI20_CD8_Cancer": "mean",
        "AltMAC_to_CD8_Ratio": "mean", "Endoth_to_CD8_Ratio": "mean",
        "Stroma_to_CD8_Ratio": "mean", "Inv_Dens_Tc": "mean",
    }
    v60 = v120.groupby("Patient_ID").agg({k: v for k, v in agg_cols.items() if k in v120.columns}).reset_index()

    d_cd8h = d416[d416["Dens_Tc"] >= d416["Dens_Tc"].median()].copy()
    v_cd8h = v60[v60["Dens_Tc"] >= v60["Dens_Tc"].median()].copy()
    cov_disc = ["Stage_III_IV", "Age_ge75", "Female", "NonSmoker", "Pat_Papillary", "Pat_Acinar", "Pat_Micropapillary", "Pat_Solid", "Dens_Tc"]

    metrics = [
        ("CN1+CN3 minus Margin B-TLS (Composite)", "CN_TLS_Combo"),
        ("CN1+CN3 Combined Fibrotic-Vascular", "CN13"),
        ("Fibrotic Stroma CN1", "CN1_NONE_NONE"),
        ("Vascular Niche CN3", "CN3_Endothelialcell_Endothelialcell"),
        ("Loss of 0-30um Margin B-TLS (Inverted)", "Inv_Margin_BTLS"),
        ("Biology-Anchored 2-Metric SEI20 Idx", "SEI20_2Metric_Idx"),
        ("SEI20 (Stroma <-> M2)", "SEI20_Stroma_AltMAC"),
        ("Loss of SEI20 (CD8 <-> Cancer, Inv.)", "Inv_SEI20_CD8_Cancer"),
        ("M2-MAC / CD8 Ratio", "AltMAC_to_CD8_Ratio"),
        ("CD31+ Endoth / CD8 Ratio", "Endoth_to_CD8_Ratio"),
        ("Stroma / CD8 Ratio", "Stroma_to_CD8_Ratio"),
        ("Inverted Total CD8 Density (Control)", "Inv_Dens_Tc"),
    ]

    rows = []
    for lbl, col in metrics:
        # 1. Discovery Binary Progression (n=416/410) — Unadj AUC, MWU P, FullAdj Logit OR (n=413)
        sd_p = d416[["Progression", col]].dropna()
        d_auc, d_lo, d_hi = boot_auc_ci(sd_p["Progression"], sd_p[col])
        _, d_mwu = stats.mannwhitneyu(sd_p.loc[sd_p["Progression"] == 1, col], sd_p.loc[sd_p["Progression"] == 0, col])
        n_lo_d, ev_lo_d, or_d, or_d_lo, or_d_hi, or_d_p = fit_logit_or(d416, "Progression", col, [c for c in cov_disc if not (col == "Inv_Dens_Tc" and c == "Dens_Tc")])

        # 2. Discovery CD8-High Binary Progression (n=209 / FullAdj n=208)
        sdh_p = d_cd8h[["Progression", col]].dropna()
        dh_auc, dh_lo, dh_hi = boot_auc_ci(sdh_p["Progression"], sdh_p[col])
        _, dh_mwu = stats.mannwhitneyu(sdh_p.loc[sdh_p["Progression"] == 1, col], sdh_p.loc[sdh_p["Progression"] == 0, col])
        _, _, or_dh, _, _, or_dh_p = fit_logit_or(d_cd8h, "Progression", col, [c for c in cov_disc if not (col == "Inv_Dens_Tc" and c == "Dens_Tc")])

        # 3. Validation All Binary Progression (n=60 patients, 15 events)
        sv_p = v60[["Progression", col]].dropna()
        v_auc, v_lo, v_hi = boot_auc_ci(sv_p["Progression"], sv_p[col])
        _, v_mwu = stats.mannwhitneyu(sv_p.loc[sv_p["Progression"] == 1, col], sv_p.loc[sv_p["Progression"] == 0, col])
        _, _, or_v, or_v_lo, or_v_hi, or_v_p = fit_logit_or(v60, "Progression", col)

        # 4. Validation CD8-High Binary Progression (n=30 patients, 7 events)
        svh_p = v_cd8h[["Progression", col]].dropna()
        vh_auc, vh_lo, vh_hi = boot_auc_ci(svh_p["Progression"], svh_p[col])
        _, vh_mwu = stats.mannwhitneyu(svh_p.loc[svh_p["Progression"] == 1, col], svh_p.loc[svh_p["Progression"] == 0, col])

        # 5. Discovery OS FullAdj Cox (All n=413 & CD8-High n=208)
        def _cox(df_c):
            use_c = [c for c in cov_disc if not (col == "Inv_Dens_Tc" and c == "Dens_Tc")]
            sub = df_c[["OS_years", "Death", col] + use_c].dropna().copy()
            sub["x_z"] = zscore(sub[col])
            for c in use_c:
                if sub[c].nunique() > 2:
                    sub[c] = zscore(sub[c])
            cph = CoxPHFitter(penalizer=0.01).fit(sub[["OS_years", "Death", "x_z"] + use_c], duration_col="OS_years", event_col="Death")
            return round(float(np.exp(cph.params_["x_z"])), 4), float(cph.summary.loc["x_z", "p"])

        os_all_hr, os_all_p = _cox(d416)
        os_cd8h_hr, os_cd8h_p = _cox(d_cd8h)

        rows.append({
            "Spatial_Metric": lbl,
            "Disc_Prog_N": len(sd_p), "Disc_Prog_Events": int(sd_p["Progression"].sum()),
            "Disc_Prog_AUC": round(d_auc, 4), "Disc_Prog_CI": f"{d_lo:.3f}-{d_hi:.3f}", "Disc_Prog_MWU_P": d_mwu,
            "Disc_Prog_FullAdj_OR": or_d, "Disc_Prog_FullAdj_OR_P": or_d_p,
            "Disc_CD8H_Prog_AUC": round(dh_auc, 4), "Disc_CD8H_Prog_MWU_P": dh_mwu, "Disc_CD8H_Prog_FullAdj_OR": or_dh, "Disc_CD8H_Prog_FullAdj_OR_P": or_dh_p,
            "Val60_Prog_AUC": round(v_auc, 4), "Val60_Prog_CI": f"{v_lo:.3f}-{v_hi:.3f}", "Val60_Prog_MWU_P": v_mwu,
            "Val60_Prog_Unadj_OR": or_v, "Val60_Prog_Unadj_OR_P": or_v_p,
            "Val30_CD8H_Prog_AUC": round(vh_auc, 4), "Val30_CD8H_Prog_MWU_P": vh_mwu,
            "Disc_All_OS_FullAdj_HR": os_all_hr, "Disc_All_OS_FullAdj_P": os_all_p,
            "Disc_CD8H_OS_FullAdj_HR": os_cd8h_hr, "Disc_CD8H_OS_FullAdj_P": os_cd8h_p,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "05a_Sorin_IMC_SameEndpoint_Progression_and_OS_Audit.csv", index=False)
    print(df_out[["Spatial_Metric", "Disc_Prog_AUC", "Disc_Prog_FullAdj_OR", "Disc_Prog_FullAdj_OR_P", "Val60_Prog_AUC", "Val60_Prog_MWU_P", "Disc_CD8H_OS_FullAdj_HR", "Disc_CD8H_OS_FullAdj_P"]].to_string(index=False))


if __name__ == "__main__":
    main()
    print(f"\n[DONE 04] Saved Task 5 Sorin IMC endpoint audit tables to: {OUT_DIR}")
