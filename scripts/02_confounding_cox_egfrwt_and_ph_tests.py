#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_confounding_cox_egfrwt_and_ph_tests.py
=========================================
Revision Analysis Task 3:
  1. Retrieve official NCI GDC WES somatic mutations (EGFR, KRAS, STK11, TP53, KEAP1)
     and WES sequencing denominator for ALL 207 CPTAC-3 patients (Wave-1 + Wave-2),
     verifying concordance against Gillette Cell 2020 on Wave-1.
  2. Multivariable Cox models adjusting for Stage + Age + Sex + EGFR + KRAS (+ STK11)
     + WHO Histological Subtype (+ Targeted/Radiation Therapy sensitivity in TCGA)
     across:
       - CPTAC-3 Expanded (n=205 / WES subset)
       - CPTAC-3 Wave-1 (n=97, full dominant WHO histological subtype + WES)
       - TCGA-LUAD Strict OOF OS (n=432) & DSS (n=400)
  3. EGFR-Wildtype subgroup replication of ECM-CAF / TIDE / SEF-5 OS, CD8-High vs
     CD8-Low stratification, and formal Exclusion x CD8-High multiplicative interaction
     in BOTH CPTAC-3 Expanded EGFR-WT & Wave-1 EGFR-WT (and TCGA EGFR-WT).
  4. Explicit per-1-SD continuous vs Median-Split binary HR reporting.
  5. Schoenfeld residual Proportional Hazards (PH) tests (predictor P + Global P)
     on ALL core Cox models across CPTAC-3, TCGA, and Sorin IMC Discovery.
"""

import os
import sys
import time
import json
import warnings
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")


def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    sd = v.std(ddof=0)
    return (v - v.mean()) / (sd + 1e-12)


def fit_cox_with_ph(df, dur_col, ev_col, pred_col, cov_cols, penalizer=0.01):
    """Fit CoxPHFitter & run Schoenfeld residual PH test (km transform + global chi2)."""
    cols = [dur_col, ev_col, pred_col] + [c for c in cov_cols if c != pred_col]
    sub = df[cols].dropna().copy()
    sub = sub[sub[dur_col] > 0].copy()
    # Drop zero-variance covariates if any in subgroup
    use_covs = [c for c in cov_cols if c != pred_col and sub[c].nunique() > 1]
    if len(sub) < 15 or sub[ev_col].sum() < 5 or sub[pred_col].nunique() <= 1:
        return None
    fit_df = sub[[dur_col, ev_col, pred_col] + use_covs].copy()
    cph = CoxPHFitter(penalizer=penalizer).fit(fit_df, duration_col=dur_col, event_col=ev_col)
    hr = float(np.exp(cph.params_[pred_col]))
    lo = float(np.exp(cph.confidence_intervals_.loc[pred_col].iloc[0]))
    hi = float(np.exp(cph.confidence_intervals_.loc[pred_col].iloc[1]))
    pval = float(cph.summary.loc[pred_col, "p"])

    # Schoenfeld PH test on unpenalized or lightly penalized fit (standard km transform)
    try:
        ph_res = proportional_hazard_test(cph, fit_df, time_transform="km")
        ph_df = ph_res.summary
        pred_ph_p = float(ph_df.loc[pred_col, "p"]) if pred_col in ph_df.index else np.nan
        glob_chi2 = float(ph_df["test_statistic"].sum())
        glob_df = int(len(ph_df))
        glob_ph_p = float(stats.chi2.sf(glob_chi2, glob_df))
    except Exception:
        pred_ph_p = glob_chi2 = glob_ph_p = np.nan
        glob_df = 0

    return {
        "N": int(len(fit_df)), "Events": int(fit_df[ev_col].sum()),
        "Covariates_Used": "+".join(use_covs) if use_covs else "Univariable",
        "HR": round(hr, 4), "CI_Lo": round(lo, 4), "CI_Hi": round(hi, 4), "Cox_P": pval,
        "C_index": round(float(cph.concordance_index_), 4),
        "PH_Pred_P": pred_ph_p, "PH_Global_Chi2": round(glob_chi2, 3) if pd.notna(glob_chi2) else np.nan,
        "PH_Global_df": glob_df, "PH_Global_P": glob_ph_p,
        "PH_Assumption_Met_005": (glob_ph_p >= 0.05) if pd.notna(glob_ph_p) else None,
    }


def fetch_cptac3_207_gdc_wes_mutations(cp207, cp110):
    """Fetch official NCI GDC open-access WES sequencing status & non-silent driver mutations for all 207 CPTAC-3 cases."""
    cached = resolve_input(
        ["revision_workspace/02_new_analyses/03a_CPTAC3_207_Official_GDC_WES_Mutations.csv",
         "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv"],
        description="Cached GDC WES mutations",
        required=False,
        prefer_output_subdir="02_new_analyses",
    )
    cache_p = OUT_DIR / "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv"
    if cached is not None and cached.exists():
        print(f"[CACHE] Loading {cached}")
        df_cached = pd.read_csv(cached)
        if cached.resolve() != cache_p.resolve():
            df_cached.to_csv(cache_p, index=False)
        return df_cached

    ids207 = cp207["patientId"].tolist()
    sess = requests.Session()
    sess.headers.update({"User-Agent": "LUAD-Revision-Audit/1.0"})

    # 1. Verify exact WES / Simple Nucleotide Variation sequenced denominator via NCI GDC /cases
    wes_pts = set()
    for attempt in range(3):
        try:
            flt_c = {"op": "in", "content": {"field": "submitter_id", "value": ids207}}
            rc = sess.get("https://api.gdc.cancer.gov/cases", params={
                "filters": json.dumps(flt_c),
                "fields": "submitter_id,summary.data_categories.data_category",
                "size": 500,
            }, timeout=30)
            rc.raise_for_status()
            for h in rc.json().get("data", {}).get("hits", []):
                cats = [c.get("data_category", "") for c in (h.get("summary", {}).get("data_categories") or [])]
                if "Simple Nucleotide Variation" in cats:
                    wes_pts.add(h["submitter_id"])
            break
        except Exception as e:
            print(f"  GDC /cases attempt {attempt+1} failed: {e}")
            time.sleep(2)

    # 2. Fetch all open-access SSM occurrences for EGFR, KRAS, STK11, TP53, KEAP1
    genes = ["EGFR", "KRAS", "STK11", "TP53", "KEAP1"]
    nonsilent_exclude = {
        "synonymous_variant", "intron_variant", "3_prime_UTR_variant", "5_prime_UTR_variant",
        "upstream_gene_variant", "downstream_gene_variant", "non_coding_transcript_exon_variant",
        "intergenic_variant", "coding_sequence_variant"
    }
    mut_sets = {g: set() for g in genes}
    conseq_seen = set()
    for attempt in range(3):
        try:
            flt_s = {
                "op": "and",
                "content": [
                    {"op": "in", "content": {"field": "case.submitter_id", "value": ids207}},
                    {"op": "in", "content": {"field": "ssm.consequence.transcript.gene.symbol", "value": genes}},
                ],
            }
            rs = sess.get("https://api.gdc.cancer.gov/ssm_occurrences", params={
                "filters": json.dumps(flt_s),
                "fields": "case.submitter_id,ssm.consequence.transcript.gene.symbol,ssm.consequence.transcript.consequence_type,ssm.consequence.transcript.is_canonical",
                "size": 3000,
            }, timeout=35)
            rs.raise_for_status()
            hits = rs.json().get("data", {}).get("hits", [])
            for h in hits:
                sid = h.get("case", {}).get("submitter_id")
                for cs in h.get("ssm", {}).get("consequence", []):
                    tr = cs.get("transcript", {})
                    sym = tr.get("gene", {}).get("symbol")
                    ctype = tr.get("consequence_type", "")
                    if sym in mut_sets:
                        conseq_seen.add(ctype)
                        if ctype and ctype not in nonsilent_exclude:
                            mut_sets[sym].add(sid)
            break
        except Exception as e:
            print(f"  GDC /ssm_occurrences attempt {attempt+1} failed: {e}")
            time.sleep(2)

    out = cp207[["patientId", "cptac3_wave"]].copy()
    out["GDC_WES_Available"] = out["patientId"].isin(wes_pts).astype(int)
    for g in genes:
        out[f"GDC_Mut_{g}"] = np.where(out["GDC_WES_Available"] == 1, out["patientId"].isin(mut_sets[g]).astype(float), np.nan)

    # Merge Gillette 2020 Wave-1 truth for concordance audit
    g20 = cp110[["patientId", "Mut_EGFR", "Mut_KRAS", "Mut_STK11", "DOMINANT_HISTOLOGICAL_SUBTYPE"]].rename(
        columns={"Mut_EGFR": "Gillette_Mut_EGFR", "Mut_KRAS": "Gillette_Mut_KRAS", "Mut_STK11": "Gillette_Mut_STK11"}
    )
    out = out.merge(g20, on="patientId", how="left")
    out.to_csv(cache_p, index=False)

    w1_chk = out.dropna(subset=["Gillette_Mut_EGFR", "GDC_Mut_EGFR"])
    print(f"[GDC WES] Sequenced={int(out['GDC_WES_Available'].sum())}/207 | W1={int(out[~out['cptac3_wave'].str.contains('Wave2')]['GDC_WES_Available'].sum())}/99 | W2={int(out[out['cptac3_wave'].str.contains('Wave2')]['GDC_WES_Available'].sum())}/108")
    print(f"[GDC WES] Non-silent counts (All207 / W1 / W2):")
    for g in genes:
        w1_n = int(out[~out["cptac3_wave"].str.contains("Wave2")][f"GDC_Mut_{g}"].sum())
        w2_n = int(out[out["cptac3_wave"].str.contains("Wave2")][f"GDC_Mut_{g}"].sum())
        print(f"  {g:6s}: {w1_n+w2_n:3d} total | W1={w1_n:2d} | W2={w2_n:2d}")
    print(f"[Concordance vs Gillette 2020 Wave-1 (n={len(w1_chk)})] EGFR={int((w1_chk['Gillette_Mut_EGFR']==w1_chk['GDC_Mut_EGFR']).sum())}/{len(w1_chk)} | KRAS={int((w1_chk['Gillette_Mut_KRAS']==w1_chk['GDC_Mut_KRAS']).sum())}/{len(w1_chk)} | STK11={int((w1_chk['Gillette_Mut_STK11']==w1_chk['GDC_Mut_STK11']).sum())}/{len(w1_chk)}")
    return out


def run_all_confounding_and_ph():
    cp207 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv", "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 Pure UNI2-h per-patient predictions",
    ))
    cp110 = pd.read_csv(resolve_input(
        ["results_CPTAC_Proteogenomics/CPTAC_LUAD_110_Proteogenomics_Master.csv", "CPTAC_LUAD_110_Proteogenomics_Master.csv"],
        description="CPTAC-LUAD 110 proteogenomics master table",
    ))
    gdc_mut = fetch_cptac3_207_gdc_wes_mutations(cp207, cp110)

    # Merge official GDC WES mutations + Wave-1 WHO histology into CPTAC-3 207
    cp = cp207.merge(gdc_mut.drop(columns=["cptac3_wave"]), on="patientId", how="left")
    cp["Age_z"] = zscore(cp["Age_num"])
    # For Wave-1, also prepare clean WHO histological subtype dummies (Acinar vs Solid vs Papillary vs Other)
    h_low = cp["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower()
    cp["Hist_Solid"] = (h_low == "solid").astype(float)
    cp["Hist_Papillary"] = (h_low == "papillary").astype(float)
    cp["Hist_OtherNonAcinar"] = (~h_low.isin(["acinar", "solid", "papillary", "nan", ""])).astype(float)
    cp.loc[cp["DOMINANT_HISTOLOGICAL_SUBTYPE"].isna(), ["Hist_Solid", "Hist_Papillary", "Hist_OtherNonAcinar"]] = np.nan

    cp_os = cp[cp["OS_years"] > 0].copy()
    cp_os["CD8_Hi_Bin"] = (cp_os["PureUNI2h_CD8_Effector_CTL"] >= cp_os["PureUNI2h_CD8_Effector_CTL"].median()).astype(float)

    heads_cp = [
        ("ECM-CAF Exclusion", "PureUNI2h_Exclusion_ECM_CAF"),
        ("TIDE Exclusion", "PureUNI2h_TIDE_Exclusion"),
        ("SEF-5 Signature", "PureUNI2h_HIR_CAF_RiskScore"),
        ("Pericyte-Vascular CAF", "PureUNI2h_Grout_MYH11_CAF"),
        ("CD8 Effector CTL (Control)", "PureUNI2h_CD8_Effector_CTL"),
    ]

    cox_rows = []
    ph_rows = []

    def record(cohort, stratum, model_spec, head_lbl, scale_lbl, res, is_core_ph=False):
        if res is None:
            return
        row = {"Cohort": cohort, "Stratum": stratum, "Model_Adjustment": model_spec,
               "Predictor": head_lbl, "HR_Scale": scale_lbl}
        row.update(res)
        cox_rows.append(row)
        if is_core_ph:
            ph_rows.append(row)

    # =========================================================================
    # A. CPTAC-3 EXPANDED (n=205) & WAVE-1 (n=97) CONFOUNDING-ADJUSTED COX
    # =========================================================================
    print("\n=== PART A: CPTAC-3 Expanded (n=205) & Wave-1 (n=97) Mutation + Histology Adjusted Cox ===")
    for h_lbl, h_col in heads_cp:
        d = cp_os.copy()
        d["pred_z"] = zscore(d[h_col])
        d["pred_med"] = (d[h_col] >= d[h_col].median()).astype(float)
        # M1: Stage + Age + Sex (per 1-SD AND median-split!)
        r1 = fit_cox_with_ph(d, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male"])
        record("CPTAC3_Expanded", "Full_n205", "M1: Stage+Age+Sex", h_lbl, "Per 1-SD (continuous Z)", r1, is_core_ph=True)
        r1m = fit_cox_with_ph(d, "OS_years", "OS_event", "pred_med", ["Stage_High", "Age_z", "Male"])
        record("CPTAC3_Expanded", "Full_n205", "M1: Stage+Age+Sex", h_lbl, "Median-Split (High vs Low)", r1m)
        # M2: Stage + Age + Sex + GDC EGFR + GDC KRAS
        r2 = fit_cox_with_ph(d, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"])
        record("CPTAC3_Expanded", "Full_WES_n205", "M2: Stage+Age+Sex+EGFR+KRAS", h_lbl, "Per 1-SD (continuous Z)", r2, is_core_ph=(h_lbl in ["ECM-CAF Exclusion", "TIDE Exclusion", "SEF-5 Signature"]))
        # M3: Stage + Age + Sex + EGFR + KRAS + STK11
        r3 = fit_cox_with_ph(d, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS", "GDC_Mut_STK11"])
        record("CPTAC3_Expanded", "Full_WES_n205", "M3: Stage+Age+Sex+EGFR+KRAS+STK11", h_lbl, "Per 1-SD (continuous Z)", r3)

        # Stage I-II (n=160) M1 & M2
        d_s12 = d[d["Stage_High"] == 0].copy()
        d_s12["pred_z"] = zscore(d_s12[h_col])
        r_s12 = fit_cox_with_ph(d_s12, "OS_years", "OS_event", "pred_z", ["Age_z", "Male"])
        record("CPTAC3_Expanded", "Stage_I_II_n160", "M1: Age+Sex", h_lbl, "Per 1-SD (continuous Z)", r_s12, is_core_ph=(h_lbl == "ECM-CAF Exclusion"))
        r_s12m = fit_cox_with_ph(d_s12, "OS_years", "OS_event", "pred_z", ["Age_z", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"])
        record("CPTAC3_Expanded", "Stage_I_II_n160", "M2: Age+Sex+EGFR+KRAS", h_lbl, "Per 1-SD (continuous Z)", r_s12m)

        # Virtual H&E CD8-High (n=103) & CD8-Low (n=102) M1 & M2
        for st_nm, flag in [("HE_CD8High_n103", 1.0), ("HE_CD8Low_n102", 0.0)]:
            ds = d[d["CD8_Hi_Bin"] == flag].copy()
            ds["pred_z"] = zscore(ds[h_col])
            ds["pred_med"] = (ds[h_col] >= ds[h_col].median()).astype(float)
            rs1 = fit_cox_with_ph(ds, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male"])
            record("CPTAC3_Expanded", st_nm, "M1: Stage+Age+Sex", h_lbl, "Per 1-SD (continuous Z)", rs1, is_core_ph=(h_lbl in ["ECM-CAF Exclusion", "TIDE Exclusion", "SEF-5 Signature"]))
            rs1m = fit_cox_with_ph(ds, "OS_years", "OS_event", "pred_med", ["Stage_High", "Age_z", "Male"])
            record("CPTAC3_Expanded", st_nm, "M1: Stage+Age+Sex", h_lbl, "Median-Split (High vs Low)", rs1m)
            rs2 = fit_cox_with_ph(ds, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"])
            record("CPTAC3_Expanded", st_nm, "M2: Stage+Age+Sex+EGFR+KRAS", h_lbl, "Per 1-SD (continuous Z)", rs2, is_core_ph=(st_nm == "HE_CD8High_n103" and h_lbl == "ECM-CAF Exclusion"))

        # Wave-1 (n=97) with BOTH WHO Dominant Histology + Gillette WES EGFR/KRAS!
        dw1 = d[~d["cptac3_wave"].str.contains("Wave2")].copy()
        dw1["pred_z"] = zscore(dw1[h_col])
        rw1 = fit_cox_with_ph(dw1, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male"])
        record("CPTAC3_Wave1", "Wave1_n97", "W1-M1: Stage+Age+Sex", h_lbl, "Per 1-SD (continuous Z)", rw1)
        rw2 = fit_cox_with_ph(dw1, "OS_years", "OS_event", "pred_z", ["Stage_High", "Age_z", "Male", "Gillette_Mut_EGFR", "Gillette_Mut_KRAS"])
        record("CPTAC3_Wave1", "Wave1_n97", "W1-M2: Stage+Age+Sex+EGFR+KRAS", h_lbl, "Per 1-SD (continuous Z)", rw2)
        rw3 = fit_cox_with_ph(dw1, "OS_years", "OS_event", "pred_z",
                              ["Stage_High", "Age_z", "Male", "Gillette_Mut_EGFR", "Gillette_Mut_KRAS", "Hist_Solid", "Hist_Papillary", "Hist_OtherNonAcinar"])
        record("CPTAC3_Wave1", "Wave1_n97", "W1-M3: Stage+Age+Sex+EGFR+KRAS+Histology", h_lbl, "Per 1-SD (continuous Z)", rw3, is_core_ph=(h_lbl == "ECM-CAF Exclusion"))

        # Wave-1 CD8-High (n=49) with EGFR + KRAS + Histology
        dw1_h = dw1[dw1["PureUNI2h_CD8_Effector_CTL"] >= dw1["PureUNI2h_CD8_Effector_CTL"].median()].copy()
        dw1_h["pred_z"] = zscore(dw1_h[h_col])
        rw1h = fit_cox_with_ph(dw1_h, "OS_years", "OS_event", "pred_z",
                               ["Stage_High", "Age_z", "Male", "Gillette_Mut_EGFR", "Gillette_Mut_KRAS", "Hist_Solid", "Hist_Papillary", "Hist_OtherNonAcinar"])
        record("CPTAC3_Wave1", "Wave1_HE_CD8High_n49", "W1-M3: Stage+Age+Sex+EGFR+KRAS+Histology", h_lbl, "Per 1-SD (continuous Z)", rw1h)

    # =========================================================================
    # B. EGFR-WILDTYPE SUBGROUP REPLICATION & MULTIPLICATIVE INTERACTION (CPTAC-3!)
    # =========================================================================
    print("\n=== PART B: EGFR-Wildtype Subgroup OS & Formal Exclusion x CD8-High Interaction (CPTAC-3) ===")
    int_rows = []
    for sub_lbl, df_sub, eg_mode in [
        ("CPTAC3_Full_All_n205", cp_os, "All_StageAgeSex"),
        ("CPTAC3_Full_All_n205_MutAdj", cp_os, "All_StageAgeSex_EGFR_KRAS"),
        ("CPTAC3_Full_EGFR_WT_Only", cp_os[cp_os["GDC_Mut_EGFR"] == 0].copy(), "EGFR_WT_StageAgeSex"),
        ("CPTAC3_Full_EGFR_WT_KRASAdj", cp_os[cp_os["GDC_Mut_EGFR"] == 0].copy(), "EGFR_WT_StageAgeSex_KRAS"),
        ("CPTAC3_Wave1_EGFR_WT_Only", cp_os[(~cp_os["cptac3_wave"].str.contains("Wave2")) & (cp_os["Gillette_Mut_EGFR"] == 0)].copy(), "W1_EGFR_WT_StageAgeSex_Hist"),
    ]:
        # Recompute subgroup CD8-High median split cleanly inside each cohort/subgroup
        ds = df_sub.copy()
        ds["CD8_Hi_Sub"] = (ds["PureUNI2h_CD8_Effector_CTL"] >= ds["PureUNI2h_CD8_Effector_CTL"].median()).astype(float)
        if eg_mode == "All_StageAgeSex":
            base_c = ["Stage_High", "Age_z", "Male"]
        elif eg_mode == "All_StageAgeSex_EGFR_KRAS":
            base_c = ["Stage_High", "Age_z", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"]
        elif eg_mode == "EGFR_WT_StageAgeSex":
            base_c = ["Stage_High", "Age_z", "Male"]
        elif eg_mode == "EGFR_WT_StageAgeSex_KRAS":
            base_c = ["Stage_High", "Age_z", "Male", "GDC_Mut_KRAS"]
        else:
            base_c = ["Stage_High", "Age_z", "Male", "Gillette_Mut_KRAS", "Hist_Solid", "Hist_Papillary", "Hist_OtherNonAcinar"]

        for h_lbl, h_col in heads_cp[:3]:
            ds["x_z"] = zscore(ds[h_col])
            ds["Int_Term"] = ds["x_z"] * ds["CD8_Hi_Sub"]
            r_int = fit_cox_with_ph(ds, "OS_years", "OS_event", "Int_Term", ["x_z", "CD8_Hi_Sub"] + base_c)
            # Also stratified CD8-High & CD8-Low inside this EGFR-WT subset!
            dh = ds[ds["CD8_Hi_Sub"] == 1].copy(); dh["x_z"] = zscore(dh[h_col])
            dl = ds[ds["CD8_Hi_Sub"] == 0].copy(); dl["x_z"] = zscore(dl[h_col])
            r_h = fit_cox_with_ph(dh, "OS_years", "OS_event", "x_z", base_c)
            r_l = fit_cox_with_ph(dl, "OS_years", "OS_event", "x_z", base_c)
            if r_int is not None:
                int_rows.append({
                    "Cohort_Subset": sub_lbl, "Adjustment": eg_mode, "Exclusion_Head": h_lbl,
                    "HR_Scale": "Per 1-SD x Binary CD8-High",
                    "N_Total": r_int["N"], "Deaths_Total": r_int["Events"],
                    "Interaction_HR": r_int["HR"], "Int_CI_Lo": r_int["CI_Lo"], "Int_CI_Hi": r_int["CI_Hi"],
                    "Interaction_P": r_int["Cox_P"], "Int_PH_Global_P": r_int["PH_Global_P"],
                    "CD8High_N": r_h["N"] if r_h else np.nan, "CD8High_Deaths": r_h["Events"] if r_h else np.nan,
                    "CD8High_AdjHR": r_h["HR"] if r_h else np.nan, "CD8High_P": r_h["Cox_P"] if r_h else np.nan,
                    "CD8Low_N": r_l["N"] if r_l else np.nan, "CD8Low_Deaths": r_l["Events"] if r_l else np.nan,
                    "CD8Low_AdjHR": r_l["HR"] if r_l else np.nan, "CD8Low_P": r_l["Cox_P"] if r_l else np.nan,
                })
                if sub_lbl in ("CPTAC3_Full_All_n205", "CPTAC3_Full_All_n205_MutAdj", "CPTAC3_Full_EGFR_WT_Only") and h_lbl in ("ECM-CAF Exclusion", "SEF-5 Signature"):
                    record("CPTAC3_Interaction", sub_lbl, eg_mode, f"{h_lbl} x CD8-High", "Per 1-SD x Binary CD8-High", r_int, is_core_ph=True)

    df_int = pd.DataFrame(int_rows)
    df_int.to_csv(OUT_DIR / "03b_CPTAC3_EGFR_WT_and_MutAdj_Interaction_Audit.csv", index=False)
    print(df_int[["Cohort_Subset", "Exclusion_Head", "N_Total", "Deaths_Total", "Interaction_HR", "Interaction_P", "CD8High_AdjHR", "CD8High_P", "CD8Low_AdjHR", "CD8Low_P"]].to_string(index=False))

    # =========================================================================
    # C. TCGA-LUAD STRICT OOF (n=432 OS / n=400 DSS) MUTATION + HISTOLOGY + THERAPY COX
    # =========================================================================
    print("\n=== PART C: TCGA-LUAD Strict OOF OS (n=432) & DSS (n=400) Mutation + Histology + Therapy Adjusted Cox ===")
    tc_oof = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv", "TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv"],
        description="TCGA Pure UNI2-h 5-fold CV OOF predictions",
    ))
    tc_full = pd.read_csv(resolve_input(
        ["results_HE_Pathomics_Full/TCGA_Full_HE_Discovery_Master.csv", "TCGA_Full_HE_Discovery_Master.csv"],
        description="TCGA full H&E discovery master table",
    ))
    tc_cm = pd.read_csv(resolve_input(
        ["gse131907_tcga_luad_raw/TCGA_LUAD_clinicalMatrix.tsv", "TCGA_LUAD_clinicalMatrix.tsv"],
        description="UCSC Xena TCGA-LUAD clinicalMatrix.tsv",
    ), sep="\t")
    tc_cm["patientId"] = tc_cm["sampleID"].astype(str).str[:12]
    # Primary tumor rows (-01) preferred per patient
    tc_cm["is_01"] = tc_cm["sampleID"].astype(str).str.endswith("-01").astype(int)
    tc_cm = tc_cm.sort_values("is_01", ascending=False).drop_duplicates("patientId")

    tc = tc_oof.merge(tc_full[["patientId", "Mut_KRAS", "Mut_STK11", "Mut_TP53", "Mut_KEAP1"]], on="patientId", how="left")
    tc = tc.merge(tc_cm[["patientId", "histological_type", "targeted_molecular_therapy", "radiation_therapy", "tobacco_smoking_history"]], on="patientId", how="left")
    tc["Age_z"] = zscore(tc["Age"])
    ht = tc["histological_type"].astype(str).str.lower()
    tc["Hist_Mixed"] = ht.str.contains("mixed").astype(float)
    tc["Hist_Papillary"] = ht.str.contains("papillary").astype(float)
    tc["Hist_AcinarLepidic"] = (ht.str.contains("acinar") | ht.str.contains("bronchioloalveolar")).astype(float)
    tc["Hist_MucinousOther"] = (ht.str.contains("mucinous") | ht.str.contains("solid") | ht.str.contains("clear") | ht.str.contains("signet")).astype(float)
    tc.loc[tc["histological_type"].isna(), ["Hist_Mixed", "Hist_Papillary", "Hist_AcinarLepidic", "Hist_MucinousOther"]] = np.nan

    tc["Targeted_Tx"] = tc["targeted_molecular_therapy"].astype(str).str.upper().map({"YES": 1.0, "NO": 0.0})
    tc["Radiation_Tx"] = tc["radiation_therapy"].astype(str).str.upper().map({"YES": 1.0, "NO": 0.0})

    tc_heads = [
        ("TIDE Exclusion", "OOF_PureUNI2h_TIDE_Exclusion"),
        ("SEF-5 Signature", "OOF_PureUNI2h_HIR_CAF_RiskScore"),
        ("ECM-CAF Exclusion", "OOF_PureUNI2h_Exclusion_ECM_CAF"),
        ("Pericyte-Vascular CAF", "OOF_PureUNI2h_Grout_MYH11_CAF"),
        ("CD8 Effector CTL (Control)", "OOF_PureUNI2h_CD8_Effector_CTL"),
        ("Mut_EGFR Prob", "OOF_PureUNI2h_Prob_Mut_EGFR"),
    ]
    for ep_lbl, dur_c, ev_c in [("OS", "OS.time", "OS"), ("DSS", "DSS.time", "DSS")]:
        d_ep = tc[tc[dur_c] > 0].copy()
        d_ep["t_yr"] = d_ep[dur_c] / 365.25
        for h_lbl, h_col in tc_heads:
            d_ep["pred_z"] = zscore(d_ep[h_col])
            d_ep["pred_med"] = (d_ep[h_col] >= d_ep[h_col].median()).astype(float)
            # T-M1: Stage+Age+Sex
            rt1 = fit_cox_with_ph(d_ep, "t_yr", ev_c, "pred_z", ["Stage_High", "Age_z", "Male"])
            record(f"TCGA_OOF_{ep_lbl}", "All", "T-M1: Stage+Age+Sex", h_lbl, "Per 1-SD (continuous Z)", rt1, is_core_ph=(h_lbl in ["TIDE Exclusion", "SEF-5 Signature", "Mut_EGFR Prob", "CD8 Effector CTL (Control)"]))
            rt1m = fit_cox_with_ph(d_ep, "t_yr", ev_c, "pred_med", ["Stage_High", "Age_z", "Male"])
            record(f"TCGA_OOF_{ep_lbl}", "All", "T-M1: Stage+Age+Sex", h_lbl, "Median-Split (High vs Low)", rt1m)
            # T-M2: + EGFR + KRAS
            rt2 = fit_cox_with_ph(d_ep, "t_yr", ev_c, "pred_z", ["Stage_High", "Age_z", "Male", "Mut_EGFR", "Mut_KRAS"])
            record(f"TCGA_OOF_{ep_lbl}", "All_Mut", "T-M2: Stage+Age+Sex+EGFR+KRAS", h_lbl, "Per 1-SD (continuous Z)", rt2)
            # T-M3: + EGFR + KRAS + Histological Subtype
            rt3 = fit_cox_with_ph(d_ep, "t_yr", ev_c, "pred_z",
                                  ["Stage_High", "Age_z", "Male", "Mut_EGFR", "Mut_KRAS", "Hist_Mixed", "Hist_Papillary", "Hist_AcinarLepidic", "Hist_MucinousOther"])
            record(f"TCGA_OOF_{ep_lbl}", "All_Mut_Hist", "T-M3: Stage+Age+Sex+EGFR+KRAS+Histology", h_lbl, "Per 1-SD (continuous Z)", rt3, is_core_ph=(ep_lbl == "OS" and h_lbl in ["TIDE Exclusion", "SEF-5 Signature"]))
            # T-M4: + Targeted_Tx + Radiation_Tx
            rt4 = fit_cox_with_ph(d_ep, "t_yr", ev_c, "pred_z",
                                  ["Stage_High", "Age_z", "Male", "Mut_EGFR", "Mut_KRAS", "Hist_Mixed", "Hist_Papillary", "Hist_AcinarLepidic", "Hist_MucinousOther", "Targeted_Tx", "Radiation_Tx"])
            record(f"TCGA_OOF_{ep_lbl}", "All_Mut_Hist_Tx", "T-M4: Stage+Age+Sex+EGFR+KRAS+Hist+Therapy", h_lbl, "Per 1-SD (continuous Z)", rt4)
            # T-M5: TCGA EGFR-WT Only
            d_wt = d_ep[d_ep["Mut_EGFR"] == 0].copy()
            d_wt["pred_z"] = zscore(d_wt[h_col])
            rt5 = fit_cox_with_ph(d_wt, "t_yr", ev_c, "pred_z", ["Stage_High", "Age_z", "Male", "Mut_KRAS", "Hist_Mixed", "Hist_Papillary", "Hist_AcinarLepidic", "Hist_MucinousOther"])
            record(f"TCGA_OOF_{ep_lbl}", "EGFR_WT_Only", "T-M5: Stage+Age+Sex+KRAS+Histology (EGFR-WT)", h_lbl, "Per 1-SD (continuous Z)", rt5)

    # =========================================================================
    # D. SORIN IMC DISCOVERY (n=413 & CD8-HIGH n=208) SCHOENFELD PH AUDIT
    # =========================================================================
    print("\n=== PART D: Sorin IMC Discovery (n=413 & CD8-High n=208) Schoenfeld PH Assumption Audit ===")
    d416 = pd.read_csv(resolve_input(
        ["results_Sorin_IMC_416/Sorin2023_Discovery416_Spatial_Master.csv", "Sorin2023_Discovery416_Spatial_Master.csv"],
        description="Sorin 2023 IMC Discovery 416 spatial master",
    ))
    d416["CN13"] = d416["CN1_NONE_NONE"] + d416["CN3_Endothelialcell_Endothelialcell"]
    d416["CN_TLS_Combo"] = zscore(d416["CN13"]) - zscore(d416["Boundary30um_Bcell_Pct"])
    cov_s = ["Stage_III_IV", "Age_ge75", "Female", "NonSmoker", "Pat_Papillary", "Pat_Acinar", "Pat_Micropapillary", "Pat_Solid", "Dens_Tc_z"]
    d416["Dens_Tc_z"] = zscore(d416["Dens_Tc"])
    cd8_s = d416[d416["Dens_Tc"] >= d416["Dens_Tc"].median()].copy()
    cd8_s["Dens_Tc_z"] = zscore(cd8_s["Dens_Tc"])

    for st_nm, df_s, feats in [
        ("Discovery_Full_n413", d416, [("M2-MAC/CD8 Ratio", "AltMAC_to_CD8_Ratio"), ("CD31+ Endoth/CD8 Ratio", "Endoth_to_CD8_Ratio"), ("Stroma/CD8 Ratio", "Stroma_to_CD8_Ratio"), ("0-30um Margin B-TLS", "Boundary30um_Bcell_Pct"), ("Total CD8 Density", "Dens_Tc")]),
        ("Discovery_CD8High_n208", cd8_s, [("Fibrotic Stroma CN1", "CN1_NONE_NONE"), ("Vascular Niche CN3", "CN3_Endothelialcell_Endothelialcell"), ("CN1+CN3 Combined", "CN13"), ("0-30um Margin B-TLS", "Boundary30um_Bcell_Pct"), ("CN1+CN3 minus Margin B-TLS", "CN_TLS_Combo"), ("Total CD8 Density", "Dens_Tc")]),
    ]:
        for lbl, fcol in feats:
            ds = df_s.copy()
            ds["x_z"] = zscore(ds[fcol])
            use_c = [c for c in cov_s if not (fcol == "Dens_Tc" and c == "Dens_Tc_z")]
            rs = fit_cox_with_ph(ds, "OS_years", "Death", "x_z", use_c)
            record("Sorin_IMC_Discovery", st_nm, "Stage+Age+Sex+Smok+5Hist+CD8", lbl, "Per 1-SD (continuous Z)", rs, is_core_ph=True)

    df_cox = pd.DataFrame(cox_rows)
    df_ph = pd.DataFrame(ph_rows)
    df_cox.to_csv(OUT_DIR / "03c_Multivariable_Mutation_Histology_Therapy_Cox_All.csv", index=False)
    df_ph.to_csv(OUT_DIR / "03d_All_Core_Cox_Schoenfeld_PH_Tests.csv", index=False)

    print("\n--- Summary: CPTAC-3 & TCGA Confounding-Adjusted ECM-CAF / TIDE / SEF-5 ---")
    key_m = df_cox[(df_cox["HR_Scale"] == "Per 1-SD (continuous Z)") & (df_cox["Predictor"].isin(["ECM-CAF Exclusion", "TIDE Exclusion", "SEF-5 Signature"])) & (df_cox["Cohort"].isin(["CPTAC3_Expanded", "CPTAC3_Wave1", "TCGA_OOF_OS", "TCGA_OOF_DSS"]))]
    print(key_m[["Cohort", "Stratum", "Model_Adjustment", "Predictor", "N", "Events", "HR", "CI_Lo", "CI_Hi", "Cox_P", "PH_Global_P"]].to_string(index=False))

    print("\n--- Summary: Schoenfeld PH Assumption Violations (PH_Global_P < 0.05) ---")
    viol = df_ph[df_ph["PH_Global_P"] < 0.05]
    print(f"Core Cox models tested: {len(df_ph)} | PH Global P >= 0.05: {int((df_ph['PH_Global_P'] >= 0.05).sum())} | PH Global P < 0.05: {len(viol)}")
    if len(viol):
        print(viol[["Cohort", "Stratum", "Model_Adjustment", "Predictor", "HR", "Cox_P", "PH_Pred_P", "PH_Global_P"]].to_string(index=False))


if __name__ == "__main__":
    run_all_confounding_and_ph()
    print(f"\n[DONE 02] Saved all Task 3 confounding Cox, EGFR-WT, and Schoenfeld PH tables to: {OUT_DIR}")
