#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_tripod_ai_calibration_dca_and_seed_script.py
===============================================
Revision Analysis Task 4 (TRIPOD+AI Calibration & Decision Curve Analysis):
  1. Blind EGFR Prediction Calibration (CITL intercept, Calibration Slope, Brier Score,
     Scaled Brier / Skill Score, ECE, Spiegelhalter z-test, 5-quantile bins) &
     Decision Curve Analysis (DCA, pt=0.05..0.70) across:
       - TCGA Strict OOF (n=457, reference)
       - CPTAC Wave-1 Blind (n=99, Gillette 2020 truth; raw + zero-leakage TCGA-Platt)
       - CPTAC Wave-2 Blind Unseen (GDC WES truth, if available from Script 02)
       - CPTAC-3 Full Blind (all WES-sequenced slides)
  2. CPTAC-3 Expanded OS (n=205, 55 deaths) & Virtual H&E CD8-High (n=103, 33 deaths)
     10-fold cross-validated Time-Dependent Survival Calibration (1-yr, 2-yr, 3-yr OS:
     IPCW Brier Score, Brier Skill Score, Risk-Tertile Observed KM vs Predicted Survival,
     Calibration Slope) & Vickers Survival Decision Curve Analysis (2-yr & 3-yr DCA)
     comparing Clinical Base (Stage+Age+Sex) vs + Pure UNI2-h ECM-CAF / TIDE / SEF-5.
"""

import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")


def zscore(s):
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)


def boot_auc_ci(y, p, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y, int), np.asarray(p, float)
    base = float(roc_auc_score(y, p))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi)


def eval_binary_calibration(y, p, label, n_bins=5):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    lp = logit(p)
    auc, a_lo, a_hi = boot_auc_ci(y, p)
    brier = float(brier_score_loss(y, p))
    prev = float(y.mean())
    null_brier = prev * (1.0 - prev)
    bss = 1.0 - brier / (null_brier + 1e-12)

    # Van Calster Calibration-in-the-Large (Intercept with slope fixed = 1)
    citl_mod = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    citl = float(citl_mod.params[0])
    citl_se = float(citl_mod.bse[0])

    # Calibration Slope (free intercept + slope on logit(p))
    slp_mod = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    cal_int = float(slp_mod.params[0])
    cal_slope = float(slp_mod.params[1])
    cal_slope_se = float(slp_mod.bse[1])

    # Spiegelhalter z-test for Brier calibration
    num = np.sum((y - p) * (1.0 - 2.0 * p))
    den = np.sqrt(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p)) + 1e-12)
    sp_z = float(num / den)
    sp_p = float(2.0 * stats.norm.sf(abs(sp_z)))

    # Equal-frequency quantile bins & ECE
    q_edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bin_idx = np.clip(np.digitize(p, q_edges[1:-1], right=True), 0, len(q_edges) - 2)
    bin_rows = []
    ece = 0.0
    for b in range(len(q_edges) - 1):
        m = bin_idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        mp = float(p[m].mean())
        obs = float(y[m].mean())
        ev = int(y[m].sum())
        # Wilson 95% CI for observed rate
        z = 1.96
        denom = 1 + z**2 / nb
        ctr = (obs + z**2 / (2 * nb)) / denom
        hw = (z * np.sqrt((obs * (1 - obs) + z**2 / (4 * nb)) / nb)) / denom
        ece += (nb / len(y)) * abs(obs - mp)
        bin_rows.append({
            "Cohort_Model": label, "Bin": b + 1, "N_Bin": nb, "Events_Bin": ev,
            "Mean_Pred_Prob": round(mp, 4), "Observed_Rate": round(obs, 4),
            "Obs_Wilson_CI_Lo": round(max(0.0, ctr - hw), 4),
            "Obs_Wilson_CI_Hi": round(min(1.0, ctr + hw), 4),
        })

    summary = {
        "Cohort_Model": label, "N": int(len(y)), "Events": int(y.sum()),
        "Prevalence": round(prev, 4), "Mean_Predicted_Prob": round(float(p.mean()), 4),
        "AUC": round(auc, 4), "AUC_CI_Lo": round(a_lo, 4), "AUC_CI_Hi": round(a_hi, 4),
        "Brier_Score": round(brier, 4), "Null_Brier": round(null_brier, 4),
        "Brier_Skill_Score": round(bss, 4), "ECE_5Bin": round(float(ece), 4),
        "CITL_Intercept": round(citl, 4), "CITL_SE": round(citl_se, 4),
        "Cal_Slope": round(cal_slope, 4), "Cal_Slope_SE": round(cal_slope_se, 4),
        "Spiegelhalter_z": round(sp_z, 3), "Spiegelhalter_P": sp_p,
    }
    return summary, bin_rows


def compute_binary_dca(y, p, label, thresholds=np.round(np.arange(0.05, 0.701, 0.025), 3)):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = int((pred_pos & (y == 1)).sum())
        fp = int((pred_pos & (y == 0)).sum())
        nb_mod = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        nb_none = 0.0
        nia_100 = (nb_mod - nb_all) / w * 100.0
        rows.append({
            "Cohort_Model": label, "Threshold_pt": float(pt),
            "TP": tp, "FP": fp, "Frac_Flagged": round(float(pred_pos.mean()), 4),
            "NB_Model": round(float(nb_mod), 5),
            "NB_TreatAll": round(float(nb_all), 5),
            "NB_TreatNone": round(float(nb_none), 5),
            "Delta_NB_vs_BestRef": round(float(nb_mod - max(nb_all, nb_none)), 5),
            "Net_Interventions_Avoided_per100": round(float(nia_100), 2),
        })
    return rows


def ipcw_brier_at_t0(t, e, surv_pred, t0):
    """Exact Inverse Probability of Censoring Weighted (IPCW) Brier score at horizon t0."""
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    s_hat = np.clip(np.asarray(surv_pred, float), 1e-5, 1.0 - 1e-5)

    # Fit KM for censoring distribution G(t) = P(C > t)
    km_c = KaplanMeierFitter().fit(t, event_observed=(1 - e))
    g_t0 = max(float(km_c.predict(t0)), 1e-4)

    # Evaluate weights
    weights = np.zeros(len(t), dtype=float)
    y_t0 = np.zeros(len(t), dtype=float)  # 1 if alive at t0, 0 if died by t0
    for i in range(len(t)):
        if t[i] <= t0 and e[i] == 1:
            g_ti = max(float(km_c.predict(max(t[i] - 1e-6, 0.0))), 1e-4)
            weights[i] = 1.0 / g_ti
            y_t0[i] = 0.0
        elif t[i] > t0:
            weights[i] = 1.0 / g_t0
            y_t0[i] = 1.0
        else:
            # Censored before t0 -> weight 0
            weights[i] = 0.0
            y_t0[i] = 0.0
    brier = float(np.mean(weights * ((y_t0 - s_hat) ** 2)))
    return brier


def km_risk_at_t0(t, e, t0):
    if len(t) == 0:
        return np.nan
    km = KaplanMeierFitter().fit(t, event_observed=e)
    return 1.0 - float(km.predict(t0))


def run_egfr_calibration_and_dca():
    print("\n=== TASK 4A: Blind EGFR Calibration, Brier Score & Decision Curve Analysis ===")
    tc_oof = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv", "TCGA_PureUNI2h_OOF_Predictions_PerPatient.csv"],
        description="TCGA Pure UNI2-h 5-fold CV OOF predictions",
    ))
    cp207 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv", "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 Pure UNI2-h per-patient predictions",
    ))
    gdc_mut_p = resolve_input(
        ["revision_workspace/02_new_analyses/03a_CPTAC3_207_Official_GDC_WES_Mutations.csv", "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv"],
        description="CPTAC-3 207 official GDC & Gillette WES mutations",
        required=False,
        prefer_output_subdir="02_new_analyses",
    )
    w1_p = resolve_input(
        ["results_GPU40x_MIL/CPTAC_GPU40x_Blind_Predictions_PerPatient.csv", "CPTAC_GPU40x_Blind_Predictions_PerPatient.csv"],
        description="CPTAC Wave-1 blind predictions",
        required=False,
    )
    if w1_p is not None:
        w1 = pd.read_csv(w1_p)
    else:
        if gdc_mut_p is None:
            raise FileNotFoundError("Need either CPTAC_GPU40x_Blind_Predictions_PerPatient.csv or 03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")
        gm_w1 = pd.read_csv(gdc_mut_p)[["patientId", "Gillette_Mut_EGFR"]]
        w1 = cp207[cp207["cptac3_wave"] == "Wave1_Discovery99_MS"].merge(gm_w1, on="patientId", how="left")
        w1 = w1.rename(columns={"Gillette_Mut_EGFR": "Mut_EGFR"})

    # Fit zero-leakage Platt recalibrator STRICTLY on TCGA OOF (n=457)
    tc_eg = tc_oof[["Mut_EGFR", "OOF_PureUNI2h_Prob_Mut_EGFR"]].dropna()
    tc_lp = logit(np.clip(tc_eg["OOF_PureUNI2h_Prob_Mut_EGFR"].values, 1e-5, 1 - 1e-5))
    platt_tc = sm.GLM(tc_eg["Mut_EGFR"].astype(float).values, sm.add_constant(tc_lp), family=sm.families.Binomial()).fit()
    a_pl, b_pl = float(platt_tc.params[0]), float(platt_tc.params[1])
    print(f"  [TCGA OOF Platt Recalibrator (zero CPTAC label access)] intercept={a_pl:.4f}, slope={b_pl:.4f}")

    def apply_tcga_platt(p_raw):
        return expit(a_pl + b_pl * logit(np.clip(p_raw, 1e-5, 1 - 1e-5)))

    cal_summaries, cal_bins, dca_all = [], [], []

    # 1. TCGA Strict OOF (reference)
    s, b = eval_binary_calibration(tc_eg["Mut_EGFR"], tc_eg["OOF_PureUNI2h_Prob_Mut_EGFR"], "TCGA_OOF_Raw_n457")
    cal_summaries.append(s); cal_bins.extend(b)

    # 2. CPTAC Wave-1 Blind (Gillette 2020 truth, n=99) — Raw & Zero-Leakage TCGA-Platt
    w1_eg = w1[["Mut_EGFR", "PureUNI2h_Prob_Mut_EGFR"]].dropna()
    s, b = eval_binary_calibration(w1_eg["Mut_EGFR"], w1_eg["PureUNI2h_Prob_Mut_EGFR"], "CPTAC_Wave1_Blind_Raw_n99")
    cal_summaries.append(s); cal_bins.extend(b)
    dca_all.extend(compute_binary_dca(w1_eg["Mut_EGFR"], w1_eg["PureUNI2h_Prob_Mut_EGFR"], "CPTAC_Wave1_Blind_Raw_n99"))

    p_w1_pl = apply_tcga_platt(w1_eg["PureUNI2h_Prob_Mut_EGFR"].values)
    s, b = eval_binary_calibration(w1_eg["Mut_EGFR"], p_w1_pl, "CPTAC_Wave1_Blind_TCGAPlatt_n99")
    cal_summaries.append(s); cal_bins.extend(b)
    dca_all.extend(compute_binary_dca(w1_eg["Mut_EGFR"], p_w1_pl, "CPTAC_Wave1_Blind_TCGAPlatt_n99"))

    # 3. Evaluate unseen Wave-2 & Full CPTAC-3 using GDC WES table
    if gdc_mut_p is not None and gdc_mut_p.exists():
        gm = pd.read_csv(gdc_mut_p)
        cp_eg = cp207.merge(gm[["patientId", "GDC_WES_Available", "GDC_Mut_EGFR"]], on="patientId", how="left")
        w2_eg = cp_eg[(cp_eg["cptac3_wave"].str.contains("Wave2")) & (cp_eg["GDC_Mut_EGFR"].notna())].copy()
        full_eg = cp_eg[cp_eg["GDC_Mut_EGFR"].notna()].copy()
        if len(w2_eg) >= 30:
            s, b = eval_binary_calibration(w2_eg["GDC_Mut_EGFR"], w2_eg["PureUNI2h_Prob_Mut_EGFR"], f"CPTAC_Wave2_Unseen_Raw_n{len(w2_eg)}")
            cal_summaries.append(s); cal_bins.extend(b)
            dca_all.extend(compute_binary_dca(w2_eg["GDC_Mut_EGFR"], w2_eg["PureUNI2h_Prob_Mut_EGFR"], f"CPTAC_Wave2_Unseen_Raw_n{len(w2_eg)}"))
            s, b = eval_binary_calibration(full_eg["GDC_Mut_EGFR"], full_eg["PureUNI2h_Prob_Mut_EGFR"], f"CPTAC3_Full_Blind_Raw_n{len(full_eg)}")
            cal_summaries.append(s); cal_bins.extend(b)
            dca_all.extend(compute_binary_dca(full_eg["GDC_Mut_EGFR"], full_eg["PureUNI2h_Prob_Mut_EGFR"], f"CPTAC3_Full_Blind_Raw_n{len(full_eg)}"))

    df_cal = pd.DataFrame(cal_summaries)
    df_bins = pd.DataFrame(cal_bins)
    df_dca = pd.DataFrame(dca_all)
    df_cal.to_csv(OUT_DIR / "04a_EGFR_Calibration_Summary.csv", index=False)
    df_bins.to_csv(OUT_DIR / "04a_EGFR_Calibration_Bins.csv", index=False)
    df_dca.to_csv(OUT_DIR / "04b_EGFR_Decision_Curve_Analysis.csv", index=False)
    print(df_cal[["Cohort_Model", "N", "Events", "Prevalence", "Mean_Predicted_Prob", "AUC", "Brier_Score", "Brier_Skill_Score", "ECE_5Bin", "CITL_Intercept", "Cal_Slope", "Spiegelhalter_P"]].to_string(index=False))
    # Print key DCA thresholds (0.15, 0.25, 0.35, 0.45, 0.55)
    print("\n  [EGFR DCA Key Thresholds — CPTAC Wave-1 Raw (n=99)]:")
    sub_d = df_dca[(df_dca["Cohort_Model"] == "CPTAC_Wave1_Blind_Raw_n99") & (df_dca["Threshold_pt"].isin([0.15, 0.25, 0.35, 0.45, 0.55]))]
    print(sub_d[["Threshold_pt", "NB_Model", "NB_TreatAll", "NB_TreatNone", "Delta_NB_vs_BestRef", "Net_Interventions_Avoided_per100"]].to_string(index=False))


def run_os_calibration_and_dca():
    print("\n=== TASK 4B: CPTAC-3 Expanded OS (n=205) & CD8-High (n=103) Time-Dependent Calibration, IPCW Brier & Survival DCA ===")
    cp207 = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv", "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 Pure UNI2-h per-patient predictions",
    ))
    os_d = cp207[cp207["OS_years"] > 0].copy().reset_index(drop=True)
    os_d["Age_z"] = zscore(os_d["Age_num"])
    os_d["ECM_z"] = zscore(os_d["PureUNI2h_Exclusion_ECM_CAF"])
    os_d["TIDE_z"] = zscore(os_d["PureUNI2h_TIDE_Exclusion"])
    os_d["SEF5_z"] = zscore(os_d["PureUNI2h_HIR_CAF_RiskScore"])
    os_d["CD8_Hi"] = (os_d["PureUNI2h_CD8_Effector_CTL"] >= os_d["PureUNI2h_CD8_Effector_CTL"].median()).astype(int)

    horizons = [1.0, 2.0, 3.0]
    cal_rows, bin_rows, dca_rows = [], [], []

    for st_nm, df_s in [("CPTAC3_Full_n205", os_d), ("CPTAC3_HE_CD8High_n103", os_d[os_d["CD8_Hi"] == 1].copy().reset_index(drop=True))]:
        df_s = df_s[["OS_years", "OS_event", "Stage_High", "Age_z", "Male", "ECM_z", "TIDE_z", "SEF5_z"]].dropna().reset_index(drop=True)
        # Re-standardize continuous predictors inside stratum
        for c in ["Age_z", "ECM_z", "TIDE_z", "SEF5_z"]:
            df_s[c] = zscore(df_s[c])

        models = {
            "Clinical_Base (Stage+Age+Sex)": ["Stage_High", "Age_z", "Male"],
            "Clinical + PureUNI2h ECM-CAF": ["Stage_High", "Age_z", "Male", "ECM_z"],
            "Clinical + PureUNI2h TIDE": ["Stage_High", "Age_z", "Male", "TIDE_z"],
            "Clinical + PureUNI2h SEF-5": ["Stage_High", "Age_z", "Male", "SEF5_z"],
        }

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        oof_surv = {m: {h: np.zeros(len(df_s)) for h in horizons} for m in models}
        oof_lp = {m: np.zeros(len(df_s)) for m in models}

        for tr_i, va_i in skf.split(df_s, df_s["OS_event"].astype(int)):
            dtr, dva = df_s.iloc[tr_i], df_s.iloc[va_i]
            for m_nm, cols in models.items():
                cph = CoxPHFitter(penalizer=0.01).fit(dtr[["OS_years", "OS_event"] + cols], duration_col="OS_years", event_col="OS_event")
                oof_lp[m_nm][va_i] = cph.predict_log_partial_hazard(dva[cols]).values
                sf = cph.predict_survival_function(dva[cols], times=horizons)
                for h in horizons:
                    oof_surv[m_nm][h][va_i] = sf.loc[h].values

        # Evaluate KM null Brier & each model's IPCW Brier, OOF C-index, Calibration Slope & Tertile Calibration
        km_all = KaplanMeierFitter().fit(df_s["OS_years"], df_s["OS_event"])
        base_briers = {}
        for m_nm in models:
            # OOF C-index (lifelines concordance_index via simple Cox on oof_lp)
            c_df = pd.DataFrame({"t": df_s["OS_years"], "e": df_s["OS_event"], "lp": oof_lp[m_nm]})
            c_fit = CoxPHFitter().fit(c_df, duration_col="t", event_col="e")
            oof_c = float(c_fit.concordance_index_)
            cal_slope = float(c_fit.params_["lp"])
            cal_slope_se = float(c_fit.standard_errors_["lp"])

            for h in horizons:
                s_hat = oof_surv[m_nm][h]
                r_hat = 1.0 - s_hat
                null_s = np.full(len(df_s), float(km_all.predict(h)))
                b_null = ipcw_brier_at_t0(df_s["OS_years"], df_s["OS_event"], null_s, h)
                b_mod = ipcw_brier_at_t0(df_s["OS_years"], df_s["OS_event"], s_hat, h)
                if m_nm.startswith("Clinical_Base"):
                    base_briers[h] = b_mod
                bss_null = 1.0 - b_mod / (b_null + 1e-12)
                delta_brier = b_mod - base_briers[h]
                obs_tot_risk = 1.0 - float(km_all.predict(h))
                cal_rows.append({
                    "Stratum": st_nm, "Model": m_nm, "Horizon_Years": h,
                    "N": len(df_s), "Deaths": int(df_s["OS_event"].sum()),
                    "OOF_C_index": round(oof_c, 4),
                    "OOF_Cal_Slope": round(cal_slope, 4), "OOF_Cal_Slope_SE": round(cal_slope_se, 4),
                    "KM_Observed_Risk": round(obs_tot_risk, 4),
                    "Mean_Predicted_Risk": round(float(r_hat.mean()), 4),
                    "IPCW_Brier_Model": round(b_mod, 4), "IPCW_Brier_NullKM": round(b_null, 4),
                    "Brier_Skill_vs_Null": round(bss_null, 4),
                    "Delta_Brier_vs_ClinBase": round(delta_brier, 4),
                })

                # Risk-tertile calibration bins at 2-yr & 3-yr
                if h in (2.0, 3.0):
                    q_b = pd.qcut(r_hat, q=3, labels=["T1_Low", "T2_Mid", "T3_High"], duplicates="drop")
                    for grp_lbl in q_b.unique():
                        mm = (q_b == grp_lbl)
                        km_g = KaplanMeierFitter().fit(df_s.loc[mm, "OS_years"], df_s.loc[mm, "OS_event"])
                        obs_r = 1.0 - float(km_g.predict(h))
                        bin_rows.append({
                            "Stratum": st_nm, "Model": m_nm, "Horizon_Years": h, "Risk_Tertile": str(grp_lbl),
                            "N_Bin": int(mm.sum()), "Deaths_Bin": int(df_s.loc[mm, "OS_event"].sum()),
                            "Mean_Pred_Risk": round(float(r_hat[mm].mean()), 4),
                            "Observed_KM_Risk": round(obs_r, 4),
                            "Abs_Cal_Error": round(abs(obs_r - float(r_hat[mm].mean())), 4),
                        })

                # Vickers Survival Decision Curve Analysis (DCA) at 2-yr & 3-yr
                if h in (2.0, 3.0):
                    p_all_event = 1.0 - float(km_all.predict(h))
                    for pt in np.round(np.arange(0.05, 0.551, 0.025), 3):
                        w = pt / (1.0 - pt)
                        nb_all = p_all_event - (1.0 - p_all_event) * w
                        flag = r_hat >= pt
                        frac_flag = float(flag.mean())
                        if flag.sum() >= 5:
                            p_ev_flag = km_risk_at_t0(df_s.loc[flag, "OS_years"], df_s.loc[flag, "OS_event"], h)
                            nb_mod = frac_flag * p_ev_flag - frac_flag * (1.0 - p_ev_flag) * w
                        elif flag.sum() == 0:
                            nb_mod = 0.0
                        else:
                            nb_mod = np.nan
                        dca_rows.append({
                            "Stratum": st_nm, "Model": m_nm, "Horizon_Years": h, "Threshold_pt": float(pt),
                            "Frac_Flagged": round(frac_flag, 4),
                            "NB_Model": round(float(nb_mod), 5) if pd.notna(nb_mod) else np.nan,
                            "NB_TreatAll": round(float(nb_all), 5),
                            "NB_TreatNone": 0.0,
                        })

    df_ocal = pd.DataFrame(cal_rows)
    df_obin = pd.DataFrame(bin_rows)
    df_odca = pd.DataFrame(dca_rows)
    df_ocal.to_csv(OUT_DIR / "04c_CPTAC3_OS_Calibration_IPCW_Brier.csv", index=False)
    df_obin.to_csv(OUT_DIR / "04c_CPTAC3_OS_Calibration_TertileBins.csv", index=False)
    df_odca.to_csv(OUT_DIR / "04d_CPTAC3_OS_Decision_Curve_Analysis.csv", index=False)

    print(df_ocal[df_ocal["Horizon_Years"] == 2.0][["Stratum", "Model", "OOF_C_index", "OOF_Cal_Slope", "IPCW_Brier_Model", "Brier_Skill_vs_Null", "Delta_Brier_vs_ClinBase"]].to_string(index=False))
    print("\n  [Survival DCA at 2-Year OS — CPTAC-3 CD8-High (n=103), Clinical Base vs + Pure UNI2-h ECM-CAF]:")
    piv = df_odca[(df_odca["Stratum"] == "CPTAC3_HE_CD8High_n103") & (df_odca["Horizon_Years"] == 2.0) & (df_odca["Threshold_pt"].isin([0.15, 0.20, 0.25, 0.30, 0.35, 0.40]))].pivot(
        index="Threshold_pt", columns="Model", values="NB_Model"
    )
    nb_all_s = df_odca[(df_odca["Stratum"] == "CPTAC3_HE_CD8High_n103") & (df_odca["Horizon_Years"] == 2.0) & (df_odca["Threshold_pt"].isin([0.15, 0.20, 0.25, 0.30, 0.35, 0.40]))].drop_duplicates("Threshold_pt").set_index("Threshold_pt")["NB_TreatAll"]
    piv["NB_TreatAll"] = nb_all_s
    print(piv.round(4).to_string())


if __name__ == "__main__":
    run_egfr_calibration_and_dca()
    run_os_calibration_and_dca()
    print(f"\n[DONE 03] Saved all Task 4 TRIPOD+AI calibration & DCA tables to: {OUT_DIR}")
