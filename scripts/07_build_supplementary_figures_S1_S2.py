#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_build_supplementary_figures_S1_S2.py
=======================================
Builds two publication-grade Supplementary Figures (Python-exclusive matplotlib,
strictly following nature-figure standards: Arial/DejaVu Sans, pdf.fonttype=42,
svg.fonttype='none', 600 DPI LZW TIFF + 300 DPI PNG + PDF + SVG + SourceData):

  - Supplementary_Figure_S1_TRIPOD_Calibration_and_DCA
      (a) Blind External EGFR Mutation Quintile Calibration (W1 n=99, W2 n=108, Full n=207 + TCGA-Platt ref)
      (b) Blind External EGFR Decision Curve Analysis (W1 & Unseen W2 vs Treat-All/None)
      (c) CPTAC-3 10-Fold OOF 3-Year OS Calibration (Full n=205 & CD8-High n=103; Clinical Base vs +Pure UNI2-h ECM-CAF)
      (d) CPTAC-3 3-Year OS Decision Curve Analysis (Full n=205 & CD8-High n=103)

  - Supplementary_Figure_S2_Confounding_Cox_and_5Seed_ICC
      (a) [Hero Left] Multivariable Cox Sensitivity Forest Plot (+EGFR/KRAS/STK11, +WHO Histology, +Therapy) & Schoenfeld PH
      (b) [Top-Right] CPTAC-3 Genotype-Stratified KM OS (EGFR-WT n=141 vs EGFR-Mut n=64; ECM-CAF x EGFR-WT Interaction)
      (c) [Bottom-Right] 207-Slide 5-Seed 256-Tile ICC(2,1) (All 207 vs 98 Ultra-Large Slides) + 5-Seed Downstream HR Stability
"""
import os
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "legend.frameon": False,
})

C = {
    "red":       "#B64342",
    "red_soft":  "#E9A6A1",
    "blue":      "#0F4D92",
    "blue2":     "#3775BA",
    "teal":      "#42949E",
    "amber":     "#E28E2C",
    "green":     "#4D9256",
    "violet":    "#7D5BA6",
    "dark":      "#272727",
    "mid":       "#767676",
    "light":     "#CFCECE",
}

ROOT = os.environ.get("LUAD_DATA_ROOT", "./data")
ANA_DIR = os.path.join(ROOT, r"revision_workspace\02_new_analyses")
GPU_DIR = os.path.join(ROOT, "results_GPU40x_MIL")
OUT_DIR = os.path.join(ROOT, r"revision_workspace\03_figures_tables")
os.makedirs(OUT_DIR, exist_ok=True)


def add_panel_label(ax, lbl, x=-0.12, y=1.08):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left", color=C["dark"])


def save_pub(fig, stem):
    base = os.path.join(OUT_DIR, stem)
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"  [SAVED] {stem} (PDF/SVG/300-PNG/600-TIFF)", flush=True)


def fmt_p(p):
    if p < 1e-4:
        return f"P={p:.1e}"
    return f"P={p:.4f}"


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: TRIPOD+AI Calibration & Clinical Decision Curves
# ==============================================================================
def build_supp_fig_s1(sd_sheets):
    print("Building Supplementary Figure S1 (TRIPOD+AI Calibration & DCA)...", flush=True)
    eg_sum  = pd.read_csv(os.path.join(ANA_DIR, "04a_EGFR_Calibration_Summary.csv"))
    eg_bins = pd.read_csv(os.path.join(ANA_DIR, "04a_EGFR_Calibration_Bins.csv"))
    eg_dca  = pd.read_csv(os.path.join(ANA_DIR, "04b_EGFR_Decision_Curve_Analysis.csv"))
    os_sum  = pd.read_csv(os.path.join(ANA_DIR, "04c_CPTAC3_OS_Calibration_IPCW_Brier.csv"))
    os_bins = pd.read_csv(os.path.join(ANA_DIR, "04c_CPTAC3_OS_Calibration_TertileBins.csv"))
    os_dca  = pd.read_csv(os.path.join(ANA_DIR, "04d_CPTAC3_OS_Decision_Curve_Analysis.csv"))

    fig = plt.figure(figsize=(15.4, 11.4))
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)

    # --- Panel a: Blind External EGFR Mutation Quintile Calibration ---
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "a", x=-0.12, y=1.08)
    ax.plot([0, 0.90], [0, 0.90], color=C["mid"], ls="--", lw=1.0, label="Perfect Calibration (Slope=1.0)")

    specs_a = [
        ("CPTAC_Wave1_Blind_Raw_n99", "CPTAC Wave-1 Blind (n=99, 34 Mut)", C["red"], "o", "-", 2.1, 0.0),
        ("CPTAC_Wave2_Unseen_Raw_n108", "CPTAC Wave-2 Unseen (n=108, 33 Mut)", C["blue"], "s", "-", 2.0, 0.008),
        ("CPTAC3_Full_Blind_Raw_n207", "CPTAC-3 Full Blind (n=207, 65 Mut)", C["dark"], "D", "-", 1.9, -0.008),
        ("CPTAC_Wave1_Blind_TCGAPlatt_n99", "Wave-1 + TCGA-Platt (Prev. Shift Ref.)", C["mid"], "^", ":", 1.4, 0.0),
    ]
    for key, lbl, col, mk, ls, lw, xj in specs_a:
        b = eg_bins[eg_bins["Cohort_Model"] == key].sort_values("Bin")
        s = eg_sum[eg_sum["Cohort_Model"] == key].iloc[0]
        if key == "CPTAC_Wave1_Blind_TCGAPlatt_n99":
            ax.plot(b["Mean_Pred_Prob"], b["Observed_Rate"], color=col, marker=mk, ls=ls, lw=lw, ms=5.0,
                    label=f"{lbl} | Slope={s['Cal_Slope']:.2f}")
        else:
            yerr_lo = np.maximum(0, b["Observed_Rate"] - b["Obs_Wilson_CI_Lo"])
            yerr_hi = np.maximum(0, b["Obs_Wilson_CI_Hi"] - b["Observed_Rate"])
            ax.errorbar(b["Mean_Pred_Prob"] + xj, b["Observed_Rate"], yerr=[yerr_lo, yerr_hi],
                        color=col, marker=mk, ls=ls, lw=lw, ms=5.5, capsize=2.8, elinewidth=1.0, alpha=0.92,
                        label=f"{lbl}\n  AUC={s['AUC']:.3f} | Brier={s['Brier_Score']:.3f} | Slope={s['Cal_Slope']:.2f} (P={s['Spiegelhalter_P']:.2f})")
    ax.set_xlim(-0.02, 0.88); ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Predicted EGFR Mutation Probability (Pure UNI2-h)", fontweight="bold")
    ax.set_ylabel("Observed EGFR Mutation Rate (95% Wilson CI)", fontweight="bold")
    ax.set_title("Blind External EGFR Mutation Calibration (Quintiles)", fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=5.9, handlelength=1.8, labelspacing=0.40)

    # --- Panel b: Blind External EGFR Clinical Decision Curve Analysis (DCA) ---
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "b", x=-0.12, y=1.08)
    d_w1 = eg_dca[(eg_dca["Cohort_Model"] == "CPTAC_Wave1_Blind_Raw_n99") & (eg_dca["Threshold_pt"] <= 0.65)]
    d_w2 = eg_dca[(eg_dca["Cohort_Model"] == "CPTAC_Wave2_Unseen_Raw_n108") & (eg_dca["Threshold_pt"] <= 0.65)]
    d_all = eg_dca[(eg_dca["Cohort_Model"] == "CPTAC3_Full_Blind_Raw_n207") & (eg_dca["Threshold_pt"] <= 0.65)]

    ax.axvspan(0.15, 0.55, color="#EEF5FA", alpha=0.55, zorder=0, label="Positive Net-Benefit Zone (pt=0.15-0.55)")
    ax.axhline(0.0, color=C["dark"], ls=":", lw=1.0, label="Test None (NB = 0)")
    ax.plot(d_all["Threshold_pt"], d_all["NB_TreatAll"], color=C["mid"], ls="--", lw=1.4, label="Test All (Full CPTAC-3 Prev. 31.4%)")
    ax.plot(d_w1["Threshold_pt"], d_w1["NB_Model"], color=C["red"], lw=2.2, label="Pure UNI2-h: Wave-1 Blind (n=99)")
    ax.plot(d_w2["Threshold_pt"], d_w2["NB_Model"], color=C["blue"], lw=2.1, ls="-.", label="Pure UNI2-h: Wave-2 Unseen (n=108)")
    ax.plot(d_all["Threshold_pt"], d_all["NB_Model"], color=C["dark"], lw=1.9, label="Pure UNI2-h: Full CPTAC-3 (n=207)")

    # Highlight pt = 0.25 clinical callout
    r25_w1 = d_w1[np.isclose(d_w1["Threshold_pt"], 0.25)].iloc[0]
    r25_w2 = d_w2[np.isclose(d_w2["Threshold_pt"], 0.25)].iloc[0]
    ax.scatter([0.25, 0.25], [r25_w1["NB_Model"], r25_w2["NB_Model"]], color=[C["red"], C["blue"]], s=36, zorder=5)
    ax.text(0.36, 0.25,
            f"At pt = 0.25 (3:1 harm:benefit):\n"
            f"Wave-1: dNB = +{r25_w1['Delta_NB_vs_BestRef']:.3f} ({r25_w1['Net_Interventions_Avoided_per100']:.1f} tests avoided/100)\n"
            f"Wave-2: dNB = +{r25_w2['Delta_NB_vs_BestRef']:.3f} ({r25_w2['Net_Interventions_Avoided_per100']:.1f} tests avoided/100)",
            fontsize=6.4, fontweight="bold", color=C["dark"],
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C["light"]))
    ax.set_xlim(0.05, 0.65); ax.set_ylim(-0.08, 0.36)
    ax.set_xlabel("Decision Threshold Probability (pt)", fontweight="bold")
    ax.set_ylabel("Clinical Net Benefit (NB)", fontweight="bold")
    ax.set_title("Blind External EGFR Decision Curve Analysis (DCA)", fontweight="bold", loc="left")
    ax.legend(loc="lower left", fontsize=6.2, handlelength=1.8)

    # --- Panel c: CPTAC-3 10-Fold OOF 3-Year OS Calibration (Tertiles) ---
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "c", x=-0.12, y=1.08)
    ax.plot([0, 0.72], [0, 0.72], color=C["mid"], ls="--", lw=1.0, label="Perfect Calibration")
    ord_t = {"T1_Low": 0, "T2_Mid": 1, "T3_High": 2}
    specs_c = [
        ("CPTAC3_Full_n205", "Clinical_Base (Stage+Age+Sex)", "Full n=205: Clinical Base", C["mid"], "o", "--", 1.5),
        ("CPTAC3_Full_n205", "Clinical + PureUNI2h ECM-CAF", "Full n=205: +Pure UNI2-h ECM-CAF", C["blue"], "o", "-", 2.2),
        ("CPTAC3_HE_CD8High_n103", "Clinical_Base (Stage+Age+Sex)", "CD8-High n=103: Clinical Base", C["red_soft"], "s", "--", 1.6),
        ("CPTAC3_HE_CD8High_n103", "Clinical + PureUNI2h ECM-CAF", "CD8-High n=103: +Pure UNI2-h ECM-CAF", C["red"], "s", "-", 2.3),
    ]
    for st, md, lbl, col, mk, ls, lw in specs_c:
        tb = os_bins[(os_bins["Stratum"] == st) & (os_bins["Model"] == md) & (os_bins["Horizon_Years"] == 3.0)].copy()
        tb["ord"] = tb["Risk_Tertile"].map(ord_t)
        tb = tb.sort_values("ord")
        sm_r = os_sum[(os_sum["Stratum"] == st) & (os_sum["Model"] == md) & (os_sum["Horizon_Years"] == 3.0)].iloc[0]
        ax.plot(tb["Mean_Pred_Risk"], tb["Observed_KM_Risk"], color=col, marker=mk, ls=ls, lw=lw, ms=6.2,
                label=f"{lbl}\n  OOF C={sm_r['OOF_C_index']:.3f} | 3y Brier={sm_r['IPCW_Brier_Model']:.4f} (Skill {sm_r['Brier_Skill_vs_Null']*100:+.1f}%)")
    ax.text(0.42, 0.05,
            "10-Fold OOF 3-Year Absolute Tertile Error:\n"
            "  Full (+ECM-CAF): <= 1.1% (vs 9.2% Base)\n"
            "  CD8-High (+ECM-CAF): <= 2.2% (vs 16.9% Base)\n"
            "  CD8-High dC = +0.125 | dBrier = -0.0389",
            transform=ax.transAxes, fontsize=6.2, fontweight="bold", color=C["dark"],
            bbox=dict(boxstyle="round,pad=0.28", fc="#FDF7F7", ec=C["red_soft"]))
    ax.set_xlim(0.08, 0.70); ax.set_ylim(0.08, 0.70)
    ax.set_xlabel("10-Fold OOF Predicted 3-Year Mortality Risk", fontweight="bold")
    ax.set_ylabel("Observed 3-Year Kaplan-Meier Mortality Risk", fontweight="bold")
    ax.set_title("CPTAC-3 3-Year OS OOF Calibration & IPCW Brier Skill", fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.8, labelspacing=0.45)

    # --- Panel d: CPTAC-3 3-Year OS Survival Decision Curve Analysis (DCA) ---
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "d", x=-0.12, y=1.08)
    od3 = os_dca[(os_dca["Horizon_Years"] == 3.0) & (os_dca["Threshold_pt"] <= 0.55)]
    ax.axvspan(0.25, 0.45, color="#FDF2F2", alpha=0.55, zorder=0, label="Key Clinical Decision Window (pt=0.25-0.45)")
    ax.axhline(0.0, color=C["dark"], ls=":", lw=1.0, label="Treat None (NB = 0)")

    # CD8-High n=103 curves (Primary Showcase) + Full n=205 reference
    cd8_all = od3[(od3["Stratum"] == "CPTAC3_HE_CD8High_n103") & (od3["Model"] == "Clinical_Base (Stage+Age+Sex)")]
    cd8_ecm = od3[(od3["Stratum"] == "CPTAC3_HE_CD8High_n103") & (od3["Model"] == "Clinical + PureUNI2h ECM-CAF")]
    cd8_tid = od3[(od3["Stratum"] == "CPTAC3_HE_CD8High_n103") & (od3["Model"] == "Clinical + PureUNI2h TIDE")]
    ful_bas = od3[(od3["Stratum"] == "CPTAC3_Full_n205") & (od3["Model"] == "Clinical_Base (Stage+Age+Sex)")]
    ful_ecm = od3[(od3["Stratum"] == "CPTAC3_Full_n205") & (od3["Model"] == "Clinical + PureUNI2h ECM-CAF")]

    ax.plot(cd8_all["Threshold_pt"], cd8_all["NB_TreatAll"], color=C["mid"], ls="--", lw=1.2, label="Treat All (CD8-High 3y Risk 37.4%)")
    ax.plot(cd8_all["Threshold_pt"], cd8_all["NB_Model"], color=C["red_soft"], ls="--", lw=1.8, label="CD8-High (n=103): Clinical Base")
    ax.plot(cd8_ecm["Threshold_pt"], cd8_ecm["NB_Model"], color=C["red"], lw=2.4, label="CD8-High (n=103): +Pure UNI2-h ECM-CAF")
    ax.plot(cd8_tid["Threshold_pt"], cd8_tid["NB_Model"], color=C["amber"], ls="-.", lw=1.7, label="CD8-High (n=103): +Pure UNI2-h TIDE")
    ax.plot(ful_bas["Threshold_pt"], ful_bas["NB_Model"], color=C["blue2"], ls=":", lw=1.5, label="Full n=205: Clinical Base")
    ax.plot(ful_ecm["Threshold_pt"], ful_ecm["NB_Model"], color=C["blue"], lw=1.9, label="Full n=205: +Pure UNI2-h ECM-CAF")

    ax.set_xlim(0.10, 0.52); ax.set_ylim(-0.08, 0.34)
    ax.set_xlabel("3-Year Mortality Risk Threshold Probability (pt)", fontweight="bold")
    ax.set_ylabel("3-Year Survival Net Benefit (NB)", fontweight="bold")
    ax.set_title("CPTAC-3 3-Year OS Decision Curve Analysis (10-Fold OOF)", fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=5.9, handlelength=1.8)

    sd_sheets["SuppFigS1a_EGFR_Cal"] = eg_bins
    sd_sheets["SuppFigS1b_EGFR_DCA"] = eg_dca
    sd_sheets["SuppFigS1c_OS_Cal"] = os_bins
    sd_sheets["SuppFigS1d_OS_DCA"] = os_dca
    save_pub(fig, "Supplementary_Figure_S1_TRIPOD_Calibration_and_DCA")


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: Mutation/Histology Cox Sensitivity + EGFR-WT + 5-Seed ICC
# ==============================================================================
def build_supp_fig_s2(sd_sheets):
    print("Building Supplementary Figure S2 (Mutation/Histology Cox Sensitivity, EGFR-WT & 5-Seed ICC)...", flush=True)
    cox_all = pd.read_csv(os.path.join(ANA_DIR, "03c_Multivariable_Mutation_Histology_Therapy_Cox_All.csv"))
    int_tbl = pd.read_csv(os.path.join(ANA_DIR, "03b_CPTAC3_EGFR_WT_and_MutAdj_Interaction_Audit.csv"))
    geno_tbl = pd.read_csv(os.path.join(ANA_DIR, "03e_CPTAC3_Genotype_Stratified_and_EGFRxExclusion_Interaction.csv"))
    icc_tbl = pd.read_csv(os.path.join(ANA_DIR, "04e_Phase2D_5Seed_ICC_Verified_Summary.csv"))
    seed_tbl = pd.read_csv(os.path.join(ANA_DIR, "04f_Phase2D_5Seed_Extended_Downstream_Stability.csv"))
    cp207 = pd.read_csv(os.path.join(GPU_DIR, "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv")).set_index("patientId")
    wes207 = pd.read_csv(os.path.join(ANA_DIR, "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")).set_index("patientId")

    fig = plt.figure(figsize=(18.2, 11.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], wspace=0.34, hspace=0.36)

    # --- Panel a (Hero Left, spans both rows): Multivariable Cox Sensitivity Forest Plot ---
    ax = fig.add_subplot(gs[:, 0])
    add_panel_label(ax, "a", x=-0.26, y=1.03)

    def get_c(coh, strat, mod, pred):
        r = cox_all[(cox_all["Cohort"] == coh) & (cox_all["Stratum"] == strat) &
                    (cox_all["Model_Adjustment"] == mod) & (cox_all["Predictor"] == pred) &
                    (cox_all["HR_Scale"] == "Per 1-SD (continuous Z)")].iloc[0]
        return float(r["HR"]), float(r["CI_Lo"]), float(r["CI_Hi"]), float(r["Cox_P"]), float(r["PH_Global_P"]), int(r["N"]), int(r["Events"])

    def get_g(ana, pred):
        r = geno_tbl[(geno_tbl["Analysis"] == ana) & (geno_tbl["Predictor"] == pred)].iloc[0]
        return float(r["Adj_HR"]), float(r["CI_Lo"]), float(r["CI_Hi"]), float(r["Cox_P"]), float(r["PH_Global_P"]), int(r["N"]), int(r["Deaths"])

    def get_i(sub, adj, head):
        r = int_tbl[(int_tbl["Cohort_Subset"] == sub) & (int_tbl["Adjustment"] == adj) & (int_tbl["Exclusion_Head"] == head)].iloc[0]
        return float(r["Interaction_HR"]), float(r["Int_CI_Lo"]), float(r["Int_CI_Hi"]), float(r["Interaction_P"]), float(r["Int_PH_Global_P"]), int(r["N_Total"]), int(r["Deaths_Total"])

    rows_forest = [
        ("HEADER", "CPTAC-3 Expanded OS (n=205, 55 deaths; Official GDC WES Mutations)", None),
        ("ITEM", "ECM-CAF | Stage+Age+Sex (Base)", get_c("CPTAC3_Expanded", "Full_n205", "M1: Stage+Age+Sex", "ECM-CAF Exclusion")),
        ("ITEM", "ECM-CAF | +EGFR+KRAS+STK11", get_c("CPTAC3_Expanded", "Full_WES_n205", "M3: Stage+Age+Sex+EGFR+KRAS+STK11", "ECM-CAF Exclusion")),
        ("ITEM", "TIDE Excl | +EGFR+KRAS+STK11", get_c("CPTAC3_Expanded", "Full_WES_n205", "M3: Stage+Age+Sex+EGFR+KRAS+STK11", "TIDE Exclusion")),
        ("ITEM", "Stage I-II (n=160) ECM-CAF | +EGFR+KRAS", get_c("CPTAC3_Expanded", "Stage_I_II_n160", "M2: Age+Sex+EGFR+KRAS", "ECM-CAF Exclusion")),
        ("ITEM", "CD8-High (n=103) ECM-CAF | +EGFR+KRAS", get_c("CPTAC3_Expanded", "HE_CD8High_n103", "M2: Stage+Age+Sex+EGFR+KRAS", "ECM-CAF Exclusion")),
        ("ITEM", "CD8-Low (n=102) ECM-CAF | +EGFR+KRAS", get_c("CPTAC3_Expanded", "HE_CD8Low_n102", "M2: Stage+Age+Sex+EGFR+KRAS", "ECM-CAF Exclusion")),
        ("ITEM", "Interaction: ECM-CAF x CD8-High (+Mut)", get_i("CPTAC3_Full_All_n205_MutAdj", "All_StageAgeSex_EGFR_KRAS", "ECM-CAF Exclusion")),
        ("HEADER", "CPTAC-3 Genotype Stratification (EGFR-WT n=141 vs. EGFR-Mut n=64)", None),
        ("ITEM", "EGFR-WT (n=141) ECM-CAF | Stage+Age+Sex", get_g("EGFR_WT_All (n=141)", "ECM-CAF Exclusion")),
        ("ITEM", "EGFR-WT (n=141) TIDE | Stage+Age+Sex", get_g("EGFR_WT_All (n=141)", "TIDE Exclusion")),
        ("ITEM", "EGFR-Mut (n=64) ECM-CAF | Stage+Age+Sex", get_g("EGFR_Mut_All (n=64)", "ECM-CAF Exclusion")),
        ("ITEM", "Interaction: ECM-CAF x EGFR-WT (n=205)", get_g("Interaction_Exclusion_x_EGFR_WT (n=205)", "ECM-CAF Exclusion x EGFR-WT")),
        ("HEADER", "CPTAC-3 Wave-1 with WHO Histological Subtype (n=97, 24 deaths)", None),
        ("ITEM", "W1 ECM-CAF | +EGFR+KRAS+WHO Subtype", get_c("CPTAC3_Wave1", "Wave1_n97", "W1-M3: Stage+Age+Sex+EGFR+KRAS+Histology", "ECM-CAF Exclusion")),
        ("ITEM", "W1 TIDE | +EGFR+KRAS+WHO Subtype", get_c("CPTAC3_Wave1", "Wave1_n97", "W1-M3: Stage+Age+Sex+EGFR+KRAS+Histology", "TIDE Exclusion")),
        ("ITEM", "W1 CD8-High (n=49) ECM-CAF | +Mut+WHO", get_c("CPTAC3_Wave1", "Wave1_HE_CD8High_n49", "W1-M3: Stage+Age+Sex+EGFR+KRAS+Histology", "ECM-CAF Exclusion")),
        ("HEADER", "TCGA-LUAD Strict OOF Sensitivity (OS n=432/378; DSS n=400/356)", None),
        ("ITEM", "TCGA OS TIDE | +EGFR+KRAS (n=428)", get_c("TCGA_OOF_OS", "All_Mut", "T-M2: Stage+Age+Sex+EGFR+KRAS", "TIDE Exclusion")),
        ("ITEM", "TCGA OS TIDE | +Mut+Histology (n=428)", get_c("TCGA_OOF_OS", "All_Mut_Hist", "T-M3: Stage+Age+Sex+EGFR+KRAS+Histology", "TIDE Exclusion")),
        ("ITEM", "TCGA OS TIDE | +Mut+Hist+Tx (n=378)", get_c("TCGA_OOF_OS", "All_Mut_Hist_Tx", "T-M4: Stage+Age+Sex+EGFR+KRAS+Hist+Therapy", "TIDE Exclusion")),
        ("ITEM", "TCGA DSS TIDE | +EGFR+KRAS (n=397)", get_c("TCGA_OOF_DSS", "All_Mut", "T-M2: Stage+Age+Sex+EGFR+KRAS", "TIDE Exclusion")),
        ("ITEM", "TCGA DSS TIDE | +Mut+Hist+Tx (n=356)", get_c("TCGA_OOF_DSS", "All_Mut_Hist_Tx", "T-M4: Stage+Age+Sex+EGFR+KRAS+Hist+Therapy", "TIDE Exclusion")),
    ]

    # Render top-to-bottom
    n_tot = len(rows_forest)
    ax.axvline(1.0, color=C["dark"], ls="--", lw=0.95, zorder=1)
    y_ticks, y_lbls = [], []
    sd_forest = []
    for idx, (kind, lbl, vals) in enumerate(rows_forest):
        y = n_tot - 1 - idx
        if kind == "HEADER":
            ax.axhspan(y - 0.42, y + 0.42, color="#EEF2F6", zorder=0)
            ax.text(0.47, y, lbl, va="center", ha="left", fontsize=6.9, fontweight="bold", color=C["blue"])
        else:
            hr, lo, hi, pv, ph_p, nn, ev = vals
            is_sig = pv < 0.05
            is_marg = (0.05 <= pv < 0.10)
            col = C["red"] if (is_sig and hr > 1) else (C["amber"] if is_marg else C["mid"])
            mk = "D" if "Interaction" in lbl else "o"
            ax.hlines(y, lo, min(hi, 5.2), color=col, lw=1.7, zorder=2)
            ax.scatter([hr], [y], color=col, s=38 if is_sig else 28, marker=mk, zorder=3)
            st = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            txt = f"{hr:.2f} ({lo:.2f}-{hi:.2f}) P={pv:.4f}{st} [PH P={ph_p:.2f}]" if pv >= 1e-3 else f"{hr:.2f} ({lo:.2f}-{hi:.2f}) P={pv:.1e}{st} [PH P={ph_p:.2f}]"
            ax.text(min(hi, 5.2) + 0.06, y, txt, va="center", ha="left", fontsize=5.8,
                    fontweight="bold" if is_sig else "normal", color=C["dark"] if is_sig else C["mid"])
            y_ticks.append(y); y_lbls.append(lbl)
            sd_forest.append({"Label": lbl, "N": nn, "Events": ev, "HR_per_1SD": hr, "CI_Lo": lo, "CI_Hi": hi, "Cox_P": pv, "PH_Global_P": ph_p})

    ax.set_yticks(y_ticks); ax.set_yticklabels(y_lbls, fontsize=6.6)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlim(0.45, 16.5)
    ax.set_ylim(-0.7, n_tot - 0.3)
    ax.set_xlabel("Multivariable Adjusted Hazard Ratio per 1-SD (Log Scale; 95% CI & Schoenfeld PH P)", fontweight="bold")
    ax.set_title("Confounding-Adjusted Cox Sensitivity (+EGFR/KRAS/STK11, WHO Subtype, Therapy; 44/44 PH Pass)", fontweight="bold", loc="left", fontsize=8.4)

    # --- Panel b (Top-Right): CPTAC-3 Genotype-Stratified KM (EGFR-WT n=141 vs EGFR-Mut n=64) ---
    sub_b = gs[0, 1].subgridspec(1, 2, wspace=0.22)
    os_df = cp207.copy()
    os_df["GDC_Mut_EGFR"] = wes207.loc[os_df.index, "GDC_Mut_EGFR"]
    os_df = os_df.dropna(subset=["OS_years", "OS_event", "GDC_Mut_EGFR", "PureUNI2h_Exclusion_ECM_CAF", "Stage_High", "Age_num", "Male"])
    os_df = os_df[os_df["OS_years"] > 0].copy()

    for bi, (eg_val, ttl_b, hr_txt, col_hi, col_lo) in enumerate([
        (0.0, "EGFR-WT (n=141, 38 deaths)", "Adj HR=1.68 (1.20-2.34)\nP=0.0023 (PH P=0.99)", C["red"], C["blue"]),
        (1.0, "EGFR-Mut (n=64, 17 deaths)", "Adj HR=0.91 (0.57-1.46)\nP=0.690 (Null Effect)", C["amber"], C["teal"]),
    ]):
        ax_k = fig.add_subplot(sub_b[0, bi])
        if bi == 0:
            add_panel_label(ax_k, "b", x=-0.18, y=1.12)
        ds = os_df[os_df["GDC_Mut_EGFR"] == eg_val].copy()
        hi = ds["PureUNI2h_Exclusion_ECM_CAF"] >= ds["PureUNI2h_Exclusion_ECM_CAF"].median()
        kmf = KaplanMeierFitter()
        kmf.fit(ds.loc[hi, "OS_years"], ds.loc[hi, "OS_event"], label=f"ECM-CAF High (n={hi.sum()})")
        kmf.plot_survival_function(ax=ax_k, ci_show=True, color=col_hi, lw=2.0)
        kmf.fit(ds.loc[~hi, "OS_years"], ds.loc[~hi, "OS_event"], label=f"ECM-CAF Low (n={(~hi).sum()})")
        kmf.plot_survival_function(ax=ax_k, ci_show=True, color=col_lo, lw=2.0)
        lr = logrank_test(ds.loc[hi, "OS_years"], ds.loc[~hi, "OS_years"], ds.loc[hi, "OS_event"], ds.loc[~hi, "OS_event"])
        extra = "\nInt. xEGFR-WT: HR=1.79 (P=0.027)" if bi == 0 else "\n46.1% of CD8-Low are EGFR-Mut"
        ax_k.text(0.04, 0.05, f"{hr_txt}\nKM {fmt_p(lr.p_value)}{extra}", transform=ax_k.transAxes,
                  fontsize=5.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C["light"]))
        ax_k.set_title(ttl_b, fontsize=8.0, fontweight="bold", loc="left")
        ax_k.set_xlabel("Overall Survival (Years)", fontweight="bold", fontsize=7.4)
        ax_k.set_ylabel("OS Probability" if bi == 0 else "", fontweight="bold", fontsize=7.4)
        ax_k.set_ylim(-0.02, 1.06)
        ax_k.legend(loc="upper right", fontsize=5.9, handlelength=1.2)

    # --- Panel c (Bottom-Right): 207-Slide 5-Seed 256-Tile ICC(2,1) + Downstream HR Stability ---
    sub_c = gs[1, 1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.42)

    # Left: All-8-Head ICC(2,1) Forest (All 207 vs 98 Ultra-Large Slides Cand >= 5,000)
    ax_icc = fig.add_subplot(sub_c[0, 0])
    add_panel_label(ax_icc, "c", x=-0.34, y=1.10)
    i_all = icc_tbl[icc_tbl["Subset"] == "All_Completed_Slides"].set_index("Target_Head")
    i_big = icc_tbl[icc_tbl["Subset"] == "UltraLargeSlides_CandGE5000"].set_index("Target_Head")
    head_ord = ["HIR_CAF_RiskScore", "Exon_v8_10_Inclusion", "Prob_Mut_EGFR", "CD8_Effector_CTL",
                "Exclusion_ECM_CAF", "TIDE_Exclusion", "Epi_CD44v_Surrogate", "Grout_MYH11_CAF"][::-1]
    nice_h = {
        "HIR_CAF_RiskScore": "SEF-5", "Exon_v8_10_Inclusion": "CD44 v8-10", "Prob_Mut_EGFR": "Mut_EGFR",
        "CD8_Effector_CTL": "CD8 CTL", "Exclusion_ECM_CAF": "ECM-CAF", "TIDE_Exclusion": "TIDE Excl.",
        "Epi_CD44v_Surrogate": "Epi-CD44v", "Grout_MYH11_CAF": "Pericyte CAF",
    }
    y_h = np.arange(len(head_ord), dtype=float)
    ax_icc.axvline(0.95, color=C["light"], ls=":", lw=0.9)
    for k, h in enumerate(head_ord):
        ra, rb = i_all.loc[h], i_big.loc[h]
        # All 207 (upper offset)
        ax_icc.hlines(k + 0.14, ra["ICC_2_1_CI_Lo"], ra["ICC_2_1_CI_Hi"], color=C["blue"], lw=1.8)
        ax_icc.scatter([ra["ICC_2_1_Agreement"]], [k + 0.14], color=C["blue"], s=32, zorder=3,
                       label="All 207 Slides (Med Jacc 3.0%)" if k == 0 else None)
        # Ultra-Large 98 (lower offset)
        ax_icc.hlines(k - 0.14, rb["ICC_2_1_CI_Lo"], rb["ICC_2_1_CI_Hi"], color=C["red"], lw=1.8)
        ax_icc.scatter([rb["ICC_2_1_Agreement"]], [k - 0.14], color=C["red"], marker="s", s=26, zorder=3,
                       label="98 Giant Slides >=5k (Jacc 1.05%)" if k == 0 else None)
        ax_icc.text(0.9965, k + 0.14, f"{ra['ICC_2_1_Agreement']:.4f}", va="center", ha="left", fontsize=5.5, color=C["blue"], fontweight="bold")
        ax_icc.text(0.9965, k - 0.14, f"{rb['ICC_2_1_Agreement']:.4f}", va="center", ha="left", fontsize=5.5, color=C["red"])

    ax_icc.set_yticks(y_h); ax_icc.set_yticklabels([nice_h[h] for h in head_ord], fontsize=6.7)
    ax_icc.set_xlim(0.975, 1.006)
    ax_icc.set_ylim(-1.65, len(head_ord) - 0.35)
    ax_icc.set_xticks([0.975, 0.985, 0.995])
    ax_icc.set_xlabel("Shrout-Fleiss ICC(2,1) (95% Boot CI)", fontweight="bold", fontsize=7.1)
    ax_icc.set_title("5-Seed 256-Tile ICC (All 207 Slides)", fontweight="bold", loc="left", fontsize=7.8)
    ax_icc.legend(loc="lower left", fontsize=5.6, handlelength=1.1, frameon=True, facecolor="white", edgecolor=C["light"])

    # Right: 5-Seed Downstream Clinical OS & Interaction HR Stability Strip
    ax_st = fig.add_subplot(sub_c[0, 1])
    add_panel_label(ax_st, "c'", x=-0.38, y=1.10)
    seeds_only = seed_tbl[seed_tbl["Run"].str.startswith("Seed_")]
    orig_r = seed_tbl[seed_tbl["Run"] == "Orig_Phase2C_LockedCSV"].iloc[0]
    ep_specs = [
        ("Full OS\n(+Mut)", "OS_Full_ECM_MutAdjHR", "OS_Full_ECM_MutAdjP"),
        ("EGFR-WT\n(n=141)", "OS_EGFRWT_ECM_HR", "OS_EGFRWT_ECM_P"),
        ("xEGFR-WT\nInteract", "OS_Int_ECMxEGFRWT_HR", "OS_Int_ECMxEGFRWT_P"),
        ("CD8-High\n(+Mut)", "OS_CD8Hi_ECM_MutAdjHR", "OS_CD8Hi_ECM_MutAdjP"),
        ("xCD8-High\n(+Mut)", "OS_Int_ECMxCD8Hi_MutAdjHR", "OS_Int_ECMxCD8Hi_MutAdjP"),
    ]
    ax_st.axvline(1.0, color=C["dark"], ls="--", lw=0.9)
    for idx_e, (elbl, hcol, pcol) in enumerate(ep_specs):
        vals_s = seeds_only[hcol].values
        pmax = seeds_only[pcol].max()
        ov = float(orig_r[hcol])
        ax_st.hlines(idx_e, vals_s.min(), vals_s.max(), color=C["red"], lw=2.4, alpha=0.75)
        ax_st.scatter(vals_s, np.full_like(vals_s, idx_e, dtype=float), color=C["red"], s=24, alpha=0.85, zorder=3,
                      label="5 Random Seeds" if idx_e == 0 else None)
        ax_st.scatter([ov], [idx_e], color=C["blue"], marker="D", s=34, zorder=4,
                      label="Locked Phase II-C" if idx_e == 0 else None)
        ax_st.text(max(vals_s.max(), ov) + 0.04, idx_e, f"5/5 P<={pmax:.3f}", va="center", ha="left", fontsize=5.6, fontweight="bold", color=C["dark"])

    ax_st.set_yticks(np.arange(len(ep_specs))); ax_st.set_yticklabels([x[0] for x in ep_specs], fontsize=6.4)
    ax_st.set_xlim(0.85, 2.95)
    ax_st.set_ylim(-1.35, len(ep_specs) - 0.35)
    ax_st.set_xlabel("Adjusted HR Across 5 Seeds", fontweight="bold", fontsize=7.1)
    ax_st.set_title("5/5-Seed OS HR Stability", fontweight="bold", loc="left", fontsize=7.8)
    ax_st.legend(loc="lower right", fontsize=5.6, handlelength=1.1, frameon=True, facecolor="white", edgecolor=C["light"])

    sd_sheets["SuppFigS2a_CoxSens"] = pd.DataFrame(sd_forest)
    sd_sheets["SuppFigS2c_5Seed_ICC"] = icc_tbl
    sd_sheets["SuppFigS2c_5Seed_HR"] = seed_tbl
    save_pub(fig, "Supplementary_Figure_S2_Confounding_Cox_and_5Seed_ICC")


def main():
    sd_sheets = {}
    build_supp_fig_s1(sd_sheets)
    build_supp_fig_s2(sd_sheets)
    sd_path = os.path.join(OUT_DIR, "SourceData_Supplementary_Figures_S1_S2.xlsx")
    with pd.ExcelWriter(sd_path, engine="openpyxl") as w:
        for nm, df in sd_sheets.items():
            df.to_excel(w, sheet_name=nm[:31], index=False)
    print(f"[DONE 07] Supplementary Figures S1 & S2 + SourceData saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
