#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00_reproduce_and_verify_online.py
=================================
Tier 1 zero-external-data, cross-platform one-click verification script (<15 s).

Independently recomputes and asserts core locked quantitative claims directly from
repository-bundled `source_data/` files:
  Check 1 - Binary SHA-256 integrity audit of MANIFEST_SHA256.txt (100% pass, 0 fail)
  Check 2 - Independent Shrout-Fleiss ICC(2,1) recomputation across all 207 CPTAC-3
            slides (5 seeds x 256 tiles) & >=5,000-tile subset (n=98) vs 04e & Table 2C
  Check 3 - Independent blind CPTAC-3 EGFR WES ROC-AUC recomputation (Full-207,
            Held-Out Wave-2, Wave-1 GDC WES & Wave-1 Gillette/cBioPortal WES)
  Check 4 - Independent CPTAC-3 Full-207 & Wave-2 blind RNA Spearman recomputation
            (5 Primary heads + 4 Secondary ECM genes) vs Table 2A & 02b
  Check 5 - Independent CPTAC-3 multivariable Cox OS & genotype interaction
            recomputation (Full-205, EGFR-WT, EGFR-Mut, ECM-CAF x EGFR-WT,
            Virtual CD8-High/Low, Stage I-II)
  Check 6 - 44/44 core Cox Schoenfeld PH assumption audit (all Global PH P >= 0.05)
            & structural integrity check of Table 1, Table 2A-2C, and all 52 sheets
            of Supplementary_Tables_S1_to_S8_Revised.xlsx

Writes a structured JSON summary to `reproduced_outputs/verification_report.json`
(or `$LUAD_OUT_DIR/verification_report.json`) without modifying any file in `source_data/`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import REPO_ROOT, SOURCE_DATA_DIR, resolve_output_dir

warnings.filterwarnings("ignore")

HEADS_8 = [
    "Exclusion_ECM_CAF",
    "HIR_CAF_RiskScore",
    "Grout_MYH11_CAF",
    "Epi_CD44v_Surrogate",
    "Exon_v8_10_Inclusion",
    "CD8_Effector_CTL",
    "TIDE_Exclusion",
    "Prob_Mut_EGFR",
]

HEAD_TO_TABLE2C = {
    "Exclusion_ECM_CAF": "Pure UNI2-h ECM-CAF",
    "HIR_CAF_RiskScore": "Pure UNI2-h SEF-5",
    "Grout_MYH11_CAF": "Pure UNI2-h Pericyte–Vascular CAF",
    "Epi_CD44v_Surrogate": "Pure UNI2-h Epithelial CD44v–DDR1",
    "Exon_v8_10_Inclusion": "Pure UNI2-h CD44 Exon v8–10 PSI",
    "CD8_Effector_CTL": "Pure UNI2-h CD8 Effector CTL",
    "TIDE_Exclusion": "Pure UNI2-h TIDE Exclusion",
    "Prob_Mut_EGFR": "Pure UNI2-h EGFR Mutation Probability",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_icc_2_1(mat: np.ndarray) -> float:
    """Two-way random-effects, single-measure, absolute-agreement ICC(2,1)."""
    X = np.asarray(mat, dtype=np.float64)
    n, k = X.shape
    grand = X.mean()
    row_means = X.mean(axis=1, keepdims=True)
    col_means = X.mean(axis=0, keepdims=True)
    ss_total = np.sum((X - grand) ** 2)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + (k / n) * (ms_cols - ms_err)
    return float((ms_rows - ms_err) / denom)


def zscore(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return (v - v.mean()) / (v.std(ddof=0) + 1e-12)


def check_1_manifest_sha256() -> dict:
    print("\n[Check 1/6] Cross-Platform Binary SHA-256 Integrity (MANIFEST_SHA256.txt)")
    manifest_path = REPO_ROOT / "MANIFEST_SHA256.txt"
    assert manifest_path.exists(), f"Missing {manifest_path}"

    lines = [
        ln.strip()
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(lines) > 0, "MANIFEST_SHA256.txt is empty"

    passed = 0
    failed = []
    for ln in lines:
        parts = re.split(r"\s+", ln, maxsplit=1)
        assert len(parts) == 2, f"Malformed manifest line: {ln}"
        expected_hash, rel_posix = parts[0].lower(), parts[1].strip().lstrip("*").replace("\\", "/")
        fp = REPO_ROOT.joinpath(*rel_posix.split("/"))
        if not fp.exists():
            failed.append({"file": rel_posix, "reason": "MISSING"})
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != expected_hash:
            failed.append({"file": rel_posix, "expected": expected_hash, "actual": actual_hash})
        else:
            passed += 1

    print(f"  Verified {passed}/{len(lines)} files (failed={len(failed)})")
    assert len(failed) == 0, f"SHA-256 mismatches detected: {failed[:5]}"
    return {"status": "PASS", "total_files": len(lines), "passed": passed, "failed": 0}


def check_2_five_seed_icc() -> dict:
    print("\n[Check 2/6] Independent 5-Seed 256-Tile ICC(2,1) Recomputation (All 207 & >=5,000-Tile n=98)")
    df_pred = pd.read_csv(SOURCE_DATA_DIR / "phase2d_5seed_icc" / "CPTAC3_256Tile_5Seed_PerSlide_Predictions.csv")
    df_ovlp = pd.read_csv(SOURCE_DATA_DIR / "phase2d_5seed_icc" / "CPTAC3_256Tile_5Seed_SlideTileOverlap_Audit.csv").set_index("patientId")
    df_04e = pd.read_csv(SOURCE_DATA_DIR / "statistical_audits" / "04e_Phase2D_5Seed_ICC_Verified_Summary.csv")
    df_t2c = pd.read_csv(SOURCE_DATA_DIR / "tables" / "Table2C_TRIPOD_Calibration_and_5Seed_ICC_Stability.csv")

    all_pids = sorted(df_pred["patientId"].unique().tolist())
    ultra_pids = sorted(df_ovlp[(df_ovlp["min_tiles_drawn"] >= 256) & (df_ovlp["total_tissue_candidates"] >= 5000)].index.tolist())
    assert len(all_pids) == 207, f"Expected 207 slides, got {len(all_pids)}"
    assert len(ultra_pids) == 98, f"Expected 98 ultra-large slides, got {len(ultra_pids)}"

    max_diff_04e = 0.0
    max_diff_t2c = 0.0
    all_iccs = {}
    ultra_iccs = {}

    for head in HEADS_8:
        piv_all = df_pred.pivot(index="patientId", columns="seed", values=head).loc[all_pids]
        piv_u = piv_all.loc[ultra_pids]
        icc_all = compute_icc_2_1(piv_all.values)
        icc_u = compute_icc_2_1(piv_u.values)
        all_iccs[head] = round(icc_all, 4)
        ultra_iccs[head] = round(icc_u, 4)

        ref_all = float(df_04e[(df_04e["Subset"] == "All_Completed_Slides") & (df_04e["Target_Head"] == head)]["ICC_2_1_Agreement"].iloc[0])
        ref_u = float(df_04e[(df_04e["Subset"] == "UltraLargeSlides_CandGE5000") & (df_04e["Target_Head"] == head)]["ICC_2_1_Agreement"].iloc[0])
        max_diff_04e = max(max_diff_04e, abs(icc_all - ref_all), abs(icc_u - ref_u))

        t2c_row = df_t2c[df_t2c["Target or Model"] == HEAD_TO_TABLE2C[head]].iloc[0]
        m_all = re.search(r"ICC\(2,1\)=([0-9.]+)", str(t2c_row["Primary Reliability Metric"]))
        m_u = re.search(r"ICC=([0-9.]+)", str(t2c_row["Secondary Metric or CI"]))
        assert m_all and m_u, f"Could not parse Table 2C ICC for {head}"
        max_diff_t2c = max(max_diff_t2c, abs(icc_all - float(m_all.group(1))), abs(icc_u - float(m_u.group(1))))
        print(f"  {head:22s}: All-207 ICC={icc_all:.4f} (04e={ref_all:.4f}) | >=5k-tile n=98 ICC={icc_u:.4f} (04e={ref_u:.4f})")

    assert max_diff_04e < 1e-4, f"ICC mismatch vs 04e: {max_diff_04e}"
    assert max_diff_t2c < 1e-4, f"ICC mismatch vs Table 2C: {max_diff_t2c}"
    all_min, all_max = min(all_iccs.values()), max(all_iccs.values())
    u_min, u_max = min(ultra_iccs.values()), max(ultra_iccs.values())
    assert abs(all_min - 0.9907) < 1e-4 and abs(all_max - 0.9948) < 1e-4
    assert abs(u_min - 0.9858) < 1e-4 and abs(u_max - 0.9923) < 1e-4
    print(f"  Range All-207: {all_min:.4f}-{all_max:.4f} | Range >=5,000-tile (n=98): {u_min:.4f}-{u_max:.4f} | max_diff={max(max_diff_04e, max_diff_t2c):.2e}")
    return {
        "status": "PASS",
        "n_all_slides": len(all_pids),
        "n_ultra_large_slides": len(ultra_pids),
        "all_207_range": [all_min, all_max],
        "ultra_large_98_range": [u_min, u_max],
        "max_abs_diff_vs_04e": round(max_diff_04e, 6),
        "max_abs_diff_vs_table2c": round(max_diff_t2c, 6),
        "icc_all_207": all_iccs,
        "icc_ultra_98": ultra_iccs,
    }


def check_3_blind_egfr_wes_auc() -> dict:
    print("\n[Check 3/6] Independent Blind CPTAC-3 EGFR WES ROC-AUC Recomputation")
    cp = pd.read_csv(SOURCE_DATA_DIR / "model_predictions" / "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv")
    gm = pd.read_csv(SOURCE_DATA_DIR / "statistical_audits" / "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")
    t2a = pd.read_csv(SOURCE_DATA_DIR / "tables" / "Table2A_PureUNI2h_CrossHospital_Omics_and_DeltaR2.csv")

    merged = cp.merge(gm, on="patientId", how="inner", suffixes=("", "_wes"))
    assert len(merged) == 207, f"Expected 207 merged CPTAC-3 cases, got {len(merged)}"

    w1 = merged[merged["cptac3_wave"] == "Wave1_Discovery99_MS"]
    w2 = merged[merged["cptac3_wave"].str.contains("Wave2", na=False)]

    auc_full = float(roc_auc_score(merged["GDC_Mut_EGFR"], merged["PureUNI2h_Prob_Mut_EGFR"]))
    auc_w2 = float(roc_auc_score(w2["GDC_Mut_EGFR"], w2["PureUNI2h_Prob_Mut_EGFR"]))
    auc_w1_gdc = float(roc_auc_score(w1["GDC_Mut_EGFR"], w1["PureUNI2h_Prob_Mut_EGFR"]))
    auc_w1_gil = float(roc_auc_score(w1["Gillette_Mut_EGFR"], w1["PureUNI2h_Prob_Mut_EGFR"]))

    n_full_mut = int(merged["GDC_Mut_EGFR"].sum())
    n_w2_mut = int(w2["GDC_Mut_EGFR"].sum())
    n_w1_gdc_mut = int(w1["GDC_Mut_EGFR"].sum())
    n_w1_gil_mut = int(w1["Gillette_Mut_EGFR"].sum())

    # Compare against Table 2A Wave-2 (0.804) & Wave-1 Gillette (0.812) & Full-207 (0.807)
    w2_t2a_str = str(t2a[t2a["External or CV Target"].str.contains("GDC WES EGFR Mutation", na=False)]["Med-AUC (95% CI)"].iloc[0])
    w2_t2a = float(re.search(r"([0-9.]+)", w2_t2a_str).group(1))
    assert abs(auc_full - 0.8065) < 0.0005 and abs(round(auc_full, 3) - 0.807) < 1e-6
    assert abs(auc_w2 - 0.8044) < 0.0005 and abs(auc_w2 - w2_t2a) < 0.001
    assert abs(auc_w1_gdc - 0.8092) < 0.0005
    assert abs(auc_w1_gil - 0.8122) < 0.0005

    print(f"  Full-207 GDC WES       (n={len(merged)}, {n_full_mut} mut): AUC = {auc_full:.4f} (Table 2A / text = 0.807)")
    print(f"  Wave-2 Held-Out GDC    (n={len(w2)}, {n_w2_mut} mut): AUC = {auc_w2:.4f} (Table 2A = {w2_t2a:.3f})")
    print(f"  Wave-1 GDC WES         (n={len(w1)}, {n_w1_gdc_mut} mut): AUC = {auc_w1_gdc:.4f}")
    print(f"  Wave-1 Gillette/cBio   (n={len(w1)}, {n_w1_gil_mut} mut): AUC = {auc_w1_gil:.4f} (Table 2A Wave-1 = 0.812)")
    print("  Note: Wave-1 GDC WES (32/99 mut, AUC=0.8092) vs cBioPortal/Gillette WES (34/99 mut, AUC=0.8122)")
    print("        reflects the 2-case annotation difference between NCI GDC open-access MAF and Gillette et al. 2020.")
    return {
        "status": "PASS",
        "full_207_gdc": {"n": len(merged), "mut": n_full_mut, "auc": round(auc_full, 4)},
        "wave2_heldout_gdc": {"n": len(w2), "mut": n_w2_mut, "auc": round(auc_w2, 4), "table2a": w2_t2a},
        "wave1_gdc": {"n": len(w1), "mut": n_w1_gdc_mut, "auc": round(auc_w1_gdc, 4)},
        "wave1_gillette_cbioportal": {"n": len(w1), "mut": n_w1_gil_mut, "auc": round(auc_w1_gil, 4)},
    }


def check_4_blind_rna_spearman() -> dict:
    print("\n[Check 4/6] Independent CPTAC-3 Full-207 & Wave-2 Blind RNA Spearman Recomputation")
    cp = pd.read_csv(SOURCE_DATA_DIR / "model_predictions" / "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv")
    df_02b = pd.read_csv(SOURCE_DATA_DIR / "statistical_audits" / "02b_Wave2_and_Full207_RNA_Primary_vs_Secondary_FDR.csv")
    t2a = pd.read_csv(SOURCE_DATA_DIR / "tables" / "Table2A_PureUNI2h_CrossHospital_Omics_and_DeltaR2.csv")
    w2 = cp[cp["cptac3_wave"].str.contains("Wave2", na=False)]

    specs = [
        ("Primary", "PureUNI2h_CD8_Effector_CTL", "GDC_CD8_Effector_CTL", "GDC RNA CD8 Effector CTL", 0.583, 0.634),
        ("Primary", "PureUNI2h_Exclusion_ECM_CAF", "GDC_Exclusion_ECM_CAF", "GDC RNA ECM-CAF", 0.523, 0.484),
        ("Primary", "PureUNI2h_HIR_CAF_RiskScore", "GDC_HIR_CAF_5Gene", "GDC RNA SEF-5", 0.436, 0.356),
        ("Primary", "PureUNI2h_Epi_CD44v_Surrogate", "GDC_Epi_CD44v_Surrogate", "GDC RNA Epithelial CD44v–DDR1", 0.414, 0.403),
        ("Primary", "PureUNI2h_Grout_MYH11_CAF", "GDC_Pericyte_Vascular_CAF", "GDC RNA Pericyte–Vascular CAF", 0.356, 0.286),
        ("Secondary", "PureUNI2h_Exclusion_ECM_CAF", "GDC_POSTN", "GDC RNA POSTN", 0.518, 0.489),
        ("Secondary", "PureUNI2h_Exclusion_ECM_CAF", "GDC_COL11A1", "GDC RNA COL11A1", 0.468, 0.460),
        ("Secondary", "PureUNI2h_Exclusion_ECM_CAF", "GDC_FAP", "GDC RNA FAP", 0.481, 0.445),
        ("Secondary", "PureUNI2h_Exclusion_ECM_CAF", "GDC_LOXL2", "GDC RNA LOXL2", 0.492, 0.428),
    ]

    results = []
    max_diff_t2a = 0.0
    for fam, pcol, tcol, t2a_target, exp_full, exp_w2 in specs:
        r_full = float(stats.spearmanr(cp[pcol], cp[tcol], nan_policy="omit").statistic)
        r_w2 = float(stats.spearmanr(w2[pcol], w2[tcol], nan_policy="omit").statistic)

        t2a_row = t2a[
            (t2a["External or CV Target"] == t2a_target)
            & (t2a["Cohort and Endpoint Family"].str.contains("Wave-2", na=False))
        ]
        assert len(t2a_row) == 1, f"Expected 1 Table 2A Wave-2 match for {t2a_target}, got {len(t2a_row)}"
        t2a_w2 = float(str(t2a_row["Spearman ρ or Metric"].iloc[0]).replace("+", ""))
        diff_w2 = abs(r_w2 - t2a_w2)
        diff_full = abs(r_full - exp_full)
        max_diff_t2a = max(max_diff_t2a, diff_w2)

        assert diff_w2 < 0.001, f"Wave-2 Spearman mismatch for {t2a_target}: live={r_w2:.4f} vs Table2A={t2a_w2:.4f}"
        assert diff_full < 0.001, f"Full-207 Spearman mismatch for {t2a_target}: live={r_full:.4f} vs expected={exp_full:.4f}"
        print(f"  [{fam:9s}] {t2a_target:30s}: Full-207={r_full:+.4f} | Wave-2={r_w2:+.4f} (Table 2A={t2a_w2:+.3f})")
        results.append({
            "family": fam,
            "target": t2a_target,
            "full207_rho": round(r_full, 4),
            "wave2_rho": round(r_w2, 4),
            "table2a_wave2_rho": t2a_w2,
        })

    assert len(df_02b) >= 18, "Unexpected 02b row count"
    return {"status": "PASS", "n_targets": len(results), "max_abs_diff_vs_table2a": round(max_diff_t2a, 5), "targets": results}


def check_5_cox_os_and_interaction() -> dict:
    print("\n[Check 5/6] Independent CPTAC-3 Multivariable Cox OS & Genotype Interaction Recomputation")
    cp = pd.read_csv(SOURCE_DATA_DIR / "model_predictions" / "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv")
    gm = pd.read_csv(SOURCE_DATA_DIR / "statistical_audits" / "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv")

    m = cp[cp["OS_years"] > 0].merge(
        gm[["patientId", "GDC_Mut_EGFR", "GDC_Mut_KRAS"]], on="patientId", how="left"
    ).copy()
    m["Age_z"] = zscore(m["Age_num"])
    m["CD8_Hi"] = (m["PureUNI2h_CD8_Effector_CTL"] >= m["PureUNI2h_CD8_Effector_CTL"].median()).astype(int)
    m["EGFR_WT"] = (m["GDC_Mut_EGFR"] == 0).astype(float)

    def fit_one(df_s: pd.DataFrame, covs: list[str], pred_col: str = "PureUNI2h_Exclusion_ECM_CAF") -> tuple[int, int, float, float]:
        d = df_s[["OS_years", "OS_event", pred_col] + covs].dropna().copy()
        d["x"] = zscore(d[pred_col])
        cph = CoxPHFitter(penalizer=0.01).fit(
            d[["OS_years", "OS_event", "x"] + covs], duration_col="OS_years", event_col="OS_event"
        )
        return len(d), int(d["OS_event"].sum()), float(cph.hazard_ratios_["x"]), float(cph.summary.loc["x", "p"])

    out = {}
    specs = [
        ("full_os", "CPTAC-3 Full OS", m, ["Stage_High", "Age_z", "Male"], 205, 55, 1.414, 0.0102),
        ("egfr_wt_os", "CPTAC-3 EGFR-WT OS", m[m["GDC_Mut_EGFR"] == 0], ["Stage_High", "Age_z", "Male"], 141, 38, 1.679, 0.0023),
        ("egfr_mut_os", "CPTAC-3 EGFR-Mut OS", m[m["GDC_Mut_EGFR"] == 1], ["Stage_High", "Age_z", "Male"], 64, 17, 0.908, 0.6898),
        ("cd8_high_os", "Virtual CD8-High OS", m[m["CD8_Hi"] == 1], ["Stage_High", "Age_z", "Male"], 103, 33, 1.929, 0.0007),
        ("cd8_low_os", "Virtual CD8-Low OS", m[m["CD8_Hi"] == 0], ["Stage_High", "Age_z", "Male"], 102, 22, 0.994, 0.9771),
        ("stage12_os", "Stage I-II OS", m[m["Stage_High"] == 0], ["Age_z", "Male"], 160, 38, 1.467, 0.0145),
    ]
    for key, label, df_s, covs, exp_n, exp_ev, exp_hr, exp_p in specs:
        n, ev, hr, p = fit_one(df_s, covs)
        assert n == exp_n and ev == exp_ev, f"{label}: expected N={exp_n}/ev={exp_ev}, got N={n}/ev={ev}"
        assert abs(hr - exp_hr) < 0.005, f"{label}: HR mismatch {hr:.4f} vs {exp_hr:.4f}"
        assert abs(p - exp_p) < 0.002, f"{label}: P mismatch {p:.5f} vs {exp_p:.5f}"
        print(f"  {label:24s} (n={n:3d}, deaths={ev:2d}): HR = {hr:.4f}, P = {p:.5f}")
        out[key] = {"n": n, "deaths": ev, "hr": round(hr, 4), "p": round(p, 5)}

    di = m[["OS_years", "OS_event", "PureUNI2h_Exclusion_ECM_CAF", "EGFR_WT", "Stage_High", "Age_z", "Male"]].dropna().copy()
    di["x"] = zscore(di["PureUNI2h_Exclusion_ECM_CAF"])
    di["Int_WT"] = di["x"] * di["EGFR_WT"]
    cph_int = CoxPHFitter(penalizer=0.01).fit(
        di[["OS_years", "OS_event", "x", "EGFR_WT", "Int_WT", "Stage_High", "Age_z", "Male"]],
        duration_col="OS_years",
        event_col="OS_event",
    )
    hr_int = float(cph_int.hazard_ratios_["Int_WT"])
    p_int = float(cph_int.summary.loc["Int_WT", "p"])
    assert len(di) == 205 and abs(hr_int - 1.794) < 0.005 and abs(p_int - 0.0268) < 0.001
    print(f"  {'ECM-CAF x EGFR-WT Int':24s} (n={len(di):3d}, deaths={int(di['OS_event'].sum()):2d}): HR = {hr_int:.4f}, P = {p_int:.5f}")
    out["ecm_x_egfrwt_interaction"] = {"n": len(di), "deaths": int(di["OS_event"].sum()), "hr": round(hr_int, 4), "p": round(p_int, 5)}
    return {"status": "PASS", "models": out}


def check_6_ph_and_tables() -> dict:
    print("\n[Check 6/6] 44/44 Core Cox Schoenfeld PH Tests & Bundled Table Integrity")
    df_ph = pd.read_csv(SOURCE_DATA_DIR / "statistical_audits" / "03d_All_Core_Cox_Schoenfeld_PH_Tests.csv")
    n_models = len(df_ph)
    n_pass = int((df_ph["PH_Global_P"] >= 0.05).sum())
    ph_min = float(df_ph["PH_Global_P"].min())
    ph_max = float(df_ph["PH_Global_P"].max())
    assert n_models == 44 and n_pass == 44, f"Expected 44/44 PH pass, got {n_pass}/{n_models}"
    assert ph_min >= 0.05
    print(f"  Core Cox Schoenfeld PH: {n_pass}/{n_models} models pass Global PH P >= 0.05 (range {ph_min:.4f}-{ph_max:.4f})")

    table_checks = {}
    for rel in [
        "tables/Table1_Clinical_Pathological_Baseline_Cohorts_Revised.csv",
        "tables/Table2A_PureUNI2h_CrossHospital_Omics_and_DeltaR2.csv",
        "tables/Table2B_PureUNI2h_Multivariable_Survival_Confounding_PH.csv",
        "tables/Table2C_TRIPOD_Calibration_and_5Seed_ICC_Stability.csv",
    ]:
        df = pd.read_csv(SOURCE_DATA_DIR / rel)
        assert len(df) > 0 and len(df.columns) > 0, f"Empty table: {rel}"
        table_checks[Path(rel).name] = {"rows": len(df), "cols": len(df.columns)}
        print(f"  Table OK: {Path(rel).name} ({len(df)} rows x {len(df.columns)} cols)")

    supp_xlsx = SOURCE_DATA_DIR / "tables" / "Supplementary_Tables_S1_to_S8_Revised.xlsx"
    wb = openpyxl.load_workbook(supp_xlsx, read_only=True)
    sheet_names = list(wb.sheetnames)
    empty_sheets = []
    for sn in sheet_names:
        ws = wb[sn]
        has_data = any(any(v is not None for v in row) for row in ws.iter_rows(min_row=2, max_row=5, values_only=True))
        if not has_data:
            empty_sheets.append(sn)
    wb.close()
    assert len(sheet_names) == 52, f"Expected 52 sheets in Supplementary_Tables_S1_to_S8_Revised.xlsx, got {len(sheet_names)}"
    assert len(empty_sheets) == 0, f"Empty supplementary sheets detected: {empty_sheets}"
    print(f"  Supplementary Workbook OK: {len(sheet_names)}/52 non-empty sheets verified")

    return {
        "status": "PASS",
        "ph_models_passed": n_pass,
        "ph_models_total": n_models,
        "ph_global_p_range": [round(ph_min, 4), round(ph_max, 4)],
        "core_tables": table_checks,
        "supplementary_sheets_verified": len(sheet_names),
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 80)
    print("LUAD Spatial Exclusion & Pure UNI2-h — Tier 1 Zero-Download Online Verification")
    print("=" * 80)

    report = {
        "repository": "luad-spatial-exclusion-pure-uni2h",
        "zenodo_doi": "10.5281/zenodo.24943741",
        "checks": {},
    }
    report["checks"]["check_1_manifest_sha256"] = check_1_manifest_sha256()
    report["checks"]["check_2_five_seed_icc"] = check_2_five_seed_icc()
    report["checks"]["check_3_blind_egfr_wes_auc"] = check_3_blind_egfr_wes_auc()
    report["checks"]["check_4_blind_rna_spearman"] = check_4_blind_rna_spearman()
    report["checks"]["check_5_cox_os_and_interaction"] = check_5_cox_os_and_interaction()
    report["checks"]["check_6_ph_and_tables"] = check_6_ph_and_tables()

    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = elapsed
    report["overall_status"] = "PASS"

    out_dir = resolve_output_dir("")
    out_json = out_dir / "verification_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"ALL VERIFICATION CHECKS PASSED (6/6 checks in {elapsed:.2f}s)")
    print(f"Report saved to: {out_json}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
