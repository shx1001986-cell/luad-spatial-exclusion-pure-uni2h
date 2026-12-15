"""
Independent Forensic Verification & Extended Downstream Clinical Stability Audit
for Colab Phase II-D 256-Tile 5-Seed Random-Sampling Sensitivity (All 207 CPTAC-3 Slides).

Outputs:
  - revision_workspace/02_new_analyses/04e_Phase2D_5Seed_ICC_Verified_Summary.csv
  - revision_workspace/02_new_analyses/04f_Phase2D_5Seed_Extended_Downstream_Stability.csv
  - revision_workspace/02_new_analyses/04g_Phase2D_Slide_Sampling_Coverage_Audit.csv
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repo_paths import resolve_input, resolve_output_dir

warnings.filterwarnings("ignore")

OUT_DIR = resolve_output_dir("02_new_analyses")

HEADS = [
    "Exclusion_ECM_CAF",
    "HIR_CAF_RiskScore",
    "Grout_MYH11_CAF",
    "Epi_CD44v_Surrogate",
    "Exon_v8_10_Inclusion",
    "CD8_Effector_CTL",
    "TIDE_Exclusion",
    "Prob_Mut_EGFR",
]
SEEDS = [42, 101, 202, 303, 404]


def compute_icc_2_1_and_3_1(mat):
    X = np.asarray(mat, dtype=np.float64)
    n, k = X.shape
    grand = X.mean()
    row_means = X.mean(axis=1, keepdims=True)
    col_means = X.mean(axis=0, keepdims=True)
    ss_total = np.sum((X - grand) ** 2)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    ms_r = ss_rows / max(n - 1, 1)
    ms_c = ss_cols / max(k - 1, 1)
    ms_e = ss_err / max((n - 1) * (k - 1), 1)
    icc_2_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    icc_3_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    return float(icc_2_1), float(icc_3_1)


def bootstrap_icc_ci(mat, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    i2_b, i3_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = compute_icc_2_1_and_3_1(mat[idx])
        if np.isfinite(a) and np.isfinite(b):
            i2_b.append(a)
            i3_b.append(b)
    return (
        float(np.percentile(i2_b, 2.5)),
        float(np.percentile(i2_b, 97.5)),
        float(np.percentile(i3_b, 2.5)),
        float(np.percentile(i3_b, 97.5)),
    )


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)


def fit_cox_var(df, time_col, event_col, target_col, cov_cols, penalizer=0.01):
    cols = [time_col, event_col, target_col] + cov_cols
    d = df[cols].dropna().copy()
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(d, duration_col=time_col, event_col=event_col)
    hr = float(np.exp(cph.params_[target_col]))
    p = float(cph.summary.loc[target_col, "p"])
    ci_lo = float(np.exp(cph.confidence_intervals_.loc[target_col].iloc[0]))
    ci_hi = float(np.exp(cph.confidence_intervals_.loc[target_col].iloc[1]))
    return len(d), int(d[event_col].sum()), hr, ci_lo, ci_hi, p


def main():
    print("=" * 80)
    print("FORENSIC AUDIT: PHASE II-D 256-TILE 5-SEED ICC & EXTENDED DOWNSTREAM STABILITY")
    print("=" * 80)

    # 1. Load all inputs (core inputs bundled in source_data/; Wave-1 MS tables optional for Tier 2)
    df_pred = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/phase2d_5seed_icc/CPTAC3_256Tile_5Seed_PerSlide_Predictions.csv",
         "phase2d_5seed_icc/CPTAC3_256Tile_5Seed_PerSlide_Predictions.csv",
         "CPTAC3_256Tile_5Seed_PerSlide_Predictions.csv"],
        description="5-seed per-slide predictions",
    ))
    df_ovlp = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/phase2d_5seed_icc/CPTAC3_256Tile_5Seed_SlideTileOverlap_Audit.csv",
         "phase2d_5seed_icc/CPTAC3_256Tile_5Seed_SlideTileOverlap_Audit.csv",
         "CPTAC3_256Tile_5Seed_SlideTileOverlap_Audit.csv"],
        description="5-seed slide tile overlap audit",
    ))
    df_colab_icc = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/phase2d_5seed_icc/CPTAC3_256Tile_5Seed_ICC_and_Spearman_Summary.csv",
         "phase2d_5seed_icc/CPTAC3_256Tile_5Seed_ICC_and_Spearman_Summary.csv",
         "CPTAC3_256Tile_5Seed_ICC_and_Spearman_Summary.csv"],
        description="5-seed ICC summary",
    ))
    df_anchor = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/phase2d_5seed_icc/CPTAC3_207_Anchor_CachedBag_Predictions.csv",
         "phase2d_5seed_icc/CPTAC3_207_Anchor_CachedBag_Predictions.csv",
         "CPTAC3_207_Anchor_CachedBag_Predictions.csv"],
        description="5-seed anchor cached-bag predictions",
    )).set_index("patientId")
    df_fid = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/phase2d_5seed_icc/Phase2D_Model_Fidelity_vs_Phase2C.csv",
         "phase2d_5seed_icc/Phase2D_Model_Fidelity_vs_Phase2C.csv",
         "Phase2D_Model_Fidelity_vs_Phase2C.csv"],
        description="Phase 2D model fidelity vs Phase 2C",
    ))

    df_p2c = pd.read_csv(resolve_input(
        ["results_GPU40x_MIL/CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv",
         "CPTAC3_207_PureUNI2h_Predictions_PerPatient.csv"],
        description="CPTAC-3 207 locked Pure UNI2-h predictions",
    )).set_index("patientId")
    df_wes = pd.read_csv(resolve_input(
        ["revision_workspace/02_new_analyses/03a_CPTAC3_207_Official_GDC_WES_Mutations.csv",
         "03a_CPTAC3_207_Official_GDC_WES_Mutations.csv"],
        description="CPTAC-3 207 official GDC WES mutations",
        prefer_output_subdir="02_new_analyses",
    )).set_index("patientId")

    w1_path = resolve_input(
        ["colab_phase2_bundle/CPTAC_FullModel_BlindTest_Master_Clean.csv",
         "CPTAC_FullModel_BlindTest_Master_Clean.csv"],
        description="Optional external Wave-1 mass-spectrometry table",
        required=False,
    )
    cp110_path = resolve_input(
        ["results_CPTAC_Proteogenomics/CPTAC_LUAD_110_Proteogenomics_Master.csv",
         "CPTAC_LUAD_110_Proteogenomics_Master.csv"],
        description="Optional external CPTAC-LUAD 110 proteogenomics master table",
        required=False,
    )
    has_external_ms = (w1_path is not None) and (cp110_path is not None)
    if not has_external_ms:
        print(
            "[INFO] External Wave-1 mass-spectrometry tables (CPTAC_FullModel_BlindTest_Master_Clean.csv / "
            "CPTAC_LUAD_110_Proteogenomics_Master.csv) were not found.\n"
            "       Running Tier 1 Core Mode (all 207-slide ICC, >=1k/>=5k subsets, anchor fidelity, "
            "EGFR AUC, Wave-2 RNA, and full CPTAC-3 OS / CD8-High / EGFR-WT 5-seed stability).\n"
            "       Optional Wave-1 MS protein & 7-covariate Delta-R2 sub-checks will be skipped "
            "(see DATA_SOURCES.md and set LUAD_DATA_ROOT for full Tier 2 re-run)."
        )

    # 2. Structural Integrity Checks
    n_rows = len(df_pred)
    n_pids = df_pred["patientId"].nunique()
    n_seeds = df_pred["seed"].nunique()
    n_nans = int(df_pred[HEADS].isna().sum().sum())
    n_dups = int(df_pred.duplicated(subset=["patientId", "seed"]).sum())
    pid_match_p2c = set(df_pred["patientId"].unique()) == set(df_p2c.index)
    pid_match_ovlp = set(df_ovlp["patientId"].unique()) == set(df_p2c.index)

    print(f"[Integrity] PerSlide rows={n_rows} (expected 1035), unique slides={n_pids}, seeds={sorted(df_pred['seed'].unique().tolist())}")
    print(f"[Integrity] NaNs in 8 heads={n_nans}, duplicates={n_dups}, 100% patientId match vs Phase2C={pid_match_p2c}, vs Overlap={pid_match_ovlp}")
    assert n_rows == 1035 and n_pids == 207 and n_seeds == 5 and n_nans == 0 and n_dups == 0
    assert pid_match_p2c and pid_match_ovlp

    # 3. Verify Phase II-D vs Phase II-C Model Fidelity independently
    print("\n[Fidelity Audit: Phase2D L4 Weights vs Original Phase2C Locked CSV on Identical Cached 207 .h5 Bags]")
    max_fid_diff = 0.0
    for _, row in df_fid.iterrows():
        h = row["Head"]
        r_local = float(stats.spearmanr(df_anchor.loc[df_p2c.index, h], df_p2c[f"PureUNI2h_{h}"]).statistic)
        pr_local = float(stats.pearsonr(df_anchor.loc[df_p2c.index, h], df_p2c[f"PureUNI2h_{h}"]).statistic)
        mad_local = float(np.max(np.abs(df_anchor.loc[df_p2c.index, h].values - df_p2c[f"PureUNI2h_{h}"].values)))
        mae_local = float(np.mean(np.abs(df_anchor.loc[df_p2c.index, h].values - df_p2c[f"PureUNI2h_{h}"].values)))
        max_fid_diff = max(max_fid_diff, abs(r_local - row["Spearman_vs_Phase2C"]))
        print(f"  {h:22s}: Spearman={r_local:.6f} (Colab={row['Spearman_vs_Phase2C']:.6f}), Pearson={pr_local:.6f}, MAE={mae_local:.4f}, MaxAbsDiff={mad_local:.4f}")
    assert max_fid_diff < 1e-5, f"Fidelity mismatch: {max_fid_diff}"
    print(f"  --> Exact local verification match (max diff = {max_fid_diff:.2e})")

    # 4. Slide Sampling Coverage & Overlap Audit
    ov = df_ovlp.set_index("patientId")
    n_lt256 = int((ov["min_tiles_drawn"] < 256).sum())
    n_ge1000 = int(((ov["min_tiles_drawn"] >= 256) & (ov["total_tissue_candidates"] >= 1000)).sum())
    n_ge5000 = int(((ov["min_tiles_drawn"] >= 256) & (ov["total_tissue_candidates"] >= 5000)).sum())
    cov_rows = []
    for col in ["total_volume_frames", "total_tissue_candidates", "unique_tiles_fetched", "unique_qc_passed", "min_tiles_drawn", "mean_pairwise_shared_tiles", "mean_pairwise_jaccard", "elapsed_sec"]:
        s = ov[col]
        cov_rows.append({
            "Metric": col,
            "N": len(s),
            "Min": round(float(s.min()), 4),
            "P05": round(float(s.quantile(0.05)), 4),
            "Q1": round(float(s.quantile(0.25)), 4),
            "Median": round(float(s.median()), 4),
            "Q3": round(float(s.quantile(0.75)), 4),
            "P95": round(float(s.quantile(0.95)), 4),
            "Max": round(float(s.max()), 4),
            "Mean": round(float(s.mean()), 4),
        })
    df_cov = pd.DataFrame(cov_rows)
    df_cov.to_csv(OUT_DIR / "04g_Phase2D_Slide_Sampling_Coverage_Audit.csv", index=False)
    print(f"\n[Coverage Audit] Slides with min_tiles_drawn < 256: {n_lt256}/207; >=256 & Cand>=1000: {n_ge1000}/207; >=256 & Cand>=5000: {n_ge5000}/207")
    print(df_cov.to_string(index=False))
    if n_lt256 > 0:
        print("  Slides with <256 tiles:", ov[ov["min_tiles_drawn"] < 256][["total_tissue_candidates", "min_tiles_drawn", "mean_pairwise_jaccard"]].to_dict("index"))

    # 5. Independent Recomputation of ICC(2,1), ICC(3,1), Pairwise Spearman, vs-Anchor & vs-OrigPhase2C_LockedCSV
    all_pids = sorted(df_p2c.index.tolist())
    large1000_pids = sorted(ov[(ov["min_tiles_drawn"] >= 256) & (ov["total_tissue_candidates"] >= 1000)].index.tolist())
    large5000_pids = sorted(ov[(ov["min_tiles_drawn"] >= 256) & (ov["total_tissue_candidates"] >= 5000)].index.tolist())

    subsets = [
        ("All_Completed_Slides", all_pids),
        ("Full256_LargeSlides_CandGE1000", large1000_pids),
        ("UltraLargeSlides_CandGE5000", large5000_pids),
    ]

    verified_rows = []
    max_icc_discrepancy = 0.0
    for sub_lbl, sub_pids in subsets:
        sub_df = df_pred[df_pred["patientId"].isin(sub_pids)]
        sub_ov = ov.loc[sub_pids]
        med_cand = float(sub_ov["total_tissue_candidates"].median())
        med_shared = float(sub_ov["mean_pairwise_shared_tiles"].median())
        med_jacc = float(sub_ov["mean_pairwise_jaccard"].median())

        for h_idx, hcol in enumerate(HEADS):
            piv = sub_df.pivot(index="patientId", columns="seed", values=hcol).loc[sub_pids]
            mat = piv.values
            icc2, icc3 = compute_icc_2_1_and_3_1(mat)
            i2_lo, i2_hi, i3_lo, i3_hi = bootstrap_icc_ci(mat, n_boot=1000, seed=42 + h_idx)

            sp_rhos, pr_rs = [], []
            for i in range(len(SEEDS)):
                for j in range(i + 1, len(SEEDS)):
                    sp_rhos.append(float(stats.spearmanr(piv[SEEDS[i]], piv[SEEDS[j]]).statistic))
                    pr_rs.append(float(stats.pearsonr(piv[SEEDS[i]], piv[SEEDS[j]]).statistic))

            # (a) vs Phase2D Cached-Bag Anchor (pure tile-sampling shift)
            anc_rhos = [float(stats.spearmanr(piv[sd], df_anchor.loc[sub_pids, hcol]).statistic) for sd in SEEDS]
            # (b) vs Original Phase2C Locked CSV (combined cross-hardware re-instantiation + random tile sampling!)
            p2c_rhos = [float(stats.spearmanr(piv[sd], df_p2c.loc[sub_pids, f"PureUNI2h_{hcol}"]).statistic) for sd in SEEDS]
            p2c_prs = [float(stats.pearsonr(piv[sd], df_p2c.loc[sub_pids, f"PureUNI2h_{hcol}"]).statistic) for sd in SEEDS]

            within_sd = float(np.median(np.std(mat, axis=1, ddof=1)))
            between_sd = float(np.std(np.mean(mat, axis=1), ddof=1))

            # Cross-check against Colab CSV for the two Colab subsets
            if sub_lbl in ("All_Completed_Slides", "Full256_LargeSlides_CandGE1000"):
                ref = df_colab_icc[(df_colab_icc["Subset"] == sub_lbl) & (df_colab_icc["Target_Head"] == hcol)].iloc[0]
                d1 = abs(round(icc2, 4) - ref["ICC_2_1_Agreement"])
                d2 = abs(round(icc3, 4) - ref["ICC_3_1_Consistency"])
                d3 = abs(round(float(np.median(sp_rhos)), 4) - ref["Pairwise_Spearman_Median"])
                d4 = abs(round(float(np.median(anc_rhos)), 4) - ref["vs_OrigPhase2C_Spearman_Median"])
                max_icc_discrepancy = max(max_icc_discrepancy, d1, d2, d3, d4)

            verified_rows.append({
                "Subset": sub_lbl,
                "Target_Head": hcol,
                "N_Slides": len(piv),
                "N_Seeds": len(SEEDS),
                "Median_Tissue_Candidates": round(med_cand, 1),
                "Median_Shared_Tiles_of_256": round(med_shared, 1),
                "Median_Pairwise_Tile_Jaccard": round(med_jacc, 4),
                "ICC_2_1_Agreement": round(icc2, 4),
                "ICC_2_1_CI_Lo": round(i2_lo, 4),
                "ICC_2_1_CI_Hi": round(i2_hi, 4),
                "ICC_3_1_Consistency": round(icc3, 4),
                "ICC_3_1_CI_Lo": round(i3_lo, 4),
                "ICC_3_1_CI_Hi": round(i3_hi, 4),
                "Pairwise_Spearman_Min": round(min(sp_rhos), 4),
                "Pairwise_Spearman_Median": round(float(np.median(sp_rhos)), 4),
                "Pairwise_Spearman_Max": round(max(sp_rhos), 4),
                "Pairwise_Pearson_Median": round(float(np.median(pr_rs)), 4),
                "vs_SameWeights_CachedBag_Spearman_Min": round(min(anc_rhos), 4),
                "vs_SameWeights_CachedBag_Spearman_Median": round(float(np.median(anc_rhos)), 4),
                "vs_SameWeights_CachedBag_Spearman_Max": round(max(anc_rhos), 4),
                "vs_OrigPhase2C_LockedCSV_Spearman_Min": round(min(p2c_rhos), 4),
                "vs_OrigPhase2C_LockedCSV_Spearman_Median": round(float(np.median(p2c_rhos)), 4),
                "vs_OrigPhase2C_LockedCSV_Spearman_Max": round(max(p2c_rhos), 4),
                "vs_OrigPhase2C_LockedCSV_Pearson_Median": round(float(np.median(p2c_prs)), 4),
                "Median_WithinSlide_SD": round(within_sd, 4),
                "BetweenSlide_SD": round(between_sd, 4),
                "Between_to_Within_SD_Ratio": round(between_sd / max(within_sd, 1e-9), 1),
            })

    df_ver = pd.DataFrame(verified_rows)
    df_ver.to_csv(OUT_DIR / "04e_Phase2D_5Seed_ICC_Verified_Summary.csv", index=False)
    print(f"\n[ICC Independent Recomputation] Max discrepancy vs Colab CSV = {max_icc_discrepancy:.6f} (PASS <= 1e-4)")
    assert max_icc_discrepancy <= 1.01e-4, f"Discrepancy too high: {max_icc_discrepancy}"

    print("\n[Ultra-Large Slide Sensitivity (Cand >= 5,000, N=%d, Med Jaccard=%.4f)]" % (
        len(large5000_pids), ov.loc[large5000_pids, "mean_pairwise_jaccard"].median()
    ))
    print(df_ver[df_ver["Subset"] == "UltraLargeSlides_CandGE5000"][[
        "Target_Head", "N_Slides", "Median_Shared_Tiles_of_256", "Median_Pairwise_Tile_Jaccard",
        "ICC_2_1_Agreement", "ICC_2_1_CI_Lo", "ICC_2_1_CI_Hi",
        "Pairwise_Spearman_Min", "Pairwise_Spearman_Max",
        "vs_OrigPhase2C_LockedCSV_Spearman_Median", "Between_to_Within_SD_Ratio"
    ]].to_string(index=False))

    # 6. Extended Downstream Multi-Omic, EGFR, Delta-R2, Mutation-Adjusted OS & EGFR-WT Stability Audit
    # Build unified clinical + WES (+ optional Wave-1 MS) + RNA base table
    base = df_p2c.copy()
    for col in ["GDC_Mut_EGFR", "GDC_Mut_KRAS", "GDC_Mut_STK11", "GDC_Mut_TP53", "Gillette_Mut_EGFR", "DOMINANT_HISTOLOGICAL_SUBTYPE"]:
        if col in df_wes.columns:
            base[col] = df_wes.loc[base.index, col]

    if has_external_ms:
        df_w1 = pd.read_csv(w1_path).set_index("patientId")
        cp110 = pd.read_csv(cp110_path).set_index("patientId")
        w1_cols = [c for c in ["Prot_Exclusion_ECM_CAF", "Prot_CD8_Effector_CTL", "Prot_Pericyte_Vascular_CAF",
                               "Prot_Epi_CD44v_Surrogate", "Prot_HIR_CAF_5Gene", "Prot_LOXL2", "Prot_FAP", "Prot_POSTN", "Prot_COL11A1",
                               "Mut_EGFR", "Mut_KRAS", "Mut_STK11"] if c in df_w1.columns]
        base_w1 = base.join(df_w1[w1_cols], how="left")
        base_w1 = base_w1.join(cp110[["SMOKING_STATUS", "REGION_OF_ORIGIN", "TSNET PURITY"]], how="left")
        base_w1["Hist_Acinar"] = (base_w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "acinar").astype(float)
        base_w1["Hist_Solid"] = (base_w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "solid").astype(float)
        base_w1["Hist_Papillary"] = (base_w1["DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "papillary").astype(float)
        base_w1["Purity"] = pd.to_numeric(base_w1["TSNET PURITY"], errors="coerce")
        base_w1["Smoker_Bin"] = base_w1["SMOKING_STATUS"].fillna("").astype(str).str.lower().apply(
            lambda s: 0.0 if ("non" in s or "never" in s) else (1.0 if ("smok" in s or "curr" in s or "form" in s) else np.nan)
        )
        base_w1["Asian_Bin"] = base_w1["REGION_OF_ORIGIN"].fillna("").astype(str).str.lower().apply(
            lambda s: 1.0 if any(k in s for k in ["asia", "china", "taiwan", "vietnam", "korea", "japan"]) else (0.0 if s not in ("nan", "") else np.nan)
        )
    else:
        base_w1 = base.copy()
        base_w1["Mut_EGFR"] = base_w1["Gillette_Mut_EGFR"]

    runs = [("Orig_Phase2C_LockedCSV", df_p2c[[f"PureUNI2h_{h}" for h in HEADS]].rename(columns={f"PureUNI2h_{h}": h for h in HEADS}))]
    runs.append(("Phase2D_L4_Anchor_CachedBag", df_anchor[HEADS]))
    for sd in SEEDS:
        sub = df_pred[df_pred["seed"] == sd].set_index("patientId").loc[base.index, HEADS]
        runs.append((f"Seed_{sd}", sub))

    ext_rows = []
    for run_lbl, pmat in runs:
        m = base_w1.copy()
        for h in HEADS:
            m[f"P_{h}"] = pmat.loc[m.index, h]

        # Wave-1 MS (n=99, only when optional external CPTAC-110 proteomics tables are present)
        if has_external_ms:
            w1 = m[m["cptac3_wave"] == "Wave1_Discovery99_MS"].dropna(subset=["Prot_Exclusion_ECM_CAF"])
            r_w1_ecm = float(stats.spearmanr(w1["P_Exclusion_ECM_CAF"], w1["Prot_Exclusion_ECM_CAF"]).statistic)
            r_w1_cd8 = float(stats.spearmanr(w1["P_CD8_Effector_CTL"], w1["Prot_CD8_Effector_CTL"]).statistic)
            r_w1_peri = float(stats.spearmanr(w1["P_Grout_MYH11_CAF"], w1["Prot_Pericyte_Vascular_CAF"]).statistic)
            r_w1_loxl2 = float(stats.spearmanr(w1["P_Exclusion_ECM_CAF"], w1["Prot_LOXL2"]).statistic)
            r_w1_fap = float(stats.spearmanr(w1["P_Exclusion_ECM_CAF"], w1["Prot_FAP"]).statistic)
            r_w1_postn = float(stats.spearmanr(w1["P_Exclusion_ECM_CAF"], w1["Prot_POSTN"]).statistic)
            r_w1_col11 = float(stats.spearmanr(w1["P_Exclusion_ECM_CAF"], w1["Prot_COL11A1"]).statistic)
        else:
            w1 = m[m["cptac3_wave"] == "Wave1_Discovery99_MS"].copy()
            r_w1_ecm = r_w1_cd8 = r_w1_peri = r_w1_loxl2 = r_w1_fap = r_w1_postn = r_w1_col11 = np.nan

        # Blind EGFR AUCs: Wave-1 (Gillette n=99 & GDC n=99), Wave-2 Unseen (GDC n=108), Full 207 (GDC n=207)
        w1_egfr_gil = w1.dropna(subset=["Mut_EGFR"])
        auc_w1_gil = float(roc_auc_score(w1_egfr_gil["Mut_EGFR"], w1_egfr_gil["P_Prob_Mut_EGFR"]))
        w1_egfr_gdc = m[m["cptac3_wave"] == "Wave1_Discovery99_MS"].dropna(subset=["GDC_Mut_EGFR"])
        auc_w1_gdc = float(roc_auc_score(w1_egfr_gdc["GDC_Mut_EGFR"], w1_egfr_gdc["P_Prob_Mut_EGFR"]))
        w2 = m[m["cptac3_wave"] != "Wave1_Discovery99_MS"].copy()
        auc_w2_egfr = float(roc_auc_score(w2["GDC_Mut_EGFR"], w2["P_Prob_Mut_EGFR"]))
        auc_full_egfr = float(roc_auc_score(m["GDC_Mut_EGFR"], m["P_Prob_Mut_EGFR"]))

        # Wave-2 RNA (n=108)
        r_w2_ecm = float(stats.spearmanr(w2["P_Exclusion_ECM_CAF"], w2["GDC_Exclusion_ECM_CAF"]).statistic)
        r_w2_cd8 = float(stats.spearmanr(w2["P_CD8_Effector_CTL"], w2["GDC_CD8_Effector_CTL"]).statistic)
        r_w2_sef5 = float(stats.spearmanr(w2["P_HIR_CAF_RiskScore"], w2["GDC_HIR_CAF_5Gene"]).statistic)
        r_w2_peri = float(stats.spearmanr(w2["P_Grout_MYH11_CAF"], w2["GDC_Pericyte_Vascular_CAF"]).statistic)

        # Wave-1 7-Covariate Delta R2 (GDC Stage, N=92, exact match to 02c)
        if has_external_ms:
            cov7_gdc = ["Hist_Acinar", "Hist_Solid", "Hist_Papillary", "Purity", "Stage_High", "Smoker_Bin", "Asian_Bin"]
            d7 = w1[["Prot_Exclusion_ECM_CAF", "P_Exclusion_ECM_CAF"] + cov7_gdc].dropna()
            X0 = sm.add_constant(d7[cov7_gdc])
            X1 = sm.add_constant(d7[cov7_gdc + ["P_Exclusion_ECM_CAF"]])
            m0 = sm.OLS(d7["Prot_Exclusion_ECM_CAF"], X0).fit()
            m1 = sm.OLS(d7["Prot_Exclusion_ECM_CAF"], X1).fit()
            dr2_n = len(d7)
            dr2_ecm = float(m1.rsquared - m0.rsquared)
            dr2_p = float(m1.pvalues["P_Exclusion_ECM_CAF"])
        else:
            dr2_n, dr2_ecm, dr2_p = 0, np.nan, np.nan

        # Survival Dataset (n=205, 55 deaths)
        os_df = m.dropna(subset=["OS_years", "OS_event", "Stage_High", "Age_num", "Male"]).copy()
        os_df = os_df[os_df["OS_years"] > 0].copy()
        os_df["z_ECM"] = zscore(os_df["P_Exclusion_ECM_CAF"])
        os_df["z_TIDE"] = zscore(os_df["P_TIDE_Exclusion"])
        os_df["z_Age"] = zscore(os_df["Age_num"])
        os_df["CD8_High"] = (os_df["P_CD8_Effector_CTL"] >= os_df["P_CD8_Effector_CTL"].median()).astype(float)
        os_df["ECM_x_CD8High"] = os_df["z_ECM"] * os_df["CD8_High"]
        os_df["EGFR_WT"] = (1.0 - os_df["GDC_Mut_EGFR"]).astype(float)
        os_df["ECM_x_EGFRWT"] = os_df["z_ECM"] * os_df["EGFR_WT"]

        # (1) Full 205 Base OS (Stage+Age+Sex)
        _, _, hr_ecm_base, _, _, p_ecm_base = fit_cox_var(os_df, "OS_years", "OS_event", "z_ECM", ["Stage_High", "z_Age", "Male"])
        _, _, hr_tide_base, _, _, p_tide_base = fit_cox_var(os_df, "OS_years", "OS_event", "z_TIDE", ["Stage_High", "z_Age", "Male"])

        # (2) Full 205 Mutation-Adjusted OS (+GDC_EGFR+KRAS+STK11)
        _, _, hr_ecm_mut, _, _, p_ecm_mut = fit_cox_var(os_df, "OS_years", "OS_event", "z_ECM", ["Stage_High", "z_Age", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS", "GDC_Mut_STK11"])
        _, _, hr_tide_mut, _, _, p_tide_mut = fit_cox_var(os_df, "OS_years", "OS_event", "z_TIDE", ["Stage_High", "z_Age", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS", "GDC_Mut_STK11"])

        # (3) CD8-High Subgroup (Base & +EGFR+KRAS) & Interaction (Base & +EGFR+KRAS)
        hi = os_df[os_df["CD8_High"] == 1].copy()
        hi["z_ECM_sub"] = zscore(hi["P_Exclusion_ECM_CAF"])
        _, _, hr_cd8hi_base, _, _, p_cd8hi_base = fit_cox_var(hi, "OS_years", "OS_event", "z_ECM_sub", ["Stage_High", "z_Age", "Male"])
        _, _, hr_cd8hi_mut, _, _, p_cd8hi_mut = fit_cox_var(hi, "OS_years", "OS_event", "z_ECM_sub", ["Stage_High", "z_Age", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"])

        _, _, hr_int_cd8_base, _, _, p_int_cd8_base = fit_cox_var(os_df, "OS_years", "OS_event", "ECM_x_CD8High", ["z_ECM", "CD8_High", "Stage_High", "z_Age", "Male"])
        _, _, hr_int_cd8_mut, _, _, p_int_cd8_mut = fit_cox_var(os_df, "OS_years", "OS_event", "ECM_x_CD8High", ["z_ECM", "CD8_High", "Stage_High", "z_Age", "Male", "GDC_Mut_EGFR", "GDC_Mut_KRAS"])

        # (4) EGFR-WT Subgroup (n=141, 38 deaths) & ECM-CAF x EGFR-WT Genotype Interaction
        ewt = os_df[os_df["EGFR_WT"] == 1].copy()
        ewt["z_ECM_ewt"] = zscore(ewt["P_Exclusion_ECM_CAF"])
        ewt["z_TIDE_ewt"] = zscore(ewt["P_TIDE_Exclusion"])
        n_ewt, ev_ewt, hr_ewt_ecm, _, _, p_ewt_ecm = fit_cox_var(ewt, "OS_years", "OS_event", "z_ECM_ewt", ["Stage_High", "z_Age", "Male"])
        _, _, hr_ewt_tide, _, _, p_ewt_tide = fit_cox_var(ewt, "OS_years", "OS_event", "z_TIDE_ewt", ["Stage_High", "z_Age", "Male"])
        _, _, hr_int_ewt, _, _, p_int_ewt = fit_cox_var(os_df, "OS_years", "OS_event", "ECM_x_EGFRWT", ["z_ECM", "EGFR_WT", "Stage_High", "z_Age", "Male"])

        ext_rows.append({
            "Run": run_lbl,
            "W1_MS_ECM_rho": round(r_w1_ecm, 4) if pd.notna(r_w1_ecm) else np.nan,
            "W1_MS_CD8_rho": round(r_w1_cd8, 4) if pd.notna(r_w1_cd8) else np.nan,
            "W1_MS_Pericyte_rho": round(r_w1_peri, 4) if pd.notna(r_w1_peri) else np.nan,
            "W1_MS_LOXL2_rho": round(r_w1_loxl2, 4) if pd.notna(r_w1_loxl2) else np.nan,
            "W1_MS_FAP_rho": round(r_w1_fap, 4) if pd.notna(r_w1_fap) else np.nan,
            "W1_MS_POSTN_rho": round(r_w1_postn, 4) if pd.notna(r_w1_postn) else np.nan,
            "W1_MS_COL11A1_rho": round(r_w1_col11, 4) if pd.notna(r_w1_col11) else np.nan,
            "W1_DeltaR2_7Cov_N92": round(dr2_ecm, 4) if pd.notna(dr2_ecm) else np.nan,
            "W1_DeltaR2_P": float(f"{dr2_p:.3e}") if pd.notna(dr2_p) else np.nan,
            "W1_EGFR_AUC_Gillette": round(auc_w1_gil, 4),
            "W1_EGFR_AUC_GDC": round(auc_w1_gdc, 4),
            "W2_Unseen_EGFR_AUC_GDC": round(auc_w2_egfr, 4),
            "Full207_EGFR_AUC_GDC": round(auc_full_egfr, 4),
            "W2_RNA_ECM_rho": round(r_w2_ecm, 4),
            "W2_RNA_CD8_rho": round(r_w2_cd8, 4),
            "W2_RNA_SEF5_rho": round(r_w2_sef5, 4),
            "W2_RNA_Pericyte_rho": round(r_w2_peri, 4),
            "OS_Full_ECM_BaseHR": round(hr_ecm_base, 3),
            "OS_Full_ECM_BaseP": round(p_ecm_base, 5),
            "OS_Full_ECM_MutAdjHR": round(hr_ecm_mut, 3),
            "OS_Full_ECM_MutAdjP": round(p_ecm_mut, 5),
            "OS_Full_TIDE_BaseHR": round(hr_tide_base, 3),
            "OS_Full_TIDE_BaseP": round(p_tide_base, 5),
            "OS_Full_TIDE_MutAdjHR": round(hr_tide_mut, 3),
            "OS_Full_TIDE_MutAdjP": round(p_tide_mut, 5),
            "OS_CD8Hi_ECM_BaseHR": round(hr_cd8hi_base, 3),
            "OS_CD8Hi_ECM_BaseP": round(p_cd8hi_base, 5),
            "OS_CD8Hi_ECM_MutAdjHR": round(hr_cd8hi_mut, 3),
            "OS_CD8Hi_ECM_MutAdjP": round(p_cd8hi_mut, 5),
            "OS_Int_ECMxCD8Hi_BaseHR": round(hr_int_cd8_base, 3),
            "OS_Int_ECMxCD8Hi_BaseP": round(p_int_cd8_base, 5),
            "OS_Int_ECMxCD8Hi_MutAdjHR": round(hr_int_cd8_mut, 3),
            "OS_Int_ECMxCD8Hi_MutAdjP": round(p_int_cd8_mut, 5),
            "OS_EGFRWT_N": n_ewt,
            "OS_EGFRWT_Deaths": ev_ewt,
            "OS_EGFRWT_ECM_HR": round(hr_ewt_ecm, 3),
            "OS_EGFRWT_ECM_P": round(p_ewt_ecm, 5),
            "OS_EGFRWT_TIDE_HR": round(hr_ewt_tide, 3),
            "OS_EGFRWT_TIDE_P": round(p_ewt_tide, 5),
            "OS_Int_ECMxEGFRWT_HR": round(hr_int_ewt, 3),
            "OS_Int_ECMxEGFRWT_P": round(p_int_ewt, 5),
        })

    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(OUT_DIR / "04f_Phase2D_5Seed_Extended_Downstream_Stability.csv", index=False)

    print("\n[Extended 5-Seed Downstream Stability Summary (Seeds 42, 101, 202, 303, 404)]")
    seeds_only = df_ext[df_ext["Run"].str.startswith("Seed_")]
    orig_row = df_ext[df_ext["Run"] == "Orig_Phase2C_LockedCSV"].iloc[0]
    key_cols = [
        "W1_MS_ECM_rho", "W1_MS_CD8_rho", "W1_MS_Pericyte_rho", "W1_MS_LOXL2_rho", "W1_MS_FAP_rho",
        "W1_DeltaR2_7Cov_N92", "W1_EGFR_AUC_GDC", "W2_Unseen_EGFR_AUC_GDC", "Full207_EGFR_AUC_GDC",
        "W2_RNA_ECM_rho", "W2_RNA_CD8_rho", "W2_RNA_SEF5_rho",
        "OS_Full_ECM_BaseHR", "OS_Full_ECM_BaseP", "OS_Full_ECM_MutAdjHR", "OS_Full_ECM_MutAdjP",
        "OS_CD8Hi_ECM_BaseHR", "OS_CD8Hi_ECM_BaseP", "OS_CD8Hi_ECM_MutAdjHR", "OS_CD8Hi_ECM_MutAdjP",
        "OS_Int_ECMxCD8Hi_BaseHR", "OS_Int_ECMxCD8Hi_BaseP", "OS_Int_ECMxCD8Hi_MutAdjHR", "OS_Int_ECMxCD8Hi_MutAdjP",
        "OS_EGFRWT_ECM_HR", "OS_EGFRWT_ECM_P", "OS_EGFRWT_TIDE_HR", "OS_EGFRWT_TIDE_P",
        "OS_Int_ECMxEGFRWT_HR", "OS_Int_ECMxEGFRWT_P",
    ]
    for c in key_cols:
        mn, md, mx = seeds_only[c].min(), seeds_only[c].median(), seeds_only[c].max()
        print(f"  {c:28s}: Orig={orig_row[c]} | 5-Seed Range = [{mn} .. {mx}] (med={md})")

    print("\n[Combined End-to-End Concordance vs Original Locked Phase II-C CSV (All 207 Slides)]")
    print(df_ver[df_ver["Subset"] == "All_Completed_Slides"][[
        "Target_Head", "ICC_2_1_Agreement", "ICC_2_1_CI_Lo", "ICC_2_1_CI_Hi",
        "Pairwise_Spearman_Min", "Pairwise_Spearman_Max",
        "vs_SameWeights_CachedBag_Spearman_Median",
        "vs_OrigPhase2C_LockedCSV_Spearman_Min", "vs_OrigPhase2C_LockedCSV_Spearman_Median", "vs_OrigPhase2C_LockedCSV_Spearman_Max"
    ]].to_string(index=False))

    print("\nALL PHASE II-D FORENSIC CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
