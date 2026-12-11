"""
Phase 3D.1 Step 6 - Population Audit, Non-ML Comparison, Statistical Revalidation (Friedman,
Wilcoxon-Holm, SKU-Cluster Bootstrap, MASE Audit), Independent COPRAS Revalidation & Sensitivity,
and Robustness Analysis.

All outputs are computed dynamically from verified Phase 3D.1 CSVs and raw/panel data (no
hard-coded Phase 3D numbers).

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d1\\step6_stats_copras_population_robustness.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3d1_context import (  # noqa: E402
    COPRAS_DIR,
    META_DIR,
    NONML_DIR,
    OPS_DIR,
    OUT_DIR,
    POP_DIR,
    ROBUST_DIR,
    STATS_DIR,
    build_cv_context,
    wape,
)
from prepare_mendeley_ts import TRAIN_END_REL_WEEK  # noqa: E402
from train_mendeley_models import CV_FOLDS  # noqa: E402
from phase3d_common import (  # noqa: E402
    ALL_16_MODELS,
    NON_ML_MODEL_NAMES,
    P3D_ROOT,
    RANDOM_SEED,
    SEGMENTS_ORDER,
    compute_naive_denom_upto,
    format_p_from_ln,
    holm_log_adjust,
    ln_p_two_sided_from_z,
)
from step3_copras_mcdm import WEIGHT_CONFIGS  # noqa: E402
from run_phase3d_final_audit import chi2_df15_exact_logsf, pure_copras_calc  # noqa: E402

MODELS = [m["model"] for m in ALL_16_MODELS]


def independent_copras_verify(X: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Independent scalar-loop COPRAS implementation to cross-check pure_copras_calc."""
    n_alt, n_crit = X.shape
    col_sums = [sum(float(X[i, j]) for i in range(n_alt)) for j in range(n_crit)]
    D = np.zeros_like(X, dtype=float)
    W_D = np.zeros_like(X, dtype=float)
    S_minus = np.zeros(n_alt, dtype=float)
    for i in range(n_alt):
        for j in range(n_crit):
            D[i, j] = X[i, j] / col_sums[j]
            W_D[i, j] = w[j] * D[i, j]
            S_minus[i] += W_D[i, j]
    s_min = min(S_minus)
    sum_s = sum(S_minus)
    inv_sum = sum(s_min / s for s in S_minus)
    Q = np.array([(s_min * sum_s) / (s * inv_sum) for s in S_minus], dtype=float)
    q_max = max(Q)
    U = np.array([100.0 * q / q_max for q in Q], dtype=float)
    return {"D": D, "W_D": W_D, "S_minus": S_minus, "Q": Q, "U": U}


def main() -> None:
    t0 = time.perf_counter()
    ctx = build_cv_context()
    panel_union = ctx["panel_union"]
    fold_metas = ctx["fold_metas"]
    cv_df = ctx["cv_df"]
    ab30 = ctx["ab30"]
    m30 = fold_metas[30].set_index("product_id")

    df_pred = pd.read_csv(
        os.path.join(OUT_DIR, "phase3d1_corrected_prediction_results.csv"),
        dtype={"sku_id": str, "model_name": str},
        low_memory=False,
    )
    df_comp = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_corrected_model_comparison.csv"))
    df_ops = pd.read_csv(os.path.join(OPS_DIR, "phase3d1_operational_benchmark.csv"))

    # =========================================================================
    # 1. POPULATION CHANGE & KEY PARITY AUDIT (527/5,876 vs 508/5,921)
    # =========================================================================
    eval_skus_527 = set(cv_df["product_id"].unique())
    p3d_cv = panel_union[
        (panel_union["relative_week"] >= 19)
        & (panel_union["relative_week"] <= TRAIN_END_REL_WEEK)
        & (~panel_union["is_warmup_row"])
        & (panel_union["product_id"].isin(ab30))
    ].copy()
    p3d_skus_508 = set(p3d_cv["product_id"].unique())
    assert len(eval_skus_527) == 527 and len(cv_df) == 5876
    assert len(p3d_skus_508) == 508 and len(p3d_cv) == 5921

    # Verify identical evaluation keys across all 16 models in df_pred
    ref_keys = cv_df[["product_id", "relative_week", "fold"]].rename(columns={"product_id": "sku_id"}).astype({"sku_id": str, "relative_week": "int64", "fold": "int64"}).sort_values(["sku_id", "relative_week"]).reset_index(drop=True)
    for m in MODELS:
        mk = df_pred.loc[df_pred["model_name"] == m, ["sku_id", "relative_week", "fold"]].astype({"sku_id": str, "relative_week": "int64", "fold": "int64"}).sort_values(["sku_id", "relative_week"]).reset_index(drop=True)
        assert ref_keys.equals(mk), f"Evaluation key mismatch for {m}"

    only_527 = sorted(eval_skus_527 - p3d_skus_508)
    only_508 = sorted(p3d_skus_508 - eval_skus_527)
    both_skus = sorted(eval_skus_527 & p3d_skus_508)
    cv_keys_set = set(zip(cv_df["product_id"], cv_df["relative_week"]))
    p3d_keys_set = set(zip(p3d_cv["product_id"], p3d_cv["relative_week"]))

    fold_pop_rows = []
    for f in CV_FOLDS:
        cut = f["train_end"]
        mc = fold_metas[cut].set_index("product_id")
        ab_f = set(mc.index[mc["in_ab_fold"]])
        va_f = panel_union[(panel_union["relative_week"] >= f["val_start"]) & (panel_union["relative_week"] <= f["val_end"]) & (~panel_union["is_warmup_row"]) & (panel_union["product_id"].isin(ab_f))]
        va_30 = p3d_cv[(p3d_cv["relative_week"] >= f["val_start"]) & (p3d_cv["relative_week"] <= f["val_end"])]
        s_f = set(va_f["product_id"].unique())
        s_30 = set(va_30["product_id"].unique())
        ov = ab_f & ab30
        fold_pop_rows.append({
            "fold": f["fold"],
            "cutoff_week": cut,
            "val_weeks": f"{f['val_start']}..{f['val_end']}",
            "ab_skus_at_cutoff": len(ab_f),
            "eval_skus_p3d1": len(s_f),
            "eval_rows_p3d1": len(va_f),
            "eval_skus_p3d_wk30": len(s_30),
            "eval_rows_p3d_wk30": len(va_30),
            "row_delta_p3d1_minus_p3d": len(va_f) - len(va_30),
            "skus_only_in_p3d1_fold": len(s_f - s_30),
            "skus_only_in_p3d_wk30_fold": len(s_30 - s_f),
            "abc_changed_vs_wk30": sum(mc.loc[s, "abc_fold"] != m30.loc[s, "abc_fold"] for s in ov),
            "xyz_changed_vs_wk30": sum(mc.loc[s, "xyz_fold"] != m30.loc[s, "xyz_fold"] for s in ov),
            "abc_xyz_changed_vs_wk30": sum(mc.loc[s, "abc_xyz_fold"] != m30.loc[s, "abc_xyz_fold"] for s in ov),
        })
    pd.DataFrame(fold_pop_rows).to_csv(os.path.join(POP_DIR, "phase3d1_fold_population_drift.csv"), index=False)

    pop_summary = {
        "p3d1_eval_rows": len(cv_df), "p3d1_eval_skus": len(eval_skus_527),
        "p3d_eval_rows": len(p3d_cv), "p3d_eval_skus": len(p3d_skus_508),
        "shared_skus": len(both_skus),
        "skus_in_p3d1_only": len(only_527),
        "skus_in_p3d_only": len(only_508),
        "shared_sku_week_rows": len(cv_keys_set & p3d_keys_set),
        "rows_in_p3d1_only": len(cv_keys_set - p3d_keys_set),
        "rows_in_p3d_only": len(p3d_keys_set - cv_keys_set),
        "p3d1_only_skus_entered_ab_early_then_dropped_to_C_by_wk30": len(only_527),
        "p3d_only_skus_in_wk30_ab_still_in_warmup_or_below_ab_early": len(only_508),
        "all_16_models_identical_keys_verified": True,
    }
    with open(os.path.join(POP_DIR, "phase3d1_population_summary.json"), "w", encoding="utf-8") as f:
        json.dump(pop_summary, f, indent=2)

    # =========================================================================
    # 2. NON-ML DEDICATED COMPARISON
    # =========================================================================
    non_ml_df = df_comp[df_comp["model"].isin(NON_ML_MODEL_NAMES)].sort_values("WAPE").reset_index(drop=True)
    non_ml_df.to_csv(os.path.join(NONML_DIR, "phase3d1_non_ml_comparison.csv"), index=False)

    # =========================================================================
    # 3. MASE DENOMINATOR AUDIT
    # =========================================================================
    denom_18_527, sku_mase18 = compute_naive_denom_upto(panel_union[panel_union["product_id"].isin(eval_skus_527)], 18)
    denom_30_527, _ = compute_naive_denom_upto(panel_union[panel_union["product_id"].isin(eval_skus_527)], 30)
    denom_18_508, _ = compute_naive_denom_upto(panel_union[panel_union["product_id"].isin(p3d_skus_508)], 18)
    denom_30_508, _ = compute_naive_denom_upto(panel_union[panel_union["product_id"].isin(p3d_skus_508)], 30)
    mase_audit_rows = []
    for _, r in df_comp.iterrows():
        mae_v = float(r["MAE"])
        mase_v = float(r["MASE"])
        recalc = mae_v / denom_18_527
        mase_audit_rows.append({
            "model": r["model"],
            "MAE": mae_v,
            "mase_denom_pre_cv_w18_527": denom_18_527,
            "MASE_reported": mase_v,
            "MASE_recalculated": recalc,
            "abs_diff": abs(mase_v - recalc),
            "consistent_(<=1e-12)": abs(mase_v - recalc) <= 1e-12,
            "MASE_if_w30_denom_527": mae_v / denom_30_527,
        })
    df_mase = pd.DataFrame(mase_audit_rows)
    assert df_mase["consistent_(<=1e-12)"].all()
    df_mase.to_csv(os.path.join(STATS_DIR, "phase3d1_mase_audit.csv"), index=False)
    mase_meta = {
        "denom_pre_cv_w18_527skus": denom_18_527,
        "denom_full_train_w30_527skus": denom_30_527,
        "denom_pre_cv_w18_508skus_p3d": denom_18_508,
        "denom_full_train_w30_508skus_p3d": denom_30_508,
        "max_numerical_consistency_diff": float(df_mase["abs_diff"].max()),
    }
    with open(os.path.join(STATS_DIR, "phase3d1_mase_denominators.json"), "w", encoding="utf-8") as f:
        json.dump(mase_meta, f, indent=2)

    # =========================================================================
    # 4. STATISTICAL SUITE (TSB-REFERENCED WILCOXON+HOLM, 10K SKU BOOTSTRAP, FRIEDMAN)
    # =========================================================================
    sku_agg = (
        df_pred.groupby(["model_name", "sku_id"], as_index=False)
        .agg(
            n_weeks=("relative_week", "count"),
            sum_actual=("actual_demand", "sum"),
            sum_abs_err=("absolute_error", "sum"),
            sku_mae=("absolute_error", "mean"),
        )
        .sort_values(["model_name", "sku_id"])
    )
    piv_mae = sku_agg.pivot(index="sku_id", columns="model_name", values="sku_mae")[MODELS]
    piv_err = sku_agg.pivot(index="sku_id", columns="model_name", values="sum_abs_err")[MODELS]
    piv_act = sku_agg.pivot(index="sku_id", columns="model_name", values="sum_actual")[MODELS]
    piv_nw = sku_agg.pivot(index="sku_id", columns="model_name", values="n_weeks")[MODELS]
    assert not piv_mae.isna().any().any()

    common_skus = piv_mae.index.to_numpy()
    n_skus = len(common_skus)
    bal_mask = (piv_nw.iloc[:, 0] == 12).to_numpy()
    n_bal = int(np.sum(bal_mask))
    den18 = np.array([sku_mase18.get(str(s), np.nan) for s in common_skus], dtype=float)
    valid_m18 = np.isfinite(den18) & (den18 > 0)
    piv_mase18 = piv_mae.loc[valid_m18].div(den18[valid_m18], axis=0)
    sum_act_vec = piv_act.iloc[:, 0].to_numpy(dtype=float)

    best_ml_m = str(df_comp[df_comp["model_type"] == "ML"].sort_values("WAPE").iloc[0]["model"])
    tsb_challengers = [m for m in MODELS if m != "tsb"]
    sec_pairs = [
        (best_ml_m, "extra_trees"),
        (best_ml_m, "xgboost"),
        ("extra_trees", "xgboost"),
        ("moving_avg_4w", best_ml_m),
        ("croston_classic", best_ml_m),
        ("arima", "ets_guarded"),
    ]
    all_pairs = [("tsb", ch, "primary_tsb_vs_challenger") for ch in tsb_challengers]
    seen = {("tsb", ch) for ch in tsb_challengers}
    for a, b in sec_pairs:
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            all_pairs.append((a, b, "secondary_comparison"))

    rng = np.random.default_rng(RANDOM_SEED)
    wil_rows, boot_rows = [], []
    for ma, mb, grp_tag in all_pairs:
        mae_a = piv_mae[ma].to_numpy(dtype=float)
        mae_b = piv_mae[mb].to_numpy(dtype=float)
        err_a = piv_err[ma].to_numpy(dtype=float)
        err_b = piv_err[mb].to_numpy(dtype=float)
        diff = mae_a - mae_b
        nz_mask = diff != 0.0
        nz_diff = diff[nz_mask]
        n_nz = int(np.sum(nz_mask))
        n_ties = len(diff) - n_nz
        wins_a = int(np.sum(diff < 0.0))
        wins_b = int(np.sum(diff > 0.0))

        ranks = rankdata(np.abs(nz_diff))
        _, cnts = np.unique(ranks, return_counts=True)
        tie_sum = float(np.sum(cnts ** 3 - cnts))
        w_plus = float(np.sum(ranks[nz_diff > 0.0]))
        w_minus = float(np.sum(ranks[nz_diff < 0.0]))
        r_rb = float((w_plus - w_minus) / (w_plus + w_minus))
        mu_w = n_nz * (n_nz + 1.0) / 4.0
        var_w = (n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0)) / 24.0 - tie_sum / 48.0
        z_signed = float((w_plus - mu_w) / math.sqrt(var_w))
        ln_p = ln_p_two_sided_from_z(z_signed)

        wb = wilcoxon(mae_a[bal_mask] - mae_b[bal_mask], zero_method="wilcox", alternative="two-sided", method="approx")
        ln_p_bal = ln_p_two_sided_from_z(float(getattr(wb, "zstatistic", 0.0)))
        wm = wilcoxon(piv_mase18[ma].to_numpy(dtype=float) - piv_mase18[mb].to_numpy(dtype=float), zero_method="wilcox", alternative="two-sided", method="approx")
        ln_p_m18 = ln_p_two_sided_from_z(float(getattr(wm, "zstatistic", 0.0)))

        # 10,000-iteration SKU-cluster bootstrap (resampling SKUs, not rows)
        b_idx = rng.integers(0, n_skus, size=(10000, n_skus))
        b_mae = np.mean(diff[b_idx], axis=1)
        b_wape = 100.0 * (np.sum(err_a[b_idx], axis=1) - np.sum(err_b[b_idx], axis=1)) / np.sum(sum_act_vec[b_idx], axis=1)
        pooled_w_diff = float(100.0 * (np.sum(err_a) - np.sum(err_b)) / np.sum(sum_act_vec))

        wil_rows.append({
            "comparison_group": grp_tag, "pair_label": f"{ma} vs {mb}", "model_a": ma, "model_b": mb,
            "n_paired_skus": n_skus, "n_nonzero_diffs": n_nz, "n_zero_ties": n_ties,
            "wins_model_a": wins_a, "wins_model_b": wins_b, "win_rate_a_excl_ties": float(wins_a / n_nz) if n_nz else 0.5,
            "W_plus": w_plus, "W_minus": w_minus, "z_signed": z_signed,
            "ln_raw_p": ln_p, "raw_p_formatted": format_p_from_ln(ln_p), "rank_biserial_r": r_rb,
            "mean_sku_mae_diff": float(np.mean(diff)), "median_sku_mae_diff": float(np.median(diff)),
            "mae_diff_ci95_low": float(np.quantile(b_mae, 0.025)), "mae_diff_ci95_high": float(np.quantile(b_mae, 0.975)),
            "pooled_wape_diff_pp": pooled_w_diff,
            "wape_diff_ci95_low": float(np.quantile(b_wape, 0.025)), "wape_diff_ci95_high": float(np.quantile(b_wape, 0.975)),
            "balanced_n_skus": n_bal, "balanced_p_formatted": format_p_from_ln(ln_p_bal),
            "mase18_n_skus": int(valid_m18.sum()), "mase18_p_formatted": format_p_from_ln(ln_p_m18),
        })
        boot_rows.append({
            "comparison_group": grp_tag, "pair_label": f"{ma} vs {mb}", "model_a": ma, "model_b": mb,
            "n_sku_clusters": n_skus, "n_bootstrap_iters": 10000, "seed": RANDOM_SEED,
            "pooled_wape_diff_pp": pooled_w_diff,
            "wape_diff_boot_mean_pp": float(np.mean(b_wape)), "wape_diff_boot_se_pp": float(np.std(b_wape, ddof=1)),
            "wape_diff_ci95_low_pp": float(np.quantile(b_wape, 0.025)), "wape_diff_ci95_high_pp": float(np.quantile(b_wape, 0.975)),
            "wape_ci_excludes_zero": bool(np.quantile(b_wape, 0.025) > 0 or np.quantile(b_wape, 0.975) < 0),
            "mean_sku_mae_diff": float(np.mean(diff)),
            "mae_diff_ci95_low": float(np.quantile(b_mae, 0.025)), "mae_diff_ci95_high": float(np.quantile(b_mae, 0.975)),
        })

    df_wil = pd.DataFrame(wil_rows)
    prim_idx = df_wil.index[df_wil["comparison_group"] == "primary_tsb_vs_challenger"].tolist()
    _, _, p_ln_adj = holm_log_adjust([float(df_wil.loc[i, "ln_raw_p"]) for i in prim_idx])
    df_wil["holm_primary_p_formatted"] = ""
    df_wil["significant_holm_05"] = False
    for pos, i in enumerate(prim_idx):
        df_wil.loc[i, "holm_primary_p_formatted"] = format_p_from_ln(p_ln_adj[pos])
        df_wil.loc[i, "significant_holm_05"] = bool(p_ln_adj[pos] < math.log(0.05))
    _, _, all_ln_adj = holm_log_adjust(df_wil["ln_raw_p"].tolist())
    df_wil["holm_all_p_formatted"] = [format_p_from_ln(lp) for lp in all_ln_adj]
    df_wil.to_csv(os.path.join(STATS_DIR, "phase3d1_corrected_wilcoxon_results.csv"), index=False)
    df_wil.to_csv(os.path.join(OUT_DIR, "phase3d1_corrected_wilcoxon_results.csv"), index=False)
    pd.DataFrame(boot_rows).to_csv(os.path.join(STATS_DIR, "phase3d1_sku_cluster_bootstrap.csv"), index=False)

    # Friedman + 120-pair post-hoc
    mat_mae = piv_mae.to_numpy(dtype=float)
    mat_bal = piv_mae.loc[bal_mask].to_numpy(dtype=float)
    mat_m18 = piv_mase18.to_numpy(dtype=float)
    fr_rows = []
    for tag, mat in [
        (f"Primary_MAE_All_{n_skus}_SKUs", mat_mae),
        (f"Sensitivity_MAE_Balanced_{n_bal}_SKUs", mat_bal),
        (f"Sensitivity_MASE_PreCV18_{int(valid_m18.sum())}_SKUs", mat_m18),
    ]:
        N, k = mat.shape
        ranks_m = np.vstack([rankdata(mat[i, :]) for i in range(N)])
        tie_s = sum(float(np.sum(c ** 3 - c)) for i in range(N) for c in [np.unique(ranks_m[i, :], return_counts=True)[1]] if np.any(c > 1))
        Rj = ranks_m.sum(axis=0)
        ss = float(np.sum((Rj - N * (k + 1.0) / 2.0) ** 2))
        chi2_m = (12.0 * ss) / (N * k * (k + 1.0) - tie_s / (k - 1.0))
        chi2_sp, _ = friedmanchisquare(*[mat[:, j] for j in range(k)])
        assert abs(chi2_m - float(chi2_sp)) < 1e-9
        ln_pf = chi2_df15_exact_logsf(chi2_m)
        kw = chi2_m / (N * (k - 1.0))
        fid = ((N - 1.0) * chi2_m) / (N * (k - 1.0) - chi2_m)
        qa = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
        cd = qa * math.sqrt(k * (k + 1.0) / (6.0 * N))
        fr_rows.append({
            "analysis": tag, "n_sku_blocks": N, "k_models": k, "df": k - 1,
            "friedman_chi2": chi2_m, "iman_davenport_F": fid, "kendalls_W": kw,
            "ln_p_value": ln_pf, "p_value_formatted": format_p_from_ln(ln_pf), "nemenyi_CD_alpha05": cd,
        })
    avg_r = np.vstack([rankdata(mat_mae[i, :]) for i in range(mat_mae.shape[0])]).mean(axis=0)
    avg_r_m18 = np.vstack([rankdata(mat_m18[i, :]) for i in range(mat_m18.shape[0])]).mean(axis=0)
    rank_rows = [{
        "analysis": "Model_Average_Rank", "model": m, "model_type": ALL_16_MODELS[j]["type"], "family": ALL_16_MODELS[j]["family"],
        "avg_friedman_rank_mae": float(avg_r[j]), "avg_friedman_rank_mase18": float(avg_r_m18[j]),
        "mean_sku_mae": float(np.mean(mat_mae[:, j])), "median_sku_mae": float(np.median(mat_mae[:, j])),
    } for j, m in enumerate(MODELS)]
    df_fr = pd.DataFrame(fr_rows + rank_rows)
    df_fr.to_csv(os.path.join(STATS_DIR, "phase3d1_corrected_friedman_results.csv"), index=False)
    df_fr.to_csv(os.path.join(OUT_DIR, "phase3d1_corrected_friedman_results.csv"), index=False)

    cd_prim = float(fr_rows[0]["nemenyi_CD_alpha05"])
    ph_rows = []
    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            w_res = wilcoxon(mat_mae[:, i] - mat_mae[:, j], zero_method="wilcox", alternative="two-sided", method="approx")
            ln_p = ln_p_two_sided_from_z(float(getattr(w_res, "zstatistic", 0.0)))
            ph_rows.append({
                "model_a": MODELS[i], "model_b": MODELS[j], "avg_rank_a": float(avg_r[i]), "avg_rank_b": float(avg_r[j]),
                "abs_rank_diff": abs(float(avg_r[i] - avg_r[j])), "nemenyi_sig_05": abs(float(avg_r[i] - avg_r[j])) > cd_prim,
                "ln_raw_p": ln_p, "raw_p_formatted": format_p_from_ln(ln_p),
            })
    df_ph = pd.DataFrame(ph_rows)
    _, _, ph_adj = holm_log_adjust(df_ph["ln_raw_p"].tolist())
    df_ph["holm_120_p_formatted"] = [format_p_from_ln(lp) for lp in ph_adj]
    df_ph["holm_120_sig_05"] = [bool(lp < math.log(0.05)) for lp in ph_adj]
    df_ph = df_ph.sort_values("abs_rank_diff", ascending=False).reset_index(drop=True)
    df_ph.to_csv(os.path.join(STATS_DIR, "phase3d1_posthoc_120pairs.csv"), index=False)
    df_ph.to_csv(os.path.join(OUT_DIR, "phase3d1_posthoc_120pairs.csv"), index=False)

    # =========================================================================
    # 5. COPRAS REVALIDATION + INDEPENDENT VERIFICATION + DISPERSION ANALYSIS
    # =========================================================================
    merged = df_comp.merge(df_ops[["model", "full_train_sec", "cohort_pred_ms", "deployment_complexity_score"]], on="model")
    merged["model"] = pd.Categorical(merged["model"], categories=MODELS, ordered=True)
    merged = merged.sort_values("model").reset_index(drop=True)
    merged["model"] = merged["model"].astype(str)

    dm = pd.DataFrame({
        "model": merged["model"], "model_type": merged["model_type"], "family": merged["family"],
        "C1_CV_WAPE_pct": merged["WAPE"].to_numpy(dtype=float),
        "C2_Abs_CV_Bias_pct": np.abs(merged["Pct_Bias"].to_numpy(dtype=float)),
        "C3_Fold_WAPE_SD_pp": merged["fold_wape_std"].to_numpy(dtype=float),
        "C4_Cohort_Pred_Latency_ms": merged["cohort_pred_ms"].to_numpy(dtype=float),
        "C5_Full_Train_Time_s": np.maximum(merged["full_train_sec"].to_numpy(dtype=float), 1e-4),
        "C6_Deployment_Complexity": merged["deployment_complexity_score"].to_numpy(dtype=float),
        "C7_CV_RMSE": merged["RMSE"].to_numpy(dtype=float),
    })
    dm.to_csv(os.path.join(COPRAS_DIR, "phase3d1_copras_decision_matrix.csv"), index=False)

    w1 = WEIGHT_CONFIGS["W1_Primary"]
    w1_vec = np.array([w1["weights"][c] for c in w1["criteria"]], dtype=float)
    X1 = dm[w1["criteria"]].to_numpy(dtype=float)
    r1 = pure_copras_calc(X1, w1_vec)
    r1_ind = independent_copras_verify(X1, w1_vec)
    assert np.allclose(r1["S_minus"], r1_ind["S_minus"], atol=1e-12)
    assert np.allclose(r1["Q"], r1_ind["Q"], atol=1e-12)
    assert np.allclose(r1["U"], r1_ind["U"], atol=1e-12)

    nm_df = pd.DataFrame(r1["D"], columns=w1["criteria"]); nm_df.insert(0, "model", dm["model"])
    wm_df = pd.DataFrame(r1["W_D"], columns=w1["criteria"]); wm_df.insert(0, "model", dm["model"])
    nm_df.to_csv(os.path.join(COPRAS_DIR, "phase3d1_copras_normalised_matrix.csv"), index=False)
    wm_df.to_csv(os.path.join(COPRAS_DIR, "phase3d1_copras_weighted_matrix.csv"), index=False)

    p3d_cop = pd.read_csv(os.path.join(P3D_ROOT, "copras", "phase3d_copras_ranking.csv")).set_index("model")["copras_rank"].to_dict()
    rk_df = pd.DataFrame({
        "copras_rank": r1["ranks"], "model": dm["model"], "model_type": dm["model_type"], "family": dm["family"],
        "S_minus_nonbeneficial": r1["S_minus"], "Q_relative_significance": r1["Q"], "U_utility_degree_pct": r1["U"],
        "phase3d_prior_copras_rank": [int(p3d_cop[m]) for m in dm["model"]],
    }).merge(dm[["model"] + w1["criteria"]], on="model")
    rk_df["rank_change_vs_p3d"] = rk_df["phase3d_prior_copras_rank"] - rk_df["copras_rank"]
    rk_df = rk_df.sort_values(["copras_rank", "S_minus_nonbeneficial"]).reset_index(drop=True)
    rk_df.to_csv(os.path.join(COPRAS_DIR, "phase3d1_corrected_copras_ranking.csv"), index=False)
    rk_df.to_csv(os.path.join(OUT_DIR, "phase3d1_corrected_copras_ranking.csv"), index=False)

    sens_df = dm[["model", "model_type", "family"]].copy()
    for wname, wcfg in WEIGHT_CONFIGS.items():
        rw = pure_copras_calc(dm[wcfg["criteria"]].to_numpy(dtype=float), np.array([wcfg["weights"][c] for c in wcfg["criteria"]], dtype=float))
        sens_df[f"{wname}_rank"] = rw["ranks"]
        sens_df[f"{wname}_U"] = rw["U"]
    sens_df = sens_df.sort_values("W1_Primary_rank").reset_index(drop=True)
    sens_df.to_csv(os.path.join(COPRAS_DIR, "phase3d1_copras_sensitivity.csv"), index=False)

    disp_rows = []
    for c in w1["criteria"] + ["C7_CV_RMSE"]:
        v = dm[c].to_numpy(dtype=float)
        disp_rows.append({
            "criterion": c, "w1_weight": w1["weights"].get(c, 0.0),
            "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
            "coeff_of_variation": float(np.std(v, ddof=1) / np.mean(v)),
            "min": float(np.min(v)), "max": float(np.max(v)),
            "max_to_min_ratio": float(np.max(v) / np.min(v)) if np.min(v) > 0 else np.inf,
            "weighted_range_in_W1": float(w1["weights"].get(c, 0.0) * (np.max(v) - np.min(v)) / np.sum(v)) if c in w1["weights"] else 0.0,
        })
    pd.DataFrame(disp_rows).to_csv(os.path.join(COPRAS_DIR, "phase3d1_copras_criterion_dispersion.csv"), index=False)

    # =========================================================================
    # 6. ROBUSTNESS ANALYSIS (SEGMENTS, ZERO DEMAND, FOLD STABILITY)
    # =========================================================================
    seg_rows = []
    for m in MODELS:
        sub = df_pred[df_pred["model_name"] == m]
        for seg in SEGMENTS_ORDER:
            s = sub[sub["abc_xyz_fold"] == seg]
            if len(s) == 0:
                continue
            y_s, p_s = s["actual_demand"].to_numpy(), s["predicted_demand"].to_numpy()
            seg_rows.append({"model": m, "segment": seg, "n_obs": len(s), "n_skus": int(s["sku_id"].nunique()),
                             "WAPE": wape(y_s, p_s), "MAE": float(np.mean(np.abs(p_s - y_s))),
                             "Pct_Bias": 100.0 * (p_s.sum() - y_s.sum()) / y_s.sum() if y_s.sum() > 0 else np.nan})
        axay = sub[sub["cohort_ax_ay_fold"] == 1]
        rest = sub[sub["cohort_ax_ay_fold"] == 0]
        for lbl_s, s in [("AX+AY", axay), ("Non_AXAY_(AZ+BX+BY+BZ)", rest)]:
            y_s, p_s = s["actual_demand"].to_numpy(), s["predicted_demand"].to_numpy()
            seg_rows.append({"model": m, "segment": lbl_s, "n_obs": len(s), "n_skus": int(s["sku_id"].nunique()),
                             "WAPE": wape(y_s, p_s), "MAE": float(np.mean(np.abs(p_s - y_s))),
                             "Pct_Bias": 100.0 * (p_s.sum() - y_s.sum()) / y_s.sum()})
    pd.DataFrame(seg_rows).to_csv(os.path.join(ROBUST_DIR, "phase3d1_segment_breakdown.csv"), index=False)

    zero_rows = []
    for m in MODELS:
        sub = df_pred[df_pred["model_name"] == m]
        z0 = sub[sub["actual_demand"] == 0]
        zp = sub[sub["actual_demand"] > 0]
        zero_rows.append({
            "model": m,
            "n_zero_actual_rows": len(z0), "zero_row_mae": float(z0["absolute_error"].mean()),
            "zero_row_pct_exact_zero_pred": float(100.0 * (z0["predicted_demand"] == 0).mean()),
            "zero_row_pct_pred_lt_0_5": float(100.0 * (z0["predicted_demand"] < 0.5).mean()),
            "n_pos_actual_rows": len(zp), "pos_row_wape": wape(zp["actual_demand"].to_numpy(), zp["predicted_demand"].to_numpy()),
            "pos_row_mae": float(zp["absolute_error"].mean()),
            "pos_row_pct_bias": float(100.0 * (zp["predicted_demand"].sum() - zp["actual_demand"].sum()) / zp["actual_demand"].sum()),
        })
    pd.DataFrame(zero_rows).to_csv(os.path.join(ROBUST_DIR, "phase3d1_zero_demand_analysis.csv"), index=False)

    fst_rows = []
    for m in MODELS:
        sub = df_pred[df_pred["model_name"] == m]
        fw = {}
        for fnum in [1, 2, 3, 4]:
            sf = sub[sub["fold"] == fnum]
            fw[f"fold{fnum}_wape"] = wape(sf["actual_demand"].to_numpy(), sf["predicted_demand"].to_numpy())
        vals = [fw[f"fold{k}_wape"] for k in [1, 2, 3, 4]]
        fst_rows.append({"model": m, **fw, "fold_mean_wape": float(np.mean(vals)), "fold_std_wape": float(np.std(vals, ddof=1)),
                         "fold_range_pp": float(max(vals) - min(vals))})
    pd.DataFrame(fst_rows).to_csv(os.path.join(ROBUST_DIR, "phase3d1_fold_stability.csv"), index=False)

    print(f"[Step 6] Population, Non-ML, Stats, COPRAS, and Robustness completed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
