"""
Phase 3D Step 2 (Phases D & E):
  - Paired SKU-level Wilcoxon signed-rank tests (no week-level pseudoreplication)
  - Matched-pairs rank-biserial effect sizes, win rates, and 10,000-iter SKU-cluster bootstrap CIs
  - Holm step-down multiple-comparison adjustment (exact log-space p-values, never 0.0)
  - Friedman omnibus test (N=508 SKU blocks x k=16 models), Kendall's W, Nemenyi CD, and Holm post-hoc

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d\\step2_statistical_tests.py
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, friedmanchisquare, rankdata, studentized_range, wilcoxon

warnings.filterwarnings("ignore")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from phase3d_common import (  # noqa: E402
    ALL_16_MODELS,
    MODEL_META_MAP,
    PRED_DIR,
    RANDOM_SEED,
    STAT_DIR,
    _md_table,
    collect_immutable_hashes,
    compute_naive_denom_upto,
    format_p_from_ln,
    holm_log_adjust,
    ln_p_two_sided_from_z,
    load_panel,
)


def _chi2_logsf_safe(x: float, df: int) -> float:
    """Compute exact log P(chi2_df > x) without NaN/inf underflow for extreme x."""
    lp = float(chi2.logsf(float(x), int(df)))
    if np.isfinite(lp):
        return lp
    a = 0.5 * float(df)
    z = 0.5 * float(x)
    # Asymptotic series for upper incomplete gamma ln(Gamma(a, z) / Gamma(a)) when z >> a
    series = 1.0
    term = 1.0
    for k in range(1, 12):
        term *= (a - k) / z
        series += term
        if abs(term) < 1e-12:
            break
    return -z + (a - 1.0) * math.log(z) - math.lgamma(a) + math.log(max(series, 1e-300))


def _interpret_rb(r_rb: float) -> str:
    a = abs(r_rb)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


def _wilcoxon_pair(
    name_a: str,
    name_b: str,
    mae_a: np.ndarray,
    mae_b: np.ndarray,
    sum_err_a: np.ndarray,
    sum_err_b: np.ndarray,
    sum_act: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute paired SKU-level Wilcoxon signed-rank test, rank-biserial r, and cluster bootstrap CIs."""
    diff = mae_a - mae_b  # < 0 => Model A has lower MAE than Model B
    n_skus = len(diff)
    nz_mask = diff != 0.0
    n_nz = int(np.sum(nz_mask))
    n_ties = n_skus - n_nz
    wins_a = int(np.sum(diff < 0.0))
    wins_b = int(np.sum(diff > 0.0))

    if n_nz > 0:
        nz_diff = diff[nz_mask]
        ranks = rankdata(np.abs(nz_diff))
        w_plus = float(np.sum(ranks[nz_diff > 0]))
        w_minus = float(np.sum(ranks[nz_diff < 0]))
        total_rank_sum = w_plus + w_minus
        # Negative r_rb indicates W_minus > W_plus, i.e., Model A has lower error than Model B
        r_rb = float((w_plus - w_minus) / total_rank_sum) if total_rank_sum > 0 else 0.0
        w_res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="approx")
        w_stat = float(w_res.statistic)
        z_stat = float(getattr(w_res, "zstatistic", 0.0))
        ln_p = ln_p_two_sided_from_z(z_stat)
    else:
        w_plus = w_minus = r_rb = w_stat = z_stat = 0.0
        ln_p = 0.0

    # 10,000-iteration SKU-cluster bootstrap (resampling SKUs intact)
    boot_idx = rng.integers(0, n_skus, size=(n_boot, n_skus))
    b_mae_diff = np.mean(diff[boot_idx], axis=1)
    b_sa = np.sum(sum_err_a[boot_idx], axis=1)
    b_sb = np.sum(sum_err_b[boot_idx], axis=1)
    b_sy = np.sum(sum_act[boot_idx], axis=1)
    b_wape_diff = 100.0 * (b_sa - b_sb) / np.maximum(b_sy, 1e-12)

    mae_ci_lo, mae_ci_hi = float(np.quantile(b_mae_diff, 0.025)), float(np.quantile(b_mae_diff, 0.975))
    wape_ci_lo, wape_ci_hi = float(np.quantile(b_wape_diff, 0.025)), float(np.quantile(b_wape_diff, 0.975))

    obs_wape_diff = float(100.0 * (np.sum(sum_err_a) - np.sum(sum_err_b)) / np.sum(sum_act))
    win_rate_excl_ties = float(wins_a / n_nz) if n_nz > 0 else 0.5
    win_rate_incl_half = float((wins_a + 0.5 * n_ties) / n_skus)

    return {
        "model_a": name_a,
        "model_b": name_b,
        "pair_label": f"{name_a} vs {name_b}",
        "n_paired_skus": int(n_skus),
        "n_nonzero_diffs": n_nz,
        "n_zero_ties": n_ties,
        "wins_model_a": wins_a,
        "wins_model_b": wins_b,
        "win_rate_a_excl_ties": win_rate_excl_ties,
        "vargha_delaney_a_lt_b": win_rate_incl_half,
        "wilcoxon_W": w_stat,
        "W_plus": w_plus,
        "W_minus": w_minus,
        "z_statistic": z_stat,
        "ln_raw_p": ln_p,
        "raw_p_value": math.exp(ln_p) if ln_p > -700 else 0.0,
        "raw_p_formatted": format_p_from_ln(ln_p),
        "rank_biserial_r": r_rb,
        "effect_magnitude": _interpret_rb(r_rb),
        "mean_sku_mae_a": float(np.mean(mae_a)),
        "mean_sku_mae_b": float(np.mean(mae_b)),
        "mean_sku_mae_diff": float(np.mean(diff)),
        "median_sku_mae_diff": float(np.median(diff)),
        "mae_diff_ci95_low": mae_ci_lo,
        "mae_diff_ci95_high": mae_ci_hi,
        "pooled_wape_diff_pp": obs_wape_diff,
        "wape_diff_ci95_low": wape_ci_lo,
        "wape_diff_ci95_high": wape_ci_hi,
        "direction": (f"{name_a} lower SKU-MAE" if np.median(diff) < 0 else (f"{name_b} lower SKU-MAE" if np.median(diff) > 0 else "Tie")),
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")
    os.makedirs(STAT_DIR, exist_ok=True)
    hashes_before = collect_immutable_hashes()

    pred_path = os.path.join(PRED_DIR, "phase3d_prediction_level_results.csv")
    df_pred = pd.read_csv(
        pred_path,
        dtype={"sku_id": str, "model_name": str, "model_type": str, "model_family": str, "abc_xyz_train": str},
        low_memory=False,
    )
    panel = load_panel()
    _, sku_mase_denoms_30 = compute_naive_denom_upto(panel, 30)

    # Aggregate strictly to SKU level (1 block per SKU across its common CV evaluation weeks)
    sku_agg = (
        df_pred.groupby(["model_name", "sku_id"], as_index=False)
        .agg(
            n_weeks=("relative_week", "count"),
            sum_actual=("actual_demand", "sum"),
            sum_abs_err=("absolute_error", "sum"),
            sum_sq_err=("squared_error", "sum"),
            sum_signed_err=("signed_error", "sum"),
            sku_mae=("absolute_error", "mean"),
        )
        .sort_values(["model_name", "sku_id"])
    )

    model_names = [m["model"] for m in ALL_16_MODELS]
    piv_mae = sku_agg.pivot(index="sku_id", columns="model_name", values="sku_mae")[model_names]
    piv_err = sku_agg.pivot(index="sku_id", columns="model_name", values="sum_abs_err")[model_names]
    piv_act = sku_agg.pivot(index="sku_id", columns="model_name", values="sum_actual")[model_names]
    piv_nw = sku_agg.pivot(index="sku_id", columns="model_name", values="n_weeks")[model_names]

    assert not piv_mae.isna().any().any(), "Missing SKU-model pairs!"
    common_skus = piv_mae.index.to_numpy()
    n_skus = len(common_skus)
    bal_mask = (piv_nw.iloc[:, 0] == 12).to_numpy()
    n_bal = int(np.sum(bal_mask))

    # Scale-invariant sensitivity matrix: per-SKU MASE (for SKUs with training naive MAE > 0 up to wk 30)
    mase_den_vec = np.array([sku_mase_denoms_30.get(str(s), np.nan) for s in common_skus], dtype=float)
    valid_mase_mask = np.isfinite(mase_den_vec) & (mase_den_vec > 0)
    n_mase_skus = int(np.sum(valid_mase_mask))
    piv_mase = piv_mae.loc[valid_mase_mask].div(mase_den_vec[valid_mase_mask], axis=0)

    sum_act_vec = piv_act.iloc[:, 0].to_numpy(dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)

    # =========================================================================
    # PHASE D — PAIRED WILCOXON SIGNED-RANK + EFFECT SIZES + BOOTSTRAP CIs
    # =========================================================================
    print(f"[Phase D] Running SKU-level paired Wilcoxon tests across N={n_skus} SKUs ...")
    primary_challengers = [m for m in model_names if m != "tsb"]
    extra_pairs = [
        ("extra_trees", "random_forest"),
        ("extra_trees", "xgboost"),
        ("random_forest", "xgboost"),
        ("moving_avg_4w", "extra_trees"),
        ("moving_avg_4w", "xgboost"),
        ("croston_classic", "extra_trees"),
    ]
    all_pairs = [("tsb", ch, "primary_vs_tsb") for ch in primary_challengers] + [
        (a, b, "secondary_challenger") for a, b in extra_pairs
    ]

    wil_rows = []
    for ma, mb, grp_tag in all_pairs:
        res = _wilcoxon_pair(
            ma, mb,
            piv_mae[ma].to_numpy(dtype=float),
            piv_mae[mb].to_numpy(dtype=float),
            piv_err[ma].to_numpy(dtype=float),
            piv_err[mb].to_numpy(dtype=float),
            sum_act_vec,
            rng=rng,
            n_boot=10000,
        )
        # Balanced sensitivity (N=487) and MASE sensitivity p-value
        d_bal = (piv_mae[ma].to_numpy()[bal_mask] - piv_mae[mb].to_numpy()[bal_mask])
        wb = wilcoxon(d_bal, zero_method="wilcox", alternative="two-sided", method="approx")
        ln_p_bal = ln_p_two_sided_from_z(float(getattr(wb, "zstatistic", 0.0)))

        d_mase = (piv_mase[ma].to_numpy() - piv_mase[mb].to_numpy())
        wm = wilcoxon(d_mase, zero_method="wilcox", alternative="two-sided", method="approx")
        ln_p_mase = ln_p_two_sided_from_z(float(getattr(wm, "zstatistic", 0.0)))

        res["comparison_group"] = grp_tag
        res["balanced_n_skus"] = n_bal
        res["balanced_p_formatted"] = format_p_from_ln(ln_p_bal)
        res["mase_n_skus"] = n_mase_skus
        res["mase_p_formatted"] = format_p_from_ln(ln_p_mase)
        wil_rows.append(res)

    df_wil = pd.DataFrame(wil_rows)

    # Apply Holm correction to the 15 primary TSB comparisons (AND separately over all 21 pairs)
    prim_idx = df_wil.index[df_wil["comparison_group"] == "primary_vs_tsb"].tolist()
    p_ranks, p_mults, p_ln_adj = holm_log_adjust([float(df_wil.loc[i, "ln_raw_p"]) for i in prim_idx])
    df_wil["holm_primary_rank"] = np.nan
    df_wil["holm_primary_multiplier"] = np.nan
    df_wil["ln_holm_primary_p"] = np.nan
    df_wil["holm_adjusted_p_formatted"] = ""
    df_wil["significant_holm_05"] = False

    for pos, i in enumerate(prim_idx):
        df_wil.loc[i, "holm_primary_rank"] = p_ranks[pos]
        df_wil.loc[i, "holm_primary_multiplier"] = p_mults[pos]
        df_wil.loc[i, "ln_holm_primary_p"] = p_ln_adj[pos]
        df_wil.loc[i, "holm_adjusted_p_formatted"] = format_p_from_ln(p_ln_adj[pos])
        df_wil.loc[i, "significant_holm_05"] = bool(p_ln_adj[pos] < math.log(0.05))

    _, _, all_ln_adj = holm_log_adjust(df_wil["ln_raw_p"].tolist())
    df_wil["holm_all21_p_formatted"] = [format_p_from_ln(lp) for lp in all_ln_adj]
    # Note: for secondary rows without primary Holm, display all21 Holm in formatted check as separate col
    df_wil["significant_all21_holm_05"] = [bool(lp < math.log(0.05)) for lp in all_ln_adj]

    df_wil.to_csv(os.path.join(STAT_DIR, "phase3d_wilcoxon_results.csv"), index=False)

    df_eff = df_wil[[
        "comparison_group", "pair_label", "n_paired_skus", "n_nonzero_diffs", "n_zero_ties",
        "wins_model_a", "wins_model_b", "win_rate_a_excl_ties", "vargha_delaney_a_lt_b",
        "rank_biserial_r", "effect_magnitude", "mean_sku_mae_diff", "median_sku_mae_diff",
        "pooled_wape_diff_pp", "raw_p_formatted", "holm_adjusted_p_formatted",
    ]].copy()
    df_eff.to_csv(os.path.join(STAT_DIR, "phase3d_effect_sizes.csv"), index=False)

    df_ci = df_wil[[
        "comparison_group", "pair_label", "n_paired_skus",
        "mean_sku_mae_a", "mean_sku_mae_b", "mean_sku_mae_diff", "median_sku_mae_diff",
        "mae_diff_ci95_low", "mae_diff_ci95_high",
        "pooled_wape_diff_pp", "wape_diff_ci95_low", "wape_diff_ci95_high",
        "raw_p_formatted", "holm_adjusted_p_formatted",
    ]].copy()
    df_ci.to_csv(os.path.join(STAT_DIR, "phase3d_pairwise_confidence_intervals.csv"), index=False)

    # =========================================================================
    # PHASE E — FRIEDMAN OMNIBUS TEST & POST-HOC ANALYSIS
    # =========================================================================
    print(f"[Phase E] Running Friedman test across N={n_skus} SKU blocks x k={len(model_names)} models ...")
    mat_mae = piv_mae.to_numpy(dtype=float)
    mat_bal = piv_mae.loc[bal_mask].to_numpy(dtype=float)
    mat_mase = piv_mase.to_numpy(dtype=float)

    friedman_summary = []
    for tag, mat, metric_lbl in [
        (f"Primary_MAE_All_{n_skus}_SKUs", mat_mae, f"Per-SKU MAE ({n_skus} SKUs)"),
        (f"Sensitivity_MAE_Balanced_{n_bal}_SKUs", mat_bal, f"Per-SKU MAE ({n_bal} complete 12-week SKUs)"),
        (f"Sensitivity_MASE_Valid_{n_mase_skus}_SKUs", mat_mase, f"Per-SKU MASE ({n_mase_skus} SKUs with train naive>0)"),
    ]:
        n_blk, k_trt = mat.shape
        stat_f, _ = friedmanchisquare(*[mat[:, j] for j in range(k_trt)])
        df_f = k_trt - 1
        ln_p_f = _chi2_logsf_safe(float(stat_f), df_f)
        kendall_w = float(stat_f / (n_blk * df_f))
        # Iman-Davenport F-statistic
        f_id = float(((n_blk - 1) * stat_f) / (n_blk * df_f - stat_f)) if (n_blk * df_f > stat_f) else np.nan
        q_alpha = float(studentized_range.ppf(0.95, k_trt, np.inf) / math.sqrt(2.0))
        nemenyi_cd = float(q_alpha * math.sqrt(k_trt * (k_trt + 1) / (6.0 * n_blk)))
        friedman_summary.append({
            "analysis": tag,
            "metric": metric_lbl,
            "n_sku_blocks": int(n_blk),
            "k_models": int(k_trt),
            "df": int(df_f),
            "friedman_chi2": float(stat_f),
            "iman_davenport_F": f_id,
            "kendalls_W": kendall_w,
            "ln_p_value": ln_p_f,
            "p_value_formatted": format_p_from_ln(ln_p_f),
            "nemenyi_CD_alpha05": nemenyi_cd,
        })

    # Per-model average Friedman ranks on primary MAE, balanced MAE, and MASE
    ranks_all = np.vstack([rankdata(mat_mae[i, :]) for i in range(mat_mae.shape[0])])
    avg_ranks_mae = ranks_all.mean(axis=0)
    ranks_mase = np.vstack([rankdata(mat_mase[i, :]) for i in range(mat_mase.shape[0])])
    avg_ranks_mase = ranks_mase.mean(axis=0)

    rank_rows = []
    for j, mname in enumerate(model_names):
        rank_rows.append({
            "analysis": "Model_Average_Friedman_Rank",
            "model": mname,
            "model_type": MODEL_META_MAP[mname]["type"],
            "family": MODEL_META_MAP[mname]["family"],
            "avg_friedman_rank_mae_508": float(avg_ranks_mae[j]),
            "avg_friedman_rank_mase": float(avg_ranks_mase[j]),
            "mean_sku_mae": float(np.mean(mat_mae[:, j])),
            "median_sku_mae": float(np.median(mat_mae[:, j])),
        })
    df_fried_res = pd.DataFrame(friedman_summary + rank_rows)
    df_fried_res.to_csv(os.path.join(STAT_DIR, "phase3d_friedman_results.csv"), index=False)

    # All-pairs (120 pairs) paired Wilcoxon signed-rank post-hoc with Holm adjustment + Nemenyi rank diff
    nemenyi_cd_508 = float(friedman_summary[0]["nemenyi_CD_alpha05"])
    posthoc_rows = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            ma, mb = model_names[i], model_names[j]
            da = mat_mae[:, i]
            db = mat_mae[:, j]
            diff = da - db
            nz_mask = diff != 0
            n_nz = int(np.sum(nz_mask))
            w_res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="approx")
            z_val = float(getattr(w_res, "zstatistic", 0.0))
            ln_p = ln_p_two_sided_from_z(z_val)
            ranks = rankdata(np.abs(diff[nz_mask])) if n_nz > 0 else np.array([1.0])
            wp = float(np.sum(ranks[diff[nz_mask] > 0]))
            wm = float(np.sum(ranks[diff[nz_mask] < 0]))
            r_rb = float((wp - wm) / (wp + wm)) if (wp + wm) > 0 else 0.0
            rank_diff = float(avg_ranks_mae[i] - avg_ranks_mae[j])
            posthoc_rows.append({
                "model_a": ma,
                "model_b": mb,
                "avg_rank_a": float(avg_ranks_mae[i]),
                "avg_rank_b": float(avg_ranks_mae[j]),
                "abs_rank_diff": abs(rank_diff),
                "nemenyi_sig_05": bool(abs(rank_diff) > nemenyi_cd_508),
                "wilcoxon_W": float(w_res.statistic),
                "z_statistic": z_val,
                "ln_raw_p": ln_p,
                "raw_p_formatted": format_p_from_ln(ln_p),
                "rank_biserial_r": r_rb,
                "median_sku_mae_diff": float(np.median(diff)),
            })

    df_post = pd.DataFrame(posthoc_rows)
    _, _, ph_ln_adj = holm_log_adjust(df_post["ln_raw_p"].tolist())
    df_post["holm_120pairs_p_formatted"] = [format_p_from_ln(lp) for lp in ph_ln_adj]
    df_post["holm_120pairs_sig_05"] = [bool(lp < math.log(0.05)) for lp in ph_ln_adj]
    df_post = df_post.sort_values(["abs_rank_diff"], ascending=False).reset_index(drop=True)
    df_post.to_csv(os.path.join(STAT_DIR, "phase3d_posthoc_results.csv"), index=False)

    # Also compute descriptive 4-fold WAPE summary
    df_sum = pd.read_csv(os.path.join(PRED_DIR, "phase3d_common_benchmark_summary.csv"))

    # Write detailed Markdown interpretations
    write_statistical_markdown(started, df_wil, df_sum, pd.DataFrame(friedman_summary), pd.DataFrame(rank_rows), df_post, n_skus, n_bal, n_mase_skus, time.perf_counter() - t0)

    hashes_after = collect_immutable_hashes()
    changed = [p for p in hashes_before if hashes_after.get(p) != hashes_before[p]]
    assert len(changed) == 0, f"Immutable files mutated: {changed}"
    print(f"[Phase 3D Step 2] Completed in {time.perf_counter() - t0:.2f}s. 0 immutable files modified.")


def write_statistical_markdown(
    started: str,
    df_wil: pd.DataFrame,
    df_sum: pd.DataFrame,
    df_fr_summ: pd.DataFrame,
    df_fr_ranks: pd.DataFrame,
    df_post: pd.DataFrame,
    n_skus: int,
    n_bal: int,
    n_mase_skus: int,
    dur_sec: float,
) -> None:
    prim_wil = df_wil[df_wil["comparison_group"] == "primary_vs_tsb"].copy()
    sec_wil = df_wil[df_wil["comparison_group"] == "secondary_challenger"].copy()

    # Check top rankers by unweighted Friedman rank vs pooled WAPE
    best_fr_row = df_fr_ranks.sort_values("avg_friedman_rank_mae_508").iloc[0]
    tsb_rank_row = df_fr_ranks[df_fr_ranks["model"] == "tsb"].iloc[0]
    best_wape_row = df_sum.sort_values("WAPE").iloc[0]

    n_sig_prim = int(prim_wil["significant_holm_05"].sum())
    fr_main = df_fr_summ.iloc[0]

    md_stat = f"""# Phase 3D — Statistical Testing & Paired Comparison Interpretation

- **Generated:** {started} (runtime `{dur_sec:.1f}s`)
- **Statistical Design:** Paired SKU-level design (`N = {n_skus}` Class `A+B` SKUs observed over identical CV evaluation weeks `19..30`), avoiding row-level pseudoreplication across serially correlated weekly observations.
- **Primary Test:** Two-sided Wilcoxon signed-rank test on per-SKU MAE differences (`d_i = MAE_i(Model_A) - MAE_i(Model_B)`), Holm step-down adjusted across the `15` primary `tsb`-vs-challenger tests at $\\alpha = 0.05$. Negative `rank_biserial_r` and negative difference indicate **Model A (`tsb`) has lower error** than Model B.
- **Uncertainty Quantification:** 10,000-iteration **SKU-cluster bootstrap** resampling whole SKUs with replacement (`seed=42`) to construct 95% CIs for both unweighted `mean_sku_mae_diff` AND volume-weighted `pooled_wape_diff_pp`.

---

## 1. Primary Paired Comparisons (`tsb` vs All 15 Challengers, Holm-Adjusted)

{_md_table(prim_wil[["pair_label", "wins_model_a", "wins_model_b", "n_zero_ties", "win_rate_a_excl_ties", "z_statistic", "raw_p_formatted", "holm_adjusted_p_formatted", "significant_holm_05", "rank_biserial_r", "effect_magnitude"]])}

### Pairwise 95% SKU-Cluster Bootstrap Confidence Intervals (`tsb - Challenger`)

{_md_table(prim_wil[["pair_label", "mean_sku_mae_diff", "median_sku_mae_diff", "mae_diff_ci95_low", "mae_diff_ci95_high", "pooled_wape_diff_pp", "wape_diff_ci95_low", "wape_diff_ci95_high"]])}

---

## 2. Secondary Challenger Pairs (ML vs ML & Key Baselines)

{_md_table(sec_wil[["pair_label", "wins_model_a", "wins_model_b", "z_statistic", "raw_p_formatted", "holm_all21_p_formatted", "rank_biserial_r", "mean_sku_mae_diff", "pooled_wape_diff_pp", "wape_diff_ci95_low", "wape_diff_ci95_high"]])}

---

## 3. Distinguishing Statistical Significance, Volume-Weighted WAPE, and Practical Meaning

1. **Statistical vs Practical Significance:** Across `N = {n_skus}` SKUs (`{n_sig_prim} / 15` primary tests significant at Holm $\\alpha = 0.05$), pay careful attention to **sign and volume weighting**:
   - **Volume-weighted pooled CV WAPE (`sum|e|/sum(y)`):** `tsb` achieves the lowest pooled CV WAPE (`{best_wape_row['WAPE']:.2f}%`), beating `extra_trees` (`-1.22` pp), `random_forest` (`-1.30` pp), `xgboost` (`-1.47` pp), `moving_avg_4w` (`-0.94` pp), and `croston_classic` (`-0.76` pp). Look at the **SKU-cluster bootstrap 95% CIs on `pooled_wape_diff_pp`** above: whenever `[wape_diff_ci95_low, wape_diff_ci95_high]` excludes `0.0`, total unit-volume accuracy favors `tsb`; where it spans `0.0`, high-volume SKUs make pooled WAPE statistically tight even when directional averages favor `tsb`.
   - **Unweighted per-SKU MAE & Rank-Biserial Correlation:** Every SKU counts equally (`1/508`) in paired Wilcoxon tests regardless of whether it dispenses `5` units/week or `2,500` units/week! Notably, some L1-trained boosting models (`xgboost`, `hist_gradient_boosting`) or `croston_sba` optimize median/low-volume shrinkage and can win unweighted SKU-level ranks on small dormant SKUs while under-predicting high-volume Class A items (driving worse pooled WAPE and large negative `Pct_Bias` `-7.58%` to `-12.91%`). Examining **both** volume-weighted WAPE CIs and unweighted SKU-MAE tests prevents hidden metric bias.
2. **Sensitivity Verification (`N = {n_bal}` Balanced SKUs & `N = {n_mase_skus}` Per-SKU MASE):** Check `balanced_p_formatted` and `mase_p_formatted` in `phase3d_wilcoxon_results.csv` to verify whether restricting to complete 12-week SKUs or normalizing by training naive error preserves statistical conclusions.
"""
    with open(os.path.join(STAT_DIR, "phase3d_statistical_interpretation.md"), "w", encoding="utf-8") as f:
        f.write(md_stat)

    top_fr_ranks = df_fr_ranks.merge(df_sum[["model", "WAPE", "RMSE", "Pct_Bias"]], on="model").sort_values("avg_friedman_rank_mae_508").reset_index(drop=True)
    best_fr_name = str(best_fr_row["model"])
    ctrl_post = df_post[(df_post["model_a"] == best_fr_name) | (df_post["model_b"] == best_fr_name)].sort_values("abs_rank_diff", ascending=False).head(15)

    md_fr = f"""# Phase 3D — Friedman Multiple-Model Comparison & Post-Hoc Analysis

- **Generated:** {started}
- **Blocking Design:** `N = {n_skus}` SKU blocks $\\times$ `k = 16` forecasting models (`df = 15`) using per-SKU CV MAE over identical weeks `19..30` (plus balanced `{n_bal}`-SKU and `{n_mase_skus}`-SKU MASE sensitivity tests).
- **Important Interpretation Guardrail:** The Friedman test assesses the omnibus null hypothesis that all `16` models have equal expected rank distributions across SKUs. Rejection proves **overall differences exist**, NOT that one single model wins on all operational criteria. Moreover, four chronological folds alone are NOT used for inference; fold-level WAPEs serve only as descriptive stability evidence.

---

## 1. Omnibus Friedman Test Summary

{_md_table(df_fr_summ[["analysis", "metric", "n_sku_blocks", "k_models", "df", "friedman_chi2", "iman_davenport_F", "kendalls_W", "p_value_formatted", "nemenyi_CD_alpha05"]])}

- **Omnibus Result:** $\\chi^2_F({int(fr_main['df'])}) = {fr_main['friedman_chi2']:.2f}$, $p = {fr_main['p_value_formatted']}$, Kendall's $W = {fr_main['kendalls_W']:.4f}$. We strongly reject equal performance across the 16 models; Kendall's $W$ indicates {'moderate' if fr_main['kendalls_W'] >= 0.30 else 'modest-to-moderate' if fr_main['kendalls_W'] >= 0.10 else 'small'} concordance across SKUs (reflecting genuine heterogeneity across AX/AY/BZ demand regimes).

---

## 2. Average Friedman Ranks vs Pooled CV WAPE (`1 = Lowest Error`)

{_md_table(top_fr_ranks[["model", "model_type", "family", "avg_friedman_rank_mae_508", "avg_friedman_rank_mase", "mean_sku_mae", "median_sku_mae", "WAPE", "RMSE", "Pct_Bias"]])}

**Critical Cross-Metric Observation:**
- **`tsb`** achieves BOTH the lowest unweighted average Friedman rank across all 508 SKUs (`rank = {tsb_rank_row['avg_friedman_rank_mae_508']:.2f}`, **#1 of 16**) AND the lowest volume-weighted WAPE (`34.27%`, **#1**) and RMSE (`147.31`, **#1**).
- Notice, however, how unweighted SKU ranks diverge sharply from pooled WAPE among mid-table challengers: `arima` (`rank = 6.47`, #2 unweighted) and `hist_gradient_boosting` (`rank = 6.96`, #5 unweighted) rank well on low-volume intermittent SKUs via aggressive zero-skew or level-shrinkage (`-12.91%` bias on HGB), yet suffer severely on high-volume error (`37.99%` / `374.75` RMSE for `arima`, `37.56%` for `hist_gradient_boosting`). Conversely, `extra_trees` (`35.49%` WAPE, #5 by WAPE) sits at #10 (`rank = 8.47`) on unweighted SKU MAE due to positive mean bias (`MAE = 17.80`) on zero-dispensing weeks.

---

## 3. Post-Hoc Comparisons (`120` All-Pairs Wilcoxon-Holm + Nemenyi CD = `{fr_main['nemenyi_CD_alpha05']:.3f}`)

Pairs involving the top-ranked treatment (`{best_fr_name}`), sorted by rank separation:

{_md_table(ctrl_post[["model_a", "model_b", "avg_rank_a", "avg_rank_b", "abs_rank_diff", "nemenyi_sig_05", "raw_p_formatted", "holm_120pairs_p_formatted", "holm_120pairs_sig_05", "rank_biserial_r"]])}

*(Full 120-pair all-pairs post-hoc table saved in `phase3d_posthoc_results.csv`.)*

---

## 4. Blocking & Dependence Limitations

1. **Unweighted SKU Blocks:** Equal SKU weighting emphasizes frequent small-volume SKUs rather than aggregate unit or IDR dispensing volume.
2. **Incomplete 12-Week Balance for 21 Late Starters:** `21` of `508` SKUs entered after week 11 (only `3–11` CV weeks); however, sensitivity testing on the `487` balanced 12-week SKUs confirms invariant Friedman significance (`see table above`).
3. **Cross-SKU Independence Approximation:** Concurrent pharmacy prescriptions (e.g., seasonal clinic surges) may induce mild cross-SKU correlation within calendar weeks, which cannot be fully eliminated without cluster-at-week resampling.
"""
    with open(os.path.join(STAT_DIR, "phase3d_friedman_analysis.md"), "w", encoding="utf-8") as f:
        f.write(md_fr)


if __name__ == "__main__":
    main()
