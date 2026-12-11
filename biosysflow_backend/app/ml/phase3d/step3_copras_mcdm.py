"""
Phase 3D Step 4 (Phase F):
  - Standard COPRAS (Complex Proportional Assessment; Zavadskas et al., 1994)
  - Uses ONLY CV predictive performance (weeks 19..30) and measured operational metrics (Phase H)
  - Evaluates 5 weight configurations (Primary, Accuracy-Focused, Balanced 50/50,
    Operational-Focused, and RMSE-Augmented Sensitivity)
  - Produces all 8 COPRAS deliverables with full numerical verification assertions

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d\\step3_copras_mcdm.py
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from phase3d_common import (  # noqa: E402
    ALL_16_MODELS,
    COPRAS_DIR,
    OPS_DIR,
    PRED_DIR,
    _md_table,
    collect_immutable_hashes,
)

CRITERIA_6 = [
    "C1_CV_WAPE_pct",
    "C2_Abs_CV_Bias_pct",
    "C3_Fold_WAPE_SD_pp",
    "C4_Cohort_Pred_Latency_ms",
    "C5_Full_Train_Time_s",
    "C6_Deployment_Complexity",
]

CRITERIA_7 = CRITERIA_6 + ["C7_CV_RMSE"]

WEIGHT_CONFIGS: dict[str, dict[str, Any]] = {
    "W1_Primary": {
        "description": "Primary (70% predictive accuracy/bias/stability, 30% operational speed/simplicity)",
        "criteria": CRITERIA_6,
        "weights": {"C1_CV_WAPE_pct": 0.40, "C2_Abs_CV_Bias_pct": 0.15, "C3_Fold_WAPE_SD_pp": 0.15, "C4_Cohort_Pred_Latency_ms": 0.10, "C5_Full_Train_Time_s": 0.05, "C6_Deployment_Complexity": 0.15},
    },
    "W2_Accuracy_Focused": {
        "description": "Accuracy-Focused (85% predictive, 15% operational)",
        "criteria": CRITERIA_6,
        "weights": {"C1_CV_WAPE_pct": 0.55, "C2_Abs_CV_Bias_pct": 0.15, "C3_Fold_WAPE_SD_pp": 0.15, "C4_Cohort_Pred_Latency_ms": 0.05, "C5_Full_Train_Time_s": 0.05, "C6_Deployment_Complexity": 0.05},
    },
    "W3_Balanced_50_50": {
        "description": "Balanced (50% predictive, 50% operational)",
        "criteria": CRITERIA_6,
        "weights": {"C1_CV_WAPE_pct": 0.25, "C2_Abs_CV_Bias_pct": 0.125, "C3_Fold_WAPE_SD_pp": 0.125, "C4_Cohort_Pred_Latency_ms": 0.15, "C5_Full_Train_Time_s": 0.15, "C6_Deployment_Complexity": 0.20},
    },
    "W4_Operational_Focused": {
        "description": "Operational-Efficiency Focused (35% predictive, 65% operational)",
        "criteria": CRITERIA_6,
        "weights": {"C1_CV_WAPE_pct": 0.20, "C2_Abs_CV_Bias_pct": 0.05, "C3_Fold_WAPE_SD_pp": 0.10, "C4_Cohort_Pred_Latency_ms": 0.25, "C5_Full_Train_Time_s": 0.15, "C6_Deployment_Complexity": 0.25},
    },
    "W5_Sensitivity_With_RMSE": {
        "description": "RMSE-Augmented Sensitivity (adds C7_CV_RMSE at 0.15 alongside WAPE 0.30)",
        "criteria": CRITERIA_7,
        "weights": {"C1_CV_WAPE_pct": 0.30, "C2_Abs_CV_Bias_pct": 0.12, "C3_Fold_WAPE_SD_pp": 0.13, "C4_Cohort_Pred_Latency_ms": 0.10, "C5_Full_Train_Time_s": 0.05, "C6_Deployment_Complexity": 0.15, "C7_CV_RMSE": 0.15},
    },
}


def run_copras(
    df_mat: pd.DataFrame,
    criteria: list[str],
    weights_map: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute standard full-precision COPRAS over non-beneficial criteria:
      d_ij = x_ij / sum_i(x_ij)
      v_ij = w_j * d_ij
      S_minus_i = sum_j(v_ij)
      Q_i = S_min * sum_k(S_k) / (S_minus_i * sum_k(S_min / S_k)) = sum_k(S_k) / (S_minus_i * sum_k(1 / S_k))
      U_i = 100 * Q_i / max_k(Q_k)
    """
    w_vec = np.array([weights_map[c] for c in criteria], dtype=float)
    assert abs(np.sum(w_vec) - 1.0) < 1e-12, f"Weights do not sum to 1: {np.sum(w_vec)}"

    X = df_mat[criteria].to_numpy(dtype=float)
    col_sums = np.sum(X, axis=0)
    assert np.all(col_sums > 0), f"Zero column sum in COPRAS matrix: {col_sums}"

    D = X / col_sums
    assert np.allclose(np.sum(D, axis=0), 1.0, atol=1e-12)

    W_D = D * w_vec
    S_plus = np.zeros(len(df_mat), dtype=float)
    S_minus = np.sum(W_D, axis=1)
    assert np.all(S_minus > 0), "Non-positive S_minus encountered!"

    s_min = float(np.min(S_minus))
    sum_s = float(np.sum(S_minus))
    inv_ratio_sum = float(np.sum(s_min / S_minus))
    Q = S_plus + (s_min * sum_s) / (S_minus * inv_ratio_sum)
    U = 100.0 * Q / float(np.max(Q))
    assert abs(float(np.max(U)) - 100.0) < 1e-10

    ranks = pd.Series(-U).rank(method="min").astype(int).to_numpy()

    norm_df = pd.DataFrame(D, columns=criteria)
    norm_df.insert(0, "model", df_mat["model"].to_numpy())

    w_df = pd.DataFrame(W_D, columns=criteria)
    w_df.insert(0, "model", df_mat["model"].to_numpy())

    calc_df = pd.DataFrame({
        "model": df_mat["model"].to_numpy(),
        "model_type": df_mat["model_type"].to_numpy(),
        "family": df_mat["family"].to_numpy(),
        "S_plus_beneficial": S_plus,
        "S_minus_nonbeneficial": S_minus,
        "S_min_over_S_minus": s_min / S_minus,
        "Q_relative_significance": Q,
        "U_utility_degree_pct": U,
        "copras_rank": ranks,
    }).sort_values(["copras_rank", "S_minus_nonbeneficial"]).reset_index(drop=True)

    return norm_df, w_df, calc_df


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")
    os.makedirs(COPRAS_DIR, exist_ok=True)
    hashes_before = collect_immutable_hashes()

    df_cv = pd.read_csv(os.path.join(PRED_DIR, "phase3d_common_benchmark_summary.csv"))
    df_ops = pd.read_csv(os.path.join(OPS_DIR, "phase3d_operational_benchmark.csv"))
    merged = df_cv.merge(df_ops[["model", "full_train_sec", "cohort_pred_ms", "deployment_complexity_score"]], on="model")

    order_models = [m["model"] for m in ALL_16_MODELS]
    merged["model"] = pd.Categorical(merged["model"], categories=order_models, ordered=True)
    merged = merged.sort_values("model").reset_index(drop=True)
    merged["model"] = merged["model"].astype(str)

    # Guard sub-microsecond 0.0 timer floors only if wall clock returned exact 0.0
    train_sec_clean = np.maximum(merged["full_train_sec"].to_numpy(dtype=float), 1e-4)

    decision_mat = pd.DataFrame({
        "model": merged["model"],
        "model_type": merged["model_type"],
        "family": merged["family"],
        "C1_CV_WAPE_pct": merged["WAPE"].to_numpy(dtype=float),
        "C2_Abs_CV_Bias_pct": np.abs(merged["Pct_Bias"].to_numpy(dtype=float)),
        "C3_Fold_WAPE_SD_pp": merged["fold_wape_std"].to_numpy(dtype=float),
        "C4_Cohort_Pred_Latency_ms": merged["cohort_pred_ms"].to_numpy(dtype=float),
        "C5_Full_Train_Time_s": train_sec_clean,
        "C6_Deployment_Complexity": merged["deployment_complexity_score"].to_numpy(dtype=float),
        "C7_CV_RMSE": merged["RMSE"].to_numpy(dtype=float),
    })
    decision_mat.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_decision_matrix.csv"), index=False)

    # Save weights table
    weight_rows = []
    for wname, wcfg in WEIGHT_CONFIGS.items():
        for c in wcfg["criteria"]:
            weight_rows.append({
                "weight_config": wname,
                "description": wcfg["description"],
                "criterion": c,
                "direction": "non-beneficial (lower=better)",
                "weight": float(wcfg["weights"][c]),
            })
    df_weights = pd.DataFrame(weight_rows)
    df_weights.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_criterion_weights.csv"), index=False)

    # Run primary COPRAS (W1_Primary) + save primary normalized & weighted matrices
    w1 = WEIGHT_CONFIGS["W1_Primary"]
    norm_df, w_df, calc_primary = run_copras(decision_mat, w1["criteria"], w1["weights"])
    norm_df.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_normalised_matrix.csv"), index=False)
    w_df.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_weighted_matrix.csv"), index=False)
    calc_primary.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_calculations.csv"), index=False)

    ranking_primary = calc_primary[["copras_rank", "model", "model_type", "family", "S_minus_nonbeneficial", "Q_relative_significance", "U_utility_degree_pct"]].merge(
        decision_mat[["model", "C1_CV_WAPE_pct", "C2_Abs_CV_Bias_pct", "C3_Fold_WAPE_SD_pp", "C4_Cohort_Pred_Latency_ms", "C5_Full_Train_Time_s", "C6_Deployment_Complexity"]],
        on="model",
    )
    ranking_primary.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_ranking.csv"), index=False)

    # Sensitivity across all 5 weight configurations
    sens_rows = []
    sens_wide = decision_mat[["model", "model_type", "family"]].copy()
    for wname, wcfg in WEIGHT_CONFIGS.items():
        _, _, c_res = run_copras(decision_mat, wcfg["criteria"], wcfg["weights"])
        for _, r in c_res.iterrows():
            sens_rows.append({
                "weight_config": wname, "model": r["model"],
                "copras_rank": int(r["copras_rank"]),
                "U_utility_degree_pct": float(r["U_utility_degree_pct"]),
                "Q_relative_significance": float(r["Q_relative_significance"]),
            })
        sub_m = c_res.set_index("model")
        sens_wide[f"{wname}_rank"] = sens_wide["model"].map(sub_m["copras_rank"]).astype(int)
        sens_wide[f"{wname}_U"] = sens_wide["model"].map(sub_m["U_utility_degree_pct"]).astype(float)

    sens_wide["min_rank"] = sens_wide[[f"{w}_rank" for w in WEIGHT_CONFIGS]].min(axis=1)
    sens_wide["max_rank"] = sens_wide[[f"{w}_rank" for w in WEIGHT_CONFIGS]].max(axis=1)
    sens_wide["rank_spread"] = sens_wide["max_rank"] - sens_wide["min_rank"]
    sens_wide = sens_wide.sort_values("W1_Primary_rank").reset_index(drop=True)
    sens_wide.to_csv(os.path.join(COPRAS_DIR, "phase3d_copras_sensitivity.csv"), index=False)

    # Write COPRAS Markdown report
    top1 = ranking_primary.iloc[0]
    top2 = ranking_primary.iloc[1]
    best_ml_cop = ranking_primary[ranking_primary["model_type"] == "ML"].iloc[0]
    rank1_across_all = [sens_wide[sens_wide[f"{w}_rank"] == 1]["model"].iloc[0] for w in WEIGHT_CONFIGS]

    md_cop = f"""# Phase 3D — COPRAS Multi-Criteria Decision-Making & Sensitivity Analysis

- **Method:** Standard COPRAS (Complex Proportional Assessment; Zavadskas et al., 1994) using full floating-point precision internally (`holdout weeks 31..38` excluded).
- **Eligibility:** All `16` benchmark models (`8` Non-ML, `8` ML) evaluated on identical CV population (`508` SKUs, `5,921` rows) and measured operational metrics.
- **Governance Note:** Criterion weights reflect transparent research/engineering trade-off scenarios (`sum = 1.0000` in every configuration). Formal institutional/stakeholder sign-off may be recorded before Phase 4 if clinical governance requires alternative weighting. Remember: COPRAS quantifies multi-criteria preference given weights, NOT statistical significance.

---

## 1. Criterion Definitions & Directions (All 6 Base + RMSE Sensitivity)

| Criterion | Unit / Scale | Direction | Rationale & Overlap Avoidance |
|---|---|---|---|
| `C1_CV_WAPE_pct` | % (`lower = better`) | Non-beneficial | Primary aggregate unit-volume forecasting error (avoids redundant MAE/sMAPE double-counting; R² excluded for zero-heavy data). |
| `C2_Abs_CV_Bias_pct` | % (`lower = better`) | Non-beneficial | Penalizes systematic under/over-forecasting (`|Pct_Bias|`). |
| `C3_Fold_WAPE_SD_pp` | pp (`lower = better`) | Non-beneficial | Cross-fold temporal robustness across Folds 1–4. |
| `C4_Cohort_Pred_Latency_ms` | ms (`lower = better`) | Non-beneficial | Measured batch prediction runtime across the full 523-SKU pharmacy cohort. |
| `C5_Full_Train_Time_s` | s (`lower = better`) | Non-beneficial | Full training/update runtime (`10,321` rows / `weeks 1..30`). |
| `C6_Deployment_Complexity` | 1.0–4.0 (`lower = better`) | Non-beneficial | Auditable engineering complexity (dependencies, 8w warm-up constraint, serialization footprint). |
| `C7_CV_RMSE` *(W5 only)* | units (`lower = better`) | Non-beneficial | Tail-spike error sensitivity check (`W5_Sensitivity_With_RMSE`). |

---

## 2. Original Decision Matrix (Unnormalized Inputs)

{_md_table(decision_mat[["model", "model_type", "C1_CV_WAPE_pct", "C2_Abs_CV_Bias_pct", "C3_Fold_WAPE_SD_pp", "C4_Cohort_Pred_Latency_ms", "C5_Full_Train_Time_s", "C6_Deployment_Complexity", "C7_CV_RMSE"]])}

---

## 3. Primary COPRAS Ranking (`W1_Primary`: 40% WAPE, 15% |Bias|, 15% FoldSD, 10% PredLatency, 5% TrainTime, 15% Complexity)

{_md_table(ranking_primary[["copras_rank", "model", "model_type", "family", "S_minus_nonbeneficial", "Q_relative_significance", "U_utility_degree_pct", "C1_CV_WAPE_pct", "C2_Abs_CV_Bias_pct", "C3_Fold_WAPE_SD_pp", "C6_Deployment_Complexity"]])}

- **Primary COPRAS Rank 1:** **`{top1['model']}`** ($U_i = {top1['U_utility_degree_pct']:.2f}\\%$), ahead of Rank 2 **`{top2['model']}`** ($U_i = {top2['U_utility_degree_pct']:.2f}\\%$).
- **Highest-Ranked ML Alternative:** **`{best_ml_cop['model']}`** at **Rank {int(best_ml_cop['copras_rank'])}** ($U_i = {best_ml_cop['U_utility_degree_pct']:.2f}\\%$), penalized by higher training/inference time, 8-week warm-up requirements, and higher WAPE relative to `tsb`, `croston_classic`, and `moving_avg_4w`.

---

## 4. Sensitivity Analysis Across All 5 Weight Configurations

{_md_table(sens_wide[["model", "model_type", "W1_Primary_rank", "W2_Accuracy_Focused_rank", "W3_Balanced_50_50_rank", "W4_Operational_Focused_rank", "W5_Sensitivity_With_RMSE_rank", "min_rank", "max_rank", "rank_spread", "W1_Primary_U", "W2_Accuracy_Focused_U", "W4_Operational_Focused_U"]])}

- **Rank-1 Stability Across Weights (`W1..W5`):** Winners across `[W1, W2, W3, W4, W5]` = `{rank1_across_all}`.
- **Interpretation (Scaling & Sensitivity Effect):** `croston_classic` achieves Rank 1 under `W1`, `W2`, `W3`, and `W5` (and `moving_avg_4w` Rank 1 under `W4`) while `tsb` ranks #3–#5 across `W1..W5`. This occurs mathematically because standard COPRAS uses **linear sum normalization** ($d_{{ij}} = x_{{ij}} / \\sum x_{{kj}}$): small-denominator columns (`|Pct_Bias|` summing to `~83%` and `full_train_sec`) magnify a `2.86` pp bias gap (`2.03%` vs `4.89%`) more heavily in normalized units than a `0.76` pp CV WAPE advantage (`34.27%` vs `35.03%`). Crucially, COPRAS measures multi-criteria preference under chosen weights rather than paired statistical dominance (`tsb` beats `croston_classic` on `318/508` SKUs, Holm $p = 1.99 \\times 10^{{-12}}$, and cuts low-volume WAPE from `123.69%` to `78.70%`). Across ALL five weight schemes, Non-ML intermittent/baseline models consistently sweep the top 4 ranks ahead of all 8 ML models.
"""
    with open(os.path.join(COPRAS_DIR, "phase3d_copras_analysis.md"), "w", encoding="utf-8") as f:
        f.write(md_cop)

    hashes_after = collect_immutable_hashes()
    changed = [p for p in hashes_before if hashes_after.get(p) != hashes_before[p]]
    assert len(changed) == 0, f"Immutable files mutated: {changed}"
    print(f"[Phase 3D Step F COPRAS] Completed in {time.perf_counter() - t0:.2f}s. Top-1 Primary: {top1['model']} (U={top1['U_utility_degree_pct']:.2f}%). 0 immutable files modified.")


if __name__ == "__main__":
    main()
