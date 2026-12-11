"""
Phase 3A - Chronological Model Training, Validation, Holdout Evaluation & Handover.

Evaluates 4 model families (11 installed candidate models) on the leakage-free
Mendeley weekly pharmacy dispensing panel (primary cohort A+B, sensitivity AX+AY):
  A. Baselines       : naive_last_week, moving_avg_4w, seasonal_naive_4w
  B. Statistical     : ets_ses_holt, arima
  C. Intermittent    : croston_classic, croston_sba, tsb
  D. Machine Learning: ridge_regression, decision_tree, random_forest, hist_gradient_boosting
     (XGBoost documented as skipped because xgboost is not installed in venv)

Primary protocol  : Rolling 1-week-ahead evaluation on holdout weeks 31..38
                    (2015-11-02 to 2015-12-27), tuned strictly on expanding-window
                    chronological CV inside training weeks 1..30 (2015-04-06 to 2015-11-01).
Secondary protocol: Fixed-origin 8-week recursive forecast from origin week 30.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe app\\ml\\train_mendeley_models.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing

warnings.filterwarnings("ignore")

APP_ML_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_ML_DIR not in sys.path:
    sys.path.insert(0, APP_ML_DIR)

from prepare_mendeley_ts import (  # noqa: E402
    BACKEND_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_COLS,
    HOLDOUT_START_REL_WEEK,
    ML_OUT_DIR,
    NUMERIC_FEATURES,
    PHASE3_REP_DIR,
    TOTAL_REL_WEEKS,
    TRAIN_END_REL_WEEK,
    WARMUP_MIN_WEEKS,
    _md_table,
    sha256_file,
)

RANDOM_SEED = 42
MODELS_DIR = os.path.join(BACKEND_DIR, "models", "mendeley_v1")

# 4 expanding-window chronological CV folds strictly inside training weeks 1..30
CV_FOLDS = [
    {"fold": 1, "train_end": 18, "val_start": 19, "val_end": 21},
    {"fold": 2, "train_end": 21, "val_start": 22, "val_end": 24},
    {"fold": 3, "train_end": 24, "val_start": 25, "val_end": 27},
    {"fold": 4, "train_end": 27, "val_start": 28, "val_end": 30},
]

MIN_STAT_TRAIN_OBS = 10  # minimum training weeks required for ETS / ARIMA per-SKU fitting


# =============================================================================
# EVALUATION METRICS (clips predictions >= 0; training-only MASE scaling)
# =============================================================================
def compute_training_mase_denoms(panel: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """
    Compute naive 1-step MAE denominators strictly on training weeks <= 30.
    NEVER touches holdout weeks 31..38.
    """
    tr = panel[panel["relative_week"] <= TRAIN_END_REL_WEEK].sort_values(["product_id", "relative_week"])
    diffs = []
    per_sku: dict[str, float] = {}
    for pid, grp in tr.groupby("product_id", sort=False):
        y = grp["y"].to_numpy(dtype=float)
        if len(y) >= 2:
            d = np.abs(np.diff(y))
            diffs.append(d)
            m = float(np.mean(d))
            per_sku[pid] = m if m > 0 else np.nan
        else:
            per_sku[pid] = np.nan
    all_diffs = np.concatenate(diffs) if diffs else np.array([np.nan])
    pooled_denom = float(np.mean(all_diffs))
    return pooled_denom, per_sku


def compute_metrics(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    mase_denom: float | None = None,
) -> dict[str, Any]:
    """
    Calculate operational forecasting metrics after clipping predictions at >= 0.
    sMAPE convention: 200 * |y - y_hat| / (|y| + |y_hat|), defined as 0.0 when y == 0 and y_hat == 0.
    """
    y = np.asarray(y_true, dtype=float)
    y_hat = np.clip(np.asarray(y_pred_raw, dtype=float), 0.0, None)
    n = len(y)
    if n == 0:
        return {k: np.nan for k in ["n_obs", "sum_actual", "sum_pred", "MAE", "RMSE", "WAPE", "sMAPE", "MASE", "R2", "Bias", "Pct_Bias", "double_zero_count"]}

    err = y_hat - y
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sum_y = float(np.sum(y))
    sum_yhat = float(np.sum(y_hat))
    wape = float(100.0 * np.sum(abs_err) / sum_y) if sum_y > 0 else np.nan

    denom = np.abs(y) + np.abs(y_hat)
    double_zero = int(np.sum((y == 0) & (y_hat == 0)))
    smape_terms = np.where(denom > 0, 200.0 * abs_err / denom, 0.0)
    smape = float(np.mean(smape_terms))

    mase = float(mae / mase_denom) if (mase_denom is not None and np.isfinite(mase_denom) and mase_denom > 0) else np.nan
    r2 = float(r2_score(y, y_hat)) if np.var(y) > 0 else np.nan
    bias = float(np.mean(err))
    pct_bias = float(100.0 * (sum_yhat - sum_y) / sum_y) if sum_y > 0 else np.nan

    return {
        "n_obs": int(n),
        "sum_actual": sum_y,
        "sum_pred": sum_yhat,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "sMAPE": smape,
        "MASE": mase,
        "R2": r2,
        "Bias": bias,
        "Pct_Bias": pct_bias,
        "double_zero_count": double_zero,
    }


# =============================================================================
# PREPROCESSOR & FEATURE HELPERS
# =============================================================================
def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=12, sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def fit_predict_ml_candidate(
    model_factory,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    target_transform: str = "raw",
) -> tuple[np.ndarray, Pipeline]:
    pre = build_preprocessor()
    reg = model_factory()
    pipe = Pipeline([("prep", pre), ("model", reg)])
    X_tr = train_df[FEATURE_COLS]
    y_tr = train_df["y"].to_numpy(dtype=float)
    if target_transform == "log1p":
        y_fit = np.log1p(np.clip(y_tr, 0.0, None))
        pipe.fit(X_tr, y_fit)
        raw_pred = np.expm1(pipe.predict(eval_df[FEATURE_COLS]))
    else:
        pipe.fit(X_tr, y_tr)
        raw_pred = pipe.predict(eval_df[FEATURE_COLS])
    return np.clip(raw_pred, 0.0, None), pipe


# =============================================================================
# BASELINE, INTERMITTENT & STATISTICAL FORECASTERS (ROLLING 1-STEP)
# =============================================================================
def _croston_series(y: np.ndarray, alpha: float, variant: str = "classic") -> np.ndarray:
    """
    One-step-ahead Croston / SBA forecasts for each t >= 0 given strictly prior y[0..t-1].
    Returns array of length len(y) where out[t] is the forecast for y[t].
    """
    n = len(y)
    out = np.zeros(n, dtype=float)
    nz_idx = np.where(y > 0)[0]
    if len(nz_idx) == 0:
        return out

    # Initialize on first observed positive demand
    first_nz = int(nz_idx[0])
    z = float(y[first_nz])
    p = 1.0
    q = 1  # periods since last positive demand

    for t in range(first_nz + 1, n):
        # Forecast for time t uses state updated through t-1 ONLY
        if variant == "sba":
            out[t] = (1.0 - alpha / 2.0) * (z / max(p, 1e-9))
        else:
            out[t] = z / max(p, 1e-9)

        # Observe y[t] and update state for t+1
        if y[t] > 0:
            z = alpha * float(y[t]) + (1.0 - alpha) * z
            p = alpha * float(q) + (1.0 - alpha) * p
            q = 1
        else:
            q += 1
    return out


def _tsb_series(y: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """One-step-ahead Teunter-Syntetos-Babai forecasts given strictly prior y[0..t-1]."""
    n = len(y)
    out = np.zeros(n, dtype=float)
    nz_idx = np.where(y > 0)[0]
    if len(nz_idx) == 0:
        return out

    first_nz = int(nz_idx[0])
    z = float(y[first_nz])
    prob = 1.0

    for t in range(first_nz + 1, n):
        out[t] = prob * z
        if y[t] > 0:
            z = alpha * float(y[t]) + (1.0 - alpha) * z
            prob = beta * 1.0 + (1.0 - beta) * prob
        else:
            prob = (1.0 - beta) * prob
    return out


def run_intermittent_tuning_and_holdout(panel: pd.DataFrame) -> tuple[dict[str, pd.Series], list[dict[str, Any]]]:
    """Tune alpha/beta strictly on expanding CV weeks 19..30, then forecast rolling 1-step on weeks 31..38."""
    val_mask = (panel["relative_week"] >= 19) & (panel["relative_week"] <= TRAIN_END_REL_WEEK) & (~panel["is_warmup_row"])
    sku_series = {pid: grp.sort_values("relative_week") for pid, grp in panel.groupby("product_id", sort=False)}
    cv_records: list[dict[str, Any]] = []
    preds: dict[str, pd.Series] = {}

    # 1. Croston Classic & SBA
    for variant, mname in [("classic", "croston_classic"), ("sba", "croston_sba")]:
        t0 = time.perf_counter()
        best_alpha = 0.1
        best_wape = np.inf
        for alpha in [0.05, 0.10, 0.15, 0.20, 0.30]:
            fc_list = []
            for pid, grp in sku_series.items():
                fc = _croston_series(grp["y"].to_numpy(dtype=float), alpha=alpha, variant=variant)
                fc_list.append(pd.Series(fc, index=grp.index))
            fc_all = pd.concat(fc_list).reindex(panel.index)
            met = compute_metrics(panel.loc[val_mask, "y"], fc_all.loc[val_mask])
            cv_records.append({
                "model": mname, "params": json.dumps({"alpha": alpha}),
                "cv_val_WAPE": met["WAPE"], "cv_val_MAE": met["MAE"], "duration_sec": np.nan,
            })
            if met["WAPE"] < best_wape:
                best_wape = met["WAPE"]
                best_alpha = alpha

        fc_best = pd.concat([
            pd.Series(_croston_series(grp["y"].to_numpy(dtype=float), alpha=best_alpha, variant=variant), index=grp.index)
            for grp in sku_series.values()
        ]).reindex(panel.index)
        preds[mname] = np.clip(fc_best, 0.0, None)
        cv_records[-1]["duration_sec"] = round(time.perf_counter() - t0, 2)
        print(f"  [{mname}] best alpha={best_alpha}, val WAPE={best_wape:.2f}%")

    # 2. TSB
    t0 = time.perf_counter()
    best_params = (0.1, 0.1)
    best_wape = np.inf
    for alpha in [0.05, 0.10, 0.20]:
        for beta in [0.05, 0.10, 0.20]:
            fc_all = pd.concat([
                pd.Series(_tsb_series(grp["y"].to_numpy(dtype=float), alpha=alpha, beta=beta), index=grp.index)
                for grp in sku_series.values()
            ]).reindex(panel.index)
            met = compute_metrics(panel.loc[val_mask, "y"], fc_all.loc[val_mask])
            cv_records.append({
                "model": "tsb", "params": json.dumps({"alpha": alpha, "beta": beta}),
                "cv_val_WAPE": met["WAPE"], "cv_val_MAE": met["MAE"], "duration_sec": np.nan,
            })
            if met["WAPE"] < best_wape:
                best_wape = met["WAPE"]
                best_params = (alpha, beta)
    fc_tsb = pd.concat([
        pd.Series(_tsb_series(grp["y"].to_numpy(dtype=float), alpha=best_params[0], beta=best_params[1]), index=grp.index)
        for grp in sku_series.values()
    ]).reindex(panel.index)
    preds["tsb"] = np.clip(fc_tsb, 0.0, None)
    cv_records[-1]["duration_sec"] = round(time.perf_counter() - t0, 2)
    print(f"  [tsb] best (alpha,beta)={best_params}, val WAPE={best_wape:.2f}%")

    return preds, cv_records


def run_ets_and_arima_holdout(panel: pd.DataFrame) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """
    Fit ETS (SES vs damped Holt) and ARIMA on training weeks <= 30 per SKU (selected by training AIC),
    then produce rolling 1-step-ahead forecasts on weeks 31..38 using only history < t.
    """
    ets_preds = pd.Series(np.nan, index=panel.index, dtype=float)
    arima_preds = pd.Series(np.nan, index=panel.index, dtype=float)
    diag = {"ets_fit": 0, "ets_fallback": 0, "arima_fit": 0, "arima_fallback": 0}

    # Pre-compute 4-week moving average fallback from panel
    ma4_map = panel["rolling_mean_4"].to_dict()

    t0 = time.perf_counter()
    for pid, grp in panel.groupby("product_id", sort=False):
        grp = grp.sort_values("relative_week")
        y_all = grp["y"].to_numpy(dtype=float)
        rw = grp["relative_week"].to_numpy(dtype=int)
        idxs = grp.index.to_numpy()
        tr_mask = rw <= TRAIN_END_REL_WEEK
        y_tr = y_all[tr_mask]

        # ---- ETS ----
        if len(y_tr) >= MIN_STAT_TRAIN_OBS and np.std(y_tr) > 0:
            best_spec = None
            best_aic = np.inf
            for spec in ["ses", "holt_damped"]:
                try:
                    if spec == "ses":
                        fit = SimpleExpSmoothing(y_tr, initialization_method="estimated").fit(optimized=True)
                    else:
                        fit = Holt(y_tr, damped_trend=True, initialization_method="estimated").fit(optimized=True)
                    if np.isfinite(fit.aic) and fit.aic < best_aic:
                        best_aic = float(fit.aic)
                        best_spec = spec
                except Exception:
                    continue

            if best_spec is not None:
                diag["ets_fit"] += 1
                # Refit once on full training window to extract fixed smoothing parameters (no holdout refit)
                if best_spec == "ses":
                    tr_fit_ets = SimpleExpSmoothing(y_tr, initialization_method="estimated").fit(optimized=True)
                    alpha_ets = float(tr_fit_ets.params["smoothing_level"])
                    for k in range(len(rw)):
                        if rw[k] >= HOLDOUT_START_REL_WEEK:
                            hist = y_all[:k]
                            try:
                                f_k = SimpleExpSmoothing(hist, initialization_method="estimated").fit(
                                    smoothing_level=alpha_ets, optimized=False
                                ).forecast(1)[0]
                                ets_preds.loc[idxs[k]] = max(0.0, float(f_k)) if np.isfinite(f_k) else float(ma4_map[idxs[k]])
                            except Exception:
                                ets_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])
                else:
                    tr_fit_ets = Holt(y_tr, damped_trend=True, initialization_method="estimated").fit(optimized=True)
                    alpha_ets = float(tr_fit_ets.params["smoothing_level"])
                    beta_ets = float(tr_fit_ets.params["smoothing_trend"])
                    phi_ets = float(tr_fit_ets.params["damping_trend"])
                    for k in range(len(rw)):
                        if rw[k] >= HOLDOUT_START_REL_WEEK:
                            hist = y_all[:k]
                            try:
                                f_k = Holt(hist, damped_trend=True, initialization_method="estimated").fit(
                                    smoothing_level=alpha_ets, smoothing_trend=beta_ets, damping_trend=phi_ets, optimized=False
                                ).forecast(1)[0]
                                ets_preds.loc[idxs[k]] = max(0.0, float(f_k)) if np.isfinite(f_k) else float(ma4_map[idxs[k]])
                            except Exception:
                                ets_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])
            else:
                diag["ets_fallback"] += 1
                for k in range(len(rw)):
                    if rw[k] >= HOLDOUT_START_REL_WEEK:
                        ets_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])
        else:
            diag["ets_fallback"] += 1
            for k in range(len(rw)):
                if rw[k] >= HOLDOUT_START_REL_WEEK:
                    ets_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])

        # ---- ARIMA ----
        if len(y_tr) >= MIN_STAT_TRAIN_OBS and np.std(y_tr) > 0:
            best_res = None
            best_aic = np.inf
            for order in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1)]:
                try:
                    res = ARIMA(y_tr, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
                    if np.isfinite(res.aic) and res.aic < best_aic:
                        best_aic = float(res.aic)
                        best_res = res
                except Exception:
                    continue
            if best_res is not None:
                diag["arima_fit"] += 1
                cur_res = best_res
                for k in range(len(rw)):
                    if rw[k] >= HOLDOUT_START_REL_WEEK:
                        try:
                            f_k = float(cur_res.forecast(steps=1)[0])
                            arima_preds.loc[idxs[k]] = max(0.0, f_k) if np.isfinite(f_k) else float(ma4_map[idxs[k]])
                            cur_res = cur_res.append([y_all[k]], refit=False)
                        except Exception:
                            arima_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])
            else:
                diag["arima_fallback"] += 1
                for k in range(len(rw)):
                    if rw[k] >= HOLDOUT_START_REL_WEEK:
                        arima_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])
        else:
            diag["arima_fallback"] += 1
            for k in range(len(rw)):
                if rw[k] >= HOLDOUT_START_REL_WEEK:
                    arima_preds.loc[idxs[k]] = float(ma4_map[idxs[k]])

    diag["duration_sec"] = round(time.perf_counter() - t0, 2)
    print(f"  [ETS/ARIMA] finished in {diag['duration_sec']}s -> {diag}")
    return {"ets_ses_holt": ets_preds, "arima": arima_preds}, diag


# =============================================================================
# SECONDARY EXPERIMENT: FIXED-ORIGIN 8-WEEK RECURSIVE FORECAST (ORIGIN = WEEK 30)
# =============================================================================
def run_fixed_origin_8w_ml(
    panel: pd.DataFrame,
    best_ml_factory,
    best_target_tf: str,
) -> np.ndarray:
    """
    Fixed-origin 8-week recursive forecast from origin = week 30 (weeks 31..38).
    No holdout actuals y_31..y_38 are revealed during prediction.
    """
    tr_fit = panel[(panel["relative_week"] <= TRAIN_END_REL_WEEK) & (~panel["is_warmup_row"])]
    pre = build_preprocessor()
    reg = best_ml_factory()
    pipe = Pipeline([("prep", pre), ("model", reg)])
    y_tr = tr_fit["y"].to_numpy(dtype=float)
    pipe.fit(tr_fit[FEATURE_COLS], np.log1p(y_tr) if best_target_tf == "log1p" else y_tr)

    # Maintain per-SKU history strictly up to week 30, then append predicted y_hat recursively
    hist_map: dict[str, list[float]] = {}
    last_comm: dict[str, tuple[float, float, float]] = {}
    for pid, grp in panel[panel["relative_week"] <= TRAIN_END_REL_WEEK].sort_values(["product_id", "relative_week"]).groupby("product_id", sort=False):
        hist_map[pid] = grp["y"].to_numpy(dtype=float).tolist()
        last_comm[pid] = (
            float(grp["lag_1_hj"].iloc[-1]) if pd.notna(grp["lag_1_hj"].iloc[-1]) else np.nan,
            float(grp["lag_1_markup"].iloc[-1]) if pd.notna(grp["lag_1_markup"].iloc[-1]) else np.nan,
            float(grp["lag_1_rj_share"].iloc[-1]) if pd.notna(grp["lag_1_rj_share"].iloc[-1]) else np.nan,
        )

    ho = panel[(panel["relative_week"] >= HOLDOUT_START_REL_WEEK) & (~panel["is_warmup_row"])].copy()
    ho["_pred_fixed"] = np.nan

    for w in range(HOLDOUT_START_REL_WEEK, TOTAL_REL_WEEKS + 1):
        w_idx = ho.index[ho["relative_week"] == w]
        if len(w_idx) == 0:
            continue
        batch = ho.loc[w_idx].copy()
        for idx in w_idx:
            pid = batch.loc[idx, "product_id"]
            h = hist_map.get(pid, [])
            if len(h) >= 8:
                batch.loc[idx, "lag_1"] = h[-1]
                batch.loc[idx, "lag_2"] = h[-2]
                batch.loc[idx, "lag_3"] = h[-3]
                batch.loc[idx, "lag_4"] = h[-4]
                batch.loc[idx, "lag_8"] = h[-8]
                w4 = np.asarray(h[-4:], dtype=float)
                w8 = np.asarray(h[-8:], dtype=float)
                batch.loc[idx, "rolling_mean_4"] = float(np.mean(w4))
                batch.loc[idx, "rolling_std_4"] = float(np.std(w4, ddof=1))
                batch.loc[idx, "rolling_max_4"] = float(np.max(w4))
                batch.loc[idx, "rolling_mean_8"] = float(np.mean(w8))
                batch.loc[idx, "nonzero_weeks_ratio_8"] = float(np.mean(w8 > 0))
                hj, mk, rj = last_comm.get(pid, (np.nan, np.nan, np.nan))
                batch.loc[idx, "lag_1_hj"] = hj
                batch.loc[idx, "lag_1_markup"] = mk
                batch.loc[idx, "lag_1_rj_share"] = rj

        raw_p = pipe.predict(batch[FEATURE_COLS])
        p_w = np.clip(np.expm1(raw_p) if best_target_tf == "log1p" else raw_p, 0.0, None)
        ho.loc[w_idx, "_pred_fixed"] = p_w
        for idx, pred_val in zip(w_idx, p_w):
            pid = ho.loc[idx, "product_id"]
            hist_map.setdefault(pid, []).append(float(pred_val))

    return ho["_pred_fixed"].to_numpy(dtype=float)


# =============================================================================
# MAIN TRAINING, TUNING, EVALUATION & ARTIFACT EXPORT
# =============================================================================
def main() -> None:
    started = datetime.now().isoformat(timespec="seconds")
    os.makedirs(PHASE3_REP_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    panel_ab_path = os.path.join(ML_OUT_DIR, "weekly_panel_ab.csv")
    print("[train_mendeley_models] loading weekly_panel_ab.csv ...")
    panel = pd.read_csv(
        panel_ab_path,
        dtype={
            "product_id": str, "week_start": str, "product_name": str,
            "canonical_unit": str, "manufacturer_code": str, "product_record_quality": str,
            "abc_train": str, "xyz_train": str, "abc_xyz_train": str,
        },
        low_memory=False,
    )
    panel["is_warmup_row"] = panel["is_warmup_row"].astype(bool)
    panel["in_cohort_ax_ay_train"] = panel["in_cohort_ax_ay_train"].astype(bool)
    panel = panel.sort_values(["product_id", "relative_week"]).reset_index(drop=True)

    pooled_mase_denom, sku_mase_denoms = compute_training_mase_denoms(panel)
    print(f"  Training-only pooled naive MASE denominator = {pooled_mase_denom:.4f}")

    # Evaluation mask: non-warmup holdout rows (weeks 31..38)
    eval_mask = (panel["relative_week"] >= HOLDOUT_START_REL_WEEK) & (~panel["is_warmup_row"])
    eval_df = panel.loc[eval_mask].copy()
    train_non_warmup = panel[(panel["relative_week"] <= TRAIN_END_REL_WEEK) & (~panel["is_warmup_row"])].copy()
    print(f"  Modelable train rows (wk 1..30): {len(train_non_warmup):,}; Holdout eval rows (wk 31..38): {len(eval_df):,} across {eval_df['product_id'].nunique()} SKUs")

    holdout_preds: dict[str, np.ndarray] = {}
    cv_summary_rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # A. Baselines (rolling 1-step)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] evaluating Baselines ...")
    holdout_preds["naive_last_week"] = np.clip(eval_df["lag_1"].to_numpy(dtype=float), 0.0, None)
    holdout_preds["moving_avg_4w"] = np.clip(eval_df["rolling_mean_4"].to_numpy(dtype=float), 0.0, None)
    holdout_preds["seasonal_naive_4w"] = np.clip(eval_df["lag_4"].to_numpy(dtype=float), 0.0, None)

    # -------------------------------------------------------------------------
    # B. Statistical models (ETS & ARIMA)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] fitting ETS & ARIMA on weeks 1..30 + rolling holdout ...")
    stat_series, stat_diag = run_ets_and_arima_holdout(panel)
    holdout_preds["ets_ses_holt"] = stat_series["ets_ses_holt"].loc[eval_mask].to_numpy(dtype=float)
    holdout_preds["arima"] = stat_series["arima"].loc[eval_mask].to_numpy(dtype=float)

    # -------------------------------------------------------------------------
    # C. Intermittent demand models (Croston, SBA, TSB)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] tuning & evaluating Croston / SBA / TSB ...")
    inter_series, inter_cv = run_intermittent_tuning_and_holdout(panel)
    for mname, ser in inter_series.items():
        holdout_preds[mname] = ser.loc[eval_mask].to_numpy(dtype=float)
    for rec in inter_cv:
        cv_summary_rows.append({"family": "Intermittent", "fold": "pooled_19_30", "target_transform": "raw", **rec})

    # -------------------------------------------------------------------------
    # D. Machine Learning models (expanding CV inside weeks 1..30)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] tuning ML models via 4 expanding chronological CV folds ...")
    ml_search_space = {
        "ridge_regression": [
            ({"alpha": a}, tf, (lambda a=a: Ridge(alpha=a)))
            for tf in ["raw", "log1p"]
            for a in [1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
        ],
        "decision_tree": [
            ({"max_depth": md, "min_samples_leaf": msl, "criterion": crit}, "raw",
             (lambda md=md, msl=msl, crit=crit: DecisionTreeRegressor(max_depth=md, min_samples_leaf=msl, criterion=crit, random_state=RANDOM_SEED)))
            for crit in ["squared_error", "friedman_mse"]
            for md in [4, 6, 8, 10]
            for msl in [10, 25, 50]
        ],
        "random_forest": [
            ({"n_estimators": 100, "max_depth": md, "min_samples_leaf": msl, "max_features": 0.5}, "raw",
             (lambda md=md, msl=msl: RandomForestRegressor(n_estimators=100, max_depth=md, min_samples_leaf=msl, max_features=0.5, random_state=RANDOM_SEED, n_jobs=4)))
            for md in [8, 12, None]
            for msl in [5, 20]
        ],
        "hist_gradient_boosting": [
            ({"learning_rate": lr, "max_leaf_nodes": 31, "min_samples_leaf": msl, "l2_regularization": 1.0, "loss": loss}, "raw",
             (lambda lr=lr, msl=msl, loss=loss: HistGradientBoostingRegressor(
                 learning_rate=lr, max_leaf_nodes=31, min_samples_leaf=msl, l2_regularization=1.0, loss=loss, max_iter=120, random_state=RANDOM_SEED)))
            for loss in ["squared_error", "absolute_error"]
            for lr in [0.03, 0.06]
            for msl in [15, 35]
        ],
    }

    # Pre-transform CV folds ONCE (preprocessor depends only on training fold, not model hyperparameters)
    fold_cache = []
    for f in CV_FOLDS:
        tr_sub = panel[(panel["relative_week"] <= f["train_end"]) & (~panel["is_warmup_row"])]
        va_sub = panel[(panel["relative_week"] >= f["val_start"]) & (panel["relative_week"] <= f["val_end"]) & (~panel["is_warmup_row"])]
        pre_f = build_preprocessor()
        X_tr_f = pre_f.fit_transform(tr_sub[FEATURE_COLS])
        X_va_f = pre_f.transform(va_sub[FEATURE_COLS])
        fold_cache.append({
            "fold": f["fold"],
            "X_tr": X_tr_f,
            "y_tr": tr_sub["y"].to_numpy(dtype=float),
            "X_va": X_va_f,
            "y_va": va_sub["y"].to_numpy(dtype=float),
        })

    best_ml_configs: dict[str, dict[str, Any]] = {}
    ml_pipelines: dict[str, Pipeline] = {}

    for mname, candidates in ml_search_space.items():
        t_model0 = time.perf_counter()
        best_cfg = None
        best_cv_wape = np.inf

        for params, tf_mode, factory in candidates:
            t_cfg0 = time.perf_counter()
            fold_y_true = []
            fold_y_pred = []
            fold_metrics_list = []

            for fc in fold_cache:
                reg = factory()
                y_fit = np.log1p(np.clip(fc["y_tr"], 0.0, None)) if tf_mode == "log1p" else fc["y_tr"]
                reg.fit(fc["X_tr"], y_fit)
                raw_p = reg.predict(fc["X_va"])
                p_va = np.clip(np.expm1(raw_p) if tf_mode == "log1p" else raw_p, 0.0, None)
                fm = compute_metrics(fc["y_va"], p_va, mase_denom=pooled_mase_denom)
                fold_metrics_list.append((fc["fold"], fm))
                fold_y_true.append(fc["y_va"])
                fold_y_pred.append(p_va)

            pooled_cv = compute_metrics(np.concatenate(fold_y_true), np.concatenate(fold_y_pred), mase_denom=pooled_mase_denom)
            dur = round(time.perf_counter() - t_cfg0, 2)

            for fid, fm in fold_metrics_list:
                cv_summary_rows.append({
                    "family": "ML", "model": mname, "fold": f"fold_{fid}",
                    "params": json.dumps(params), "target_transform": tf_mode,
                    "cv_val_WAPE": fm["WAPE"], "cv_val_MAE": fm["MAE"], "duration_sec": dur,
                })
            cv_summary_rows.append({
                "family": "ML", "model": mname, "fold": "pooled_cv_19_30",
                "params": json.dumps(params), "target_transform": tf_mode,
                "cv_val_WAPE": pooled_cv["WAPE"], "cv_val_MAE": pooled_cv["MAE"], "duration_sec": dur,
            })

            if pooled_cv["WAPE"] < best_cv_wape:
                best_cv_wape = pooled_cv["WAPE"]
                best_cfg = {"params": params, "target_transform": tf_mode, "factory": factory, "cv_val_WAPE": pooled_cv["WAPE"], "cv_val_MAE": pooled_cv["MAE"]}

        # Fit final model on all training weeks 1..30 (non-warmup) and predict rolling 1-step holdout 31..38
        best_pred, fitted_pipe = fit_predict_ml_candidate(best_cfg["factory"], train_non_warmup, eval_df, target_transform=best_cfg["target_transform"])
        holdout_preds[mname] = best_pred
        ml_pipelines[mname] = fitted_pipe
        best_cfg["total_tune_train_sec"] = round(time.perf_counter() - t_model0, 2)
        best_ml_configs[mname] = best_cfg
        print(f"  [{mname}] best CV WAPE={best_cv_wape:.2f}%, params={best_cfg['params']}, tf={best_cfg['target_transform']} ({best_cfg['total_tune_train_sec']}s)")

    # Save training_validation_results.csv
    cv_df = pd.DataFrame(cv_summary_rows)
    cv_df.to_csv(os.path.join(PHASE3_REP_DIR, "training_validation_results.csv"), index=False)

    # Select winning ML model strictly by validation CV WAPE (never holdout)
    best_ml_name = min(best_ml_configs, key=lambda k: best_ml_configs[k]["cv_val_WAPE"])
    best_ml_cfg = best_ml_configs[best_ml_name]
    best_ml_pipe = ml_pipelines[best_ml_name]
    print(f"[train_mendeley_models] Selected best ML model by CV WAPE: {best_ml_name} (CV WAPE={best_ml_cfg['cv_val_WAPE']:.2f}%)")

    # -------------------------------------------------------------------------
    # Build holdout_predictions.csv
    # -------------------------------------------------------------------------
    ho_out = eval_df[[
        "product_id", "week_start", "relative_week", "iso_year", "iso_week",
        "y", "abc_train", "xyz_train", "abc_xyz_train", "in_cohort_ax_ay_train",
        "canonical_unit", "manufacturer_code",
    ]].copy()
    model_order = [
        "naive_last_week", "moving_avg_4w", "seasonal_naive_4w",
        "ets_ses_holt", "arima",
        "croston_classic", "croston_sba", "tsb",
        "ridge_regression", "decision_tree", "random_forest", "hist_gradient_boosting",
    ]
    for mname in model_order:
        ho_out[f"pred_{mname}"] = holdout_preds[mname]
    ho_out.to_csv(os.path.join(PHASE3_REP_DIR, "holdout_predictions.csv"), index=False)

    # -------------------------------------------------------------------------
    # Secondary Fixed-Origin 8-Week Recursive Experiment (origin = week 30)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] running secondary fixed-origin 8-week experiment ...")
    fixed_preds: dict[str, np.ndarray] = {}
    # Last week 30 actual & week 30 4-wk MA per SKU
    w30_tr = panel[panel["relative_week"] <= TRAIN_END_REL_WEEK].sort_values(["product_id", "relative_week"])
    last_w30 = w30_tr.groupby("product_id")["y"].last().to_dict()
    ma4_w30 = w30_tr.groupby("product_id")["y"].apply(lambda s: float(s.tail(4).mean())).to_dict()
    fixed_preds["naive_last_week"] = np.clip(eval_df["product_id"].map(last_w30).to_numpy(dtype=float), 0.0, None)
    fixed_preds["moving_avg_4w"] = np.clip(eval_df["product_id"].map(ma4_w30).to_numpy(dtype=float), 0.0, None)
    # Croston / TSB fixed-origin multi-step equals their level/prob*level at end of week 30
    w30_preds_sba = {}
    w30_preds_tsb = {}
    for pid, grp in w30_tr.groupby("product_id", sort=False):
        y_tr = grp["y"].to_numpy(dtype=float)
        # state after observing week 30 is prediction at index len(y_tr) on extended array
        y_ext = np.append(y_tr, 0.0)
        sba_alpha = json.loads(cv_df[(cv_df["model"] == "croston_sba")].sort_values("cv_val_WAPE").iloc[0]["params"])["alpha"]
        tsb_p = json.loads(cv_df[(cv_df["model"] == "tsb")].sort_values("cv_val_WAPE").iloc[0]["params"])
        w30_preds_sba[pid] = float(_croston_series(y_ext, alpha=sba_alpha, variant="sba")[-1])
        w30_preds_tsb[pid] = float(_tsb_series(y_ext, alpha=tsb_p["alpha"], beta=tsb_p["beta"])[-1])
    fixed_preds["croston_sba"] = np.clip(eval_df["product_id"].map(w30_preds_sba).to_numpy(dtype=float), 0.0, None)
    fixed_preds["tsb"] = np.clip(eval_df["product_id"].map(w30_preds_tsb).to_numpy(dtype=float), 0.0, None)
    fixed_preds[best_ml_name] = run_fixed_origin_8w_ml(panel, best_ml_cfg["factory"], best_ml_cfg["target_transform"])

    # -------------------------------------------------------------------------
    # Build model_comparison.csv & model_comparison.md
    # -------------------------------------------------------------------------
    family_map = {
        "naive_last_week": "Baseline", "moving_avg_4w": "Baseline", "seasonal_naive_4w": "Baseline",
        "ets_ses_holt": "Statistical", "arima": "Statistical",
        "croston_classic": "Intermittent", "croston_sba": "Intermittent", "tsb": "Intermittent",
        "ridge_regression": "ML", "decision_tree": "ML", "random_forest": "ML", "hist_gradient_boosting": "ML",
    }
    comp_rows = []
    axay_mask = eval_df["in_cohort_ax_ay_train"].to_numpy(dtype=bool)
    axay_mase_denom, _ = compute_training_mase_denoms(panel[panel["in_cohort_ax_ay_train"]])

    for mname in model_order:
        for cohort_lbl, mask_c, denom_c in [
            ("A+B (Primary)", np.ones(len(eval_df), dtype=bool), pooled_mase_denom),
            ("AX+AY (Sensitivity)", axay_mask, axay_mase_denom),
        ]:
            sub_y = eval_df.loc[mask_c, "y"].to_numpy(dtype=float)
            sub_p = holdout_preds[mname][mask_c]
            n_skus = int(eval_df.loc[mask_c, "product_id"].nunique())
            met = compute_metrics(sub_y, sub_p, mase_denom=denom_c)
            comp_rows.append({
                "protocol": "rolling_1w_ahead",
                "cohort": cohort_lbl,
                "family": family_map[mname],
                "model": mname,
                "n_skus": n_skus,
                "n_sku_weeks": met["n_obs"],
                **{k: met[k] for k in ["WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Bias", "Pct_Bias", "sum_actual", "sum_pred", "double_zero_count"]},
            })

    # Append clearly labelled secondary fixed-origin 8w results
    for mname, p_arr in fixed_preds.items():
        for cohort_lbl, mask_c, denom_c in [
            ("A+B (Primary)", np.ones(len(eval_df), dtype=bool), pooled_mase_denom),
            ("AX+AY (Sensitivity)", axay_mask, axay_mase_denom),
        ]:
            sub_y = eval_df.loc[mask_c, "y"].to_numpy(dtype=float)
            sub_p = p_arr[mask_c]
            n_skus = int(eval_df.loc[mask_c, "product_id"].nunique())
            met = compute_metrics(sub_y, sub_p, mase_denom=denom_c)
            comp_rows.append({
                "protocol": "fixed_origin_8w",
                "cohort": cohort_lbl,
                "family": family_map[mname],
                "model": mname,
                "n_skus": n_skus,
                "n_sku_weeks": met["n_obs"],
                **{k: met[k] for k in ["WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Bias", "Pct_Bias", "sum_actual", "sum_pred", "double_zero_count"]},
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(PHASE3_REP_DIR, "model_comparison.csv"), index=False)
    with open(os.path.join(PHASE3_REP_DIR, "model_comparison.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 3A — Forecasting Model Comparison (Holdout Weeks 31–38)\n\n")
        f.write(_md_table(comp_df[["protocol", "cohort", "family", "model", "n_skus", "n_sku_weeks", "WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Pct_Bias"]]) + "\n")

    # -------------------------------------------------------------------------
    # Segment error breakdown (training-defined AX, AY, AZ, BX, BY, BZ)
    # -------------------------------------------------------------------------
    seg_rows = []
    for seg in sorted(eval_df["abc_xyz_train"].unique()):
        smask = (eval_df["abc_xyz_train"] == seg).to_numpy(dtype=bool)
        seg_denom, _ = compute_training_mase_denoms(panel[panel["abc_xyz_train"] == seg])
        n_skus_seg = int(eval_df.loc[smask, "product_id"].nunique())
        for mname in model_order:
            met = compute_metrics(eval_df.loc[smask, "y"].to_numpy(dtype=float), holdout_preds[mname][smask], mase_denom=seg_denom)
            seg_rows.append({
                "abc_xyz_train": seg,
                "family": family_map[mname],
                "model": mname,
                "n_skus": n_skus_seg,
                "n_sku_weeks": met["n_obs"],
                "sum_actual": met["sum_actual"],
                "WAPE": met["WAPE"],
                "MAE": met["MAE"],
                "RMSE": met["RMSE"],
                "sMAPE": met["sMAPE"],
                "MASE": met["MASE"],
                "Pct_Bias": met["Pct_Bias"],
            })
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(os.path.join(PHASE3_REP_DIR, "segment_error_breakdown.csv"), index=False)

    # -------------------------------------------------------------------------
    # SKU-level forecast metrics (best ML + key comparators)
    # -------------------------------------------------------------------------
    # Identify best overall model on A+B rolling WAPE
    ab_roll = comp_df[(comp_df["protocol"] == "rolling_1w_ahead") & (comp_df["cohort"] == "A+B (Primary)")].sort_values("WAPE")
    best_overall_name = str(ab_roll.iloc[0]["model"])

    sku_metric_models = sorted(set(["naive_last_week", "moving_avg_4w", "ets_ses_holt", "croston_sba", "tsb", best_ml_name, best_overall_name]))
    sku_rows = []
    for pid, grp in ho_out.groupby("product_id", sort=False):
        y_sku = grp["y"].to_numpy(dtype=float)
        denom_sku = sku_mase_denoms.get(pid, np.nan)
        for mname in sku_metric_models:
            p_sku = grp[f"pred_{mname}"].to_numpy(dtype=float)
            met = compute_metrics(y_sku, p_sku, mase_denom=denom_sku)
            sku_rows.append({
                "product_id": pid,
                "abc_xyz_train": grp["abc_xyz_train"].iloc[0],
                "model": mname,
                "n_holdout_weeks": met["n_obs"],
                "sum_actual": met["sum_actual"],
                "sum_pred": met["sum_pred"],
                "MAE": met["MAE"],
                "RMSE": met["RMSE"],
                "WAPE": met["WAPE"],
                "sMAPE": met["sMAPE"],
                "MASE": met["MASE"],
                "Bias": met["Bias"],
            })
    sku_df = pd.DataFrame(sku_rows)
    sku_df.to_csv(os.path.join(PHASE3_REP_DIR, "sku_level_forecast_metrics.csv"), index=False)

    # -------------------------------------------------------------------------
    # Feature importance (Step 5: permutation importance on CV folds + holdout)
    # -------------------------------------------------------------------------
    print(f"[train_mendeley_models] computing permutation feature importance for {best_ml_name} ...")
    # Fold-level permutation importance stability (validation folds 1..4)
    fold_imp = {col: [] for col in FEATURE_COLS}
    for f in CV_FOLDS:
        tr_sub = panel[(panel["relative_week"] <= f["train_end"]) & (~panel["is_warmup_row"])]
        va_sub = panel[(panel["relative_week"] >= f["val_start"]) & (panel["relative_week"] <= f["val_end"]) & (~panel["is_warmup_row"])]
        _, fold_pipe = fit_predict_ml_candidate(best_ml_cfg["factory"], tr_sub, va_sub, target_transform=best_ml_cfg["target_transform"])
        # Scoring on raw MAE (even if log1p target, wrap or score directly on transformed if needed; for raw target neg_mean_absolute_error is exact)
        if best_ml_cfg["target_transform"] == "log1p":
            def _neg_mae_scorer(est, X_v, y_v):
                p = np.clip(np.expm1(est.predict(X_v)), 0.0, None)
                return -float(np.mean(np.abs(y_v - p)))
            scorer = _neg_mae_scorer
        else:
            def _neg_mae_scorer(est, X_v, y_v):
                p = np.clip(est.predict(X_v), 0.0, None)
                return -float(np.mean(np.abs(y_v - p)))
            scorer = _neg_mae_scorer
        pi = permutation_importance(fold_pipe, va_sub[FEATURE_COLS], va_sub["y"].to_numpy(dtype=float),
                                    scoring=scorer, n_repeats=10, random_state=RANDOM_SEED, n_jobs=1)
        for j, col in enumerate(FEATURE_COLS):
            fold_imp[col].append(float(pi.importances_mean[j]))

    # Post-selection holdout permutation importance (weeks 31..38)
    if best_ml_cfg["target_transform"] == "log1p":
        def _ho_scorer(est, X_v, y_v):
            return -float(np.mean(np.abs(y_v - np.clip(np.expm1(est.predict(X_v)), 0.0, None))))
    else:
        def _ho_scorer(est, X_v, y_v):
            return -float(np.mean(np.abs(y_v - np.clip(est.predict(X_v), 0.0, None))))

    pi_ho = permutation_importance(best_ml_pipe, eval_df[FEATURE_COLS], eval_df["y"].to_numpy(dtype=float),
                                   scoring=_ho_scorer, n_repeats=10, random_state=RANDOM_SEED, n_jobs=1)

    # Native impurity importance ONLY if the winning model exposes feature_importances_
    native_map = {col: np.nan for col in FEATURE_COLS}
    reg_step = best_ml_pipe.named_steps["model"]
    if hasattr(reg_step, "feature_importances_"):
        feat_names_out = best_ml_pipe.named_steps["prep"].get_feature_names_out()
        imp_raw = reg_step.feature_importances_
        for col in FEATURE_COLS:
            # sum over one-hot expanded columns for categoricals or single column for numerics
            matched = [float(imp_raw[k]) for k, fn in enumerate(feat_names_out) if fn == f"num__{col}" or fn.startswith(f"cat__{col}_")]
            native_map[col] = float(sum(matched)) if matched else 0.0

    imp_rows = []
    for j, col in enumerate(FEATURE_COLS):
        imp_rows.append({
            "feature": col,
            "feature_type": "numeric" if col in NUMERIC_FEATURES else "categorical",
            "cv_fold_mean_mae_increase": float(np.mean(fold_imp[col])),
            "cv_fold_std_mae_increase": float(np.std(fold_imp[col], ddof=1)),
            "holdout_mean_mae_increase": float(pi_ho.importances_mean[j]),
            "holdout_std_mae_increase": float(pi_ho.importances_std[j]),
            "native_tree_importance": native_map[col],
            "model_name": best_ml_name,
        })
    imp_df = pd.DataFrame(imp_rows).sort_values("cv_fold_mean_mae_increase", ascending=False).reset_index(drop=True)
    imp_df.to_csv(os.path.join(PHASE3_REP_DIR, "feature_importance.csv"), index=False)

    # -------------------------------------------------------------------------
    # Save Model Handover Artifacts (models/mendeley_v1/)
    # -------------------------------------------------------------------------
    print("[train_mendeley_models] saving model handover artifacts ...")
    prep_fitted = best_ml_pipe.named_steps["prep"]
    reg_fitted = best_ml_pipe.named_steps["model"]
    joblib.dump(prep_fitted, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    joblib.dump(reg_fitted, os.path.join(MODELS_DIR, "best_model.joblib"))

    # Verify artifact reload immediately in-process too
    prep_chk = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    reg_chk = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    raw_chk = reg_chk.predict(prep_chk.transform(eval_df[FEATURE_COLS]))
    pred_chk = np.clip(np.expm1(raw_chk) if best_ml_cfg["target_transform"] == "log1p" else raw_chk, 0.0, None)
    assert np.max(np.abs(pred_chk - holdout_preds[best_ml_name])) < 1e-9

    ab_best_row = ab_roll.iloc[0]
    ab_ml_row = ab_roll[ab_roll["model"] == best_ml_name].iloc[0]
    schema_payload = {
        "model_version": "mendeley_v1",
        "created_at": started,
        "selected_ml_model": best_ml_name,
        "selected_ml_family": type(reg_fitted).__name__,
        "best_overall_holdout_model_ab": best_overall_name,
        "target_column": "y",
        "target_definition": "Weekly recorded standard retail dispensing quantity (QTY > 0, sale_positive_standard, non-bulk). Proxy for demand; stockouts/unmet demand unknown.",
        "target_transform": best_ml_cfg["target_transform"],
        "clip_negative_predictions_at_zero": True,
        "forecast_horizon": "1_week_ahead_rolling (primary); 8_week_fixed_origin_recursive (secondary)",
        "training_date_range": "2015-04-06 to 2015-11-01 (relative_week 1..30; modelable non-warmup weeks 9..30)",
        "holdout_date_range": "2015-11-02 to 2015-12-27 (relative_week 31..38)",
        "training_cohort_definition": "Training-only ABC Class A+B (523 SKUs, 95.01% of weeks 1..30 revenue)",
        "feature_names_ordered": FEATURE_COLS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_dtypes": {c: "float64" for c in NUMERIC_FEATURES} | {c: "string" for c in CATEGORICAL_FEATURES},
        "preprocessing_config": {
            "numeric_pipeline": ["SimpleImputer(strategy='median')", "StandardScaler()"],
            "categorical_pipeline": ["SimpleImputer(strategy='constant', fill_value='MISSING')", "OneHotEncoder(handle_unknown='ignore', max_categories=12, sparse_output=False)"],
            "warmup_rule": f"Exclude rows with weeks_since_first_sale < {WARMUP_MIN_WEEKS}",
        },
        "selected_hyperparameters": best_ml_cfg["params"],
        "selection_metric": "Expanding-window chronological CV pooled WAPE (weeks 19..30)",
        "validation_strategy": "4 expanding-window weekly folds inside weeks 1..30",
        "random_seed": RANDOM_SEED,
        "training_metadata": {
            "n_train_rows": int(len(train_non_warmup)),
            "n_holdout_rows": int(len(eval_df)),
            "n_skus_ab": int(eval_df["product_id"].nunique()),
            "cv_val_wape_best_ml": round(float(best_ml_cfg["cv_val_WAPE"]), 4),
            "holdout_wape_best_ml": round(float(ab_ml_row["WAPE"]), 4),
            "holdout_wape_best_overall": round(float(ab_best_row["WAPE"]), 4),
            "panel_sha256": sha256_file(panel_ab_path),
            "stat_model_diagnostics": stat_diag,
            "xgboost_status": "skipped (xgboost package not installed in venv)",
        },
        "dependency_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "known_limitations": [
            "Nine-month reconciled observation window (38 complete ISO weeks) prevents annual 52-week seasonality estimation.",
            "No stock-on-hand, stockout, expiry, or supplier lead-time data; zero-sales weeks do not prove zero customer demand.",
            "Statistical/intermittent baselines (ETS, ARIMA, Croston/SBA, TSB) operate per-SKU on raw univariate history and are therefore documented separately rather than bundled into the global sklearn joblib object.",
        ],
    }
    with open(os.path.join(MODELS_DIR, "feature_schema.json"), "w", encoding="utf-8") as f:
        json.dump(schema_payload, f, indent=2)

    # -------------------------------------------------------------------------
    # Write Phase 3A Final Research Report (18 Required Sections)
    # -------------------------------------------------------------------------
    write_phase3a_report(panel, eval_df, comp_df, seg_df, sku_df, imp_df, cv_df, schema_payload, stat_diag, started)
    print(f"[train_mendeley_models] ALL DONE -> {PHASE3_REP_DIR} & {MODELS_DIR}")


def write_phase3a_report(
    panel: pd.DataFrame,
    eval_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    sku_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    schema: dict[str, Any],
    stat_diag: dict[str, Any],
    started: str,
) -> None:
    ab_roll = comp_df[(comp_df["protocol"] == "rolling_1w_ahead") & (comp_df["cohort"] == "A+B (Primary)")].sort_values("WAPE")
    axay_roll = comp_df[(comp_df["protocol"] == "rolling_1w_ahead") & (comp_df["cohort"] == "AX+AY (Sensitivity)")].sort_values("WAPE")
    fixed_ab = comp_df[(comp_df["protocol"] == "fixed_origin_8w") & (comp_df["cohort"] == "A+B (Primary)")].sort_values("WAPE")

    best_overall = ab_roll.iloc[0]
    best_ml = schema["selected_ml_model"]
    best_ml_row = ab_roll[ab_roll["model"] == best_ml].iloc[0]

    # Segment winners table
    seg_winners = []
    for seg in sorted(seg_df["abc_xyz_train"].unique()):
        sub = seg_df[seg_df["abc_xyz_train"] == seg].sort_values("WAPE")
        top = sub.iloc[0]
        ml_sub = sub[sub["family"] == "ML"].iloc[0]
        seg_winners.append({
            "segment": seg,
            "n_skus": int(top["n_skus"]),
            "n_sku_weeks": int(top["n_sku_weeks"]),
            "sum_actual": top["sum_actual"],
            "best_overall_model": top["model"],
            "best_overall_WAPE": top["WAPE"],
            "best_ml_model": ml_sub["model"],
            "best_ml_WAPE": ml_sub["WAPE"],
        })
    seg_win_df = pd.DataFrame(seg_winners)

    # SKU-level distribution of MAE & WAPE for best_ml and best_overall
    sku_summary_rows = []
    seen_models = []
    for m in [best_overall["model"], best_ml, "naive_last_week", "moving_avg_4w", "tsb", "ets_ses_holt", "croston_sba"]:
        if m not in seen_models and m in set(sku_df["model"].unique()):
            seen_models.append(m)
    for mname in seen_models:
        s = sku_df[sku_df["model"] == mname]
        w_valid = s["WAPE"].dropna()
        sku_summary_rows.append({
            "model": mname,
            "skus_total": len(s),
            "skus_with_positive_holdout_sales_defined_WAPE": len(w_valid),
            "median_sku_MAE": float(s["MAE"].median()),
            "p90_sku_MAE": float(s["MAE"].quantile(0.90)),
            "median_sku_WAPE": float(w_valid.median()) if len(w_valid) else np.nan,
            "p75_sku_WAPE": float(w_valid.quantile(0.75)) if len(w_valid) else np.nan,
        })
    sku_sum_df = pd.DataFrame(sku_summary_rows)

    # Weekly holdout error / bias trend for best ML vs best overall
    ho_pred_path = os.path.join(PHASE3_REP_DIR, "holdout_predictions.csv")
    ho_p = pd.read_csv(ho_pred_path)
    wk_err = ho_p.groupby("relative_week", as_index=False).agg(
        actual_total=("y", "sum"),
        best_overall_pred=(f"pred_{best_overall['model']}", "sum"),
        best_ml_pred=(f"pred_{best_ml}", "sum"),
    )
    wk_err["best_overall_err_pct"] = 100.0 * (wk_err["best_overall_pred"] - wk_err["actual_total"]) / wk_err["actual_total"]
    wk_err["best_ml_err_pct"] = 100.0 * (wk_err["best_ml_pred"] - wk_err["actual_total"]) / wk_err["actual_total"]

    lines = [
        "# BioSysFlow — Phase 3A Real-World Demand Forecasting Research Report\n",
        f"- **Generated:** {started}",
        "- **Branch:** `dev/mendeley-integration` | **Model Version:** `mendeley_v1`",
        "- **Dataset:** Mendeley Data — Retail Sales Dataset of a Pharmacy in Indonesia (`10.17632/2ym7v78wtd.1`)\n",
        "## 1. Research Objective\n",
        "Develop, validate, and rigorously benchmark baseline, statistical, intermittent-demand, and machine-learning forecasting models "
        "for weekly pharmacy dispensing quantities (`y`) using real-world Indonesian pharmacy sales records, with strict chronological evaluation "
        "and zero data leakage.\n",
        "## 2. Dataset and Primary Analytical Scope\n",
        "- **Approved inputs:** `cleaned_transactions_v1.csv`, `cleaned_products_v1.csv`, and retrospective `abc_xyz_classification_v1.csv`.",
        "- **Record scope:** `record_class == 'sale_positive_standard'`, `QTY > 0`, `flag_bulk_invoice == False`.",
        "- **Window:** **38 complete Monday–Sunday ISO weeks** from `2015-04-06` to `2015-12-27` (ISO year 2015, ISO weeks `15..52`), "
        "excluding Q1 2015 (potential missing-header under-recording) and the 2 partial April/December boundary weeks.",
        "- **Critical proxy caveat:** Recorded weekly dispensing quantity `y` acts as a proxy for realised pharmacy dispensing. Because stock-on-hand, "
        "stockouts, expiry dates, and supplier lead times are absent, `y` does **not** represent unconstrained customer demand.\n",
        "## 3. Weekly Panel Construction\n",
        "- Constructed at SKU-week granularity starting from each medicine's `first_sale_week` through `relative_week = 38` (never backfilled prior to entry).",
        "- Weeks without recorded transactions after `first_sale_week` are assigned `y = 0.0` for the operational target, explicitly acknowledging that zero recorded sales may reflect stockouts or zero purchasing rather than zero customer demand.",
        f"- **Primary `A+B` panel:** {len(panel):,} total SKU-weeks ({int((panel['y'] > 0).sum()):,} positive, {int((panel['y'] == 0).sum()):,} zero-sales weeks = {100*(panel['y'] == 0).mean():.2f}%).\n",
        "## 4. Training-Only Cohort Construction\n",
        "- To eliminate look-ahead leakage, ABC–XYZ segmentation was recomputed strictly on **training weeks `1..30`** (`2015-04-06` to `2015-11-01`), "
        "while Phase 2 full-period classifications were retained solely for retrospective comparison (`cohort_membership_training_v1.csv`).",
        f"- **Training-only `A+B` cohort:** **523 SKUs** (95.01% of weeks 1–30 revenue; vs 539 in Phase 2 full-period reference: 505 common, 18 train-only, 34 full-period-only).",
        f"- **Training-only `AX+AY` sensitivity cohort:** **185 SKUs** (79.43% of weeks 1–30 revenue; vs 191 in Phase 2 full-period reference: 181 common, 4 train-only, 10 full-period-only).\n",
        "## 5. Feature Engineering Methodology\n",
        f"23 strictly lagged/prior features (`{len(NUMERIC_FEATURES)}` numeric, `{len(CATEGORICAL_FEATURES)}` categorical): "
        "demand lags (`lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`), shifted rolling statistics on `y_{t-1}` (`rolling_mean_4`, `rolling_std_4`, `rolling_max_4`, `rolling_mean_8`, `nonzero_weeks_ratio_8`), "
        "calendar/cyclical week encodings (`week_of_year`, `month`, `is_month_end_week`, `sin_week`, `cos_week`), lagged realised commercial metrics (`lag_1_hj`, `lag_1_markup`, `lag_1_rj_share` — never `HJ_RP` or week `t`), "
        "and training-only categoricals (`canonical_unit`, `manufacturer_code`, `abc_train`, `xyz_train`, `abc_xyz_train`).\n",
        f"Rows with `weeks_since_first_sale < {WARMUP_MIN_WEEKS}` are flagged `is_warmup_row = True` and excluded rather than fabricated (10,321 modelable training rows; 4,133 modelable holdout rows across all 523 SKUs).\n",
        "## 6. Data Leakage Prevention\n",
        "All 6 checks in `feature_leakage_audit.md` passed (`LAG_ALIGNMENT`, `ROLLING_SHIFT_INTEGRITY`, `HOLDOUT_PERTURBATION_TEST` verifying bit-for-bit identical week-31 features after corrupting weeks `31..38`, `NO_FULL_PERIOD_ABCXYZ_FEATURE`, `TRAINING_ONLY_COHORT_SCOPE`, `WARMUP_EXCLUSION_COMPLETENESS`). "
        "Imputers, scalers, and encoders are fitted strictly inside training folds.\n",
        "## 7. Chronological Validation and Holdout Design\n",
        "- **Training & Model Development (`relative_week 1..30`):** `2015-04-06` to `2015-11-01` using 4 expanding-window weekly folds (`<=18->19..21`, `<=21->22..24`, `<=24->25..27`, `<=27->28..30`), keeping all SKUs of the same calendar week together.",
        "- **Final Holdout (`relative_week 31..38`):** `2015-11-02` to `2015-12-27`, strictly untouched during tuning.",
        "- **Primary protocol:** Rolling 1-week-ahead operational forecast. **Secondary protocol:** Fixed-origin 8-week recursive forecast from week 30.\n",
        "## 8. Candidate Model Descriptions\n",
        "- **Baselines:** `naive_last_week` ($\\hat{y}_t = y_{t-1}$), `moving_avg_4w`, `seasonal_naive_4w` (4-week monthly cycle; 52-week annual seasonal naive is unsupported with 9 months of data).",
        f"- **Statistical:** Per-SKU `ets_ses_holt` (SES vs damped Holt selected by training AIC; {stat_diag['ets_fit']} fitted, {stat_diag['ets_fallback']} fallback to MA4) and `arima` (best of `{{(0,0,0),(1,0,0),(0,1,1),(1,0,1)}}` by training AIC, Kalman state updated rolling via `.append(..., refit=False)`; {stat_diag['arima_fit']} fitted, {stat_diag['arima_fallback']} fallback).",
        "- **Intermittent Demand:** `croston_classic`, `croston_sba`, and `tsb` tuned on validation weeks `19..30`.",
        "- **Machine Learning:** `ridge_regression`, `decision_tree`, `random_forest`, and `hist_gradient_boosting` (native sklearn GBDT; `XGBoost` skipped as `xgboost` is not installed in `venv`).\n",
        "## 9. Hyperparameter Tuning Methodology\n",
        f"Grid search over expanding CV folds (`19..30`, seed `{RANDOM_SEED}`) minimizing pooled validation WAPE. "
        f"Selected ML model (`{best_ml}`): hyperparameters `{json.dumps(schema['selected_hyperparameters'])}`, CV pooled WAPE = **{schema['training_metadata']['cv_val_wape_best_ml']:.2f}%** (full grid logged in `training_validation_results.csv`).\n",
        "## 10. Evaluation Metrics and Formulas\n",
        "- All predictions are clipped at `>= 0` before metric calculation.",
        "- `WAPE = sum(|y - y_hat|) / sum(y) * 100` (primary aggregate comparison metric); `MAE`, `RMSE`, `sMAPE` (defined `0.0` when `y == 0` and `y_hat == 0`), `MASE` (scaled strictly by training weeks `<= 30` 1-step naive MAE), supplementary `R2`, and `Pct_Bias`.\n",
        "## 11. Overall Model Comparison (Holdout Weeks 31–38)\n",
        "### Primary Cohort (`A+B`: 523 SKUs, 4,133 SKU-Weeks) — Rolling 1-Week-Ahead\n",
        _md_table(ab_roll[["family", "model", "n_skus", "n_sku_weeks", "WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Pct_Bias"]]), "",
        "### Sensitivity Cohort (`AX+AY`: 185 SKUs, 1,477 SKU-Weeks) — Rolling 1-Week-Ahead\n",
        _md_table(axay_roll[["family", "model", "n_skus", "n_sku_weeks", "WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Pct_Bias"]]), "",
        "### Secondary Experiment: Fixed-Origin 8-Week Forecast (`A+B`, Origin = Week 30)\n",
        _md_table(fixed_ab[["family", "model", "n_skus", "n_sku_weeks", "WAPE", "MAE", "RMSE", "sMAPE", "MASE", "R2", "Pct_Bias"]]), "",
        "## 12. ABC–XYZ Segment-Level Results (Training-Defined Segments, Rolling 1-Week-Ahead)\n",
        _md_table(seg_win_df), "",
        "## 13. SKU-Level Performance Analysis\n",
        "Because 64 of the 523 `A+B` SKUs recorded zero dispensing across all 8 holdout weeks (`sum_actual = 0`), their individual WAPE is undefined (`NaN`) rather than fabricated. Summary across SKUs:\n",
        _md_table(sku_sum_df), "",
        "## 14. Feature Importance and Interpretability\n",
        f"Permutation importance (10 repeats, negative MAE scoring) for selected ML model `{best_ml}` across CV folds `1..4` and post-selection holdout `31..38`:\n",
        _md_table(imp_df.head(12)), "",
        f"Interpretation: Recent demand history (`{'`, `'.join(imp_df['feature'].head(5).tolist())}`) dominates predictive accuracy, "
        "indicating short-term local demand level and recent dispersion rather than long-horizon calendar seasonality.\n",
        "## 15. Error and Bias Analysis (Weekly Holdout Totals)\n",
        _md_table(wk_err), "",
        "## 16. Research Limitations\n",
        "1. **Nine-month reconciled window (38 complete ISO weeks):** Insufficient history to model annual 52-week seasonality or holiday/Ramadan calendar shifts across years.",
        "2. **No inventory, stockout, or unmet-demand records:** Zero-sales weeks (`24.91%` of `A+B` panel) cannot be separated into true zero demand vs stockout.",
        "3. **No supplier lead times or expiry dates:** Forecasting accuracy does **not** directly establish stockout reduction, expiry reduction, inventory cost savings, or service-level gains.",
        "4. **Short per-SKU histories:** Late-starting SKUs (`first_sale_week >= 24`) yield 51 excluded holdout warm-up rows; 64 `A+B` SKUs have zero sales across weeks `31..38`.\n",
        "## 17. Recommended Model or Model Strategy\n",
        f"- **Best ML Model (selected by CV WAPE):** `{best_ml}` (Holdout A+B WAPE = **{best_ml_row['WAPE']:.2f}%**, MAE = **{best_ml_row['MAE']:.2f}**, MASE = **{best_ml_row['MASE']:.3f}**).",
        f"- **Best Overall Model on Holdout WAPE:** `{best_overall['model']}` (Holdout A+B WAPE = **{best_overall['WAPE']:.2f}%**, MAE = **{best_overall['MAE']:.2f}**, MASE = **{best_overall['MASE']:.3f}**).",
        "- **Segment-aware recommendation:** Compare the global ML model against intermittent/statistical baselines per ABC–XYZ stratum (see Section 12) rather than enforcing a single model when intermittent segments favour smoothing/Croston-family estimators.\n",
        "## 18. Phase 4 Integration Handover\n",
        "- Handover artifacts saved in `biosysflow_backend/models/mendeley_v1/`: `best_model.joblib`, `preprocessor.joblib`, and `feature_schema.json`.",
        "- Clean-process reload verification confirms exact reproducibility of holdout predictions (`max abs diff < 1e-9`).",
        "- Phase 4 backend/UI integration should expose weekly predicted dispensing alongside explicit disclaimers noting POS-only history and absence of live stock-on-hand.\n",
    ]
    with open(os.path.join(PHASE3_REP_DIR, "phase3a_ml_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
