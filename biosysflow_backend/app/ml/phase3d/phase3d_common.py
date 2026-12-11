"""
Shared constants, metrics, exact log-space p-value helpers, and immutability
snapshot utilities for BioSysFlow Phase 3D validation.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PHASE3D_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ML_DIR = os.path.dirname(PHASE3D_DIR)
BACKEND_DIR = os.path.dirname(os.path.dirname(APP_ML_DIR))
for _p in (PHASE3D_DIR, APP_ML_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prepare_mendeley_ts import (  # noqa: E402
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
from train_mendeley_models import (  # noqa: E402
    CV_FOLDS,
    MIN_STAT_TRAIN_OBS,
    _croston_series,
    _tsb_series,
    build_preprocessor,
    compute_training_mase_denoms,
)

RANDOM_SEED = 42

REPORTS_ROOT = os.path.join(BACKEND_DIR, "reports")
PHASE1_DIR = os.path.join(BACKEND_DIR, "data", "processed", "v1")
PHASE2_DIR = os.path.join(REPORTS_ROOT, "phase2_eda")
PHASE3B_DIR = os.path.join(REPORTS_ROOT, "phase3b_verification")
PHASE3C_DIR = os.path.join(REPORTS_ROOT, "phase3c_strategy")
PHASE3C_ML_DIR = os.path.join(REPORTS_ROOT, "phase3c_ml_benchmark")

P3D_ROOT = os.path.join(REPORTS_ROOT, "phase3d_validation")
AUDIT_DIR = os.path.join(P3D_ROOT, "audit")
PRED_DIR = os.path.join(P3D_ROOT, "predictions")
STAT_DIR = os.path.join(P3D_ROOT, "statistics")
COPRAS_DIR = os.path.join(P3D_ROOT, "copras")
ROBUST_DIR = os.path.join(P3D_ROOT, "robustness")
OPS_DIR = os.path.join(P3D_ROOT, "operational")
FIG_ROOT = os.path.join(P3D_ROOT, "figures")
TIFF_DIR = os.path.join(FIG_ROOT, "tiff")
SVG_DIR = os.path.join(FIG_ROOT, "svg")
DECISION_DIR = os.path.join(P3D_ROOT, "final_decision")
REPORT_DIR = os.path.join(P3D_ROOT, "reports")

MODELS_V1_DIR = os.path.join(BACKEND_DIR, "models", "mendeley_v1")
MODELS_BENCH_DIR = os.path.join(BACKEND_DIR, "models", "mendeley_ml_benchmark")

SEGMENTS_ORDER = ["AX", "AY", "AZ", "BX", "BY", "BZ"]

ALL_16_MODELS: list[dict[str, Any]] = [
    {"model": "tsb", "type": "Non-ML", "family": "Intermittent", "display": "TSB (a=0.20, b=0.20)"},
    {"model": "croston_classic", "type": "Non-ML", "family": "Intermittent", "display": "Croston Classic (a=0.30)"},
    {"model": "croston_sba", "type": "Non-ML", "family": "Intermittent", "display": "Croston SBA (a=0.15)"},
    {"model": "moving_avg_4w", "type": "Non-ML", "family": "Baseline", "display": "Moving Average (4w)"},
    {"model": "naive_last_week", "type": "Non-ML", "family": "Baseline", "display": "Naive Last Week"},
    {"model": "seasonal_naive_4w", "type": "Non-ML", "family": "Baseline", "display": "Seasonal Naive (4w)"},
    {"model": "ets_guarded", "type": "Non-ML", "family": "Statistical", "display": "ETS (SES/Damped Holt Guarded)"},
    {"model": "arima", "type": "Non-ML", "family": "Statistical", "display": "ARIMA (AIC-selected)"},
    {"model": "linear_regression", "type": "ML", "family": "Simple Regression", "display": "Linear Regression"},
    {"model": "ridge_regression", "type": "ML", "family": "Simple Regression", "display": "Ridge Regression (alpha=2000)"},
    {"model": "decision_tree", "type": "ML", "family": "Decision-Tree", "display": "Decision Tree"},
    {"model": "random_forest", "type": "ML", "family": "Decision-Tree", "display": "Random Forest (200 trees)"},
    {"model": "extra_trees", "type": "ML", "family": "Decision-Tree", "display": "Extra Trees (200 trees)"},
    {"model": "gradient_boosting", "type": "ML", "family": "Boosting", "display": "Gradient Boosting (Huber)"},
    {"model": "hist_gradient_boosting", "type": "ML", "family": "Boosting", "display": "HistGradientBoosting (L1)"},
    {"model": "xgboost", "type": "ML", "family": "Boosting", "display": "XGBoost (reg:absoluteerror)"},
]

MODEL_META_MAP = {m["model"]: m for m in ALL_16_MODELS}
ML_MODEL_NAMES = [m["model"] for m in ALL_16_MODELS if m["type"] == "ML"]
NON_ML_MODEL_NAMES = [m["model"] for m in ALL_16_MODELS if m["type"] == "Non-ML"]

LOCKED_ML_FACTORIES: dict[str, tuple[dict[str, Any], Any]] = {
    "linear_regression": (
        {"fit_intercept": True},
        lambda: LinearRegression(fit_intercept=True),
    ),
    "ridge_regression": (
        {"alpha": 2000.0},
        lambda: Ridge(alpha=2000.0, random_state=RANDOM_SEED),
    ),
    "decision_tree": (
        {"criterion": "squared_error", "max_depth": 12, "max_features": None, "min_samples_leaf": 50, "min_samples_split": 10},
        lambda: DecisionTreeRegressor(
            criterion="squared_error", max_depth=12, max_features=None,
            min_samples_leaf=50, min_samples_split=10, random_state=RANDOM_SEED,
        ),
    ),
    "random_forest": (
        {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 20, "n_estimators": 200},
        lambda: RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=20, max_features=0.5,
            random_state=RANDOM_SEED, n_jobs=4,
        ),
    ),
    "extra_trees": (
        {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 15, "n_estimators": 200},
        lambda: ExtraTreesRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=15, max_features=0.5,
            random_state=RANDOM_SEED, n_jobs=4,
        ),
    ),
    "gradient_boosting": (
        {"learning_rate": 0.03, "loss": "huber", "max_depth": 3, "min_samples_leaf": 20, "n_estimators": 200, "subsample": 0.8},
        lambda: GradientBoostingRegressor(
            learning_rate=0.03, loss="huber", max_depth=3, min_samples_leaf=20,
            n_estimators=200, subsample=0.8, random_state=RANDOM_SEED,
        ),
    ),
    "hist_gradient_boosting": (
        {"l2_regularization": 1.0, "learning_rate": 0.03, "loss": "absolute_error", "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 35},
        lambda: HistGradientBoostingRegressor(
            l2_regularization=1.0, learning_rate=0.03, loss="absolute_error",
            max_iter=200, max_leaf_nodes=15, min_samples_leaf=35, random_state=RANDOM_SEED,
        ),
    ),
    "xgboost": (
        {
            "colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": 3,
            "min_child_weight": 15, "n_estimators": 350, "objective": "reg:absoluteerror",
            "reg_alpha": 1.0, "reg_lambda": 20.0, "subsample": 0.7,
        },
        lambda: XGBRegressor(
            colsample_bytree=0.8, learning_rate=0.05, max_depth=3,
            min_child_weight=15, n_estimators=350, objective="reg:absoluteerror",
            reg_alpha=1.0, reg_lambda=20.0, subsample=0.7,
            tree_method="hist", random_state=RANDOM_SEED, n_jobs=4, verbosity=0,
        ),
    ),
}


def load_panel() -> pd.DataFrame:
    panel_path = os.path.join(ML_OUT_DIR, "weekly_panel_ab.csv")
    panel = pd.read_csv(
        panel_path,
        dtype={
            "product_id": str, "week_start": str, "product_name": str,
            "canonical_unit": str, "manufacturer_code": str, "product_record_quality": str,
            "abc_train": str, "xyz_train": str, "abc_xyz_train": str,
        },
        low_memory=False,
    )
    panel["is_warmup_row"] = panel["is_warmup_row"].astype(bool)
    panel["in_cohort_ax_ay_train"] = panel["in_cohort_ax_ay_train"].astype(bool)
    return panel.sort_values(["product_id", "relative_week"]).reset_index(drop=True)


def collect_immutable_hashes() -> dict[str, str]:
    """Snapshot SHA-256 hashes of all raw files, requirements.txt, and Phases 1–3C-ML outputs."""
    files: list[str] = []
    for fname in ["transaction.csv", "ms_product.csv", "ms_sales.csv", "det_sales.csv"]:
        p = os.path.join(BACKEND_DIR, "data", fname)
        if os.path.isfile(p):
            files.append(p)
    req_txt = os.path.join(BACKEND_DIR, "requirements.txt")
    if os.path.isfile(req_txt):
        files.append(req_txt)
    for folder in [
        PHASE1_DIR,
        ML_OUT_DIR,
        PHASE2_DIR,
        PHASE3_REP_DIR,
        PHASE3B_DIR,
        PHASE3C_DIR,
        PHASE3C_ML_DIR,
        MODELS_V1_DIR,
        MODELS_BENCH_DIR,
    ]:
        if os.path.isdir(folder):
            for root, _, fnames in os.walk(folder):
                for fn in fnames:
                    files.append(os.path.join(root, fn))
    return {p: sha256_file(p) for p in sorted(set(files))}


def compute_safe_metrics(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    mase_denom: float | None = None,
) -> dict[str, Any]:
    """Compute operational metrics with >= 0 prediction clipping and zero-safe sMAPE."""
    y = np.asarray(y_true, dtype=float)
    y_hat = np.clip(np.asarray(y_pred_raw, dtype=float), 0.0, None)
    n = len(y)
    if n == 0:
        return {
            k: np.nan
            for k in [
                "n_obs", "sum_actual", "sum_pred", "MAE", "RMSE",
                "WAPE", "sMAPE", "MASE", "R2", "Bias", "Pct_Bias", "double_zero_count",
            ]
        }
    err = y_hat - y
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sum_y = float(np.sum(y))
    sum_yhat = float(np.sum(y_hat))
    wape = float(100.0 * np.sum(abs_err) / sum_y) if sum_y > 0 else np.nan
    denom = np.abs(y) + np.abs(y_hat)
    double_zero = int(np.sum((y == 0) & (y_hat == 0)))
    smape_terms = np.divide(200.0 * abs_err, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    smape = float(np.mean(smape_terms))
    mase = float(mae / mase_denom) if (mase_denom is not None and np.isfinite(mase_denom) and mase_denom > 0) else np.nan
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((y - np.mean(y)) ** 2)) if np.var(y) > 0 else np.nan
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


def compute_naive_denom_upto(panel: pd.DataFrame, max_rel_week: int) -> tuple[float, dict[str, float]]:
    """Compute naive 1-step training MAE denominator strictly within relative_week <= max_rel_week."""
    sub = panel[panel["relative_week"] <= max_rel_week].sort_values(["product_id", "relative_week"])
    diffs = []
    per_sku: dict[str, float] = {}
    for pid, grp in sub.groupby("product_id", sort=False):
        y = grp["y"].to_numpy(dtype=float)
        if len(y) >= 2:
            d = np.abs(np.diff(y))
            diffs.append(d)
            m = float(np.mean(d))
            per_sku[str(pid)] = m if m > 0 else np.nan
        else:
            per_sku[str(pid)] = np.nan
    pooled = float(np.mean(np.concatenate(diffs))) if diffs else np.nan
    return pooled, per_sku


def ln_p_two_sided_from_z(z: float) -> float:
    """Exact log(2 * sf(|z|)) preventing underflow to 0.0 for large |z|."""
    return math.log(2.0) + float(norm.logsf(abs(float(z))))


def format_p_from_ln(ln_p: float) -> str:
    """Format exact p-value in scientific notation without ever printing 0.0."""
    if not np.isfinite(ln_p):
        return "NaN"
    if ln_p >= math.log(1e-3):
        return f"{math.exp(ln_p):.4f}"
    log10_p = ln_p / math.log(10.0)
    exp = int(math.floor(log10_p))
    mant = 10.0 ** (log10_p - exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return f"{mant:.2f}e{exp:+d}"


def holm_log_adjust(ln_ps: list[float]) -> tuple[list[int], list[int], list[float]]:
    """Log-space Holm step-down adjusted p-values (preserving rank order)."""
    m = len(ln_ps)
    order = sorted(range(m), key=lambda i: ln_ps[i])
    ranks = [0] * m
    mults = [0] * m
    ln_adj = [0.0] * m
    running_max = -math.inf
    for step, idx in enumerate(order):
        rank = step + 1
        mult = m - step
        cand = min(0.0, ln_ps[idx] + math.log(mult))
        running_max = max(running_max, cand)
        ranks[idx] = rank
        mults[idx] = mult
        ln_adj[idx] = running_max
    return ranks, mults, ln_adj
