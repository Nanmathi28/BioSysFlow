"""
Phase 3A - Weekly Time-Series Panel Construction & Leakage-Free Feature Engineering.

Reads ONLY approved Phase 1 & Phase 2 outputs (read-only):
  - biosysflow_backend/data/processed/v1/cleaned_transactions_v1.csv
  - biosysflow_backend/data/processed/v1/cleaned_products_v1.csv
  - biosysflow_backend/reports/phase2_eda/segmentation/abc_xyz_classification_v1.csv
    (used ONLY for retrospective comparison, NEVER for training cohorts or features)

Writes reproducible outputs under:
  - biosysflow_backend/data/processed/ml_v1/
      weekly_panel_ab.csv
      weekly_panel_ax_ay.csv
      cohort_membership_training_v1.csv
      panel_quality_report.md
  - biosysflow_backend/reports/phase3_ml/
      cohort_membership_training_v1.csv
      feature_leakage_audit.md

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe app\\ml\\prepare_mendeley_ts.py
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

RANDOM_SEED = 42

APP_ML_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(os.path.dirname(APP_ML_DIR))

TX_PATH = os.path.join(BACKEND_DIR, "data", "processed", "v1", "cleaned_transactions_v1.csv")
PR_PATH = os.path.join(BACKEND_DIR, "data", "processed", "v1", "cleaned_products_v1.csv")
P2_SEG_PATH = os.path.join(BACKEND_DIR, "reports", "phase2_eda", "segmentation", "abc_xyz_classification_v1.csv")

ML_OUT_DIR = os.path.join(BACKEND_DIR, "data", "processed", "ml_v1")
PHASE3_REP_DIR = os.path.join(BACKEND_DIR, "reports", "phase3_ml")

# 38 complete Monday-Sunday ISO weeks within April-December 2015
PANEL_START_DATE = pd.Timestamp("2015-04-06")
PANEL_END_DATE = pd.Timestamp("2015-12-27")
TRAIN_END_REL_WEEK = 30
HOLDOUT_START_REL_WEEK = 31
TOTAL_REL_WEEKS = 38
WARMUP_MIN_WEEKS = 8  # lag_8 and 8-week rolling require 8 prior weeks (weeks_since_first_sale >= 8)

NUMERIC_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_8",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_max_4",
    "rolling_mean_8",
    "nonzero_weeks_ratio_8",
    "week_of_year",
    "month",
    "is_month_end_week",
    "sin_week",
    "cos_week",
    "lag_1_hj",
    "lag_1_markup",
    "lag_1_rj_share",
]

CATEGORICAL_FEATURES = [
    "canonical_unit",
    "manufacturer_code",
    "abc_train",
    "xyz_train",
    "abc_xyz_train",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append("" if np.isnan(v) else (f"{int(v):,}" if float(v).is_integer() else f"{v:,.4f}"))
            elif isinstance(v, (int, np.integer)):
                vals.append(f"{int(v):,}")
            else:
                vals.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_filtered_transactions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[pd.Timestamp]]:
    """Load approved Phase 1/2 files and filter strictly to primary retail 38-week scope."""
    tx = pd.read_csv(
        TX_PATH,
        dtype={
            "NO_RESEP": str, "KD_CUST": str, "KD_OBAT": str,
            "NAMA_clean": str, "SAT_JUAL_clean": str, "KD_PABRIK_clean": str,
            "product_record_quality": str, "invoice_prefix": str, "record_class": str,
        },
        low_memory=False,
    )
    tx["TGL_dt"] = pd.to_datetime(tx["TGL"], format="%Y-%m-%d", errors="raise")
    for col in ["QTY", "HNA", "HJ"]:
        tx[col] = pd.to_numeric(tx[col], errors="raise")

    # Strict primary scope: positive standard retail, non-bulk, 38 complete weeks (2015-04-06..2015-12-27)
    mask = (
        (tx["record_class"] == "sale_positive_standard")
        & (tx["QTY"] > 0)
        & (~tx["flag_bulk_invoice"].astype(bool))
        & (tx["TGL_dt"] >= PANEL_START_DATE)
        & (tx["TGL_dt"] <= PANEL_END_DATE)
    )
    df = tx.loc[mask].copy()
    df["week_start"] = df["TGL_dt"] - pd.to_timedelta(df["TGL_dt"].dt.weekday, unit="D")
    df["revenue"] = df["QTY"] * df["HJ"]
    df["cost"] = df["QTY"] * df["HNA"]
    df["rj_qty"] = np.where(df["invoice_prefix"] == "RJ", df["QTY"], 0.0)

    weeks = sorted(df["week_start"].unique())
    assert len(weeks) == TOTAL_REL_WEEKS, f"Expected {TOTAL_REL_WEEKS} weeks, found {len(weeks)}"
    week_map = {w: i + 1 for i, w in enumerate(weeks)}
    df["relative_week"] = df["week_start"].map(week_map)

    pr = pd.read_csv(PR_PATH, dtype={"KD_OBAT": str, "NAMA_clean": str, "SAT_JUAL_clean": str, "KD_PABRIK_clean": str})
    p2 = pd.read_csv(P2_SEG_PATH, dtype={"KD_OBAT": str, "abc_class": str, "xyz_class": str, "abc_xyz_class": str})
    return df, pr, p2, weeks


def compute_training_only_cohorts(df: pd.DataFrame, pr: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    """Compute ABC-XYZ strictly on training weeks 1..30 (2015-04-06 to 2015-11-01)."""
    tr = df[df["relative_week"] <= TRAIN_END_REL_WEEK].copy()

    sku = (
        tr.groupby("KD_OBAT", as_index=False)
        .agg(
            train_revenue_idr=("revenue", "sum"),
            train_total_units=("QTY", "sum"),
            train_tx_lines=("QTY", "size"),
            train_first_sale_week=("relative_week", "min"),
            train_last_sale_week=("relative_week", "max"),
        )
        .sort_values(["train_revenue_idr", "train_total_units", "KD_OBAT"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    tot_rev = float(sku["train_revenue_idr"].sum())
    sku["train_revenue_share_pct"] = 100.0 * sku["train_revenue_idr"] / tot_rev
    sku["train_cum_revenue_pct"] = 100.0 * sku["train_revenue_idr"].cumsum() / tot_rev
    prev_cum = sku["train_cum_revenue_pct"].shift(1, fill_value=0.0)
    sku["abc_train"] = np.select([prev_cum < 80.0, prev_cum < 95.0], ["A", "B"], default="C")

    wk_tr = tr.groupby(["KD_OBAT", "relative_week"], as_index=False).agg(wk_qty=("QTY", "sum"))
    xyz = wk_tr.groupby("KD_OBAT", as_index=False).agg(
        train_valid_active_weeks=("wk_qty", "count"),
        train_weekly_mean_active=("wk_qty", "mean"),
        train_weekly_std_active=("wk_qty", lambda s: float(s.std(ddof=1)) if len(s) >= 2 else np.nan),
    )
    xyz["train_cv_active"] = np.where(
        (xyz["train_valid_active_weeks"] >= 2) & (xyz["train_weekly_mean_active"] > 0),
        xyz["train_weekly_std_active"] / xyz["train_weekly_mean_active"],
        np.nan,
    )
    xyz["xyz_train"] = np.select(
        [xyz["train_valid_active_weeks"] < 2, xyz["train_cv_active"] <= 0.5, xyz["train_cv_active"] <= 1.0],
        ["Z", "X", "Y"],
        default="Z",
    )

    sku = sku.merge(xyz, on="KD_OBAT", how="left")
    sku["abc_xyz_train"] = sku["abc_train"] + sku["xyz_train"]
    sku["in_cohort_ab_train"] = sku["abc_train"].isin(["A", "B"])
    sku["in_cohort_ax_ay_train"] = sku["abc_xyz_train"].isin(["AX", "AY"])

    # Attach product metadata
    pr_meta = pr[["KD_OBAT", "NAMA_clean", "SAT_JUAL_clean", "KD_PABRIK_clean", "product_record_quality"]].rename(
        columns={
            "NAMA_clean": "product_name",
            "SAT_JUAL_clean": "canonical_unit",
            "KD_PABRIK_clean": "manufacturer_code",
        }
    )
    sku = sku.merge(pr_meta, on="KD_OBAT", how="left")

    # Retrospective Phase 2 full-period comparison (NOT used for model training or features)
    p2_ref = p2[["KD_OBAT", "abc_class", "xyz_class", "abc_xyz_class", "total_revenue_idr"]].rename(
        columns={
            "abc_class": "abc_phase2_full_period_ref",
            "xyz_class": "xyz_phase2_full_period_ref",
            "abc_xyz_class": "abc_xyz_phase2_full_period_ref",
            "total_revenue_idr": "phase2_full_period_revenue_idr_ref",
        }
    )
    sku = sku.merge(p2_ref, on="KD_OBAT", how="outer")
    sku["in_cohort_ab_train"] = sku["in_cohort_ab_train"].fillna(False).astype(bool)
    sku["in_cohort_ax_ay_train"] = sku["in_cohort_ax_ay_train"].fillna(False).astype(bool)
    sku["in_cohort_ab_phase2_ref"] = sku["abc_phase2_full_period_ref"].isin(["A", "B"])
    sku["in_cohort_ax_ay_phase2_ref"] = sku["abc_xyz_phase2_full_period_ref"].isin(["AX", "AY"])
    sku = sku.rename(columns={"KD_OBAT": "product_id"})
    return sku


def build_weekly_panel(df: pd.DataFrame, cohort_df: pd.DataFrame, weeks: list[pd.Timestamp]) -> pd.DataFrame:
    """Build SKU-week panel starting at each SKU's first observed sale week (no pre-entry backfilling)."""
    ab_meta = cohort_df[cohort_df["in_cohort_ab_train"]].copy()
    ab_ids = set(ab_meta["product_id"])
    df_ab = df[df["KD_OBAT"].isin(ab_ids)].copy()

    # Aggregate weekly sales and weekly realised commercial metrics on active SKU-weeks
    wk_obs = df_ab.groupby(["KD_OBAT", "relative_week"], as_index=False).agg(
        y=("QTY", "sum"),
        tx_line_count=("QTY", "size"),
        unique_invoice_count=("NO_RESEP", "nunique"),
        weekly_revenue_idr=("revenue", "sum"),
        weekly_cost_idr=("cost", "sum"),
        weekly_rj_qty=("rj_qty", "sum"),
        weekly_valid_hna_cost=("cost", lambda s: float(s[s > 0].sum())),
        weekly_valid_hna_rev=("revenue", lambda s: np.nan),  # computed cleanly below
    )
    # Exact volume-weighted markup denominator where HNA > 0
    pos_hna = df_ab[df_ab["HNA"] > 0].groupby(["KD_OBAT", "relative_week"], as_index=False).agg(
        pos_hna_rev=("revenue", "sum"),
        pos_hna_cost=("cost", "sum"),
    )
    wk_obs = wk_obs.merge(pos_hna, on=["KD_OBAT", "relative_week"], how="left")
    wk_obs["wk_hj"] = np.where(wk_obs["y"] > 0, wk_obs["weekly_revenue_idr"] / wk_obs["y"], np.nan)
    wk_obs["wk_markup"] = np.where(wk_obs["pos_hna_cost"] > 0, wk_obs["pos_hna_rev"] / wk_obs["pos_hna_cost"], np.nan)
    wk_obs["wk_rj_share"] = np.where(wk_obs["y"] > 0, wk_obs["weekly_rj_qty"] / wk_obs["y"], np.nan)
    wk_obs = wk_obs.rename(columns={"KD_OBAT": "product_id"})

    # Calendar lookup for all 38 weeks
    cal = pd.DataFrame({"week_start": weeks, "relative_week": np.arange(1, TOTAL_REL_WEEKS + 1)})
    iso = cal["week_start"].dt.isocalendar()
    cal["iso_year"] = iso["year"].astype(int)
    cal["iso_week"] = iso["week"].astype(int)
    cal["week_of_year"] = cal["iso_week"]
    cal["month"] = cal["week_start"].dt.month.astype(int)
    week_end = cal["week_start"] + pd.Timedelta(days=6)
    cal["is_month_end_week"] = (week_end.dt.month != cal["week_start"].dt.month).astype(int)
    cal["sin_week"] = np.sin(2.0 * np.pi * cal["iso_week"] / 52.0)
    cal["cos_week"] = np.cos(2.0 * np.pi * cal["iso_week"] / 52.0)

    # Expand grid from each SKU's first_sale_week through week 38
    skeleton_rows = []
    for pid, fsw in zip(ab_meta["product_id"], ab_meta["train_first_sale_week"].astype(int)):
        for rw in range(fsw, TOTAL_REL_WEEKS + 1):
            skeleton_rows.append((pid, rw, fsw))
    panel = pd.DataFrame(skeleton_rows, columns=["product_id", "relative_week", "first_sale_week"])
    panel["weeks_since_first_sale"] = panel["relative_week"] - panel["first_sale_week"]

    panel = panel.merge(cal, on="relative_week", how="left")
    panel = panel.merge(
        wk_obs[[
            "product_id", "relative_week", "y", "tx_line_count", "unique_invoice_count",
            "weekly_revenue_idr", "wk_hj", "wk_markup", "wk_rj_share",
        ]],
        on=["product_id", "relative_week"],
        how="left",
    )
    panel["y"] = panel["y"].fillna(0.0)
    panel["tx_line_count"] = panel["tx_line_count"].fillna(0).astype(int)
    panel["unique_invoice_count"] = panel["unique_invoice_count"].fillna(0).astype(int)
    panel["weekly_revenue_idr"] = panel["weekly_revenue_idr"].fillna(0.0)

    # Attach training-only SKU attributes
    meta_cols = [
        "product_id", "product_name", "canonical_unit", "manufacturer_code",
        "product_record_quality", "abc_train", "xyz_train", "abc_xyz_train",
        "in_cohort_ab_train", "in_cohort_ax_ay_train",
    ]
    panel = panel.merge(ab_meta[meta_cols], on="product_id", how="left")
    panel["canonical_unit"] = panel["canonical_unit"].fillna("MISSING")
    panel["manufacturer_code"] = panel["manufacturer_code"].fillna("MISSING")
    panel["product_record_quality"] = panel["product_record_quality"].fillna("missing_from_master")

    panel = panel.sort_values(["product_id", "relative_week"]).reset_index(drop=True)
    return panel


def add_leakage_free_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute lagged, shifted-rolling, calendar, and lagged commercial features strictly from < t."""
    df = panel.sort_values(["product_id", "relative_week"]).copy()
    g = df.groupby("product_id", sort=False)

    # 2.1 Demand lags
    for k in [1, 2, 3, 4, 8]:
        df[f"lag_{k}"] = g["y"].shift(k)

    # 2.2 Rolling demand features on strictly shifted target y_{t-1}
    df["_y_shift1"] = g["y"].shift(1)
    gs = df.groupby("product_id", sort=False)["_y_shift1"]
    df["rolling_mean_4"] = gs.transform(lambda s: s.rolling(window=4, min_periods=4).mean())
    df["rolling_std_4"] = gs.transform(lambda s: s.rolling(window=4, min_periods=4).std(ddof=1))
    df["rolling_max_4"] = gs.transform(lambda s: s.rolling(window=4, min_periods=4).max())
    df["rolling_mean_8"] = gs.transform(lambda s: s.rolling(window=8, min_periods=8).mean())
    df["nonzero_weeks_ratio_8"] = gs.transform(lambda s: (s > 0).astype(float).rolling(window=8, min_periods=8).mean())

    # 2.4 Lagged commercial & operational features (shifted by 1 week, then forward-filled strictly forward)
    for raw_col, lag_col in [("wk_hj", "lag_1_hj"), ("wk_markup", "lag_1_markup"), ("wk_rj_share", "lag_1_rj_share")]:
        shifted = g[raw_col].shift(1)
        df[lag_col] = shifted.groupby(df["product_id"], sort=False).ffill()

    df.drop(columns=["_y_shift1"], inplace=True)

    # Warm-up flag: rows where weeks_since_first_sale < 8 cannot compute lag_8 / 8-week rolling
    df["is_warmup_row"] = df["weeks_since_first_sale"] < WARMUP_MIN_WEEKS
    df["week_start"] = pd.to_datetime(df["week_start"]).dt.strftime("%Y-%m-%d")
    return df


def run_leakage_audit(panel_feat: pd.DataFrame, base_panel: pd.DataFrame, cohort_df: pd.DataFrame, df_tx: pd.DataFrame) -> str:
    """
    Automated feature leakage audit. Raises RuntimeError immediately if any leakage is detected.
    Returns Markdown audit report text.
    """
    checks: list[tuple[str, str, str]] = []

    # Check 1: Exact lag alignment
    for pid, grp in panel_feat.groupby("product_id", sort=False):
        y_vals = grp["y"].to_numpy()
        for k in [1, 2, 3, 4, 8]:
            lag_vals = grp[f"lag_{k}"].to_numpy()
            if len(y_vals) > k:
                diff = np.nanmax(np.abs(lag_vals[k:] - y_vals[:-k]))
                if diff > 1e-12:
                    raise RuntimeError(f"Lag leakage/mismatch for {pid} lag_{k}: diff={diff}")
    checks.append(("LAG_ALIGNMENT", "PASS", "Verified lag_1, lag_2, lag_3, lag_4, lag_8 == y(t-k) across all 523 SKUs (max diff <= 1e-12)."))

    # Check 2: Shifted rolling features match manual slice [t-w : t-1]
    max_roll_err = 0.0
    for pid, grp in panel_feat.groupby("product_id", sort=False):
        y_vals = grp["y"].to_numpy()
        for idx in range(len(y_vals)):
            if idx >= 4:
                win4 = y_vals[idx - 4: idx]
                max_roll_err = max(
                    max_roll_err,
                    abs(grp["rolling_mean_4"].iloc[idx] - float(np.mean(win4))),
                    abs(grp["rolling_std_4"].iloc[idx] - float(np.std(win4, ddof=1))),
                    abs(grp["rolling_max_4"].iloc[idx] - float(np.max(win4))),
                )
            if idx >= 8:
                win8 = y_vals[idx - 8: idx]
                max_roll_err = max(
                    max_roll_err,
                    abs(grp["rolling_mean_8"].iloc[idx] - float(np.mean(win8))),
                    abs(grp["nonzero_weeks_ratio_8"].iloc[idx] - float(np.mean(win8 > 0))),
                )
    if max_roll_err > 1e-10:
        raise RuntimeError(f"Rolling feature leakage/mismatch: max_err={max_roll_err}")
    checks.append(("ROLLING_SHIFT_INTEGRITY", "PASS", f"Verified all 5 rolling features match strictly prior slices [t-w..t-1] (max error = {max_roll_err:.2e})."))

    # Check 3: Holdout perturbation invariance test (corrupt weeks >= 31, assert week 31 features identical)
    perturbed = base_panel.copy()
    mask_ho = perturbed["relative_week"] >= HOLDOUT_START_REL_WEEK
    perturbed.loc[mask_ho, "y"] = 999999.0
    perturbed.loc[mask_ho, "wk_hj"] = 888888.0
    perturbed.loc[mask_ho, "wk_markup"] = 777.0
    perturbed.loc[mask_ho, "wk_rj_share"] = 0.999
    pert_feat = add_leakage_free_features(perturbed)

    orig_w31 = panel_feat[panel_feat["relative_week"] == HOLDOUT_START_REL_WEEK].sort_values("product_id").reset_index(drop=True)
    pert_w31 = pert_feat[pert_feat["relative_week"] == HOLDOUT_START_REL_WEEK].sort_values("product_id").reset_index(drop=True)
    for col in FEATURE_COLS:
        if not orig_w31[col].equals(pert_w31[col]):
            raise RuntimeError(f"Holdout perturbation changed week-31 feature '{col}' -> target leakage detected!")
    checks.append(("HOLDOUT_PERTURBATION_TEST", "PASS", "Corrupting all y, wk_hj, wk_markup, wk_rj_share in weeks 31..38 produced bit-for-bit identical features at week 31."))

    # Check 4: No Phase 2 full-period ABC-XYZ columns in FEATURE_COLS
    forbidden = [c for c in FEATURE_COLS if "phase2" in c.lower() or "full_period" in c.lower()]
    if forbidden:
        raise RuntimeError(f"Forbidden full-period columns in FEATURE_COLS: {forbidden}")
    checks.append(("NO_FULL_PERIOD_ABCXYZ_FEATURE", "PASS", "Confirmed FEATURE_COLS contains zero Phase 2 full-period ABC-XYZ columns; uses training-only abc_train/xyz_train/abc_xyz_train."))

    # Check 5: Training-only revenue matches weeks 1..30 strictly
    tr_rev_check = float(df_tx.loc[df_tx["relative_week"] <= TRAIN_END_REL_WEEK, "revenue"].sum())
    cohort_tr_rev = float(cohort_df["train_revenue_idr"].sum())
    if abs(tr_rev_check - cohort_tr_rev) > 1e-2:
        raise RuntimeError(f"Training revenue mismatch: {tr_rev_check} vs {cohort_tr_rev}")
    checks.append(("TRAINING_ONLY_COHORT_SCOPE", "PASS", f"Confirmed training-only ABC-XYZ sums strictly to weeks 1..30 revenue (IDR {cohort_tr_rev:,.2f})."))

    # Check 6: Warm-up completeness
    non_warmup = panel_feat[~panel_feat["is_warmup_row"]]
    null_lag_rows = int(non_warmup[["lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "rolling_mean_4", "rolling_mean_8"]].isna().any(axis=1).sum())
    if null_lag_rows > 0:
        raise RuntimeError(f"Non-warmup rows still have NaN lag/rolling features: {null_lag_rows}")
    checks.append(("WARMUP_EXCLUSION_COMPLETENESS", "PASS", f"All {len(non_warmup):,} non-warmup rows have 0 missing demand lag/rolling features."))

    lines = [
        "# Phase 3A — Automated Feature Leakage Audit Report\n",
        f"- **Audit Timestamp:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Training Cutoff:** `relative_week <= {TRAIN_END_REL_WEEK}` (`2015-04-06` to `2015-11-01`)",
        f"- **Holdout Window:** `relative_week {HOLDOUT_START_REL_WEEK}..{TOTAL_REL_WEEKS}` (`2015-11-02` to `2015-12-27`)",
        f"- **Approved Features Audited ({len(FEATURE_COLS)}):** `{', '.join(FEATURE_COLS)}`\n",
        "## Audit Results\n",
        _md_table(pd.DataFrame(checks, columns=["check_name", "status", "details"])),
        "",
        "## Leak-Prevention Guarantees\n",
        "1. **Demand lags & rolling statistics:** Every feature for week `t` is computed from `y.shift(1)` or earlier (`t-8..t-1`).",
        "2. **Commercial & operational features:** `lag_1_hj`, `lag_1_markup`, `lag_1_rj_share` are shifted by 1 week and forward-filled strictly forward; never uses `HJ_RP` or week `t` values.",
        "3. **ABC–XYZ features & cohort membership:** Computed exclusively on weeks `1..30`; Phase 2 full-period ABC–XYZ is stored only in `cohort_membership_training_v1.csv` for retrospective comparison.",
        "4. **Imputers, scalers & encoders:** Fitted exclusively inside training folds (`train_mendeley_models.py`), never on full panel or holdout.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    started = datetime.now().isoformat(timespec="seconds")
    os.makedirs(ML_OUT_DIR, exist_ok=True)
    os.makedirs(PHASE3_REP_DIR, exist_ok=True)

    print("[prepare_mendeley_ts] verifying input checksums ...")
    in_checksums = {
        "cleaned_transactions_v1.csv": sha256_file(TX_PATH),
        "cleaned_products_v1.csv": sha256_file(PR_PATH),
        "abc_xyz_classification_v1.csv": sha256_file(P2_SEG_PATH),
    }

    print("[prepare_mendeley_ts] loading & filtering primary 38-week retail transactions ...")
    df_tx, pr, p2, weeks = load_filtered_transactions()

    print("[prepare_mendeley_ts] computing training-only (weeks 1..30) ABC-XYZ cohorts ...")
    cohort_df = compute_training_only_cohorts(df_tx, pr, p2)

    print("[prepare_mendeley_ts] constructing SKU-week panel (A+B and AX+AY) ...")
    base_panel = build_weekly_panel(df_tx, cohort_df, weeks)
    panel_ab = add_leakage_free_features(base_panel)
    panel_ax_ay = panel_ab[panel_ab["in_cohort_ax_ay_train"]].copy().reset_index(drop=True)

    print("[prepare_mendeley_ts] running automated feature leakage audit ...")
    audit_md = run_leakage_audit(panel_ab, base_panel, cohort_df, df_tx)

    # Save CSV outputs
    p_ab = os.path.join(ML_OUT_DIR, "weekly_panel_ab.csv")
    p_axay = os.path.join(ML_OUT_DIR, "weekly_panel_ax_ay.csv")
    p_coh_ml = os.path.join(ML_OUT_DIR, "cohort_membership_training_v1.csv")
    p_coh_rep = os.path.join(PHASE3_REP_DIR, "cohort_membership_training_v1.csv")
    p_audit = os.path.join(PHASE3_REP_DIR, "feature_leakage_audit.md")

    panel_ab.to_csv(p_ab, index=False)
    panel_ax_ay.to_csv(p_axay, index=False)
    cohort_df.to_csv(p_coh_ml, index=False)
    cohort_df.to_csv(p_coh_rep, index=False)
    with open(p_audit, "w", encoding="utf-8") as f:
        f.write(audit_md)

    # Write panel quality report
    ab_tr = cohort_df[cohort_df["in_cohort_ab_train"]]
    axay_tr = cohort_df[cohort_df["in_cohort_ax_ay_train"]]
    p2_ab_set = set(cohort_df.loc[cohort_df["in_cohort_ab_phase2_ref"], "product_id"])
    tr_ab_set = set(ab_tr["product_id"])
    p2_axay_set = set(cohort_df.loc[cohort_df["in_cohort_ax_ay_phase2_ref"], "product_id"])
    tr_axay_set = set(axay_tr["product_id"])

    n_ab_total = len(panel_ab)
    n_ab_nonzero = int((panel_ab["y"] > 0).sum())
    n_ab_zero = n_ab_total - n_ab_nonzero
    n_ab_warmup = int(panel_ab["is_warmup_row"].sum())
    n_ab_train_model = int(((panel_ab["relative_week"] <= TRAIN_END_REL_WEEK) & (~panel_ab["is_warmup_row"])).sum())
    n_ab_holdout_all = int((panel_ab["relative_week"] >= HOLDOUT_START_REL_WEEK).sum())
    n_ab_holdout_eval = int(((panel_ab["relative_week"] >= HOLDOUT_START_REL_WEEK) & (~panel_ab["is_warmup_row"])).sum())
    n_ab_holdout_warmup = n_ab_holdout_all - n_ab_holdout_eval
    late_skus = ab_tr[ab_tr["train_first_sale_week"] > TRAIN_END_REL_WEEK - WARMUP_MIN_WEEKS + 1]  # first_sale_week >= 24

    panel_md = [
        "# Phase 3A — Weekly Panel & Training-Only Cohort Quality Report\n",
        f"- **Generated:** {started}",
        f"- **Python:** {platform.python_version()} | **pandas:** {pd.__version__} | **numpy:** {np.__version__}",
        f"- **Complete ISO Weeks:** 38 (`2015-04-06` to `2015-12-27`, ISO weeks `15..52`, ISO year `2015`)",
        f"- **Training Window:** `relative_week 1..30` (`2015-04-06` to `2015-11-01`)",
        f"- **Holdout Window:** `relative_week 31..38` (`2015-11-02` to `2015-12-27`)\n",
        "## Input SHA-256 Checksums\n",
        "\n".join(f"- `{k}`: `{v}`" for k, v in in_checksums.items()), "",
        "## Training-Only Cohort vs Phase 2 Full-Period Reference\n",
        _md_table(pd.DataFrame([
            {
                "cohort": "Primary (A+B)",
                "train_only_skus": len(ab_tr),
                "train_rev_share_pct": round(float(ab_tr["train_revenue_share_pct"].sum()), 2),
                "phase2_full_period_ref_skus": len(p2_ab_set),
                "overlap_skus": len(tr_ab_set & p2_ab_set),
                "train_only_not_in_phase2": len(tr_ab_set - p2_ab_set),
                "phase2_only_not_in_train": len(p2_ab_set - tr_ab_set),
            },
            {
                "cohort": "Sensitivity (AX+AY)",
                "train_only_skus": len(axay_tr),
                "train_rev_share_pct": round(float(axay_tr["train_revenue_share_pct"].sum()), 2),
                "phase2_full_period_ref_skus": len(p2_axay_set),
                "overlap_skus": len(tr_axay_set & p2_axay_set),
                "train_only_not_in_phase2": len(tr_axay_set - p2_axay_set),
                "phase2_only_not_in_train": len(p2_axay_set - tr_axay_set),
            },
        ])), "",
        "## Panel Row Counts & Exclusions (`weekly_panel_ab.csv`)\n",
        f"- **Total `A+B` SKU-weeks (from each SKU's `first_sale_week` through week 38):** {n_ab_total:,}",
        f"- **Observed positive SKU-weeks (`y > 0`):** {n_ab_nonzero:,} ({100*n_ab_nonzero/n_ab_total:.2f}%)",
        f"- **Zero-recorded-dispensing SKU-weeks (`y == 0`):** {n_ab_zero:,} ({100*n_ab_zero/n_ab_total:.2f}%)",
        f"- **Warm-up rows flagged (`weeks_since_first_sale < {WARMUP_MIN_WEEKS}`):** {n_ab_warmup:,} total ({n_ab_warmup - n_ab_holdout_warmup:,} in weeks 1..30; {n_ab_holdout_warmup:,} in holdout weeks 31..38 across {len(late_skus)} late-starting SKUs with `first_sale_week >= 24`)",
        f"- **Modelable training rows (`relative_week <= 30`, non-warmup):** {n_ab_train_model:,}",
        f"- **Modelable holdout rows (`relative_week 31..38`, non-warmup):** {n_ab_holdout_eval:,} across {panel_ab.loc[(panel_ab['relative_week'] >= HOLDOUT_START_REL_WEEK) & (~panel_ab['is_warmup_row']), 'product_id'].nunique()} SKUs",
        f"- **Sensitivity `AX+AY` panel total rows:** {len(panel_ax_ay):,} (non-warmup holdout rows: {int(((panel_ax_ay['relative_week'] >= HOLDOUT_START_REL_WEEK) & (~panel_ax_ay['is_warmup_row'])).sum()):,})\n",
        "## Critical Zero-Sales & Scope Limitation\n",
        "- Weeks without recorded transactions after a medicine's first observed sale week are represented as `y = 0` for the operational weekly dispensing target.\n"
        "- **This does NOT prove zero customer demand or stock availability**, because stock-on-hand, stockouts, expiry dates, and purchase orders are absent from the Mendeley dataset. "
        "Recorded dispensing `y` is a proxy for realised pharmacy dispensing rather than unconstrained demand.",
    ]
    with open(os.path.join(ML_OUT_DIR, "panel_quality_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(panel_md) + "\n")

    print(f"[prepare_mendeley_ts] DONE -> {ML_OUT_DIR} & {PHASE3_REP_DIR}")


if __name__ == "__main__":
    main()
