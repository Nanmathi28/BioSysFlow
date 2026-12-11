"""
Phase 3D.1 shared context builder (resume session).

Reconstructs - WITHOUT modification of logic - the strict fold-specific CV context used by
`step1_fold_specific_benchmark.py` (lines building fold_metas, panel_union, fold_cache and the
5,876-row evaluation index), so that resume/verification scripts can audit and extend the
benchmark without re-running the full step 1 pipeline.

All learned state (ABC-XYZ labels, cohort gates, imputer/scaler/one-hot) is fitted strictly on
relative_week <= fold training cutoff.
"""
from __future__ import annotations

import os
import sys
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd

PHASE3D1_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ML_DIR = os.path.dirname(PHASE3D1_DIR)
PHASE3D_DIR = os.path.join(APP_ML_DIR, "phase3d")
for _p in (PHASE3D1_DIR, PHASE3D_DIR, APP_ML_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prepare_mendeley_ts import FEATURE_COLS, TRAIN_END_REL_WEEK, load_filtered_transactions  # noqa: E402
from train_mendeley_models import CV_FOLDS, build_preprocessor  # noqa: E402
from step1_fold_specific_benchmark import (  # noqa: E402
    OUT_DIR,
    attach_fold_labels,
    build_clean_union_panel,
    compute_abc_xyz_at_cutoff,
)

CUTOFFS = [18, 21, 24, 27, 30]
META_DIR = os.path.join(OUT_DIR, "_meta")
ML_BENCH_DIR = os.path.join(OUT_DIR, "ml_benchmark")
HOLDOUT_DIR = os.path.join(OUT_DIR, "holdout")
ARTIFACT_DIR = os.path.join(OUT_DIR, "model_artifacts")
STATS_DIR = os.path.join(OUT_DIR, "statistics")
OPS_DIR = os.path.join(OUT_DIR, "operational")
ROBUST_DIR = os.path.join(OUT_DIR, "robustness")
POP_DIR = os.path.join(OUT_DIR, "population")
NONML_DIR = os.path.join(OUT_DIR, "non_ml")
INTEGRITY_DIR = os.path.join(OUT_DIR, "integrity")
COPRAS_DIR = os.path.join(OUT_DIR, "copras")
for _d in (META_DIR, ML_BENCH_DIR, HOLDOUT_DIR, ARTIFACT_DIR, STATS_DIR, OPS_DIR, ROBUST_DIR, POP_DIR, NONML_DIR, INTEGRITY_DIR, COPRAS_DIR):
    os.makedirs(_d, exist_ok=True)


def build_base(df_tx: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load data, compute fold-cutoff ABC-XYZ metas and the union panel (identical to step1)."""
    if df_tx is None:
        df_tx, pr, _, weeks = load_filtered_transactions()
    else:
        _, pr, _, weeks = load_filtered_transactions()
    fold_metas = {cut: compute_abc_xyz_at_cutoff(df_tx, pr, cut) for cut in CUTOFFS}
    union_ab: set[str] = set()
    for mdf in fold_metas.values():
        union_ab |= set(mdf.loc[mdf["in_ab_fold"], "product_id"])
    panel_union = build_clean_union_panel(df_tx, pr, weeks, union_ab)
    b30 = fold_metas[30]
    ab30 = set(b30.loc[b30["in_ab_fold"], "product_id"])
    return {
        "df_tx": df_tx, "pr": pr, "weeks": weeks, "fold_metas": fold_metas,
        "union_ab": union_ab, "panel_union": panel_union, "ab30": ab30,
    }


def build_cv_context(base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build per-fold train/validation matrices and the shared evaluation index (identical to step1)."""
    if base is None:
        base = build_base()
    panel_union = base["panel_union"]
    fold_metas = base["fold_metas"]
    fold_cache = []
    eval_idx = []
    axay, abcz = [], []
    for f in CV_FOLDS:
        cut = f["train_end"]
        mc = fold_metas[cut]
        ab_f = set(mc.loc[mc["in_ab_fold"], "product_id"])
        tr_raw = panel_union[(panel_union["relative_week"] <= cut) & (~panel_union["is_warmup_row"]) & (panel_union["product_id"].isin(ab_f))]
        va_raw = panel_union[
            (panel_union["relative_week"] >= f["val_start"]) & (panel_union["relative_week"] <= f["val_end"])
            & (~panel_union["is_warmup_row"]) & (panel_union["product_id"].isin(ab_f))
        ]
        tr_lbl = attach_fold_labels(tr_raw, mc)
        va_lbl = attach_fold_labels(va_raw, mc)
        pre_f = build_preprocessor()
        X_tr = pre_f.fit_transform(tr_lbl[FEATURE_COLS])
        X_va = pre_f.transform(va_lbl[FEATURE_COLS])
        eval_idx.append(va_lbl.index)
        ax_map = mc.set_index("product_id")["in_axay_fold"]
        axay.append(va_lbl["product_id"].map(ax_map).fillna(False).astype(bool))
        abcz.append(va_lbl["abc_xyz_train"])
        fold_cache.append({
            "fold": f["fold"], "train_end": cut, "val_start": f["val_start"], "val_end": f["val_end"],
            "va_index": va_lbl.index, "va_y": va_lbl["y"].to_numpy(dtype=float),
            "X_tr": X_tr, "y_tr": tr_lbl["y"].to_numpy(dtype=float), "X_va": X_va,
            "n_train_rows": len(tr_lbl), "n_train_skus": int(tr_lbl["product_id"].nunique()),
            "train_max_week": int(tr_lbl["relative_week"].max()),
            "va_min_week": int(va_lbl["relative_week"].min()), "va_max_week": int(va_lbl["relative_week"].max()),
        })
    all_idx = eval_idx[0].append(eval_idx[1:])
    cv_df = panel_union.loc[all_idx].copy()
    cv_df["fold"] = np.concatenate([np.full(len(fc["va_index"]), fc["fold"], dtype=int) for fc in fold_cache])
    cv_df["cohort_ax_ay_fold"] = pd.concat(axay).loc[all_idx].to_numpy(dtype=bool)
    cv_df["abc_xyz_fold"] = pd.concat(abcz).loc[all_idx].to_numpy()
    cv_df = cv_df.sort_values(["product_id", "relative_week"])
    out = dict(base)
    out.update({"fold_cache": fold_cache, "cv_df": cv_df, "cv_index": cv_df.index,
                "y_cv": panel_union.loc[cv_df.index, "y"].to_numpy(dtype=float)})
    return out


def wape(y: np.ndarray, p: np.ndarray) -> float:
    return 100.0 * float(np.sum(np.abs(np.asarray(p) - np.asarray(y)))) / float(np.sum(y))
