"""
Phase 3D.1 Step 5 - Re-measured operational benchmark for ALL 16 models (8 ML + 8 Non-ML).

Measures actual training time, cohort/per-SKU inference latency, peak traced memory (tracemalloc),
and actual serialized artifact sizes from disk (no Phase 3D copy-paste, no fabricated proxies).
Reads clean-process reload verification directly from model_artifacts/phase3d1_artifact_manifest.csv.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d1\\step5_operational_benchmark.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import tracemalloc
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3d1_context import ARTIFACT_DIR, OPS_DIR, OUT_DIR, build_base  # noqa: E402
from prepare_mendeley_ts import FEATURE_COLS, HOLDOUT_START_REL_WEEK, TRAIN_END_REL_WEEK  # noqa: E402
from train_mendeley_models import MIN_STAT_TRAIN_OBS, _croston_series, _tsb_series, build_preprocessor  # noqa: E402
from phase3d_common import ALL_16_MODELS, ML_MODEL_NAMES, MODEL_META_MAP  # noqa: E402
from step1_fold_specific_benchmark import attach_fold_labels  # noqa: E402
from step2_revalidation_and_reports import COMPLEXITY_SCORES, build_ml_from_params  # noqa: E402


def main() -> None:
    t_start = time.perf_counter()
    base = build_base()
    meta30 = base["fold_metas"][30]
    ab30 = base["ab30"]
    pb = base["panel_union"][base["panel_union"]["product_id"].isin(ab30)].copy()
    p_lbl = attach_fold_labels(pb, meta30)
    tr_full = p_lbl[(p_lbl["relative_week"] <= TRAIN_END_REL_WEEK) & (~p_lbl["is_warmup_row"])]
    ho_w31 = p_lbl[p_lbl["relative_week"] == HOLDOUT_START_REL_WEEK]
    n_cohort = int(ho_w31["product_id"].nunique())

    art_man = pd.read_csv(os.path.join(ARTIFACT_DIR, "phase3d1_artifact_manifest.csv")).set_index("model")
    comp = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_corrected_model_comparison.csv")).set_index("model")

    # Pre-group series <= 30 for Non-ML timing
    sku_series = []
    for pid, grp in pb[pb["relative_week"] <= TRAIN_END_REL_WEEK].sort_values(["product_id", "relative_week"]).groupby("product_id", sort=False):
        sku_series.append((str(pid), grp["y"].to_numpy(dtype=float)))

    rows = []

    # ---- 1. Baselines (MA4, Naive, Seasonal Naive 4w) ----
    for m, min_h in [("moving_avg_4w", 4), ("naive_last_week", 1), ("seasonal_naive_4w", 4)]:
        tracemalloc.start()
        t0 = time.perf_counter()
        if m == "naive_last_week":
            st = {pid: float(y[-1]) for pid, y in sku_series}
        else:
            st = {pid: y[-4:] for pid, y in sku_series}
        tr_sec = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tp0 = time.perf_counter()
        for _ in range(100):
            if m == "moving_avg_4w":
                _ = [max(0.0, float(np.mean(v))) for v in st.values()]
            elif m == "naive_last_week":
                _ = [max(0.0, v) for v in st.values()]
            else:
                _ = [max(0.0, float(v[0]) if len(v) >= 4 else float(v[-1])) for v in st.values()]
        pred_ms = ((time.perf_counter() - tp0) / 100.0) * 1000.0
        art_kb = float(art_man.loc[m, "bundle_bytes"]) / 1024.0
        rel_ok = "N/A (stateless)" if m in ("naive_last_week", "seasonal_naive_4w") else ("PASS" if bool(art_man.loc[m, "clean_reload_pass_(<=1e-9)"]) else "FAIL")
        rows.append({
            "model": m, "model_type": "Non-ML", "family": MODEL_META_MAP[m]["family"],
            "full_train_sec": round(tr_sec, 6), "cohort_pred_ms": round(pred_ms, 4),
            "per_sku_pred_ms": round(pred_ms / n_cohort, 6), "peak_mem_mb": round(peak_b / (1024.0 * 1024.0), 4),
            "artifact_size_kb": round(art_kb, 2), "min_history_weeks_req": min_h,
            "deployment_complexity_score": COMPLEXITY_SCORES[m], "clean_reload_verified": rel_ok,
            "notes": f"Measured directly on {n_cohort}-SKU cohort (weeks<=30 state)",
        })

    # ---- 2. Intermittent (TSB, Croston Classic, Croston SBA) ----
    for m, fn in [
        ("tsb", lambda y: _tsb_series(np.append(y, 0.0), 0.20, 0.20)[-1]),
        ("croston_classic", lambda y: _croston_series(np.append(y, 0.0), 0.30, "classic")[-1]),
        ("croston_sba", lambda y: _croston_series(np.append(y, 0.0), 0.15, "sba")[-1]),
    ]:
        tracemalloc.start()
        t0 = time.perf_counter()
        st = {pid: max(0.0, float(fn(y))) for pid, y in sku_series}
        tr_sec = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tp0 = time.perf_counter()
        for _ in range(100):
            _ = [st[pid] for pid, _ in sku_series]
        pred_ms = ((time.perf_counter() - tp0) / 100.0) * 1000.0
        art_kb = float(art_man.loc[m, "bundle_bytes"]) / 1024.0
        rel_ok = "PASS" if bool(art_man.loc[m, "clean_reload_pass_(<=1e-9)"]) else "FAIL"
        rows.append({
            "model": m, "model_type": "Non-ML", "family": MODEL_META_MAP[m]["family"],
            "full_train_sec": round(tr_sec, 6), "cohort_pred_ms": round(pred_ms, 4),
            "per_sku_pred_ms": round(pred_ms / n_cohort, 6), "peak_mem_mb": round(peak_b / (1024.0 * 1024.0), 4),
            "artifact_size_kb": round(art_kb, 2), "min_history_weeks_req": 1,
            "deployment_complexity_score": COMPLEXITY_SCORES[m], "clean_reload_verified": rel_ok,
            "notes": f"Measured directly on {len(sku_series)}-SKU series (weeks<=30); state saved in .npz",
        })

    # ---- 3. Statistical (ETS Guarded, ARIMA) ----
    # Measure single-process full-cohort fit & 1-step forecast + serialized fitted parameter dict size
    tracemalloc.start()
    t0 = time.perf_counter()
    ets_models = []
    for pid, y_tr in sku_series:
        if len(y_tr) >= MIN_STAT_TRAIN_OBS and np.std(y_tr) > 0:
            try:
                f_s = SimpleExpSmoothing(y_tr, initialization_method="estimated").fit(optimized=True)
            except Exception:
                f_s = None
            try:
                f_h = Holt(y_tr, damped_trend=True, initialization_method="estimated").fit(optimized=True)
            except Exception:
                f_h = None
            ets_models.append((pid, f_s, f_h))
    ets_tr_sec = time.perf_counter() - t0
    _, ets_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tp0 = time.perf_counter()
    for _, f_s, f_h in ets_models:
        if f_s is not None:
            _ = f_s.forecast(1)
        elif f_h is not None:
            _ = f_h.forecast(1)
    ets_pred_ms = (time.perf_counter() - tp0) * 1000.0
    with tempfile.TemporaryDirectory() as td:
        ep = os.path.join(td, "ets_params.joblib")
        joblib.dump([(pid, getattr(f_s, "params", None), getattr(f_h, "params", None)) for pid, f_s, f_h in ets_models], ep)
        ets_kb = os.path.getsize(ep) / 1024.0
    rows.append({
        "model": "ets_guarded", "model_type": "Non-ML", "family": "Statistical",
        "full_train_sec": round(ets_tr_sec, 4), "cohort_pred_ms": round(ets_pred_ms, 3),
        "per_sku_pred_ms": round(ets_pred_ms / n_cohort, 5), "peak_mem_mb": round(ets_peak / (1024.0 * 1024.0), 3),
        "artifact_size_kb": round(ets_kb, 2), "min_history_weeks_req": MIN_STAT_TRAIN_OBS,
        "deployment_complexity_score": COMPLEXITY_SCORES["ets_guarded"], "clean_reload_verified": "N/A (per-SKU refit)",
        "notes": "Measured single-thread fit & 1-step forecast across all cohort SKUs (<=30); param state size",
    })

    tracemalloc.start()
    t0 = time.perf_counter()
    ar_models = []
    for pid, y_tr in sku_series:
        best_res, best_aic = None, np.inf
        if len(y_tr) >= MIN_STAT_TRAIN_OBS and np.std(y_tr) > 0:
            for order in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1)]:
                try:
                    r = ARIMA(y_tr, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
                    if np.isfinite(r.aic) and r.aic < best_aic:
                        best_aic, best_res = float(r.aic), r
                except Exception:
                    continue
        ar_models.append((pid, best_res))
    ar_tr_sec = time.perf_counter() - t0
    _, ar_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tp0 = time.perf_counter()
    for _, r in ar_models:
        if r is not None:
            _ = r.forecast(1)
    ar_pred_ms = (time.perf_counter() - tp0) * 1000.0
    with tempfile.TemporaryDirectory() as td:
        ap = os.path.join(td, "arima_params.joblib")
        joblib.dump([(pid, r.model.order, r.params) if r is not None else (pid, None, None) for pid, r in ar_models], ap)
        ar_kb = os.path.getsize(ap) / 1024.0
    rows.append({
        "model": "arima", "model_type": "Non-ML", "family": "Statistical",
        "full_train_sec": round(ar_tr_sec, 4), "cohort_pred_ms": round(ar_pred_ms, 3),
        "per_sku_pred_ms": round(ar_pred_ms / n_cohort, 5), "peak_mem_mb": round(ar_peak / (1024.0 * 1024.0), 3),
        "artifact_size_kb": round(ar_kb, 2), "min_history_weeks_req": MIN_STAT_TRAIN_OBS,
        "deployment_complexity_score": COMPLEXITY_SCORES["arima"], "clean_reload_verified": "N/A (per-SKU refit)",
        "notes": "Measured single-thread 4-order AIC fit & 1-step forecast across cohort SKUs (<=30); param state size",
    })

    # ---- 4. 8 Re-Tuned ML Models ----
    pre_full = build_preprocessor()
    t_pre0 = time.perf_counter()
    X_tr = pre_full.fit_transform(tr_full[FEATURE_COLS])
    pre_fit_sec = time.perf_counter() - t_pre0
    y_tr = tr_full["y"].to_numpy(dtype=float)

    for m in ML_MODEL_NAMES:
        params = json.loads(str(comp.loc[m, "selected_params_p3d1"]))
        tracemalloc.start()
        t0 = time.perf_counter()
        reg = build_ml_from_params(m, params)
        reg.fit(X_tr, y_tr)
        tr_sec = pre_fit_sec + (time.perf_counter() - t0)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tp0 = time.perf_counter()
        for _ in range(10):
            _ = np.clip(reg.predict(pre_full.transform(ho_w31[FEATURE_COLS])), 0.0, None)
        pred_ms = ((time.perf_counter() - tp0) / 10.0) * 1000.0
        art_kb = float(art_man.loc[m, "bundle_bytes"]) / 1024.0
        rel_ok = "PASS" if bool(art_man.loc[m, "clean_reload_pass_(<=1e-9)"]) else "FAIL"
        rows.append({
            "model": m, "model_type": "ML", "family": MODEL_META_MAP[m]["family"],
            "full_train_sec": round(tr_sec, 4), "cohort_pred_ms": round(pred_ms, 3),
            "per_sku_pred_ms": round(pred_ms / n_cohort, 5), "peak_mem_mb": round(peak_b / (1024.0 * 1024.0), 3),
            "artifact_size_kb": round(art_kb, 2), "min_history_weeks_req": 8,
            "deployment_complexity_score": COMPLEXITY_SCORES[m], "clean_reload_verified": rel_ok,
            "notes": "Measured Phase 3D.1 selected ML hyperparams; bundle .joblib size includes preprocessor",
        })

    order_m = [m["model"] for m in ALL_16_MODELS]
    df_ops = pd.DataFrame(rows)
    df_ops["model"] = pd.Categorical(df_ops["model"], categories=order_m, ordered=True)
    df_ops = df_ops.sort_values("model").reset_index(drop=True)
    df_ops["model"] = df_ops["model"].astype(str)
    df_ops.to_csv(os.path.join(OPS_DIR, "phase3d1_operational_benchmark.csv"), index=False)
    df_ops.to_csv(os.path.join(OUT_DIR, "phase3d1_operational_benchmark.csv"), index=False)
    print(f"[Step 5] Operational benchmark for all 16 models saved in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
