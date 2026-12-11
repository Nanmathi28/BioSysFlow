"""
Phase 3D.1 Step 3 - Resumable, checkpointed audit of the full 148-configuration ML search.

Why this exists (resume session): task-874 completed the 148-config search but persisted only the
per-family best result to the console, and step1 was edited (20:36) after the CV CSVs were written
(20:32). This script re-executes the *identical* search space on the *identical* strict fold-specific
CV folds with a per-configuration checkpoint so that:
  - every one of the 148 configurations has a persisted fold-level record (training log);
  - selected hyperparameters are re-derived and compared with the saved selections;
  - the selected configurations' out-of-fold predictions are compared row-by-row with
    phase3d1_corrected_prediction_results.csv (reproducibility proof);
  - an interruption resumes from the last completed configuration (no repeated work).

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d1\\step3_grid_audit.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3d1_context import ML_BENCH_DIR, OUT_DIR, build_cv_context, wape  # noqa: E402
from run_phase3c_ml_benchmark import build_search_spaces  # noqa: E402
from phase3d_common import ML_MODEL_NAMES  # noqa: E402

CKPT = os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_all_148_configs.csv")
LOG = os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_training_log.txt")


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_config(factory, ctx) -> tuple[pd.Series, list[dict], float]:
    pu = ctx["panel_union"]
    ser = pd.Series(np.nan, index=pu.index, dtype=float)
    frows = []
    t0 = time.perf_counter()
    for fc in ctx["fold_cache"]:
        tf = time.perf_counter()
        reg = factory()
        reg.fit(fc["X_tr"], fc["y_tr"])
        p = np.clip(reg.predict(fc["X_va"]), 0.0, None)
        ser.loc[fc["va_index"]] = p
        y = fc["va_y"]
        frows.append({"fold": fc["fold"], "wape": wape(y, p), "mae": float(np.mean(np.abs(p - y))),
                      "fit_predict_sec": time.perf_counter() - tf, "n_val": len(y)})
    return ser, frows, time.perf_counter() - t0


def main() -> None:
    log("Step 3 grid audit start. Building strict fold-specific CV context ...")
    ctx = build_cv_context()
    cv_index, y_cv = ctx["cv_index"], ctx["y_cv"]
    log(f"CV panel: {len(cv_index):,} rows, {ctx['cv_df']['product_id'].nunique()} SKUs; folds: "
        + ", ".join(f"F{fc['fold']} train<= {fc['train_max_week']} ({fc['n_train_rows']} rows) val {fc['va_min_week']}-{fc['va_max_week']} ({len(fc['va_y'])} rows)" for fc in ctx["fold_cache"]))
    spaces = build_search_spaces()
    n_total = sum(len(spaces[m]) for m in ML_MODEL_NAMES)
    assert n_total == 148, f"Search space size changed: {n_total}"

    done = pd.read_csv(CKPT) if os.path.isfile(CKPT) else pd.DataFrame()
    done_keys = set(zip(done["model"], done["config_idx"])) if len(done) else set()
    log(f"Checkpoint: {len(done_keys)}/148 configurations already complete; resuming remaining.")

    for m in ML_MODEL_NAMES:
        for ci, (cfg, factory) in enumerate(spaces[m]):
            if (m, ci) in done_keys:
                continue
            ser, frows, sec = run_config(factory, ctx)
            p = ser.loc[cv_index].to_numpy(dtype=float)
            assert np.all(np.isfinite(p))
            row = {"model": m, "config_idx": ci, "params_json": json.dumps(cfg, sort_keys=True),
                   "pooled_cv_wape": wape(y_cv, p), "pooled_cv_mae": float(np.mean(np.abs(p - y_cv))),
                   "pooled_pct_bias": 100.0 * (p.sum() - y_cv.sum()) / y_cv.sum(), "total_sec": round(sec, 3),
                   "completed_at": datetime.now().isoformat(timespec="seconds")}
            for fr in frows:
                row[f"fold{fr['fold']}_wape"] = fr["wape"]
                row[f"fold{fr['fold']}_mae"] = fr["mae"]
                row[f"fold{fr['fold']}_sec"] = round(fr["fit_predict_sec"], 3)
            pd.DataFrame([row]).to_csv(CKPT, mode="a", header=not os.path.isfile(CKPT), index=False)
            log(f"{m:24s} cfg {ci:2d}/{len(spaces[m]) - 1}: WAPE={row['pooled_cv_wape']:.4f}% ({sec:.1f}s) {row['params_json']}")

    grid = pd.read_csv(CKPT)
    assert len(grid) == 148 and grid.duplicated(["model", "config_idx"]).sum() == 0
    grid["rank_within_model"] = grid.groupby("model")["pooled_cv_wape"].rank(method="first").astype(int)
    grid.sort_values(["model", "config_idx"]).to_csv(CKPT, index=False)

    # ---- Selection + reproduction checks vs saved outputs ----
    saved_comp = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_corrected_model_comparison.csv")).set_index("model")
    saved_pred = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_corrected_prediction_results.csv"),
                             dtype={"sku_id": str, "model_name": str}, usecols=["sku_id", "relative_week", "fold", "model_name", "predicted_demand", "actual_demand"])
    cv_df = ctx["cv_df"]
    keys = pd.DataFrame({"sku_id": cv_df["product_id"].astype(str).to_numpy(), "relative_week": cv_df["relative_week"].to_numpy(dtype=int),
                         "fold": cv_df["fold"].to_numpy(dtype=int), "actual_demand": y_cv})
    best_rows, fold_rows, chk_rows, oof_chunks = [], [], [], []
    for m in ML_MODEL_NAMES:
        g = grid[grid["model"] == m]
        # Deterministic selection rule identical to step1: first strictly-lowest WAPE in search order
        b = g.sort_values(["pooled_cv_wape", "config_idx"]).iloc[0]
        cfg, factory = spaces[m][int(b["config_idx"])]
        ser, frows, sec = run_config(factory, ctx)
        p = ser.loc[cv_index].to_numpy(dtype=float)
        refit_w = wape(y_cv, p)
        sp = saved_pred[saved_pred["model_name"] == m].merge(keys, on=["sku_id", "relative_week"], suffixes=("_saved", ""))
        assert len(sp) == len(keys), f"Key mismatch for {m}: {len(sp)} vs {len(keys)}"
        sp = keys.merge(sp[["sku_id", "relative_week", "predicted_demand", "fold_saved", "actual_demand_saved"]], on=["sku_id", "relative_week"])
        max_diff = float(np.max(np.abs(sp["predicted_demand"].to_numpy() - p)))
        chk_rows.append({
            "model": m, "n_configs": len(g), "selected_config_idx": int(b["config_idx"]), "selected_params": b["params_json"],
            "saved_params_step1": saved_comp.loc[m, "selected_params_p3d1"], "params_match": b["params_json"] == saved_comp.loc[m, "selected_params_p3d1"],
            "grid_ckpt_wape": float(b["pooled_cv_wape"]), "refit_wape": refit_w, "saved_wape": float(saved_comp.loc[m, "WAPE"]),
            "refit_vs_ckpt_abs_diff": abs(refit_w - float(b["pooled_cv_wape"])), "refit_vs_saved_wape_abs_diff": abs(refit_w - float(saved_comp.loc[m, "WAPE"])),
            "max_abs_pred_diff_vs_saved_csv": max_diff, "fold_keys_match": bool((sp["fold"] == sp["fold_saved"]).all()),
            "actuals_match": bool(np.allclose(sp["actual_demand"], sp["actual_demand_saved"])),
            "second_best_wape": float(g.sort_values("pooled_cv_wape").iloc[1]["pooled_cv_wape"]) if len(g) > 1 else np.nan,
        })
        best_rows.append({"model": m, "config_idx": int(b["config_idx"]), "params_json": b["params_json"], "pooled_cv_wape": refit_w,
                          "n_configs_searched": len(g), "random_seed": 42, "selection_rule": "min pooled WAPE over 4 strict folds (5,876 rows); ties -> earliest config"})
        for fr in frows:
            msk = keys["fold"].to_numpy() == fr["fold"]
            yy, pp = y_cv[msk], p[msk]
            fold_rows.append({"model": m, "fold": fr["fold"], "n_obs": int(msk.sum()), "n_skus": int(keys.loc[msk, "sku_id"].nunique()),
                              "WAPE": wape(yy, pp), "MAE": float(np.mean(np.abs(pp - yy))), "RMSE": float(np.sqrt(np.mean((pp - yy) ** 2))),
                              "Pct_Bias": 100.0 * (pp.sum() - yy.sum()) / yy.sum(), "fit_predict_sec": round(fr["fit_predict_sec"], 3)})
        ch = keys.copy()
        ch["model_name"] = m
        ch["predicted_demand"] = p
        oof_chunks.append(ch)
        log(f"Reproduction {m}: params_match={chk_rows[-1]['params_match']} refit WAPE={refit_w:.4f} saved={float(saved_comp.loc[m, 'WAPE']):.4f} max|dpred|={max_diff:.3e}")

    pd.DataFrame(best_rows).to_csv(os.path.join(ML_BENCH_DIR, "phase3d1_ml_best_hyperparameters.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(ML_BENCH_DIR, "phase3d1_ml_fold_metrics.csv"), index=False)
    pd.concat(oof_chunks, ignore_index=True).to_csv(os.path.join(ML_BENCH_DIR, "phase3d1_ml_oof_predictions_selected.csv"), index=False)
    df_chk = pd.DataFrame(chk_rows)
    df_chk.to_csv(os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_reproduction_check.csv"), index=False)
    ok = bool(df_chk["params_match"].all() and (df_chk["max_abs_pred_diff_vs_saved_csv"] < 1e-6).all() and (df_chk["refit_vs_ckpt_abs_diff"] < 1e-9).all())
    log(f"Grid audit complete: 148/148 configs; reproduction status = {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
