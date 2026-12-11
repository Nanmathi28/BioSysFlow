"""
Phase 3D.1 Step 4 - Clean holdout (weeks 31..38) predictions, leakage perturbation proofs for ALL
16 models, saved model artifacts, and clean-process reload verification.

Holdout = POST-SELECTION DIAGNOSTIC ONLY. Model specifications / hyperparameters are frozen from
CV (weeks <= 30). Nothing in this script feeds back into tuning or selection.

Protocols
- Rolling 1-week-ahead: model state/fit uses weeks <= 30; the forecast for week t uses only observed
  demand from weeks < t (lags / recursive state updates).
- Fixed-origin 8-week: origin = end of week 30; weeks 31..38 forecast recursively from information
  available at week 30 only. Actual holdout demand is never used as a lag or fallback.
- Predictions clipped at >= 0. Warm-up rows (weeks_since_first_sale < 8) excluded from scoring for
  every model (identical evaluation keys).

Proofs (rebuilding the panel from corrupted RAW transactions):
  A. Corrupt every transaction in weeks >= 31  -> all 16 fixed-origin forecasts bit-identical and all
     16 rolling forecasts for week 31 bit-identical.
  B. Corrupt every transaction in weeks >= 35  -> all 16 rolling forecasts for weeks 31..35
     bit-identical (prefix causality of the rolling protocol).

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d1\\step4_holdout_and_artifacts.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3d1_context import ARTIFACT_DIR, HOLDOUT_DIR, META_DIR, OUT_DIR, build_base, wape  # noqa: E402
from prepare_mendeley_ts import FEATURE_COLS, HOLDOUT_START_REL_WEEK, TOTAL_REL_WEEKS, TRAIN_END_REL_WEEK, load_filtered_transactions  # noqa: E402
from train_mendeley_models import MIN_STAT_TRAIN_OBS, _croston_series, _tsb_series, build_preprocessor  # noqa: E402
from run_phase3c_ml_benchmark import build_search_spaces  # noqa: E402
from phase3d_common import ALL_16_MODELS, ML_MODEL_NAMES, compute_naive_denom_upto, compute_safe_metrics  # noqa: E402
from step1_fold_specific_benchmark import _arima_clean, _ets_guarded_clean, attach_fold_labels, run_fixed_origin_8w_ml_clean  # noqa: E402

MODELS = [m["model"] for m in ALL_16_MODELS]


def selected_configs() -> dict[str, tuple[dict, Any]]:
    comp = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_corrected_model_comparison.csv")).set_index("model")
    spaces = build_search_spaces()
    out = {}
    for m in ML_MODEL_NAMES:
        p = str(comp.loc[m, "selected_params_p3d1"])
        match = [pair for pair in spaces[m] if json.dumps(pair[0], sort_keys=True) == p]
        assert len(match) == 1, m
        out[m] = match[0]
    return out


def compute_holdout(base: dict[str, Any], sel: dict[str, tuple[dict, Any]], keep_models: bool = False) -> dict[str, Any]:
    """Faithful re-implementation of step1 holdout logic (lines 898-997) returning row-level output."""
    panel_union, ab30, meta30 = base["panel_union"], base["ab30"], base["fold_metas"][30]
    pb = panel_union[panel_union["product_id"].isin(ab30)].copy()
    ho_mask = (pb["relative_week"] >= HOLDOUT_START_REL_WEEK) & (~pb["is_warmup_row"])
    ho_df = pb.loc[ho_mask].copy()
    roll: dict[str, np.ndarray] = {}
    fix: dict[str, np.ndarray] = {}
    roll["moving_avg_4w"] = np.clip(ho_df["rolling_mean_4"].to_numpy(dtype=float), 0.0, None)
    roll["naive_last_week"] = np.clip(ho_df["lag_1"].to_numpy(dtype=float), 0.0, None)
    roll["seasonal_naive_4w"] = np.clip(ho_df["lag_4"].to_numpy(dtype=float), 0.0, None)

    sers = {k: pd.Series(np.nan, index=pb.index, dtype=float) for k in
            ["ma4_fix", "naive_fix", "snaive_fix", "tsb_fix", "cc_fix", "cs_fix", "tsb_roll", "cc_roll", "cs_roll"]}
    states = {"tsb": {}, "croston_classic": {}, "croston_sba": {}, "ma4_hist": {}, "naive_last": {}}
    for pid, grp in pb.groupby("product_id", sort=False):
        grp = grp.sort_values("relative_week")
        rw = grp["relative_week"].to_numpy(dtype=int)
        y_all = grp["y"].to_numpy(dtype=float)
        idxs = grp.index.to_numpy()
        sers["tsb_roll"].loc[idxs] = _tsb_series(y_all, 0.20, 0.20)
        sers["cc_roll"].loc[idxs] = _croston_series(y_all, 0.30, "classic")
        sers["cs_roll"].loc[idxs] = _croston_series(y_all, 0.15, "sba")
        val_pos = np.where(rw >= HOLDOUT_START_REL_WEEK)[0]
        if len(val_pos) == 0:
            continue
        y_tr = y_all[rw <= TRAIN_END_REL_WEEK]
        hm = y_tr.tolist()
        for pos in val_pos:
            v = float(np.mean(hm[-4:])) if len(hm) >= 4 else (float(np.mean(hm)) if hm else 0.0)
            sers["ma4_fix"].loc[idxs[pos]] = max(0.0, v)
            hm.append(max(0.0, v))
        last_y = max(0.0, float(y_tr[-1])) if len(y_tr) > 0 else 0.0
        for pos in val_pos:
            sers["naive_fix"].loc[idxs[pos]] = last_y
        hsn = y_tr.tolist()
        for pos in val_pos:
            v = max(0.0, float(hsn[-4])) if len(hsn) >= 4 else last_y
            sers["snaive_fix"].loc[idxs[pos]] = v
            hsn.append(v)
        tv = max(0.0, float(_tsb_series(np.append(y_tr, 0.0), 0.20, 0.20)[-1]))
        cv = max(0.0, float(_croston_series(np.append(y_tr, 0.0), 0.30, "classic")[-1]))
        sv = max(0.0, float(_croston_series(np.append(y_tr, 0.0), 0.15, "sba")[-1]))
        for pos in val_pos:
            sers["tsb_fix"].loc[idxs[pos]] = tv
            sers["cc_fix"].loc[idxs[pos]] = cv
            sers["cs_fix"].loc[idxs[pos]] = sv
        states["tsb"][pid] = tv
        states["croston_classic"][pid] = cv
        states["croston_sba"][pid] = sv
        states["ma4_hist"][pid] = y_tr[-4:].tolist()
        states["naive_last"][pid] = last_y

    roll["tsb"] = np.clip(sers["tsb_roll"].loc[ho_mask].to_numpy(dtype=float), 0.0, None)
    roll["croston_classic"] = np.clip(sers["cc_roll"].loc[ho_mask].to_numpy(dtype=float), 0.0, None)
    roll["croston_sba"] = np.clip(sers["cs_roll"].loc[ho_mask].to_numpy(dtype=float), 0.0, None)
    fix["moving_avg_4w"] = sers["ma4_fix"].loc[ho_mask].to_numpy(dtype=float)
    fix["naive_last_week"] = sers["naive_fix"].loc[ho_mask].to_numpy(dtype=float)
    fix["seasonal_naive_4w"] = sers["snaive_fix"].loc[ho_mask].to_numpy(dtype=float)
    fix["tsb"] = sers["tsb_fix"].loc[ho_mask].to_numpy(dtype=float)
    fix["croston_classic"] = sers["cc_fix"].loc[ho_mask].to_numpy(dtype=float)
    fix["croston_sba"] = sers["cs_fix"].loc[ho_mask].to_numpy(dtype=float)

    pb["_ma4_fix"] = sers["ma4_fix"].fillna(pb["rolling_mean_4"])
    groups2 = [(str(pid), grp.sort_values("relative_week")) for pid, grp in pb.groupby("product_id", sort=False)]
    for mname, fn in [("ets_guarded", _ets_guarded_clean), ("arima", _arima_clean)]:
        res = Parallel(n_jobs=4)(
            delayed(fn)(grp["relative_week"].to_numpy(dtype=int), grp["y"].to_numpy(dtype=float),
                        grp["rolling_mean_4"].to_numpy(dtype=float), grp["_ma4_fix"].to_numpy(dtype=float),
                        grp.index.to_numpy(), TRAIN_END_REL_WEEK, HOLDOUT_START_REL_WEEK, TOTAL_REL_WEEKS)
            for _, grp in groups2)
        rser = pd.Series(np.nan, index=pb.index, dtype=float)
        fser = pd.Series(np.nan, index=pb.index, dtype=float)
        for vi, rv, fv in res:
            if len(vi) > 0:
                rser.loc[vi] = rv
                fser.loc[vi] = fv
        roll[mname] = rser.loc[ho_mask].to_numpy(dtype=float)
        fix[mname] = fser.loc[ho_mask].to_numpy(dtype=float)

    lbl = attach_fold_labels(pb, meta30)
    tr30 = lbl[(lbl["relative_week"] <= TRAIN_END_REL_WEEK) & (~lbl["is_warmup_row"])]
    ho30 = lbl.loc[ho_mask]
    pre30 = build_preprocessor()
    X_tr30 = pre30.fit_transform(tr30[FEATURE_COLS])
    y_tr30 = tr30["y"].to_numpy(dtype=float)
    X_ho30 = pre30.transform(ho30[FEATURE_COLS])
    fitted = {}
    for m in ML_MODEL_NAMES:
        _, factory = sel[m]
        reg = factory()
        reg.fit(X_tr30, y_tr30)
        roll[m] = np.clip(reg.predict(X_ho30), 0.0, None)
        fix[m] = run_fixed_origin_8w_ml_clean(pb, meta30, factory)
        if keep_models:
            fitted[m] = reg
    for m in MODELS:
        assert len(roll[m]) == len(ho_df) and len(fix[m]) == len(ho_df) and np.all(np.isfinite(roll[m])) and np.all(np.isfinite(fix[m])), m
    return {"ho_df": ho_df, "roll": roll, "fix": fix, "pb": pb, "pre30": pre30, "fitted": fitted,
            "ho30_features": ho30[FEATURE_COLS].copy(), "tr30_rows": len(tr30), "tr30_skus": int(tr30["product_id"].nunique()), "states": states}


def corrupt_tx(df_tx: pd.DataFrame, from_week: int) -> pd.DataFrame:
    t = df_tx.copy()
    m = t["relative_week"] >= from_week
    t.loc[m, "QTY"] = 999999.0
    t.loc[m, "revenue"] = 999999999.0
    t.loc[m, "HJ"] = 99999.0
    t.loc[m, "HNA"] = 1000.0
    t.loc[m, "cost"] = 1.0
    t.loc[m, "rj_qty"] = 999999.0
    return t


RELOAD_SCRIPT = r'''
import sys, json, joblib, numpy as np, pandas as pd
art_dir, feat_csv, ref_npz, out_json = sys.argv[1:5]
X = pd.read_pickle(feat_csv)
ref = np.load(ref_npz)
res = {}
for m in json.loads(sys.argv[5]):
    b = joblib.load(f"{art_dir}/{m}.joblib")
    p = np.clip(b["model"].predict(b["preprocessor"].transform(X[b["feature_cols"]])), 0.0, None)
    res[m] = float(np.max(np.abs(p - ref[m])))
json.dump(res, open(out_json, "w"))
'''


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")
    sel = selected_configs()
    print("[Step 4] Building clean base & computing holdout (rolling + fixed-origin) for 16 models ...", flush=True)
    base = build_base()
    H = compute_holdout(base, sel, keep_models=True)
    ho_df = H["ho_df"]
    n_rows, n_skus = len(ho_df), ho_df["product_id"].nunique()
    print(f"  Holdout eval population: {n_rows:,} rows, {n_skus} SKUs (cohort = A+B at week-30 cutoff, non-warm-up)", flush=True)

    # ---------------- Perturbation proofs from corrupted RAW transactions ----------------
    proofs = []
    for tag, wk in [("A_corrupt_weeks_ge31", 31), ("B_corrupt_weeks_ge35", 35)]:
        print(f"[Step 4] Perturbation proof {tag} (rebuild panel from corrupted raw transactions) ...", flush=True)
        bp = build_base(corrupt_tx(base["df_tx"], wk))
        assert bp["ab30"] == base["ab30"] and bp["union_ab"] == base["union_ab"]
        Hp = compute_holdout(bp, sel)
        assert Hp["ho_df"].index.equals(ho_df.index)
        rw = ho_df["relative_week"].to_numpy()
        msk_prot = (rw == 31) if wk == 31 else (rw <= 35)
        assert Hp["pb"][Hp["pb"]["relative_week"] <= TRAIN_END_REL_WEEK].equals(
            H["pb"][H["pb"]["relative_week"] <= TRAIN_END_REL_WEEK]
        ), f"Training panel leaked in {tag}!"
        assert Hp["ho30_features"].iloc[msk_prot].equals(
            H["ho30_features"].iloc[msk_prot]
        ), f"Protected holdout features leaked in {tag}!"
        y_changed = int(np.sum(Hp["ho_df"]["y"].to_numpy() != ho_df["y"].to_numpy()))
        for m in MODELS:
            d_fix = float(np.max(np.abs(Hp["fix"][m] - H["fix"][m])))
            d_roll = float(np.max(np.abs(Hp["roll"][m][msk_prot] - H["roll"][m][msk_prot])))
            later = rw > (31 if wk == 31 else 35)
            d_roll_later = float(np.max(np.abs(Hp["roll"][m][later] - H["roll"][m][later]))) if later.any() else np.nan
            proofs.append({"test": tag, "model": m, "corrupted_from_week": wk, "holdout_actual_values_changed": y_changed,
                           "protected_features_bit_exact": True,
                           "fixed_origin_max_abs_diff": d_fix, "fixed_origin_pass": d_fix <= 1e-11,
                           "rolling_protected_weeks": "31" if wk == 31 else "31-35",
                           "rolling_protected_max_abs_diff": d_roll, "rolling_pass": d_roll <= 1e-11,
                           "rolling_later_weeks_max_abs_diff (expected >0, sanity)": d_roll_later})
    df_proofs = pd.DataFrame(proofs)
    df_proofs.to_csv(os.path.join(HOLDOUT_DIR, "phase3d1_holdout_perturbation_proofs.csv"), index=False)
    all_pass = bool(df_proofs["fixed_origin_pass"].all() and df_proofs["rolling_pass"].all())
    print(f"  Perturbation proofs: {'ALL PASS' if all_pass else 'FAILURES PRESENT'} ({len(df_proofs)} model-tests)", flush=True)
    assert all_pass, df_proofs[~(df_proofs["fixed_origin_pass"] & df_proofs["rolling_pass"])]

    # ---------------- Row-level prediction files ----------------
    meta = ho_df[["product_id", "relative_week", "iso_week", "week_start", "first_sale_week", "weeks_since_first_sale", "y"]].copy()
    meta = meta.rename(columns={"product_id": "sku_id", "y": "actual_demand", "iso_week": "calendar_week"})
    meta["n_obs_weeks_at_origin_w30"] = TRAIN_END_REL_WEEK - meta["first_sale_week"] + 1
    meta["late_entry_after_cv_start_w18"] = (meta["first_sale_week"] > 18).astype(int)
    meta["stat_min_obs_met_(>=10wk)"] = (meta["n_obs_weeks_at_origin_w30"] >= MIN_STAT_TRAIN_OBS).astype(int)
    meta["ml_recursive_hist_has_ma4_pseudo_obs"] = ((meta["first_sale_week"] > TRAIN_END_REL_WEEK - 7)).astype(int)
    roll_chunks, fix_chunks = [], []
    for mm in ALL_16_MODELS:
        m = mm["model"]
        for proto, store, chunks in [("rolling_1w", H["roll"], roll_chunks), ("fixed_origin_8w", H["fix"], fix_chunks)]:
            c = meta.copy()
            c["protocol"] = proto
            c["horizon_weeks"] = (c["relative_week"] - TRAIN_END_REL_WEEK) if proto == "fixed_origin_8w" else 1
            c["model_name"], c["model_type"], c["model_family"] = m, mm["type"], mm["family"]
            c["predicted_demand"] = store[m]
            c["signed_error"] = c["predicted_demand"] - c["actual_demand"]
            c["absolute_error"] = c["signed_error"].abs()
            chunks.append(c)
    df_roll = pd.concat(roll_chunks, ignore_index=True)
    df_fix = pd.concat(fix_chunks, ignore_index=True)
    df_roll.to_csv(os.path.join(HOLDOUT_DIR, "phase3d1_holdout_rolling_1w_predictions.csv"), index=False)
    df_fix.to_csv(os.path.join(HOLDOUT_DIR, "phase3d1_holdout_fixed_origin_8w_predictions.csv"), index=False)

    # ---------------- Metrics ----------------
    y = ho_df["y"].to_numpy(dtype=float)
    mase30, _ = compute_naive_denom_upto(H["pb"], 30)
    prior = pd.read_csv(os.path.join(OUT_DIR, "phase3d1_holdout_diagnostic.csv")).set_index("model")
    mrows, hrows, wrows = [], [], []
    for mm in ALL_16_MODELS:
        m = mm["model"]
        r = compute_safe_metrics(y, H["roll"][m], mase_denom=mase30)
        f = compute_safe_metrics(y, H["fix"][m], mase_denom=mase30)
        mrows.append({"model": m, "model_type": mm["type"], "family": mm["family"], "n_obs": n_rows, "n_skus": n_skus,
                      "roll_1w_WAPE": r["WAPE"], "roll_1w_MAE": r["MAE"], "roll_1w_RMSE": r["RMSE"], "roll_1w_MASE_w30denom": r["MASE"], "roll_1w_Pct_Bias": r["Pct_Bias"],
                      "fix_8w_WAPE": f["WAPE"], "fix_8w_MAE": f["MAE"], "fix_8w_RMSE": f["RMSE"], "fix_8w_MASE_w30denom": f["MASE"], "fix_8w_Pct_Bias": f["Pct_Bias"],
                      "horizon_degradation_pp": f["WAPE"] - r["WAPE"],
                      "repro_vs_task921_roll_abs_diff": abs(r["WAPE"] - float(prior.loc[m, "roll_1w_WAPE"])),
                      "repro_vs_task921_fix_abs_diff": abs(f["WAPE"] - float(prior.loc[m, "fix_8w_WAPE"])),
                      "evidence_status": "POST-SELECTION DIAGNOSTIC ONLY - not used for tuning or model selection"})
        for h in range(1, 9):
            msk = ho_df["relative_week"].to_numpy() == TRAIN_END_REL_WEEK + h
            hrows.append({"model": m, "horizon_weeks": h, "relative_week": TRAIN_END_REL_WEEK + h, "n_obs": int(msk.sum()),
                          "fixed_origin_WAPE": wape(y[msk], H["fix"][m][msk]), "rolling_1w_WAPE": wape(y[msk], H["roll"][m][msk]),
                          "fixed_origin_Pct_Bias": 100.0 * (H["fix"][m][msk].sum() - y[msk].sum()) / y[msk].sum()})
    df_m = pd.DataFrame(mrows).sort_values("roll_1w_WAPE").reset_index(drop=True)
    df_m.to_csv(os.path.join(HOLDOUT_DIR, "phase3d1_holdout_metrics.csv"), index=False)
    pd.DataFrame(hrows).to_csv(os.path.join(HOLDOUT_DIR, "phase3d1_holdout_horizon_metrics.csv"), index=False)

    # ---------------- Saved artifacts + clean-process reload ----------------
    import sklearn, xgboost
    ref = {}
    art_rows = []
    for m in ML_MODEL_NAMES:
        bundle = {"model_name": m, "params": sel[m][0], "preprocessor": H["pre30"], "model": H["fitted"][m], "feature_cols": FEATURE_COLS,
                  "training_window": "relative_week <= 30, non-warm-up rows, A+B cohort at week-30 cutoff",
                  "n_train_rows": H["tr30_rows"], "n_train_skus": H["tr30_skus"], "random_seed": 42,
                  "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numpy": np.__version__},
                  "created_at": started, "status": "RESEARCH ARTIFACT - not integrated into the application"}
        p = os.path.join(ARTIFACT_DIR, f"{m}.joblib")
        joblib.dump(bundle, p)
        mp = os.path.join(ARTIFACT_DIR, "_size_probe_model_only.joblib")
        joblib.dump(H["fitted"][m], mp)
        model_only = os.path.getsize(mp)
        os.remove(mp)
        ref[m] = H["roll"][m]
        art_rows.append({"model": m, "artifact_file": f"model_artifacts/{m}.joblib", "bundle_bytes": os.path.getsize(p), "model_only_bytes": model_only})
    pp = os.path.join(ARTIFACT_DIR, "_size_probe_pre.joblib")
    joblib.dump(H["pre30"], pp)
    pre_bytes = os.path.getsize(pp)
    os.remove(pp)
    # Non-ML forecasting state needed to issue the next forecasts from the week-30 origin
    st = H["states"]
    sids = sorted(st["tsb"].keys())
    np.savez(os.path.join(ARTIFACT_DIR, "tsb_state.npz"), sku=np.array(sids), forecast=np.array([st["tsb"][s] for s in sids]), alpha=0.20, beta=0.20)
    np.savez(os.path.join(ARTIFACT_DIR, "croston_classic_state.npz"), sku=np.array(sids), forecast=np.array([st["croston_classic"][s] for s in sids]), alpha=0.30)
    np.savez(os.path.join(ARTIFACT_DIR, "croston_sba_state.npz"), sku=np.array(sids), forecast=np.array([st["croston_sba"][s] for s in sids]), alpha=0.15)
    ma4 = np.full((len(sids), 4), np.nan)
    for i, s in enumerate(sids):
        h = st["ma4_hist"][s]
        ma4[i, 4 - len(h):] = h
    np.savez(os.path.join(ARTIFACT_DIR, "moving_avg_4w_state.npz"), sku=np.array(sids), last4=ma4)
    np.savez(os.path.join(ARTIFACT_DIR, "naive_last_week_state.npz"), sku=np.array(sids), last=np.array([st["naive_last"][s] for s in sids]))
    np.savez(os.path.join(ARTIFACT_DIR, "seasonal_naive_4w_state.npz"), sku=np.array(sids), last4=ma4)
    for m in ["tsb", "croston_classic", "croston_sba", "moving_avg_4w", "naive_last_week", "seasonal_naive_4w"]:
        art_rows.append({"model": m, "artifact_file": f"model_artifacts/{m}_state.npz", "bundle_bytes": os.path.getsize(os.path.join(ARTIFACT_DIR, f"{m}_state.npz")), "model_only_bytes": np.nan})
    # Reload check of non-ML state: forecast from state must equal fixed-origin week-31 forecast
    w31 = ho_df["relative_week"].to_numpy() == 31
    sk31 = ho_df.loc[w31, "product_id"].astype(str).to_numpy()
    nonml_reload = {}
    for m in ["tsb", "croston_classic", "croston_sba"]:
        z = np.load(os.path.join(ARTIFACT_DIR, f"{m}_state.npz"))
        mp_ = dict(zip(z["sku"].tolist(), z["forecast"].tolist()))
        nonml_reload[m] = float(np.max(np.abs(np.array([mp_[s] for s in sk31]) - H["fix"][m][w31])))
    z = np.load(os.path.join(ARTIFACT_DIR, "moving_avg_4w_state.npz"))
    mp_ = {s: float(np.nanmean(r)) for s, r in zip(z["sku"].tolist(), z["last4"])}
    nonml_reload["moving_avg_4w"] = float(np.max(np.abs(np.maximum(0, np.array([mp_[s] for s in sk31])) - H["fix"]["moving_avg_4w"][w31])))

    feat_p = os.path.join(META_DIR, "holdout_rolling_features_w31_38.pkl")
    H["ho30_features"].to_pickle(feat_p)
    ref_p = os.path.join(META_DIR, "holdout_rolling_reference_preds.npz")
    np.savez(ref_p, **ref)
    scr_p = os.path.join(META_DIR, "_clean_reload_check.py")
    with open(scr_p, "w", encoding="utf-8") as f:
        f.write(RELOAD_SCRIPT)
    out_j = os.path.join(META_DIR, "clean_reload_result.json")
    rc = subprocess.run([sys.executable, "-I", scr_p, ARTIFACT_DIR, feat_p, ref_p, out_j, json.dumps(ML_MODEL_NAMES)], capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    rel = json.load(open(out_j))
    for r in art_rows:
        m = r["model"]
        if m in rel:
            r["clean_process_reload_max_abs_diff"] = rel[m]
            r["clean_reload_pass_(<=1e-9)"] = rel[m] <= 1e-9
            r["preprocessor_bytes_included"] = pre_bytes
        elif m in nonml_reload:
            r["clean_process_reload_max_abs_diff"] = nonml_reload[m]
            r["clean_reload_pass_(<=1e-9)"] = nonml_reload[m] <= 1e-9
    pd.DataFrame(art_rows).to_csv(os.path.join(ARTIFACT_DIR, "phase3d1_artifact_manifest.csv"), index=False)
    print(f"  Clean-process reload max diffs: {rel}", flush=True)
    print(f"  Non-ML state reload diffs: {nonml_reload}", flush=True)

    with open(os.path.join(META_DIR, "step4_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"started": started, "runtime_sec": time.perf_counter() - t0, "n_rows": n_rows, "n_skus": int(n_skus),
                   "mase_denom_w30": mase30, "perturbation_all_pass": all_pass, "train30_rows": H["tr30_rows"], "train30_skus": H["tr30_skus"],
                   "n_late_entry_rows": int(meta["late_entry_after_cv_start_w18"].sum()),
                   "n_rows_stat_min_obs_not_met": int((meta["stat_min_obs_met_(>=10wk)"] == 0).sum())}, f, indent=2)
    print(f"[Step 4] Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
