"""
Stage 1 production TSB forecasting parity & unit tests.

Verifies:
  1. Bit-level / <= 1e-9 parity against saved Phase 3D.1 research predictions
     (CV 5,876 rows, Holdout rolling 1w 4,133 rows, Holdout fixed-origin 8w 4,133 rows,
     and origin week-30 state artifact `tsb_state.npz`).
  2. Mutually exclusive fallback ladder (0 -> NULL, 1-3 -> short_history_mean,
     4-7 -> moving_avg_4w, >=8 -> tsb, plus runtime stability guard).
  3. Zero-demand, intermittent demand, new medicine, negative/NaN/Inf rejection,
     incomplete-week exclusion, non-negative clipping, and deterministic repeatability.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

APP_ML_DIR = os.path.join(BACKEND_DIR, "app", "ml")
PHASE3D1_DIR = os.path.join(APP_ML_DIR, "phase3d1")
for _p in (APP_ML_DIR, PHASE3D1_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.ml.production import (  # noqa: E402
    DEFAULT_TSB_CONFIG,
    FallbackReason,
    FallbackTier,
    ForecastStatus,
    HorizonTier,
    SalesTransactionRecord,
    aggregate_weekly_sales,
    fit_tsb_state,
    forecast_batch,
    forecast_medicine,
    iso_week_monday,
    latest_completed_week_start,
    predict_from_state,
    run_tsb_series,
    update_tsb_state,
)

P3D1_DIR = os.path.join(BACKEND_DIR, "reports", "phase3d1_validation")


class TestTSBUnitAndFallbackPolicy(unittest.TestCase):
    ORIGIN = date(2026, 11, 30)  # ISO Monday (week ends Sunday 2026-12-06)

    def test_zero_demand_and_trailing_decay(self) -> None:
        zeros = run_tsb_series([0.0, 0.0, 0.0, 0.0], alpha=0.20, beta=0.20)
        np.testing.assert_array_equal(zeros, np.zeros(4))
        st_zero = fit_tsb_state([0.0, 0.0, 0.0], alpha=0.20, beta=0.20)
        self.assertFalse(st_zero.initialized)
        self.assertEqual(predict_from_state(st_zero, horizon_weeks=3), [0.0, 0.0, 0.0])

        # Trailing zero weeks decay p_t by (1 - beta)^k while preserving z_t
        series = [10.0, 0.0, 0.0, 0.0, 0.0]
        st = fit_tsb_state(series, alpha=0.20, beta=0.20)
        self.assertTrue(st.initialized)
        self.assertAlmostEqual(st.level_z, 10.0, places=12)
        self.assertAlmostEqual(st.prob_p, 0.80 ** 4, places=12)
        self.assertAlmostEqual(predict_from_state(st, 1)[0], 10.0 * (0.80 ** 4), places=12)

    def test_intermittent_demand_and_incremental_equivalence(self) -> None:
        series = [0.0, 12.0, 0.0, 0.0, 8.0, 0.0, 15.0, 0.0, 0.0, 5.0]
        rolling = run_tsb_series(series, alpha=0.20, beta=0.20)
        st = fit_tsb_state(series[:-1], alpha=0.20, beta=0.20)
        self.assertAlmostEqual(predict_from_state(st, 1)[0], float(rolling[-1]), places=12)

        st_full = fit_tsb_state(series, alpha=0.20, beta=0.20)
        st_inc = update_tsb_state(st, series[-1], alpha=0.20, beta=0.20)
        self.assertAlmostEqual(st_full.level_z, st_inc.level_z, places=12)
        self.assertAlmostEqual(st_full.prob_p, st_inc.prob_p, places=12)
        self.assertEqual(st_full.observed_span_weeks, st_inc.observed_span_weeks)
        self.assertEqual(st_full.positive_weeks, st_inc.positive_weeks)

    def test_new_medicine_returns_null_never_zero(self) -> None:
        res = forecast_medicine(101, [], self.ORIGIN, max_horizon_weeks=4)
        self.assertIsNone(res.predicted_demand_1w)
        self.assertEqual(res.model_used, "none")
        self.assertEqual(res.fallback_tier, FallbackTier.NULL_INSUFFICIENT)
        self.assertEqual(res.fallback_reason, FallbackReason.NO_COMPLETE_SALES_HISTORY)
        self.assertEqual(res.forecast_status, ForecastStatus.INSUFFICIENT_HISTORY)
        self.assertEqual(res.observed_span_weeks, 0)
        self.assertTrue(all(h.predicted_demand is None for h in res.horizons))

    def test_mutually_exclusive_fallback_ladder(self) -> None:
        # 1-3 weeks -> short_history_mean
        r2 = forecast_medicine(1, [10.0, 20.0], self.ORIGIN, max_horizon_weeks=2)
        self.assertEqual(r2.model_used, "short_history_mean")
        self.assertEqual(r2.fallback_tier, FallbackTier.SHORT_HISTORY_MEAN)
        self.assertEqual(r2.forecast_status, ForecastStatus.LOW_CONFIDENCE)
        self.assertAlmostEqual(r2.predicted_demand_1w or 0.0, 15.0, places=12)

        # 4-7 weeks -> moving_avg_4w
        r5 = forecast_medicine(2, [100.0, 10.0, 20.0, 30.0, 40.0], self.ORIGIN, max_horizon_weeks=2)
        self.assertEqual(r5.model_used, "moving_avg_4w")
        self.assertEqual(r5.fallback_tier, FallbackTier.MA4_SHORT_HISTORY)
        self.assertEqual(r5.forecast_status, ForecastStatus.LOW_CONFIDENCE)
        self.assertAlmostEqual(r5.predicted_demand_1w or 0.0, 25.0, places=12)

        # >= 8 weeks -> Primary TSB
        r8 = forecast_medicine(3, [10.0, 0.0, 12.0, 8.0, 0.0, 10.0, 6.0, 14.0], self.ORIGIN, max_horizon_weeks=8)
        self.assertEqual(r8.model_used, "tsb")
        self.assertEqual(r8.fallback_tier, FallbackTier.PRIMARY_TSB)
        self.assertEqual(r8.forecast_status, ForecastStatus.OK)
        self.assertEqual(r8.horizons[0].horizon_tier, HorizonTier.PRIMARY_OPERATIONAL_1W)
        self.assertEqual(r8.horizons[1].horizon_tier, HorizonTier.PLANNING_MULTIWEEK)
        self.assertEqual(len(r8.horizons), 8)
        self.assertGreaterEqual(r8.predicted_demand_1w or -1.0, 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_tsb_series([10.0, -1.0])
        with self.assertRaises(ValueError):
            run_tsb_series([10.0, float("nan")])
        with self.assertRaises(ValueError):
            run_tsb_series([10.0, float("inf")])
        with self.assertRaises(ValueError):
            run_tsb_series([10.0], alpha=0.0, beta=0.20)
        with self.assertRaises(ValueError):
            forecast_medicine(1, [10.0], date(2026, 12, 1))  # Tuesday, not ISO Monday
        with self.assertRaises(ValueError):
            forecast_medicine(1, [10.0], self.ORIGIN, max_horizon_weeks=9)

    def test_aggregation_isolation_and_determinism(self) -> None:
        # Origin Monday = 2026-11-30 (cutoff Sunday 2026-12-06)
        txs = [
            SalesTransactionRecord(medicine_id=10, sale_date=date(2026, 10, 5), quantity_sold=12.0, transaction_type="sale_standard"),
            SalesTransactionRecord(medicine_id=10, sale_date=date(2026, 10, 12), quantity_sold=8.0, transaction_type="sale_standard"),
            # Cancelled/return must be ignored
            SalesTransactionRecord(medicine_id=10, sale_date=date(2026, 10, 12), quantity_sold=99.0, transaction_type="return_void"),
            # Incomplete future week (2026-12-07) must be ignored
            SalesTransactionRecord(medicine_id=10, sale_date=date(2026, 12, 7), quantity_sold=999.0, transaction_type="sale_standard"),
        ]
        agg = aggregate_weekly_sales(txs, self.ORIGIN)
        self.assertEqual(len(agg[10]), 9)  # Oct 5 .. Nov 30 inclusive = 9 weeks
        self.assertEqual(agg[10][0], 12.0)
        self.assertEqual(agg[10][1], 8.0)
        self.assertEqual(float(np.sum(agg[10][2:])), 0.0)

        fixed_ts = datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc)
        b1 = forecast_batch([10, 20], txs, self.ORIGIN, max_horizon_weeks=4, generated_at=fixed_ts)
        b2 = forecast_batch([20, 10], txs, self.ORIGIN, max_horizon_weeks=4, generated_at=fixed_ts)
        self.assertEqual(b1, b2)
        self.assertIsNone(b1[1].predicted_demand_1w)  # medicine_id=20 has 0 history
        self.assertEqual(iso_week_monday(date(2026, 12, 6)), date(2026, 11, 30))
        self.assertEqual(latest_completed_week_start(date(2026, 12, 7)), date(2026, 11, 30))


class TestPhase3D1ResearchParity(unittest.TestCase):
    """Exact parity checks against saved Phase 3D.1 research outputs (tolerance <= 1e-9)."""

    @classmethod
    def setUpClass(cls) -> None:
        from prepare_mendeley_ts import load_filtered_transactions  # noqa: E402
        from step1_fold_specific_benchmark import (  # noqa: E402
            build_clean_union_panel,
            compute_abc_xyz_at_cutoff,
        )

        cls.df_tx, cls.pr, _, cls.weeks = load_filtered_transactions()
        fold_metas = {c: compute_abc_xyz_at_cutoff(cls.df_tx, cls.pr, c) for c in (18, 21, 24, 27, 30)}
        union_ab: set[str] = set()
        for mdf in fold_metas.values():
            union_ab |= set(mdf.loc[mdf["in_ab_fold"], "product_id"])
        cls.ab30 = set(fold_metas[30].loc[fold_metas[30]["in_ab_fold"], "product_id"])
        cls.panel_union = build_clean_union_panel(cls.df_tx, cls.pr, cls.weeks, union_ab)

    def test_phase3d1_cv_rolling_1w_parity(self) -> None:
        ref = pd.read_csv(
            os.path.join(P3D1_DIR, "phase3d1_corrected_prediction_results.csv"),
            dtype={"sku_id": str, "model_name": str},
            usecols=["sku_id", "relative_week", "model_name", "actual_demand", "predicted_demand"],
        )
        ref_tsb = ref[ref["model_name"] == "tsb"].copy()
        self.assertEqual(len(ref_tsb), 5876)

        eval_skus = set(ref_tsb["sku_id"].unique())
        sub = self.panel_union[self.panel_union["product_id"].isin(eval_skus)]
        pred_chunks = []
        for pid, grp in sub.groupby("product_id", sort=False):
            g = grp.sort_values("relative_week")
            p = run_tsb_series(
                g["y"].to_numpy(dtype=float),
                alpha=DEFAULT_TSB_CONFIG.alpha,
                beta=DEFAULT_TSB_CONFIG.beta,
                clip_lower=DEFAULT_TSB_CONFIG.clip_lower,
            )
            pred_chunks.append(
                pd.DataFrame({
                    "sku_id": str(pid),
                    "relative_week": g["relative_week"].to_numpy(dtype=int),
                    "prod_pred": p,
                })
            )
        prod_df = pd.concat(pred_chunks, ignore_index=True)
        merged = ref_tsb.merge(prod_df, on=["sku_id", "relative_week"], how="inner")
        self.assertEqual(len(merged), 5876)
        max_diff = float(np.max(np.abs(merged["prod_pred"].to_numpy() - merged["predicted_demand"].to_numpy())))
        self.assertLessEqual(max_diff, 1e-9, f"CV rolling 1w max_abs_diff={max_diff}")

        wape_pct = 100.0 * float(np.sum(np.abs(merged["prod_pred"] - merged["actual_demand"]))) / float(np.sum(merged["actual_demand"]))
        self.assertAlmostEqual(wape_pct, 33.96231062553768, places=9)

    def test_phase3d1_holdout_rolling_1w_parity(self) -> None:
        ref = pd.read_csv(
            os.path.join(P3D1_DIR, "holdout", "phase3d1_holdout_rolling_1w_predictions.csv"),
            dtype={"sku_id": str, "model_name": str},
            usecols=["sku_id", "relative_week", "model_name", "actual_demand", "predicted_demand"],
        )
        ref_tsb = ref[ref["model_name"] == "tsb"].copy()
        self.assertEqual(len(ref_tsb), 4133)

        sub = self.panel_union[self.panel_union["product_id"].isin(self.ab30)]
        pred_chunks = []
        for pid, grp in sub.groupby("product_id", sort=False):
            g = grp.sort_values("relative_week")
            p = run_tsb_series(
                g["y"].to_numpy(dtype=float),
                alpha=DEFAULT_TSB_CONFIG.alpha,
                beta=DEFAULT_TSB_CONFIG.beta,
                clip_lower=DEFAULT_TSB_CONFIG.clip_lower,
            )
            pred_chunks.append(
                pd.DataFrame({
                    "sku_id": str(pid),
                    "relative_week": g["relative_week"].to_numpy(dtype=int),
                    "prod_pred": p,
                })
            )
        merged = ref_tsb.merge(pd.concat(pred_chunks, ignore_index=True), on=["sku_id", "relative_week"], how="inner")
        self.assertEqual(len(merged), 4133)
        max_diff = float(np.max(np.abs(merged["prod_pred"].to_numpy() - merged["predicted_demand"].to_numpy())))
        self.assertLessEqual(max_diff, 1e-9, f"Holdout rolling 1w max_abs_diff={max_diff}")

    def test_phase3d1_holdout_fixed_origin_8w_and_service_parity(self) -> None:
        # 1. Exact state & 8-week fixed-origin parity against tsb_state.npz + fixed_origin_8w CSV
        npz = np.load(os.path.join(P3D1_DIR, "model_artifacts", "tsb_state.npz"))
        npz_map = dict(zip(npz["sku"].tolist(), npz["forecast"].tolist()))

        ref_fix = pd.read_csv(
            os.path.join(P3D1_DIR, "holdout", "phase3d1_holdout_fixed_origin_8w_predictions.csv"),
            dtype={"sku_id": str, "model_name": str},
            usecols=["sku_id", "relative_week", "model_name", "actual_demand", "predicted_demand"],
        )
        ref_tsb = ref_fix[ref_fix["model_name"] == "tsb"].copy()
        self.assertEqual(len(ref_tsb), 4133)

        sub = self.panel_union[self.panel_union["product_id"].isin(self.ab30)]
        state_preds: dict[str, float] = {}
        for pid, grp in sub.groupby("product_id", sort=False):
            g = grp[grp["relative_week"] <= 30].sort_values("relative_week")
            st = fit_tsb_state(g["y"].to_numpy(dtype=float), alpha=0.20, beta=0.20)
            state_preds[str(pid)] = predict_from_state(st, horizon_weeks=1, clip_lower=0.0)[0]

        npz_diffs = [abs(state_preds[s] - float(npz_map[s])) for s in npz_map]
        self.assertLessEqual(max(npz_diffs), 1e-9)

        ref_tsb["prod_pred"] = ref_tsb["sku_id"].map(state_preds)
        max_fix_diff = float(np.max(np.abs(ref_tsb["prod_pred"].to_numpy() - ref_tsb["predicted_demand"].to_numpy())))
        self.assertLessEqual(max_fix_diff, 1e-9)
        wape_8w = 100.0 * float(np.sum(np.abs(ref_tsb["prod_pred"] - ref_tsb["actual_demand"]))) / float(np.sum(ref_tsb["actual_demand"]))
        self.assertAlmostEqual(wape_8w, 38.0509, places=4)

        # 2. End-to-end production forecast_batch parity on raw transactions (<= week 30, origin = 2015-10-26)
        ab30_sorted = sorted(self.ab30)
        sku_to_id = {sku: idx + 1 for idx, sku in enumerate(ab30_sorted)}
        id_to_sku = {idx + 1: sku for idx, sku in enumerate(ab30_sorted)}

        tx_sub = self.df_tx[(self.df_tx["KD_OBAT"].isin(self.ab30)) & (self.df_tx["relative_week"] <= 30)]
        tx_records = [
            SalesTransactionRecord(
                medicine_id=sku_to_id[str(kd)],
                sale_date=pd.Timestamp(tgl).date(),
                quantity_sold=float(qty),
                transaction_type="sale_standard",
            )
            for kd, tgl, qty in zip(tx_sub["KD_OBAT"], tx_sub["TGL"], tx_sub["QTY"])
        ]
        origin_w30 = date(2015, 10, 26)
        batch_results = forecast_batch(
            medicine_ids=list(sku_to_id.values()),
            transactions=tx_records,
            origin_week_start=origin_w30,
            max_horizon_weeks=8,
        )
        res_by_sku = {id_to_sku[r.medicine_id]: r for r in batch_results}

        # Every SKU with >= 8 complete weeks at week 30 must match tsb_state.npz <= 1e-9
        ge8_diffs = []
        lt8_count = 0
        for sku, r in res_by_sku.items():
            if r.observed_span_weeks >= 8:
                self.assertEqual(r.fallback_tier, FallbackTier.PRIMARY_TSB)
                self.assertEqual(r.model_used, "tsb")
                ge8_diffs.append(abs((r.predicted_demand_1w or 0.0) - float(npz_map[sku])))
            else:
                lt8_count += 1
                self.assertIn(r.fallback_tier, (FallbackTier.MA4_SHORT_HISTORY, FallbackTier.SHORT_HISTORY_MEAN))
        self.assertGreater(len(ge8_diffs), 500)
        self.assertLessEqual(max(ge8_diffs), 1e-9)
        self.assertGreaterEqual(lt8_count, 0)


if __name__ == "__main__":
    unittest.main()
