"""
Stage 1 production forecasting service for BioSysFlow.

Handles:
  - Monday-Sunday ISO-week aggregation from production sales ledger records
  - Continuous post-entry zero-filling (never backfilling prior to first sale)
  - Mutually exclusive fallback ladder aligned with Phase 3D.1 warmup (=8w):
      >= 8 weeks -> Primary TSB (with runtime stability guard -> MA4 fallback)
       4-7 weeks -> Moving Average (4 weeks)
       1-3 weeks -> Short-history mean
         0 weeks -> NULL (insufficient_history; never coerced to 0)
  - Deterministic structured outputs for downstream DB persistence and APIs
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Sequence

import numpy as np

from app.ml.production.forecast_config import (
    DEFAULT_TSB_CONFIG,
    FallbackReason,
    FallbackTier,
    ForecastStatus,
    HorizonTier,
    TSBConfig,
)
from app.ml.production.tsb_forecaster import TSBState, fit_tsb_state, predict_from_state, validate_demand_series


@dataclass(frozen=True)
class SalesTransactionRecord:
    """Minimal sales ledger input matching proposed `medicine_sales_transactions`."""

    medicine_id: int
    sale_date: date
    quantity_sold: float
    transaction_type: str = "sale_standard"


@dataclass(frozen=True)
class HorizonForecast:
    """Forecast output for a single target ISO week horizon."""

    horizon_weeks: int
    horizon_tier: str
    target_week_start: date
    predicted_demand: float | None


@dataclass(frozen=True)
class MedicineForecastResult:
    """Structured per-medicine forecast output including state, fallback audit, and horizons."""

    medicine_id: int
    origin_week_start: date
    historical_cutoff_date: date
    predicted_demand_1w: float | None
    model_used: str
    model_version: str
    params: dict[str, float | int]
    fallback_tier: str
    fallback_reason: str
    forecast_status: str
    observed_span_weeks: int
    positive_weeks: int
    trailing_4w_mean: float | None
    tsb_level_z: float | None
    tsb_prob_p: float | None
    edge_case_flags: tuple[str, ...] = field(default_factory=tuple)
    horizons: tuple[HorizonForecast, ...] = field(default_factory=tuple)
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def iso_week_monday(d: date) -> date:
    """Return the Monday starting the ISO week containing date `d`."""
    return d - timedelta(days=d.weekday())


def latest_completed_week_start(as_of: date | None = None) -> date:
    """Return the Monday of the most recent fully completed Mon-Sun ISO week."""
    ref = as_of or datetime.now(timezone.utc).date()
    current_week_monday = iso_week_monday(ref)
    return current_week_monday - timedelta(days=7)


def aggregate_weekly_sales(
    transactions: Iterable[SalesTransactionRecord],
    origin_week_start: date,
) -> dict[int, np.ndarray]:
    """
    Aggregate `sale_standard` transactions up to `origin_week_start + 6 days` into
    contiguous post-entry Mon-Sun ISO-week arrays keyed by `medicine_id`.
    """
    if origin_week_start.weekday() != 0:
        raise ValueError(f"origin_week_start must be an ISO Monday; got {origin_week_start}.")
    cutoff_date = origin_week_start + timedelta(days=6)

    weekly_totals: dict[int, dict[date, float]] = {}
    for tx in transactions:
        if tx.transaction_type != "sale_standard":
            continue
        if tx.sale_date > cutoff_date:
            continue
        qty = float(tx.quantity_sold)
        if not np.isfinite(qty) or qty < 0.0:
            raise ValueError(
                f"Invalid sale_standard quantity_sold={tx.quantity_sold!r} for medicine_id={tx.medicine_id}."
            )
        if qty == 0.0:
            continue
        wk = iso_week_monday(tx.sale_date)
        med_map = weekly_totals.setdefault(int(tx.medicine_id), {})
        med_map[wk] = med_map.get(wk, 0.0) + qty

    series_by_med: dict[int, np.ndarray] = {}
    for med_id, wk_map in weekly_totals.items():
        first_wk = min(wk_map.keys())
        n_weeks = ((origin_week_start - first_wk).days // 7) + 1
        arr = np.zeros(n_weeks, dtype=np.float64)
        for wk, tot in wk_map.items():
            idx = (wk - first_wk).days // 7
            arr[idx] = tot
        series_by_med[med_id] = arr
    return series_by_med


def _triggers_stability_guard(
    y: np.ndarray,
    pred: float,
    config: TSBConfig,
) -> bool:
    if not np.isfinite(pred) or pred < 0.0:
        return True
    max_hist = float(np.max(y))
    last_4w_sum = float(np.sum(y[-config.ma_window_weeks:])) if len(y) >= config.ma_window_weeks else float(np.sum(y))
    return (
        pred > config.stability_max_multiplier * max_hist
        and pred > config.stability_abs_floor
        and last_4w_sum <= 0.0
    )


def forecast_medicine(
    medicine_id: int,
    weekly_series: Sequence[float] | np.ndarray,
    origin_week_start: date,
    max_horizon_weeks: int = 1,
    config: TSBConfig = DEFAULT_TSB_CONFIG,
    generated_at: datetime | None = None,
) -> MedicineForecastResult:
    """
    Generate structured weekly forecasts for one medicine using the validated TSB
    recurrence and mutually exclusive fallback ladder.
    """
    if origin_week_start.weekday() != 0:
        raise ValueError(f"origin_week_start must be an ISO Monday; got {origin_week_start}.")
    if max_horizon_weeks < 1 or max_horizon_weeks > config.max_horizon_weeks:
        raise ValueError(
            f"max_horizon_weeks must be in [1, {config.max_horizon_weeks}]; got {max_horizon_weeks}."
        )

    y = validate_demand_series(weekly_series)
    span = int(len(y))
    pos_weeks = int(np.sum(y > 0.0)) if span > 0 else 0
    cutoff_date = origin_week_start + timedelta(days=6)
    ts = generated_at or datetime.now(timezone.utc)
    params_dict: dict[str, float | int] = {
        "alpha": config.alpha,
        "beta": config.beta,
        "clip_lower": config.clip_lower,
        "warmup_min_weeks": config.warmup_min_weeks,
    }
    flags: list[str] = []

    if span == 0 or pos_weeks == 0:
        horizons = tuple(
            HorizonForecast(
                horizon_weeks=h,
                horizon_tier=HorizonTier.PRIMARY_OPERATIONAL_1W if h == 1 else HorizonTier.PLANNING_MULTIWEEK,
                target_week_start=origin_week_start + timedelta(days=7 * h),
                predicted_demand=None,
            )
            for h in range(1, max_horizon_weeks + 1)
        )
        return MedicineForecastResult(
            medicine_id=int(medicine_id),
            origin_week_start=origin_week_start,
            historical_cutoff_date=cutoff_date,
            predicted_demand_1w=None,
            model_used="none",
            model_version=config.model_version,
            params=params_dict,
            fallback_tier=FallbackTier.NULL_INSUFFICIENT,
            fallback_reason=FallbackReason.NO_COMPLETE_SALES_HISTORY,
            forecast_status=ForecastStatus.INSUFFICIENT_HISTORY,
            observed_span_weeks=0,
            positive_weeks=0,
            trailing_4w_mean=None,
            tsb_level_z=None,
            tsb_prob_p=None,
            edge_case_flags=("new_medicine_no_history",),
            horizons=horizons,
            generated_at=ts,
        )

    ma4 = float(max(config.clip_lower, float(np.mean(y[-config.ma_window_weeks:]))))
    tsb_state: TSBState | None = None

    if span < config.ma_window_weeks:
        # 1-3 complete active span weeks -> Short-history mean
        pred_val = float(max(config.clip_lower, float(np.mean(y))))
        model_used = "short_history_mean"
        fallback_tier = FallbackTier.SHORT_HISTORY_MEAN
        fallback_reason = FallbackReason.HISTORY_1_TO_3_WEEKS
        forecast_status = ForecastStatus.LOW_CONFIDENCE
        flags.append("short_history_lt_4w")
    elif span < config.warmup_min_weeks:
        # 4-7 complete active span weeks -> Moving Average (4 weeks), matching Phase 3D.1 8w warmup rule
        pred_val = ma4
        model_used = "moving_avg_4w"
        fallback_tier = FallbackTier.MA4_SHORT_HISTORY
        fallback_reason = FallbackReason.HISTORY_4_TO_7_BELOW_WARMUP
        forecast_status = ForecastStatus.LOW_CONFIDENCE
        flags.append("short_history_4_to_7w")
    else:
        # >= 8 complete active span weeks -> Primary TSB
        tsb_state = fit_tsb_state(y, alpha=config.alpha, beta=config.beta, last_week_start=origin_week_start)
        pred_val = predict_from_state(tsb_state, horizon_weeks=1, clip_lower=config.clip_lower)[0]
        if _triggers_stability_guard(y, pred_val, config):
            pred_val = ma4
            model_used = "moving_avg_4w"
            fallback_tier = FallbackTier.MA4_SAFETY_FALLBACK
            fallback_reason = FallbackReason.TSB_RUNTIME_STABILITY_GUARD
            forecast_status = ForecastStatus.FALLBACK
            flags.append("stability_fallback_triggered")
        else:
            model_used = config.model_name
            fallback_tier = FallbackTier.PRIMARY_TSB
            fallback_reason = FallbackReason.NONE
            forecast_status = ForecastStatus.OK

        if span >= 8:
            last8 = y[-8:]
            if float(np.mean(last8 > 0.0)) <= 0.50:
                flags.append("intermittent_demand")
            if float(np.max(last8)) == 0.0:
                flags.append("dormant_8w_plus")
            elif float(np.max(y[-4:])) == 0.0:
                flags.append("no_recent_dispensing_4w")

    if pred_val == 0.0:
        flags.append("zero_forecast")

    horizons = tuple(
        HorizonForecast(
            horizon_weeks=h,
            horizon_tier=HorizonTier.PRIMARY_OPERATIONAL_1W if h == 1 else HorizonTier.PLANNING_MULTIWEEK,
            target_week_start=origin_week_start + timedelta(days=7 * h),
            predicted_demand=pred_val,
        )
        for h in range(1, max_horizon_weeks + 1)
    )
    return MedicineForecastResult(
        medicine_id=int(medicine_id),
        origin_week_start=origin_week_start,
        historical_cutoff_date=cutoff_date,
        predicted_demand_1w=pred_val,
        model_used=model_used,
        model_version=config.model_version,
        params=params_dict,
        fallback_tier=fallback_tier,
        fallback_reason=fallback_reason,
        forecast_status=forecast_status,
        observed_span_weeks=span,
        positive_weeks=pos_weeks,
        trailing_4w_mean=ma4,
        tsb_level_z=tsb_state.level_z if tsb_state and tsb_state.initialized else None,
        tsb_prob_p=tsb_state.prob_p if tsb_state and tsb_state.initialized else None,
        edge_case_flags=tuple(flags),
        horizons=horizons,
        generated_at=ts,
    )


def forecast_batch(
    medicine_ids: Sequence[int],
    transactions: Iterable[SalesTransactionRecord],
    origin_week_start: date,
    max_horizon_weeks: int = 8,
    config: TSBConfig = DEFAULT_TSB_CONFIG,
    generated_at: datetime | None = None,
) -> list[MedicineForecastResult]:
    """Deterministically generate weekly forecasts for all provided `medicine_ids`."""
    ts = generated_at or datetime.now(timezone.utc)
    weekly_map = aggregate_weekly_sales(transactions, origin_week_start)
    results: list[MedicineForecastResult] = []
    for mid in sorted({int(m) for m in medicine_ids}):
        series = weekly_map.get(mid, np.array([], dtype=np.float64))
        results.append(
            forecast_medicine(
                medicine_id=mid,
                weekly_series=series,
                origin_week_start=origin_week_start,
                max_horizon_weeks=max_horizon_weeks,
                config=config,
                generated_at=ts,
            )
        )
    return results
