"""Pydantic v2 request and response contracts for Stage 3 `/api/v2/` endpoints."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

PLANNING_LIMITATION_NOTICE = (
    "Secondary planning projections (weeks 2-8) use flat fixed-origin TSB extrapolation; "
    "Phase 3D.1 8-week fixed-origin holdout WAPE was 38.05% (vs. 33.96% 1-week CV WAPE). "
    "Treat weeks 2-8 as directional planning estimates only."
)

PRODUCTION_DATA_DISCLAIMER = (
    "Demand forecasts reflect recorded BioSysFlow dispensed/sold quantities only (INR context). "
    "Zero recorded sales do not guarantee zero true demand, and forecasts do not predict "
    "stockouts, expiry, or supplier lead times."
)


class ForecastGenerateRequest(BaseModel):
    origin_week_start: Optional[date] = None
    max_horizon_weeks: int = Field(default=8, ge=1, le=8)
    force_rerun: bool = False


class ForecastRunMetadata(BaseModel):
    id: int
    run_uuid: str
    model_name: str
    model_version: str
    alpha: float
    beta: float
    forecast_origin_week_start: date
    historical_cutoff_date: date
    trigger_source: str
    medicines_evaluated: int
    tsb_primary_count: int
    fallback_count: int
    insufficient_history_count: int
    status: str
    created_at: datetime


class ForecastGenerateResponse(BaseModel):
    run: ForecastRunMetadata
    forecasts_upserted: int
    max_horizon_weeks: int
    currency: str = "INR"
    currency_symbol: str = "₹"


class ForecastSummaryItem(BaseModel):
    medicine_id: int
    medicine_name: str
    category: str
    unit_price_inr: Optional[float] = None
    current_stock: Optional[int] = None
    target_week_start: date
    horizon_weeks: int
    predicted_qty: Optional[float] = None
    model_used: str
    fallback_tier: str
    fallback_reason: str
    forecast_status: str
    observed_span_weeks: int
    tsb_level_state: Optional[float] = None
    tsb_prob_state: Optional[float] = None


class ForecastSummaryResponse(BaseModel):
    latest_run: Optional[ForecastRunMetadata] = None
    currency: str = "INR"
    currency_symbol: str = "₹"
    breakdown: dict[str, int]
    items: list[ForecastSummaryItem]
    data_disclaimer: str = PRODUCTION_DATA_DISCLAIMER


class WeeklyHistoryPoint(BaseModel):
    week_start: date
    week_end: date
    quantity_sold: float


class HorizonForecastItem(BaseModel):
    horizon_weeks: int
    horizon_tier: str
    target_week_start: date
    predicted_qty: Optional[float] = None


class ForecastEvaluationItem(BaseModel):
    id: int
    forecast_id: int
    target_week_start: date
    horizon_weeks: int
    actual_qty: float
    predicted_qty: float
    abs_error: float
    signed_error: float
    evaluated_at: datetime


class MedicineForecastDetailResponse(BaseModel):
    medicine_id: int
    medicine_name: str
    category: str
    unit_price_inr: Optional[float] = None
    currency: str = "INR"
    currency_symbol: str = "₹"
    run: Optional[ForecastRunMetadata] = None
    model_used: Optional[str] = None
    fallback_tier: Optional[str] = None
    fallback_reason: Optional[str] = None
    forecast_status: Optional[str] = None
    observed_span_weeks: int = 0
    tsb_level_state: Optional[float] = None
    tsb_prob_state: Optional[float] = None
    historical_weekly_sales: list[WeeklyHistoryPoint]
    operational_forecast_1w: Optional[HorizonForecastItem] = None
    planning_forecasts_2_to_8w: list[HorizonForecastItem]
    planning_limitation_notice: str = PLANNING_LIMITATION_NOTICE
    evaluations: list[ForecastEvaluationItem]
    data_disclaimer: str = PRODUCTION_DATA_DISCLAIMER


class ForecastEvaluateRequest(BaseModel):
    as_of_date: Optional[date] = None
    horizon_weeks: Optional[int] = Field(default=None, ge=1, le=8)


class ForecastEvaluateResponse(BaseModel):
    as_of_date: date
    newly_evaluated: int
    total_evaluations: int
    overall_wape_pct: Optional[float] = None
    overall_mae: Optional[float] = None
    h1_wape_pct: Optional[float] = None
    h1_mae: Optional[float] = None


class CounterSaleLineIn(BaseModel):
    medicine_id: int = Field(..., gt=0)
    sale_date: date
    quantity_sold: float
    unit_price: Optional[float] = Field(default=None, ge=0)
    transaction_type: Literal["sale_standard", "return_void", "adjustment"] = "sale_standard"
    source_channel: Literal["pos_counter", "pos_import"] = "pos_counter"
    external_tx_ref: Optional[str] = Field(default=None, max_length=64)


class CounterSaleRecordRequest(BaseModel):
    items: list[CounterSaleLineIn] = Field(..., min_length=1, max_length=500)


class CounterSaleRecordResponse(BaseModel):
    inserted: int
    skipped_duplicates: int
    transaction_ids: list[int]
    currency: str = "INR"


class RecentSaleItem(BaseModel):
    id: int
    medicine_id: int
    medicine_name: str
    sale_date: date
    quantity_sold: float
    unit_price: Optional[float] = None
    transaction_type: str
    source_channel: str
    source_order_id: Optional[int] = None
    external_tx_ref: Optional[str] = None
    recorded_by_user_id: Optional[int] = None
    created_at: datetime


class RecentSalesResponse(BaseModel):
    total_returned: int
    currency: str = "INR"
    items: list[RecentSaleItem]


class ResearchModelMetric(BaseModel):
    rank_cv_wape: int
    model: str
    display_name: str
    model_type: str
    family: str
    n_skus_eval: int
    n_obs_eval: int
    cv_wape_pct: float
    cv_mae: float
    cv_rmse: float
    cv_mase: float
    cv_pct_bias: float
    friedman_avg_rank: Optional[float] = None
    copras_rank: Optional[int] = None
    copras_utility_pct: Optional[float] = None
    holdout_roll_1w_wape_pct: Optional[float] = None
    holdout_fix_8w_wape_pct: Optional[float] = None


class ResearchBenchmarksResponse(BaseModel):
    dataset_name: str
    dataset_doi: str
    dataset_year: int
    benchmark_currency: str
    production_currency: str
    is_live_production_data: bool = False
    disclaimer: str
    selected_production_model: dict[str, Any]
    best_ml_challenger: dict[str, Any]
    copras_winner: dict[str, Any]
    statistical_summary: dict[str, Any]
    models: list[ResearchModelMetric]
