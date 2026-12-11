"""
Stage 1 production forecasting configuration and constants.

Authoritative parameters and research benchmark references are transferred directly
from Phase 3D.1 validation outputs (no retraining or parameter overrides).
"""
from __future__ import annotations

from dataclasses import dataclass


class FallbackTier:
    PRIMARY_TSB = "tier_0_primary_tsb"
    MA4_SAFETY_FALLBACK = "tier_1_ma4_safety_fallback"
    MA4_SHORT_HISTORY = "tier_1_ma4_short_history"
    SHORT_HISTORY_MEAN = "tier_2_short_history_mean"
    NULL_INSUFFICIENT = "tier_3_null_insufficient"


class ForecastStatus:
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    FALLBACK = "fallback"
    INSUFFICIENT_HISTORY = "insufficient_history"


class FallbackReason:
    NONE = "none"
    TSB_RUNTIME_STABILITY_GUARD = "tsb_runtime_stability_guard"
    HISTORY_4_TO_7_BELOW_WARMUP = "history_4_to_7_weeks_below_tsb_warmup"
    HISTORY_1_TO_3_WEEKS = "history_1_to_3_weeks"
    NO_COMPLETE_SALES_HISTORY = "no_complete_sales_history"


class HorizonTier:
    PRIMARY_OPERATIONAL_1W = "primary_operational_1w"
    PLANNING_MULTIWEEK = "planning_multiweek"


@dataclass(frozen=True)
class TSBConfig:
    """Locked TSB production configuration validated in Phase 3D.1."""

    model_name: str = "tsb"
    model_version: str = "biosysflow_tsb_v1"
    alpha: float = 0.20
    beta: float = 0.20
    clip_lower: float = 0.0
    warmup_min_weeks: int = 8
    ma_window_weeks: int = 4
    max_horizon_weeks: int = 8
    stability_max_multiplier: float = 5.0
    stability_abs_floor: float = 100.0


DEFAULT_TSB_CONFIG = TSBConfig()

PHASE3D1_BENCHMARK_REF: dict[str, float | str] = {
    "model": "tsb",
    "cv_wape_pct": 33.9623,
    "best_ml_challenger": "random_forest",
    "best_ml_cv_wape_pct": 35.1507,
    "copras_winner": "croston_classic",
    "holdout_rolling_1w_wape_pct": 34.1978,
    "holdout_fixed_8w_wape_pct": 38.0509,
}
