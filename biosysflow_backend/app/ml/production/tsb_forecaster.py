"""
Validated Teunter-Syntetos-Babai (TSB) stateful forecasting engine.

Implements the exact recurrence validated in Phase 3D.1 (alpha=0.20, beta=0.20):
  - Initialization at first positive demand observation y[i0] > 0:
      z = float(y[i0]), p = 1.0
  - Chronological update for t > i0:
      if y[t] > 0:
          z = alpha * y[t] + (1 - alpha) * z
          p = beta * 1.0 + (1 - beta) * p
      else:
          p = (1 - beta) * p
  - Point forecast at horizon h >= 1:
      max(clip_lower, p * z)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TSBState:
    """Immutable per-medicine TSB state at a completed ISO-week origin."""

    level_z: float
    prob_p: float
    observed_span_weeks: int
    positive_weeks: int
    initialized: bool
    last_week_start: date | None = None

    @property
    def point_rate(self) -> float:
        return self.prob_p * self.level_z if self.initialized else 0.0


def validate_tsb_params(alpha: float, beta: float) -> None:
    """Ensure TSB smoothing parameters lie strictly in (0, 1]."""
    for name, val in (("alpha", alpha), ("beta", beta)):
        if not isinstance(val, (int, float)) or not np.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(f"TSB parameter '{name}' must be finite and in (0, 1]; got {val!r}.")


def validate_demand_series(weekly_quantities: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a sequence of weekly sales to float64 and reject NaN/Inf/negative values."""
    arr = np.asarray(weekly_quantities, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"weekly_quantities must be 1-dimensional; got shape {arr.shape}.")
    if arr.size > 0:
        if not np.all(np.isfinite(arr)):
            raise ValueError("weekly_quantities contains NaN or Inf.")
        if np.any(arr < 0.0):
            raise ValueError("weekly_quantities contains negative demand values.")
    return arr


def run_tsb_series(
    weekly_quantities: Sequence[float] | np.ndarray,
    alpha: float = 0.20,
    beta: float = 0.20,
    clip_lower: float = 0.0,
) -> np.ndarray:
    """
    Generate one-step-ahead in-sample/rolling TSB predictions for each week t,
    using strictly prior observations y[0..t-1]. Matches Phase 3D.1 `_tsb_series`.
    """
    validate_tsb_params(alpha, beta)
    y = validate_demand_series(weekly_quantities)
    n = len(y)
    out = np.zeros(n, dtype=np.float64)
    nz_idx = np.where(y > 0.0)[0]
    if len(nz_idx) == 0:
        return out

    first_nz = int(nz_idx[0])
    z = float(y[first_nz])
    prob = 1.0

    for t in range(first_nz + 1, n):
        out[t] = max(clip_lower, prob * z)
        if y[t] > 0.0:
            z = alpha * float(y[t]) + (1.0 - alpha) * z
            prob = beta * 1.0 + (1.0 - beta) * prob
        else:
            prob = (1.0 - beta) * prob
    return out


def fit_tsb_state(
    weekly_quantities: Sequence[float] | np.ndarray,
    alpha: float = 0.20,
    beta: float = 0.20,
    last_week_start: date | None = None,
) -> TSBState:
    """Fit end-of-history TSB state from a chronological weekly demand sequence."""
    validate_tsb_params(alpha, beta)
    y = validate_demand_series(weekly_quantities)
    n = len(y)
    if n == 0:
        return TSBState(
            level_z=0.0,
            prob_p=0.0,
            observed_span_weeks=0,
            positive_weeks=0,
            initialized=False,
            last_week_start=last_week_start,
        )

    nz_idx = np.where(y > 0.0)[0]
    if len(nz_idx) == 0:
        return TSBState(
            level_z=0.0,
            prob_p=0.0,
            observed_span_weeks=n,
            positive_weeks=0,
            initialized=False,
            last_week_start=last_week_start,
        )

    first_nz = int(nz_idx[0])
    z = float(y[first_nz])
    prob = 1.0
    for t in range(first_nz + 1, n):
        if y[t] > 0.0:
            z = alpha * float(y[t]) + (1.0 - alpha) * z
            prob = beta * 1.0 + (1.0 - beta) * prob
        else:
            prob = (1.0 - beta) * prob

    return TSBState(
        level_z=float(z),
        prob_p=float(prob),
        observed_span_weeks=n,
        positive_weeks=int(len(nz_idx)),
        initialized=True,
        last_week_start=last_week_start,
    )


def update_tsb_state(
    state: TSBState,
    observed_qty: float,
    week_start: date | None = None,
    alpha: float = 0.20,
    beta: float = 0.20,
) -> TSBState:
    """Incrementally advance an existing TSBState by one newly completed ISO week."""
    validate_tsb_params(alpha, beta)
    if not isinstance(observed_qty, (int, float)) or not np.isfinite(observed_qty) or observed_qty < 0.0:
        raise ValueError(f"observed_qty must be finite and >= 0; got {observed_qty!r}.")

    qty = float(observed_qty)
    next_span = state.observed_span_weeks + 1
    if not state.initialized:
        if qty > 0.0:
            return TSBState(
                level_z=qty,
                prob_p=1.0,
                observed_span_weeks=next_span,
                positive_weeks=state.positive_weeks + 1,
                initialized=True,
                last_week_start=week_start,
            )
        return TSBState(
            level_z=0.0,
            prob_p=0.0,
            observed_span_weeks=next_span,
            positive_weeks=state.positive_weeks,
            initialized=False,
            last_week_start=week_start,
        )

    if qty > 0.0:
        z_new = alpha * qty + (1.0 - alpha) * state.level_z
        p_new = beta * 1.0 + (1.0 - beta) * state.prob_p
        pos_new = state.positive_weeks + 1
    else:
        z_new = state.level_z
        p_new = (1.0 - beta) * state.prob_p
        pos_new = state.positive_weeks

    return TSBState(
        level_z=float(z_new),
        prob_p=float(p_new),
        observed_span_weeks=next_span,
        positive_weeks=pos_new,
        initialized=True,
        last_week_start=week_start,
    )


def predict_from_state(
    state: TSBState,
    horizon_weeks: int = 1,
    clip_lower: float = 0.0,
) -> list[float]:
    """Emit non-negative point forecasts for horizons h=1..horizon_weeks from TSBState."""
    if horizon_weeks < 1:
        raise ValueError(f"horizon_weeks must be >= 1; got {horizon_weeks}.")
    raw = state.prob_p * state.level_z if state.initialized else 0.0
    if not np.isfinite(raw):
        raise ValueError(f"Non-finite TSB forecast rate computed: {raw!r}.")
    val = float(max(clip_lower, raw))
    return [val for _ in range(horizon_weeks)]
