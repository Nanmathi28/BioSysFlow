"""Legacy `/forecast` router decoupled from deleted research CSV/pickle artifacts."""
from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.ml.production.forecast_service import latest_completed_week_start
from app.models.forecasting import (
    ForecastEvaluation,
    ForecastModelRun,
    MedicineSalesTransaction,
    WeeklyDemandForecast,
)
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.schemas.forecast import ForecastItem, ForecastResponse

router = APIRouter(prefix="/forecast", tags=["Forecast"])


def _realized_model_accuracy(db: Session) -> float:
    """Compute h=1 accuracy from closed evaluations (`100 - WAPE`), or 0.0 when unevaluated."""
    rows = (
        db.query(ForecastEvaluation.abs_error, ForecastEvaluation.actual_qty)
        .filter(ForecastEvaluation.horizon_weeks == 1)
        .all()
    )
    if not rows:
        return 0.0
    total_actual = sum(float(act or 0.0) for _, act in rows)
    if total_actual <= 0.0:
        return 0.0
    total_abs = sum(float(err or 0.0) for err, _ in rows)
    wape_pct = 100.0 * total_abs / total_actual
    return round(max(0.0, 100.0 - wape_pct), 1)


@router.get("", response_model=ForecastResponse)
def get_forecast(horizon_months: int = 6, db: Session = Depends(get_db)):
    """
    Legacy `/forecast` view backed by persisted Stage 2/3 TSB `h=1` forecasts and
    realized `medicine_sales_transactions` baselines (no CSV or synthetic fallback).
    """
    medicines = db.query(Medicine).order_by(Medicine.id.asc()).all()
    inventory_map = {
        int(inv.medicine_id): inv
        for inv in db.query(Inventory).all()
    }

    latest_run = (
        db.query(ForecastModelRun)
        .filter(ForecastModelRun.status == "completed")
        .order_by(ForecastModelRun.forecast_origin_week_start.desc(), ForecastModelRun.id.desc())
        .first()
    )

    forecast_map: dict[int, float] = {}
    if latest_run is not None:
        fc_rows = (
            db.query(WeeklyDemandForecast.medicine_id, WeeklyDemandForecast.predicted_qty)
            .filter(
                WeeklyDemandForecast.forecast_origin_week_start == latest_run.forecast_origin_week_start,
                WeeklyDemandForecast.horizon_weeks == 1,
                WeeklyDemandForecast.predicted_qty.isnot(None),
            )
            .all()
        )
        forecast_map = {int(mid): float(qty) for mid, qty in fc_rows if qty is not None}

    cutoff_sunday = (
        latest_run.forecast_origin_week_start + timedelta(days=6)
        if latest_run is not None
        else latest_completed_week_start() + timedelta(days=6)
    )
    window_start = cutoff_sunday - timedelta(days=27)

    recent_totals: dict[int, float] = {}
    tx_rows = (
        db.query(MedicineSalesTransaction.medicine_id, MedicineSalesTransaction.quantity_sold)
        .filter(
            MedicineSalesTransaction.transaction_type == "sale_standard",
            MedicineSalesTransaction.sale_date >= window_start,
            MedicineSalesTransaction.sale_date <= cutoff_sunday,
        )
        .all()
    )
    for mid, qty in tx_rows:
        m_id = int(mid)
        recent_totals[m_id] = recent_totals.get(m_id, 0.0) + float(qty or 0.0)

    accuracy = _realized_model_accuracy(db)
    forecasts: list[ForecastItem] = []

    for medicine in medicines:
        med_id = int(medicine.id)
        inventory = inventory_map.get(med_id)
        if inventory is None:
            continue

        baseline_weekly = recent_totals.get(med_id, 0.0) / 4.0
        has_forecast = med_id in forecast_map
        predicted_demand = max(0, int(round(forecast_map[med_id]))) if has_forecast else 0

        if not has_forecast or baseline_weekly <= 0.0:
            trend = "stable"
            growth_percentage = 0.0
        else:
            diff_ratio = (forecast_map[med_id] - baseline_weekly) / baseline_weekly
            growth_percentage = round(diff_ratio * 100.0, 1)
            if diff_ratio > 0.10:
                trend = "up"
            elif diff_ratio < -0.10:
                trend = "down"
            else:
                trend = "stable"

        forecasts.append(
            ForecastItem(
                medicine_id=med_id,
                medicine_name=str(medicine.medicine_name),
                current_stock=int(inventory.current_stock),
                current_demand=max(0, int(round(baseline_weekly))),
                predicted_demand=predicted_demand,
                confidence=accuracy if has_forecast else 0.0,
                trend=trend,
                growth_percentage=growth_percentage,
            )
        )

    return ForecastResponse(
        forecasts=forecasts,
        model_accuracy=accuracy,
        horizon_months=horizon_months,
    )


@router.get("/chart-data")
def get_chart_data(db: Session = Depends(get_db)):
    """Realized monthly dispensed totals from `medicine_sales_transactions`."""
    rows = (
        db.query(MedicineSalesTransaction.sale_date, MedicineSalesTransaction.quantity_sold)
        .filter(MedicineSalesTransaction.transaction_type == "sale_standard")
        .all()
    )
    monthly_totals: dict[str, float] = {}
    for sale_dt, qty in rows:
        ym = sale_dt.strftime("%Y-%m")
        monthly_totals[ym] = monthly_totals.get(ym, 0.0) + float(qty or 0.0)

    return {
        "monthly_sales_trend": [
            {"month": ym, "total_sales": int(round(monthly_totals[ym]))}
            for ym in sorted(monthly_totals.keys())[-12:]
        ]
    }
