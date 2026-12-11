"""Stage 3 FastAPI router for `/api/v2/forecasts/*`."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.dependencies import require_admin_or_cron_secret, require_roles
from app.database.connection import get_db
from app.ml.production.forecast_config import DEFAULT_TSB_CONFIG, FallbackTier, HorizonTier
from app.ml.production.forecast_service import (
    forecast_medicine,
    iso_week_monday,
    latest_completed_week_start,
)
from app.models.forecasting import (
    ForecastEvaluation,
    ForecastModelRun,
    MedicineSalesTransaction,
    WeeklyDemandForecast,
)
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.schemas.v2_forecasting import (
    PRODUCTION_DATA_DISCLAIMER,
    PLANNING_LIMITATION_NOTICE,
    ForecastEvaluateRequest,
    ForecastEvaluateResponse,
    ForecastEvaluationItem,
    ForecastGenerateRequest,
    ForecastGenerateResponse,
    ForecastRunMetadata,
    ForecastSummaryItem,
    ForecastSummaryResponse,
    HorizonForecastItem,
    MedicineForecastDetailResponse,
    WeeklyHistoryPoint,
)
from app.services.sales_ledger_service import load_weekly_sales_series

router = APIRouter(prefix="/api/v2/forecasts", tags=["Forecasts v2"])


def _run_to_schema(run: ForecastModelRun) -> ForecastRunMetadata:
    origin = run.forecast_origin_week_start
    return ForecastRunMetadata(
        id=int(run.id),
        run_uuid=str(run.run_uuid),
        model_name=str(run.model_name),
        model_version=str(run.model_version),
        alpha=float(run.alpha),
        beta=float(run.beta),
        forecast_origin_week_start=origin,
        historical_cutoff_date=origin + timedelta(days=6),
        trigger_source=str(run.trigger_source),
        medicines_evaluated=int(run.medicines_evaluated),
        tsb_primary_count=int(run.tsb_primary_count),
        fallback_count=int(run.fallback_count),
        insufficient_history_count=int(run.insufficient_history_count),
        status=str(run.status),
        created_at=run.created_at,
    )


def _horizon_tier(horizon_weeks: int) -> str:
    return (
        HorizonTier.PRIMARY_OPERATIONAL_1W
        if int(horizon_weeks) == 1
        else HorizonTier.PLANNING_MULTIWEEK
    )


def _compute_error_summary(rows: list[ForecastEvaluation]) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    total_abs = sum(float(r.abs_error) for r in rows)
    total_act = sum(float(r.actual_qty) for r in rows)
    mae = total_abs / len(rows)
    wape = (100.0 * total_abs / total_act) if total_act > 0.0 else None
    return wape, mae


@router.post("/generate", response_model=ForecastGenerateResponse)
def generate_forecasts(
    req: ForecastGenerateRequest = Body(default_factory=ForecastGenerateRequest),
    actor: dict[str, Any] = Depends(require_admin_or_cron_secret),
    db: Session = Depends(get_db),
):
    """
    Generate TSB (alpha=0.20, beta=0.20) weekly demand forecasts across h=1..8 for all
    medicines using complete Mon-Sun ISO weeks from `medicine_sales_transactions`.
    """
    today = datetime.now(timezone.utc).date()
    origin = req.origin_week_start or latest_completed_week_start(today)
    if origin.weekday() != 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"origin_week_start must be an ISO Monday (weekday=0); got {origin}.",
        )
    cutoff_sunday = origin + timedelta(days=6)
    if cutoff_sunday >= today:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Forecast origin week ending {cutoff_sunday} is not yet closed "
                f"(current UTC date is {today})."
            ),
        )

    medicines = db.query(Medicine).order_by(Medicine.id).all()
    series_map = load_weekly_sales_series(db, cutoff_sunday)

    results = []
    tsb_primary_count = 0
    fallback_count = 0
    insufficient_history_count = 0
    run_ts = datetime.now(timezone.utc)

    for med in medicines:
        series = series_map.get(int(med.id), [])
        res = forecast_medicine(
            medicine_id=int(med.id),
            weekly_series=series,
            origin_week_start=origin,
            max_horizon_weeks=req.max_horizon_weeks,
            config=DEFAULT_TSB_CONFIG,
            generated_at=run_ts,
        )
        results.append(res)
        if res.fallback_tier == FallbackTier.PRIMARY_TSB:
            tsb_primary_count += 1
        elif res.fallback_tier == FallbackTier.NULL_INSUFFICIENT:
            insufficient_history_count += 1
        else:
            fallback_count += 1

    run = ForecastModelRun(
        model_name=DEFAULT_TSB_CONFIG.model_name,
        model_version=DEFAULT_TSB_CONFIG.model_version,
        alpha=DEFAULT_TSB_CONFIG.alpha,
        beta=DEFAULT_TSB_CONFIG.beta,
        forecast_origin_week_start=origin,
        trigger_source=str(actor["trigger_source"]),
        medicines_evaluated=len(results),
        tsb_primary_count=tsb_primary_count,
        fallback_count=fallback_count,
        insufficient_history_count=insufficient_history_count,
        status="completed",
    )
    db.add(run)
    db.flush()

    existing_rows = {
        (int(row.medicine_id), int(row.horizon_weeks)): row
        for row in db.query(WeeklyDemandForecast)
        .filter(WeeklyDemandForecast.forecast_origin_week_start == origin)
        .all()
    }

    upserted = 0
    for res in results:
        for h_fc in res.horizons:
            key = (res.medicine_id, int(h_fc.horizon_weeks))
            existing = existing_rows.get(key)
            if existing is not None:
                existing.run_id = run.id
                existing.target_week_start = h_fc.target_week_start
                existing.predicted_qty = h_fc.predicted_demand
                existing.model_used = res.model_used
                existing.fallback_tier = res.fallback_tier
                existing.fallback_reason = res.fallback_reason
                existing.forecast_status = res.forecast_status
                existing.observed_span_weeks = res.observed_span_weeks
                existing.tsb_level_state = res.tsb_level_z
                existing.tsb_prob_state = res.tsb_prob_p
            else:
                db.add(
                    WeeklyDemandForecast(
                        run_id=run.id,
                        medicine_id=res.medicine_id,
                        forecast_origin_week_start=origin,
                        target_week_start=h_fc.target_week_start,
                        horizon_weeks=h_fc.horizon_weeks,
                        predicted_qty=h_fc.predicted_demand,
                        model_used=res.model_used,
                        fallback_tier=res.fallback_tier,
                        fallback_reason=res.fallback_reason,
                        forecast_status=res.forecast_status,
                        observed_span_weeks=res.observed_span_weeks,
                        tsb_level_state=res.tsb_level_z,
                        tsb_prob_state=res.tsb_prob_p,
                    )
                )
            upserted += 1

    db.commit()
    db.refresh(run)

    return ForecastGenerateResponse(
        run=_run_to_schema(run),
        forecasts_upserted=upserted,
        max_horizon_weeks=req.max_horizon_weeks,
    )


@router.get("/summary", response_model=ForecastSummaryResponse)
def get_forecast_summary(
    _user=Depends(require_roles("admin", "pharmacist")),
    db: Session = Depends(get_db),
):
    """Return latest forecast run metadata, tier counts, and h=1 operational projections."""
    latest_run = (
        db.query(ForecastModelRun)
        .filter(ForecastModelRun.status == "completed")
        .order_by(ForecastModelRun.forecast_origin_week_start.desc(), ForecastModelRun.id.desc())
        .first()
    )
    if latest_run is None:
        return ForecastSummaryResponse(
            latest_run=None,
            breakdown={
                "medicines_evaluated": 0,
                "tsb_primary_count": 0,
                "fallback_count": 0,
                "insufficient_history_count": 0,
            },
            items=[],
            data_disclaimer=PRODUCTION_DATA_DISCLAIMER,
        )

    rows = (
        db.query(WeeklyDemandForecast, Medicine, Inventory)
        .join(Medicine, WeeklyDemandForecast.medicine_id == Medicine.id)
        .outerjoin(Inventory, Inventory.medicine_id == Medicine.id)
        .filter(
            WeeklyDemandForecast.forecast_origin_week_start == latest_run.forecast_origin_week_start,
            WeeklyDemandForecast.horizon_weeks == 1,
        )
        .order_by(Medicine.id.asc())
        .all()
    )

    items = [
        ForecastSummaryItem(
            medicine_id=int(med.id),
            medicine_name=str(med.medicine_name),
            category=str(med.category),
            unit_price_inr=float(med.price) if med.price is not None else None,
            current_stock=int(inv.current_stock) if inv is not None else None,
            target_week_start=fc.target_week_start,
            horizon_weeks=int(fc.horizon_weeks),
            predicted_qty=float(fc.predicted_qty) if fc.predicted_qty is not None else None,
            model_used=str(fc.model_used),
            fallback_tier=str(fc.fallback_tier),
            fallback_reason=str(fc.fallback_reason),
            forecast_status=str(fc.forecast_status),
            observed_span_weeks=int(fc.observed_span_weeks),
            tsb_level_state=float(fc.tsb_level_state) if fc.tsb_level_state is not None else None,
            tsb_prob_state=float(fc.tsb_prob_state) if fc.tsb_prob_state is not None else None,
        )
        for fc, med, inv in rows
    ]

    return ForecastSummaryResponse(
        latest_run=_run_to_schema(latest_run),
        breakdown={
            "medicines_evaluated": int(latest_run.medicines_evaluated),
            "tsb_primary_count": int(latest_run.tsb_primary_count),
            "fallback_count": int(latest_run.fallback_count),
            "insufficient_history_count": int(latest_run.insufficient_history_count),
        },
        items=items,
        data_disclaimer=PRODUCTION_DATA_DISCLAIMER,
    )


@router.get("/medicine/{medicine_id}", response_model=MedicineForecastDetailResponse)
def get_medicine_forecast_detail(
    medicine_id: int,
    _user=Depends(require_roles("admin", "pharmacist")),
    db: Session = Depends(get_db),
):
    """
    Return historical weekly sales series, h=1 operational forecast, h=2..8 planning
    projections (with 38.05% holdout limitation notice), fallback metadata, and evaluations.
    """
    med = db.query(Medicine).filter(Medicine.id == medicine_id).first()
    if med is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Medicine id={medicine_id} not found.",
        )

    latest_run = (
        db.query(ForecastModelRun)
        .filter(ForecastModelRun.status == "completed")
        .order_by(ForecastModelRun.forecast_origin_week_start.desc(), ForecastModelRun.id.desc())
        .first()
    )

    origin = (
        latest_run.forecast_origin_week_start
        if latest_run is not None
        else latest_completed_week_start()
    )
    cutoff_sunday = origin + timedelta(days=6)

    # Build contiguous post-entry Mon-Sun history matching TSB aggregation input
    tx_rows = (
        db.query(MedicineSalesTransaction.sale_date, MedicineSalesTransaction.quantity_sold)
        .filter(
            MedicineSalesTransaction.medicine_id == medicine_id,
            MedicineSalesTransaction.transaction_type == "sale_standard",
            MedicineSalesTransaction.sale_date <= cutoff_sunday,
        )
        .all()
    )
    wk_totals: dict[date, float] = {}
    for sale_dt, qty in tx_rows:
        q = float(qty or 0.0)
        if q <= 0.0:
            continue
        wk = iso_week_monday(sale_dt)
        wk_totals[wk] = wk_totals.get(wk, 0.0) + q

    history_points: list[WeeklyHistoryPoint] = []
    if wk_totals:
        first_wk = min(wk_totals.keys())
        n_weeks = ((origin - first_wk).days // 7) + 1
        for idx in range(max(0, n_weeks)):
            wk_start = first_wk + timedelta(days=7 * idx)
            history_points.append(
                WeeklyHistoryPoint(
                    week_start=wk_start,
                    week_end=wk_start + timedelta(days=6),
                    quantity_sold=round(wk_totals.get(wk_start, 0.0), 4),
                )
            )

    fc_rows: list[WeeklyDemandForecast] = []
    if latest_run is not None:
        fc_rows = (
            db.query(WeeklyDemandForecast)
            .filter(
                WeeklyDemandForecast.medicine_id == medicine_id,
                WeeklyDemandForecast.forecast_origin_week_start == origin,
            )
            .order_by(WeeklyDemandForecast.horizon_weeks.asc())
            .all()
        )

    operational_1w: HorizonForecastItem | None = None
    planning_2_to_8w: list[HorizonForecastItem] = []
    for fc in fc_rows:
        item = HorizonForecastItem(
            horizon_weeks=int(fc.horizon_weeks),
            horizon_tier=_horizon_tier(int(fc.horizon_weeks)),
            target_week_start=fc.target_week_start,
            predicted_qty=float(fc.predicted_qty) if fc.predicted_qty is not None else None,
        )
        if int(fc.horizon_weeks) == 1:
            operational_1w = item
        else:
            planning_2_to_8w.append(item)

    anchor = fc_rows[0] if fc_rows else None
    eval_rows = (
        db.query(ForecastEvaluation)
        .filter(ForecastEvaluation.medicine_id == medicine_id)
        .order_by(ForecastEvaluation.target_week_start.desc(), ForecastEvaluation.horizon_weeks.asc())
        .all()
    )

    evaluations = [
        ForecastEvaluationItem(
            id=int(ev.id),
            forecast_id=int(ev.forecast_id),
            target_week_start=ev.target_week_start,
            horizon_weeks=int(ev.horizon_weeks),
            actual_qty=float(ev.actual_qty),
            predicted_qty=float(ev.predicted_qty),
            abs_error=float(ev.abs_error),
            signed_error=float(ev.signed_error),
            evaluated_at=ev.evaluated_at,
        )
        for ev in eval_rows
    ]

    return MedicineForecastDetailResponse(
        medicine_id=int(med.id),
        medicine_name=str(med.medicine_name),
        category=str(med.category),
        unit_price_inr=float(med.price) if med.price is not None else None,
        run=_run_to_schema(latest_run) if latest_run is not None else None,
        model_used=str(anchor.model_used) if anchor is not None else None,
        fallback_tier=str(anchor.fallback_tier) if anchor is not None else None,
        fallback_reason=str(anchor.fallback_reason) if anchor is not None else None,
        forecast_status=str(anchor.forecast_status) if anchor is not None else None,
        observed_span_weeks=int(anchor.observed_span_weeks) if anchor is not None else len(history_points),
        tsb_level_state=(
            float(anchor.tsb_level_state)
            if anchor is not None and anchor.tsb_level_state is not None
            else None
        ),
        tsb_prob_state=(
            float(anchor.tsb_prob_state)
            if anchor is not None and anchor.tsb_prob_state is not None
            else None
        ),
        historical_weekly_sales=history_points,
        operational_forecast_1w=operational_1w,
        planning_forecasts_2_to_8w=planning_2_to_8w,
        planning_limitation_notice=PLANNING_LIMITATION_NOTICE,
        evaluations=evaluations,
        data_disclaimer=PRODUCTION_DATA_DISCLAIMER,
    )


@router.post("/evaluate", response_model=ForecastEvaluateResponse)
def evaluate_closed_forecasts(
    req: ForecastEvaluateRequest = Body(default_factory=ForecastEvaluateRequest),
    _actor: dict[str, Any] = Depends(require_admin_or_cron_secret),
    db: Session = Depends(get_db),
):
    """
    Evaluate closed target weeks in `weekly_demand_forecasts` against realised
    `medicine_sales_transactions` (`sale_standard`) and record `forecast_evaluations` idempotently.
    """
    ref_date = req.as_of_date or datetime.now(timezone.utc).date()

    pending_query = (
        db.query(WeeklyDemandForecast)
        .outerjoin(ForecastEvaluation, ForecastEvaluation.forecast_id == WeeklyDemandForecast.id)
        .filter(
            ForecastEvaluation.id.is_(None),
            WeeklyDemandForecast.predicted_qty.isnot(None),
        )
    )
    if req.horizon_weeks is not None:
        pending_query = pending_query.filter(WeeklyDemandForecast.horizon_weeks == req.horizon_weeks)

    candidates = [
        fc
        for fc in pending_query.all()
        if (fc.target_week_start + timedelta(days=6)) < ref_date
    ]

    newly_evaluated = 0
    if candidates:
        min_start = min(fc.target_week_start for fc in candidates)
        max_end = max(fc.target_week_start + timedelta(days=6) for fc in candidates)
        med_ids = {int(fc.medicine_id) for fc in candidates}

        sales_rows = (
            db.query(
                MedicineSalesTransaction.medicine_id,
                MedicineSalesTransaction.sale_date,
                MedicineSalesTransaction.quantity_sold,
            )
            .filter(
                MedicineSalesTransaction.transaction_type == "sale_standard",
                MedicineSalesTransaction.medicine_id.in_(med_ids),
                MedicineSalesTransaction.sale_date >= min_start,
                MedicineSalesTransaction.sale_date <= max_end,
            )
            .all()
        )
        realized: dict[tuple[int, date], float] = {}
        for mid, sale_dt, qty in sales_rows:
            key = (int(mid), iso_week_monday(sale_dt))
            realized[key] = realized.get(key, 0.0) + float(qty or 0.0)

        for fc in candidates:
            actual_qty = max(0.0, realized.get((int(fc.medicine_id), fc.target_week_start), 0.0))
            pred_qty = float(fc.predicted_qty)
            signed_err = pred_qty - actual_qty
            abs_err = abs(signed_err)
            ev = ForecastEvaluation(
                forecast_id=int(fc.id),
                medicine_id=int(fc.medicine_id),
                target_week_start=fc.target_week_start,
                horizon_weeks=int(fc.horizon_weeks),
                actual_qty=actual_qty,
                predicted_qty=pred_qty,
                abs_error=abs_err,
                signed_error=signed_err,
            )
            try:
                with db.begin_nested():
                    db.add(ev)
                    db.flush()
                newly_evaluated += 1
            except IntegrityError:
                continue

        if newly_evaluated > 0:
            db.commit()

    all_evals = db.query(ForecastEvaluation).all()
    h1_evals = [e for e in all_evals if int(e.horizon_weeks) == 1]
    overall_wape, overall_mae = _compute_error_summary(all_evals)
    h1_wape, h1_mae = _compute_error_summary(h1_evals)

    return ForecastEvaluateResponse(
        as_of_date=ref_date,
        newly_evaluated=newly_evaluated,
        total_evaluations=len(all_evals),
        overall_wape_pct=round(overall_wape, 4) if overall_wape is not None else None,
        overall_mae=round(overall_mae, 4) if overall_mae is not None else None,
        h1_wape_pct=round(h1_wape, 4) if h1_wape is not None else None,
        h1_mae=round(h1_mae, 4) if h1_mae is not None else None,
    )
