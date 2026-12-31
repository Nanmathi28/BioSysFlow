from collections import Counter, defaultdict
from datetime import datetime
import logging
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session, joinedload

from app.database.connection import get_db
from app.models.dataset import MedicineDailyRecord
from app.models.inventory import Inventory, OPERATIONAL_RECORD_SOURCES
from app.models.medicine import Medicine
from app.ml.predict import predict_demand_for_medicine
from app.schemas.forecast import ForecastItem, ForecastResponse

router = APIRouter(prefix="/forecast", tags=["Forecast"])
logger = logging.getLogger(__name__)


def load_inventory_basis(db: Session, medicine_ids: list[int]) -> dict[int, Inventory]:
    """Prefer verified operational stock, then demo stock, then dated CSV snapshots."""
    if not medicine_ids:
        return {}
    rows = (
        db.query(Inventory)
        .filter(
            Inventory.medicine_id.in_(medicine_ids),
            Inventory.record_source.in_((*OPERATIONAL_RECORD_SOURCES, "dataset_snapshot")),
        )
        .order_by(Inventory.medicine_id, Inventory.id)
        .all()
    )
    rank = {"operational": 0, "demo_operational": 1, "dataset_snapshot": 2}
    chosen: dict[int, Inventory] = {}
    for row in rows:
        existing = chosen.get(row.medicine_id)
        if existing is None or rank[row.record_source] < rank[existing.record_source]:
            chosen[row.medicine_id] = row
        elif (existing.record_source == "dataset_snapshot" and row.record_source == "dataset_snapshot"
              and (row.observed_on or datetime.min.date()) > (existing.observed_on or datetime.min.date())):
            chosen[row.medicine_id] = row
    return chosen


def load_historical_lookup(db: Session, medicine_ids: list[int]) -> dict[int, dict[str, Any]]:
    """Build model features from persisted daily observations, keyed by app medicine PK."""
    if not medicine_ids:
        return {}

    records = (
        db.query(MedicineDailyRecord)
        .options(
            joinedload(MedicineDailyRecord.supplier_label),
            joinedload(MedicineDailyRecord.medicine),
        )
        .filter(MedicineDailyRecord.medicine_id.in_(medicine_ids))
        .order_by(MedicineDailyRecord.medicine_id, MedicineDailyRecord.observed_on)
        .all()
    )
    grouped: dict[int, list[MedicineDailyRecord]] = defaultdict(list)
    for record in records:
        grouped[record.medicine_id].append(record)

    lookup: dict[int, dict[str, Any]] = {}
    for medicine_id, group in grouped.items():
        latest = group[-1]
        supplier_mode = Counter(item.supplier_label.supplier_name for item in group).most_common(1)
        lookup[medicine_id] = {
            "Quantity_Sold": sum(item.quantity_sold for item in group) / len(group),
            "Avg_Last_7_Days_Sales": sum(item.avg_last_7_days_sales for item in group) / len(group),
            "Avg_Last_30_Days_Sales": sum(item.avg_last_30_days_sales for item in group) / len(group),
            "Supplier_Lead_Time": sum(item.supplier_lead_time for item in group) / len(group),
            "Supplier_Name": supplier_mode[0][0] if supplier_mode else None,
            "Season": latest.season,
            "Month": latest.month,
            "Is_Festival": latest.is_festival,
            "Days_To_Expiry": latest.days_to_expiry,
            "Storage_Requirements": group[-1].medicine.storage_requirements,
            "observed_on": latest.observed_on,
        }
    return lookup


def build_medicine_features(
    medicine: Medicine,
    inventory: Inventory,
    history: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build features only when persisted history and required catalogue data exist."""
    if not history or not medicine.medicine_form or not medicine.category or not medicine.manufacturer:
        return None
    if medicine.price is None or history.get("Supplier_Name") is None:
        return None

    now = datetime.now()
    if inventory.record_source == "dataset_snapshot":
        # Keep model features aligned to the historical observation date.
        days_to_expiry = int(history["Days_To_Expiry"])
    elif inventory.expiry_date is not None:
        expiry_date = inventory.expiry_date.date() if isinstance(inventory.expiry_date, datetime) else inventory.expiry_date
        days_to_expiry = max(0, (expiry_date - now.date()).days)
    else:
        days_to_expiry = int(history["Days_To_Expiry"])

    return {
        "Category": medicine.category,
        "Manufacturer": medicine.manufacturer,
        "Medicine_Form": medicine.medicine_form,
        "Price": float(medicine.price),
        "Current_Stock": int(inventory.current_stock),
        "Safety_Stock": int(inventory.safety_stock),
        "Reorder_Level": int(inventory.reorder_level),
        "Days_To_Expiry": days_to_expiry,
        "Quantity_Sold": float(history["Quantity_Sold"]),
        "Avg_Last_7_Days_Sales": float(history["Avg_Last_7_Days_Sales"]),
        "Avg_Last_30_Days_Sales": float(history["Avg_Last_30_Days_Sales"]),
        "Supplier_Name": history["Supplier_Name"],
        "Supplier_Lead_Time": float(history["Supplier_Lead_Time"]),
        "Season": history["Season"],
        "Month": int(history["Month"]),
        "Is_Festival": int(history["Is_Festival"]),
        "Storage_Requirements": medicine.storage_requirements,
    }


def run_prediction_with_method(medicine_data: dict[str, Any]) -> tuple[int, str]:
    """Return a model result, or an explicitly identified observed baseline."""
    try:
        result = predict_demand_for_medicine(medicine_data)
        return max(0, int(round(float(result)))), "model"
    except Exception as exc:
        logger.exception("Demand model prediction failed; using observed 30-day mean (%s).", type(exc).__name__)
        baseline = max(0, int(round(float(medicine_data["Avg_Last_30_Days_Sales"]))))
        return baseline, "observed_30_day_mean"


def run_prediction(medicine_data: dict[str, Any]) -> int:
    """Compatibility helper for consumers that only need the numeric value."""
    return run_prediction_with_method(medicine_data)[0]


@router.get("", response_model=ForecastResponse)
def get_forecast(horizon_months: int | None = None, db: Session = Depends(get_db)):
    """Generate inference on request; the saved model has no declared month horizon."""
    medicines = db.query(Medicine).order_by(Medicine.id).all()
    inventory_map = load_inventory_basis(db, [medicine.id for medicine in medicines])
    history = load_historical_lookup(db, [medicine.id for medicine in medicines])

    forecasts = []
    for medicine in medicines:
        inventory = inventory_map.get(medicine.id)
        if inventory is None:
            continue
        features = build_medicine_features(medicine, inventory, history.get(medicine.id))
        if features is None:
            continue

        predicted_demand, prediction_method = run_prediction_with_method(features)
        baseline = features["Avg_Last_30_Days_Sales"]
        if baseline == 0:
            trend, growth = "stable", 0.0
        else:
            ratio = (predicted_demand - baseline) / baseline
            trend = "up" if ratio > 0.10 else "down" if ratio < -0.10 else "stable"
            growth = round(ratio * 100, 1)

        forecasts.append(ForecastItem(
            medicine_id=medicine.id,
            medicine_name=medicine.medicine_name,
            current_stock=features["Current_Stock"],
            current_demand=int(round(baseline)),
            predicted_demand=predicted_demand,
            confidence=None,
            trend=trend,
            growth_percentage=growth,
            prediction_method=prediction_method,
            inventory_source=inventory.record_source,
            inventory_as_of=inventory.observed_on if inventory.record_source == "dataset_snapshot" else None,
        ))

    return ForecastResponse(
        forecasts=forecasts,
        model_accuracy=None,
        # Keep accepting the legacy query parameter, but do not imply it changes
        # the trained Future_Demand target or makes it a monthly forecast.
        horizon_months=None,
    )


@router.get("/chart-data")
def get_chart_data(db: Session = Depends(get_db)):
    """Return observed monthly units and explicitly labeled estimated gross value."""
    rows = (
        db.query(MedicineDailyRecord, Medicine.price)
        .join(Medicine, Medicine.id == MedicineDailyRecord.medicine_id)
        .order_by(MedicineDailyRecord.observed_on)
        .all()
    )
    totals: dict[tuple[int, int], dict[str, float]] = defaultdict(lambda: {"units": 0.0, "gross": 0.0})
    for record, price in rows:
        key = (record.observed_on.year, record.observed_on.month)
        totals[key]["units"] += record.quantity_sold
        totals[key]["gross"] += record.quantity_sold * float(price or 0)

    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    monthly = [
        {
            "month": f"{month_names[month - 1]} {year}",
            "total_sales": round(values["gross"], 2),
            "total_sales_basis": "estimated units sold multiplied by catalogue price",
            "total_units_sold": int(values["units"]),
            "data_type": "historical_observation",
        }
        for (year, month), values in sorted(totals.items())
    ]
    return {"monthly_sales_trend": monthly}
