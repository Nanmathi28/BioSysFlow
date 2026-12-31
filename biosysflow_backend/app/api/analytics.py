from collections import defaultdict
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.database.connection import get_db
from app.models.dataset import MedicineDailyRecord
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.models.supplier import Supplier
from app.schemas.analytics import (
    AnalyticsResponse,
    CategoryDistribution,
    ExpiryRiskDistribution,
    MonthlyTrend,
    StockStatusDistribution,
    SupplierPerformance,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


def calculate_stock_status(current_stock: int, reorder_level: int, safety_stock: int) -> str:
    if current_stock <= safety_stock:
        return "RED"
    if current_stock <= reorder_level:
        return "YELLOW"
    return "GREEN"


@router.get("", response_model=AnalyticsResponse)
def get_analytics(db: Session = Depends(get_db)):
    operational = Inventory.record_source == "operational"

    category_rows = (
        db.query(Medicine.category, func.sum(Inventory.current_stock))
        .join(Inventory, Inventory.medicine_id == Medicine.id)
        .filter(operational)
        .group_by(Medicine.category)
        .all()
    )
    category_colors = {
        "Analgesics": "#3b82f6", "Antibiotics": "#10b981", "Antihistamines": "#f59e0b",
        "Diabetes": "#8b5cf6", "Cardiovascular": "#ef4444", "Gastroenterology": "#06b6d4",
        "Vitamins": "#ec4899", "Respiratory": "#14b8a6", "Steroids": "#f97316",
    }
    category_distribution = [
        CategoryDistribution(category=category, count=int(stock or 0), color=category_colors.get(category, "#6b7280"))
        for category, stock in category_rows
    ]

    inventories = db.query(Inventory).filter(operational).all()
    status_counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
    for item in inventories:
        status_counts[calculate_stock_status(item.current_stock, item.reorder_level, item.safety_stock)] += 1
    stock_status_distribution = [
        StockStatusDistribution(name="Green", value=status_counts["GREEN"], color="#22c55e"),
        StockStatusDistribution(name="Yellow", value=status_counts["YELLOW"], color="#f59e0b"),
        StockStatusDistribution(name="Red", value=status_counts["RED"], color="#ef4444"),
    ]

    now = datetime.now()
    critical_date = now + timedelta(days=30)
    warning_end = now + timedelta(days=60)
    safe_date = now + timedelta(days=90)
    expiry_ranges = [
        ("< 30 days", None, critical_date, "#ef4444"),
        ("31-60 days", critical_date, warning_end, "#f59e0b"),
        ("61-90 days", warning_end, safe_date, "#3b82f6"),
        ("> 90 days", safe_date, None, "#22c55e"),
    ]
    expiry_risk_distribution = []
    for label, lower, upper, color in expiry_ranges:
        query = db.query(func.count(Inventory.id)).filter(operational, Inventory.expiry_date.isnot(None))
        if lower is not None:
            query = query.filter(Inventory.expiry_date > lower)
        if upper is not None:
            query = query.filter(Inventory.expiry_date <= upper)
        expiry_risk_distribution.append(
            ExpiryRiskDistribution(range=label, count=query.scalar() or 0, color=color)
        )

    loss_by_category: dict[str, float] = defaultdict(float)
    for inventory in db.query(Inventory).options(joinedload(Inventory.medicine)).filter(operational).all():
        if inventory.expiry_date is None or inventory.medicine is None or inventory.medicine.price is None:
            continue
        if (inventory.expiry_date - now).days <= 90:
            loss_by_category[inventory.medicine.category] += inventory.current_stock * float(inventory.medicine.price)
    loss_by_category_data = [
        {"category": category, "loss": round(loss, 2)}
        for category, loss in sorted(loss_by_category.items())
    ]

    monthly_units: dict[tuple[int, int], int] = defaultdict(int)
    history = db.query(MedicineDailyRecord.observed_on, MedicineDailyRecord.quantity_sold).all()
    for observed_on, quantity_sold in history:
        monthly_units[(observed_on.year, observed_on.month)] += quantity_sold
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    monthly_trends = [
        MonthlyTrend(month=f"{month_names[month - 1]} {year}", value=units, data_type="historical_observation")
        for (year, month), units in sorted(monthly_units.items())
    ]

    suppliers = db.query(Supplier).all()
    supplier_performance = [
        SupplierPerformance(
            supplier_id=supplier.id,
            supplier_name=supplier.supplier_name,
            reliability=float(supplier.reliability_score or 80),
            medicines_count=0,
        )
        for supplier in suppliers
    ]

    snapshot_rows = db.query(Inventory).filter(
        Inventory.record_source == "dataset_snapshot"
    ).all()
    latest_snapshot_date = max((row.observed_on for row in snapshot_rows if row.observed_on), default=None)
    expiry_30 = expiry_90 = 0
    for row in snapshot_rows:
        if row.expiry_date is None or row.observed_on is None:
            continue
        expiry_day = row.expiry_date.date() if isinstance(row.expiry_date, datetime) else row.expiry_date
        days_at_observation = (expiry_day - row.observed_on).days
        expiry_30 += 0 <= days_at_observation <= 30
        expiry_90 += 0 <= days_at_observation <= 90

    return AnalyticsResponse(
        category_distribution=category_distribution,
        stock_status_distribution=stock_status_distribution,
        expiry_risk_distribution=expiry_risk_distribution,
        loss_by_category=loss_by_category_data,
        monthly_trends=monthly_trends,
        supplier_performance=supplier_performance,
        dataset_snapshot_summary={
            "observation_count": len(snapshot_rows),
            "stock_units": sum(row.current_stock for row in snapshot_rows),
            "as_of": latest_snapshot_date.isoformat() if latest_snapshot_date else None,
            "expiry_within_30_days_at_observation": expiry_30,
            "expiry_within_90_days_at_observation": expiry_90,
        },
    )
