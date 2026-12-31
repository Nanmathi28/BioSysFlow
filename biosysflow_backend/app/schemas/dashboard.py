from pydantic import BaseModel
from datetime import date


class DashboardSummary(BaseModel):
    total_medicines: int
    total_inventory_items: int
    demo_inventory_items: int = 0
    low_stock_items: int
    critical_stock_items: int
    near_expiry_items: int
    total_suppliers: int
    dataset_snapshot_items: int = 0
    dataset_snapshot_as_of: date | None = None
