from pydantic import BaseModel
from typing import List


class CategoryDistribution(BaseModel):
    category: str
    count: int
    color: str


class StockStatusDistribution(BaseModel):
    name: str
    value: int
    color: str


class ExpiryRiskDistribution(BaseModel):
    range: str
    count: int
    color: str

class LossByCategory(BaseModel):
    category: str
    loss: float


class MonthlyTrend(BaseModel):
    month: str
    value: int
    data_type: str = "historical_observation"


class SupplierPerformance(BaseModel):
    supplier_id: int
    supplier_name: str
    reliability: float
    medicines_count: int


class DatasetSnapshotSummary(BaseModel):
    observation_count: int
    stock_units: int
    as_of: str | None
    expiry_within_30_days_at_observation: int
    expiry_within_90_days_at_observation: int


class AnalyticsResponse(BaseModel):
    category_distribution: List[CategoryDistribution]
    stock_status_distribution: List[StockStatusDistribution]
    expiry_risk_distribution: List[ExpiryRiskDistribution]
    loss_by_category: List[LossByCategory]
    monthly_trends: List[MonthlyTrend]
    supplier_performance: List[SupplierPerformance]
    dataset_snapshot_summary: DatasetSnapshotSummary
