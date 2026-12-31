from pydantic import BaseModel, ConfigDict
from typing import List
from datetime import date


class ForecastItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    medicine_id: int
    medicine_name: str
    current_stock: int
    current_demand: int          # Quantity_Sold from dataset (historical)
    predicted_demand: int
    confidence: float | None
    trend: str                   # "up" | "down" | "stable"
    growth_percentage: float
    prediction_method: str = "model"
    inventory_source: str = "operational"
    inventory_as_of: date | None = None
class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    forecasts: List[ForecastItem]
    model_accuracy: float | None
    horizon_months: int | None
