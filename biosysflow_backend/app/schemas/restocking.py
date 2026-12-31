from pydantic import BaseModel


class RestockItem(BaseModel):
    medicine_id: int
    medicine_name: str
    current_stock: int
    predicted_demand: int
    safety_stock: int
    recommended_reorder_qty: int
    priority_level: str
    supplier_name: str
    order_status: str
    prediction_method: str = "model"
    inventory_source: str = "operational"

class RestockResponse(BaseModel):
    recommendations: list[RestockItem]
    total_estimated_cost: float
    critical_count: int
    high_priority_count: int
    evaluated_medicines: int = 0
    skipped_incomplete_data: int = 0
