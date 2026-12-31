from pydantic import BaseModel, ConfigDict
from datetime import date, datetime
from app.models.inventory import StockStatus


class InventoryBase(BaseModel):
    medicine_id: int
    current_stock: int = 0
    reorder_level: int = 10
    safety_stock: int = 5
    batch_number: str | None = None
    expiry_date: datetime | None = None


class ExpiryItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    medicine_id: int
    medicine_name: str
    category: str
    batch_number: str | None = None
    expiry_date: datetime | None = None
    stock_status: StockStatus
    updated_at: datetime


class DatasetExpiryItemResponse(BaseModel):
    id: int
    medicine_id: int
    medicine_name: str
    category: str
    batch_number: str | None = None
    expiry_date: datetime | None = None
    observed_on: date | None = None
    days_to_expiry_at_observation: int | None = None
    record_source: str = "dataset_snapshot"

class InventoryCreate(InventoryBase):
    pass


class InventoryUpdate(BaseModel):
    current_stock: int | None = None
    reorder_level: int | None = None
    safety_stock: int | None = None
    batch_number: str | None = None
    expiry_date: datetime | None = None


class InventoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    medicine_id: int
    current_stock: int
    reorder_level: int
    safety_stock: int
    stock_status: StockStatus
    batch_number: str | None = None
    expiry_date: datetime | None = None
    record_source: str = "operational"
    observed_on: date | None = None
    updated_at: datetime
