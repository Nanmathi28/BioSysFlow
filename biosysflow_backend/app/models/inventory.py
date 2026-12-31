from sqlalchemy import Column, Integer, Date, DateTime, String, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database.connection import Base
import enum


# Dataset snapshots are historical; demo inventory is separately identifiable
# and can participate in the demo forecast and restock views.
OPERATIONAL_RECORD_SOURCES = ("operational", "demo_operational")


class StockStatus(str, enum.Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class Inventory(Base):
    __tablename__ = "inventory"
    
    id = Column(Integer, primary_key=True, index=True)
    medicine_id = Column(Integer, ForeignKey("medicines.id"), nullable=False)
    current_stock = Column(Integer, default=0, nullable=False)
    reorder_level = Column(Integer, default=10, nullable=False)
    safety_stock = Column(Integer, default=5, nullable=False)
    stock_status = Column(String, default=StockStatus.GREEN, nullable=False)
    batch_number = Column(String, nullable=True)
    expiry_date = Column(DateTime, nullable=True)
    record_source = Column(String, nullable=False, default="operational", server_default="operational")
    observed_on = Column(Date, nullable=True)
    
    updated_at = Column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now()
    )
    
    medicine = relationship("Medicine", backref="inventory")
