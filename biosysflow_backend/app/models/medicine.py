from sqlalchemy import Column, Integer, String, DateTime, Text, Float
from sqlalchemy.sql import func
from app.database.connection import Base


class Medicine(Base):
    __tablename__ = "medicines"
    
    id = Column(Integer, primary_key=True, index=True)
    source_dataset_id = Column(Integer, unique=True, index=True, nullable=True)
    medicine_name = Column(String, nullable=False)
    category = Column(String, nullable=False)
    manufacturer = Column(String, nullable=False)
    medicine_form = Column(String, nullable=True)
    price = Column(Float, nullable=True)
    description = Column(Text, nullable=True)
    storage_requirements = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
