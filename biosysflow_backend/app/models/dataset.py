from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database.connection import Base


class DatasetImport(Base):
    __tablename__ = "dataset_imports"

    id = Column(Integer, primary_key=True, index=True)
    dataset_name = Column(String, nullable=False)
    version = Column(String, nullable=False)
    source_file = Column(String, nullable=False)
    source_sha256 = Column(String(64), nullable=False)
    date_start = Column(Date, nullable=False)
    date_end = Column(Date, nullable=False)
    record_count = Column(Integer, nullable=False)
    imported_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("dataset_name", "source_sha256", name="uq_dataset_import_name_sha256"),
    )


class DatasetSupplierLabel(Base):
    __tablename__ = "dataset_supplier_labels"

    id = Column(Integer, primary_key=True, index=True)
    dataset_import_id = Column(Integer, ForeignKey("dataset_imports.id"), nullable=False)
    supplier_name = Column(String, nullable=False)

    dataset_import = relationship("DatasetImport")
    __table_args__ = (
        UniqueConstraint("dataset_import_id", "supplier_name", name="uq_dataset_supplier_import_name"),
    )


class MedicineDailyRecord(Base):
    __tablename__ = "medicine_daily_records"

    id = Column(Integer, primary_key=True, index=True)
    medicine_id = Column(Integer, ForeignKey("medicines.id"), nullable=False)
    dataset_import_id = Column(Integer, ForeignKey("dataset_imports.id"), nullable=False)
    supplier_label_id = Column(Integer, ForeignKey("dataset_supplier_labels.id"), nullable=False)
    observed_on = Column(Date, nullable=False)

    current_stock = Column(Integer, nullable=False)
    quantity_sold = Column(Integer, nullable=False)
    supplier_lead_time = Column(Integer, nullable=False)
    batch_number = Column(String, nullable=False)
    manufacturing_date = Column(Date, nullable=False)
    expiry_date = Column(Date, nullable=False)
    days_to_expiry = Column(Integer, nullable=False)
    season = Column(String, nullable=False)
    month = Column(Integer, nullable=False)
    is_festival = Column(Integer, nullable=False)
    avg_last_7_days_sales = Column(Float, nullable=False)
    avg_last_30_days_sales = Column(Float, nullable=False)
    safety_stock = Column(Integer, nullable=False)
    reorder_level = Column(Integer, nullable=False)
    future_demand = Column(Integer, nullable=False)
    stock_status = Column(String, nullable=False)
    expiry_risk = Column(String, nullable=False)
    reorder_required = Column(String, nullable=False)
    recommended_reorder_qty = Column(Integer, nullable=False)
    demand_level = Column(String, nullable=False)
    stock_cover_days = Column(Float, nullable=False)
    criticality_level = Column(String, nullable=False)

    medicine = relationship("Medicine", backref="daily_records")
    dataset_import = relationship("DatasetImport")
    supplier_label = relationship("DatasetSupplierLabel")

    __table_args__ = (
        UniqueConstraint("medicine_id", "observed_on", name="uq_medicine_daily_records_medicine_date"),
        Index("ix_medicine_daily_records_observed_on", "observed_on"),
        Index("ix_medicine_daily_records_import_id", "dataset_import_id"),
    )
