"""
Additive Stage 2 SQLAlchemy models for BioSysFlow unified sales ledger and weekly
TSB demand forecasting.

All production entities key strictly to `medicines.id` (`INTEGER FK`) and never mix
Mendeley 2015 research identifiers (`KD_OBAT`) with live production transactions.
"""
from __future__ import annotations

import uuid

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database.connection import Base

BIGINT_SQLITE_PK = BigInteger().with_variant(Integer, "sqlite")


class MedicineSalesTransaction(Base):
    """Unified production sales ledger combining counter POS sales and fulfilled online orders."""

    __tablename__ = "medicine_sales_transactions"

    id = Column(BIGINT_SQLITE_PK, primary_key=True, autoincrement=True)
    medicine_id = Column(Integer, ForeignKey("medicines.id", ondelete="RESTRICT"), nullable=False)
    sale_date = Column(Date, nullable=False)
    quantity_sold = Column(Float, nullable=False)
    unit_price = Column(Float, nullable=True)
    transaction_type = Column(String(24), nullable=False, server_default="sale_standard")
    source_channel = Column(String(24), nullable=False)
    source_order_id = Column(Integer, ForeignKey("orders.id", ondelete="SET NULL"), nullable=True)
    external_tx_ref = Column(String(64), nullable=True)
    recorded_by_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    medicine = relationship("Medicine")
    source_order = relationship("Order")
    recorded_by = relationship("User")

    __table_args__ = (
        CheckConstraint(
            "transaction_type IN ('sale_standard', 'return_void', 'adjustment')",
            name="ck_mst_transaction_type",
        ),
        CheckConstraint(
            "source_channel IN ('online_order', 'pos_counter', 'pos_import')",
            name="ck_mst_source_channel",
        ),
        CheckConstraint(
            "(transaction_type = 'sale_standard' AND quantity_sold > 0) OR "
            "(transaction_type <> 'sale_standard' AND quantity_sold <> 0)",
            name="ck_mst_quantity_valid",
        ),
        CheckConstraint("unit_price IS NULL OR unit_price >= 0", name="ck_mst_unit_price_nonneg"),
        Index(
            "uq_mst_source_order_med",
            "source_order_id",
            "medicine_id",
            unique=True,
            postgresql_where=text("source_order_id IS NOT NULL"),
            sqlite_where=text("source_order_id IS NOT NULL"),
        ),
        Index(
            "uq_mst_external_tx_ref",
            "external_tx_ref",
            unique=True,
            postgresql_where=text("external_tx_ref IS NOT NULL"),
            sqlite_where=text("external_tx_ref IS NOT NULL"),
        ),
        Index(
            "idx_mst_med_date_std",
            "medicine_id",
            "sale_date",
            postgresql_where=text("transaction_type = 'sale_standard'"),
            sqlite_where=text("transaction_type = 'sale_standard'"),
        ),
    )


class ForecastModelRun(Base):
    """Immutable audit record of each weekly TSB batch forecast execution."""

    __tablename__ = "forecast_model_runs"

    id = Column(BIGINT_SQLITE_PK, primary_key=True, autoincrement=True)
    run_uuid = Column(String(36), nullable=False, unique=True, default=lambda: str(uuid.uuid4()))
    model_name = Column(String(64), nullable=False, server_default="tsb")
    model_version = Column(String(32), nullable=False, server_default="biosysflow_tsb_v1")
    alpha = Column(Float, nullable=False, server_default="0.2")
    beta = Column(Float, nullable=False, server_default="0.2")
    forecast_origin_week_start = Column(Date, nullable=False)
    trigger_source = Column(String(32), nullable=False, server_default="admin_manual")
    medicines_evaluated = Column(Integer, nullable=False, server_default="0")
    tsb_primary_count = Column(Integer, nullable=False, server_default="0")
    fallback_count = Column(Integer, nullable=False, server_default="0")
    insufficient_history_count = Column(Integer, nullable=False, server_default="0")
    status = Column(String(24), nullable=False, server_default="running")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    forecasts = relationship("WeeklyDemandForecast", back_populates="run", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("alpha > 0 AND alpha <= 1", name="ck_fmr_alpha_range"),
        CheckConstraint("beta > 0 AND beta <= 1", name="ck_fmr_beta_range"),
        CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_fmr_status"),
        CheckConstraint("medicines_evaluated >= 0", name="ck_fmr_meds_eval_nonneg"),
        Index("idx_fmr_origin_created", "forecast_origin_week_start", "created_at"),
    )


class WeeklyDemandForecast(Base):
    """Weekly SKU-level operational (h=1) and planning (h=2..8) demand forecast records."""

    __tablename__ = "weekly_demand_forecasts"

    id = Column(BIGINT_SQLITE_PK, primary_key=True, autoincrement=True)
    run_id = Column(BIGINT_SQLITE_PK, ForeignKey("forecast_model_runs.id", ondelete="CASCADE"), nullable=False)
    medicine_id = Column(Integer, ForeignKey("medicines.id", ondelete="CASCADE"), nullable=False)
    forecast_origin_week_start = Column(Date, nullable=False)
    target_week_start = Column(Date, nullable=False)
    horizon_weeks = Column(SmallInteger, nullable=False)
    predicted_qty = Column(Float, nullable=True)
    model_used = Column(String(32), nullable=False)
    fallback_tier = Column(String(32), nullable=False)
    fallback_reason = Column(String(64), nullable=False)
    forecast_status = Column(String(24), nullable=False)
    observed_span_weeks = Column(SmallInteger, nullable=False, server_default="0")
    tsb_level_state = Column(Float, nullable=True)
    tsb_prob_state = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    run = relationship("ForecastModelRun", back_populates="forecasts")
    medicine = relationship("Medicine")
    evaluation = relationship("ForecastEvaluation", back_populates="forecast", uselist=False, cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("medicine_id", "forecast_origin_week_start", "horizon_weeks", name="uq_wdf_med_origin_horizon"),
        CheckConstraint("horizon_weeks >= 1 AND horizon_weeks <= 8", name="ck_wdf_horizon_range"),
        CheckConstraint("predicted_qty IS NULL OR predicted_qty >= 0", name="ck_wdf_pred_nonneg"),
        CheckConstraint("observed_span_weeks >= 0", name="ck_wdf_span_nonneg"),
        CheckConstraint("tsb_prob_state IS NULL OR (tsb_prob_state >= 0 AND tsb_prob_state <= 1)", name="ck_wdf_prob_range"),
        CheckConstraint(
            "model_used IN ('tsb', 'moving_avg_4w', 'short_history_mean', 'none')",
            name="ck_wdf_model_used",
        ),
        CheckConstraint(
            "forecast_status IN ('ok', 'low_confidence', 'fallback', 'insufficient_history')",
            name="ck_wdf_forecast_status",
        ),
        CheckConstraint(
            "(fallback_tier = 'tier_3_null_insufficient' AND predicted_qty IS NULL) OR "
            "(fallback_tier <> 'tier_3_null_insufficient' AND predicted_qty IS NOT NULL)",
            name="ck_wdf_null_consistency",
        ),
        Index("idx_wdf_origin_horizon", "forecast_origin_week_start", "horizon_weeks", "medicine_id"),
        Index("idx_wdf_med_target", "medicine_id", "target_week_start"),
    )


class ForecastEvaluation(Base):
    """Post-week-close actual-vs-predicted evaluation metrics for monitoring."""

    __tablename__ = "forecast_evaluations"

    id = Column(BIGINT_SQLITE_PK, primary_key=True, autoincrement=True)
    forecast_id = Column(
        BIGINT_SQLITE_PK,
        ForeignKey("weekly_demand_forecasts.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    medicine_id = Column(Integer, ForeignKey("medicines.id", ondelete="CASCADE"), nullable=False)
    target_week_start = Column(Date, nullable=False)
    horizon_weeks = Column(SmallInteger, nullable=False)
    actual_qty = Column(Float, nullable=False)
    predicted_qty = Column(Float, nullable=False)
    abs_error = Column(Float, nullable=False)
    signed_error = Column(Float, nullable=False)
    evaluated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    forecast = relationship("WeeklyDemandForecast", back_populates="evaluation")
    medicine = relationship("Medicine")

    __table_args__ = (
        CheckConstraint("horizon_weeks >= 1 AND horizon_weeks <= 8", name="ck_fe_horizon_range"),
        CheckConstraint("actual_qty >= 0", name="ck_fe_actual_nonneg"),
        CheckConstraint("predicted_qty >= 0", name="ck_fe_pred_nonneg"),
        CheckConstraint("abs_error >= 0", name="ck_fe_abs_err_nonneg"),
        Index("idx_fe_med_target", "medicine_id", "target_week_start"),
    )


class MedicineExternalMapping(Base):
    """Optional bridge mapping `medicines.id` to external research SKUs without mixing datasets."""

    __tablename__ = "medicine_external_mappings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    medicine_id = Column(Integer, ForeignKey("medicines.id", ondelete="CASCADE"), nullable=False, unique=True)
    external_system = Column(String(32), nullable=False)
    external_code = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    medicine = relationship("Medicine")

    __table_args__ = (
        UniqueConstraint("external_system", "external_code", name="uq_mem_system_code"),
    )
