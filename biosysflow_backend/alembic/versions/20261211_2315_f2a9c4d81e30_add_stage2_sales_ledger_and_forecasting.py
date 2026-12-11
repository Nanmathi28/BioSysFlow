"""add stage2 sales ledger and forecasting tables

Revision ID: f2a9c4d81e30
Revises: c652e47acb4d
Create Date: 2026-12-11 23:15:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "f2a9c4d81e30"
down_revision = "c652e47acb4d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "medicine_sales_transactions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("medicine_id", sa.Integer(), nullable=False),
        sa.Column("sale_date", sa.Date(), nullable=False),
        sa.Column("quantity_sold", sa.Float(), nullable=False),
        sa.Column("unit_price", sa.Float(), nullable=True),
        sa.Column("transaction_type", sa.String(length=24), server_default="sale_standard", nullable=False),
        sa.Column("source_channel", sa.String(length=24), nullable=False),
        sa.Column("source_order_id", sa.Integer(), nullable=True),
        sa.Column("external_tx_ref", sa.String(length=64), nullable=True),
        sa.Column("recorded_by_user_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["medicine_id"], ["medicines.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["source_order_id"], ["orders.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["recorded_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "transaction_type IN ('sale_standard', 'return_void', 'adjustment')",
            name="ck_mst_transaction_type",
        ),
        sa.CheckConstraint(
            "source_channel IN ('online_order', 'pos_counter', 'pos_import')",
            name="ck_mst_source_channel",
        ),
        sa.CheckConstraint(
            "(transaction_type = 'sale_standard' AND quantity_sold > 0) OR "
            "(transaction_type <> 'sale_standard' AND quantity_sold <> 0)",
            name="ck_mst_quantity_valid",
        ),
        sa.CheckConstraint("unit_price IS NULL OR unit_price >= 0", name="ck_mst_unit_price_nonneg"),
    )
    op.create_index(
        "uq_mst_source_order_med",
        "medicine_sales_transactions",
        ["source_order_id", "medicine_id"],
        unique=True,
        postgresql_where=sa.text("source_order_id IS NOT NULL"),
    )
    op.create_index(
        "uq_mst_external_tx_ref",
        "medicine_sales_transactions",
        ["external_tx_ref"],
        unique=True,
        postgresql_where=sa.text("external_tx_ref IS NOT NULL"),
    )
    op.create_index(
        "idx_mst_med_date_std",
        "medicine_sales_transactions",
        ["medicine_id", "sale_date"],
        unique=False,
        postgresql_where=sa.text("transaction_type = 'sale_standard'"),
    )

    op.create_table(
        "forecast_model_runs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("run_uuid", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=64), server_default="tsb", nullable=False),
        sa.Column("model_version", sa.String(length=32), server_default="biosysflow_tsb_v1", nullable=False),
        sa.Column("alpha", sa.Float(), server_default="0.2", nullable=False),
        sa.Column("beta", sa.Float(), server_default="0.2", nullable=False),
        sa.Column("forecast_origin_week_start", sa.Date(), nullable=False),
        sa.Column("trigger_source", sa.String(length=32), server_default="admin_manual", nullable=False),
        sa.Column("medicines_evaluated", sa.Integer(), server_default="0", nullable=False),
        sa.Column("tsb_primary_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("fallback_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("insufficient_history_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("status", sa.String(length=24), server_default="running", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_uuid", name="uq_fmr_run_uuid"),
        sa.CheckConstraint("alpha > 0 AND alpha <= 1", name="ck_fmr_alpha_range"),
        sa.CheckConstraint("beta > 0 AND beta <= 1", name="ck_fmr_beta_range"),
        sa.CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_fmr_status"),
        sa.CheckConstraint("medicines_evaluated >= 0", name="ck_fmr_meds_eval_nonneg"),
    )
    op.create_index(
        "idx_fmr_origin_created",
        "forecast_model_runs",
        ["forecast_origin_week_start", "created_at"],
        unique=False,
    )

    op.create_table(
        "weekly_demand_forecasts",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("medicine_id", sa.Integer(), nullable=False),
        sa.Column("forecast_origin_week_start", sa.Date(), nullable=False),
        sa.Column("target_week_start", sa.Date(), nullable=False),
        sa.Column("horizon_weeks", sa.SmallInteger(), nullable=False),
        sa.Column("predicted_qty", sa.Float(), nullable=True),
        sa.Column("model_used", sa.String(length=32), nullable=False),
        sa.Column("fallback_tier", sa.String(length=32), nullable=False),
        sa.Column("fallback_reason", sa.String(length=64), nullable=False),
        sa.Column("forecast_status", sa.String(length=24), nullable=False),
        sa.Column("observed_span_weeks", sa.SmallInteger(), server_default="0", nullable=False),
        sa.Column("tsb_level_state", sa.Float(), nullable=True),
        sa.Column("tsb_prob_state", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["forecast_model_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["medicine_id"], ["medicines.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "medicine_id",
            "forecast_origin_week_start",
            "horizon_weeks",
            name="uq_wdf_med_origin_horizon",
        ),
        sa.CheckConstraint("horizon_weeks >= 1 AND horizon_weeks <= 8", name="ck_wdf_horizon_range"),
        sa.CheckConstraint("predicted_qty IS NULL OR predicted_qty >= 0", name="ck_wdf_pred_nonneg"),
        sa.CheckConstraint("observed_span_weeks >= 0", name="ck_wdf_span_nonneg"),
        sa.CheckConstraint(
            "tsb_prob_state IS NULL OR (tsb_prob_state >= 0 AND tsb_prob_state <= 1)",
            name="ck_wdf_prob_range",
        ),
        sa.CheckConstraint(
            "model_used IN ('tsb', 'moving_avg_4w', 'short_history_mean', 'none')",
            name="ck_wdf_model_used",
        ),
        sa.CheckConstraint(
            "forecast_status IN ('ok', 'low_confidence', 'fallback', 'insufficient_history')",
            name="ck_wdf_forecast_status",
        ),
        sa.CheckConstraint(
            "(fallback_tier = 'tier_3_null_insufficient' AND predicted_qty IS NULL) OR "
            "(fallback_tier <> 'tier_3_null_insufficient' AND predicted_qty IS NOT NULL)",
            name="ck_wdf_null_consistency",
        ),
    )
    op.create_index(
        "idx_wdf_origin_horizon",
        "weekly_demand_forecasts",
        ["forecast_origin_week_start", "horizon_weeks", "medicine_id"],
        unique=False,
    )
    op.create_index(
        "idx_wdf_med_target",
        "weekly_demand_forecasts",
        ["medicine_id", "target_week_start"],
        unique=False,
    )

    op.create_table(
        "forecast_evaluations",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("forecast_id", sa.BigInteger(), nullable=False),
        sa.Column("medicine_id", sa.Integer(), nullable=False),
        sa.Column("target_week_start", sa.Date(), nullable=False),
        sa.Column("horizon_weeks", sa.SmallInteger(), nullable=False),
        sa.Column("actual_qty", sa.Float(), nullable=False),
        sa.Column("predicted_qty", sa.Float(), nullable=False),
        sa.Column("abs_error", sa.Float(), nullable=False),
        sa.Column("signed_error", sa.Float(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["forecast_id"], ["weekly_demand_forecasts.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["medicine_id"], ["medicines.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("forecast_id", name="uq_fe_forecast_id"),
        sa.CheckConstraint("horizon_weeks >= 1 AND horizon_weeks <= 8", name="ck_fe_horizon_range"),
        sa.CheckConstraint("actual_qty >= 0", name="ck_fe_actual_nonneg"),
        sa.CheckConstraint("predicted_qty >= 0", name="ck_fe_pred_nonneg"),
        sa.CheckConstraint("abs_error >= 0", name="ck_fe_abs_err_nonneg"),
    )
    op.create_index(
        "idx_fe_med_target",
        "forecast_evaluations",
        ["medicine_id", "target_week_start"],
        unique=False,
    )

    op.create_table(
        "medicine_external_mappings",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("medicine_id", sa.Integer(), nullable=False),
        sa.Column("external_system", sa.String(length=32), nullable=False),
        sa.Column("external_code", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["medicine_id"], ["medicines.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("medicine_id", name="uq_mem_medicine_id"),
        sa.UniqueConstraint("external_system", "external_code", name="uq_mem_system_code"),
    )


def downgrade() -> None:
    op.drop_table("medicine_external_mappings")
    op.drop_index("idx_fe_med_target", table_name="forecast_evaluations")
    op.drop_table("forecast_evaluations")
    op.drop_index("idx_wdf_med_target", table_name="weekly_demand_forecasts")
    op.drop_index("idx_wdf_origin_horizon", table_name="weekly_demand_forecasts")
    op.drop_table("weekly_demand_forecasts")
    op.drop_index("idx_fmr_origin_created", table_name="forecast_model_runs")
    op.drop_table("forecast_model_runs")
    op.drop_index("idx_mst_med_date_std", table_name="medicine_sales_transactions")
    op.drop_index("uq_mst_external_tx_ref", table_name="medicine_sales_transactions")
    op.drop_index("uq_mst_source_order_med", table_name="medicine_sales_transactions")
    op.drop_table("medicine_sales_transactions")
