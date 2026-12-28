"""add source dataset identity and historical research observations

Revision ID: b7d9f15a6c20
Revises: c652e47acb4d
Create Date: 2026-12-28 14:30:00.000000
"""
from alembic import op
import sqlalchemy as sa


revision = "b7d9f15a6c20"
down_revision = "c652e47acb4d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("medicines", sa.Column("source_dataset_id", sa.Integer(), nullable=True))
    op.add_column("medicines", sa.Column("storage_requirements", sa.String(), nullable=True))
    op.create_index("ix_medicines_source_dataset_id", "medicines", ["source_dataset_id"], unique=True)

    op.add_column(
        "inventory",
        sa.Column("record_source", sa.String(), nullable=False, server_default="operational"),
    )
    op.add_column("inventory", sa.Column("observed_on", sa.Date(), nullable=True))

    op.create_table(
        "dataset_imports",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("dataset_name", sa.String(), nullable=False),
        sa.Column("version", sa.String(), nullable=False),
        sa.Column("source_file", sa.String(), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=False),
        sa.Column("date_start", sa.Date(), nullable=False),
        sa.Column("date_end", sa.Date(), nullable=False),
        sa.Column("record_count", sa.Integer(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.UniqueConstraint("dataset_name", "source_sha256", name="uq_dataset_import_name_sha256"),
    )
    op.create_index("ix_dataset_imports_id", "dataset_imports", ["id"])

    op.create_table(
        "dataset_supplier_labels",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("dataset_import_id", sa.Integer(), nullable=False),
        sa.Column("supplier_name", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_import_id"], ["dataset_imports.id"]),
        sa.UniqueConstraint("dataset_import_id", "supplier_name", name="uq_dataset_supplier_import_name"),
    )
    op.create_index("ix_dataset_supplier_labels_id", "dataset_supplier_labels", ["id"])

    op.create_table(
        "medicine_daily_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("medicine_id", sa.Integer(), nullable=False),
        sa.Column("dataset_import_id", sa.Integer(), nullable=False),
        sa.Column("supplier_label_id", sa.Integer(), nullable=False),
        sa.Column("observed_on", sa.Date(), nullable=False),
        sa.Column("current_stock", sa.Integer(), nullable=False),
        sa.Column("quantity_sold", sa.Integer(), nullable=False),
        sa.Column("supplier_lead_time", sa.Integer(), nullable=False),
        sa.Column("batch_number", sa.String(), nullable=False),
        sa.Column("manufacturing_date", sa.Date(), nullable=False),
        sa.Column("expiry_date", sa.Date(), nullable=False),
        sa.Column("days_to_expiry", sa.Integer(), nullable=False),
        sa.Column("season", sa.String(), nullable=False),
        sa.Column("month", sa.Integer(), nullable=False),
        sa.Column("is_festival", sa.Integer(), nullable=False),
        sa.Column("avg_last_7_days_sales", sa.Float(), nullable=False),
        sa.Column("avg_last_30_days_sales", sa.Float(), nullable=False),
        sa.Column("safety_stock", sa.Integer(), nullable=False),
        sa.Column("reorder_level", sa.Integer(), nullable=False),
        sa.Column("future_demand", sa.Integer(), nullable=False),
        sa.Column("stock_status", sa.String(), nullable=False),
        sa.Column("expiry_risk", sa.String(), nullable=False),
        sa.Column("reorder_required", sa.String(), nullable=False),
        sa.Column("recommended_reorder_qty", sa.Integer(), nullable=False),
        sa.Column("demand_level", sa.String(), nullable=False),
        sa.Column("stock_cover_days", sa.Float(), nullable=False),
        sa.Column("criticality_level", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["medicine_id"], ["medicines.id"]),
        sa.ForeignKeyConstraint(["dataset_import_id"], ["dataset_imports.id"]),
        sa.ForeignKeyConstraint(["supplier_label_id"], ["dataset_supplier_labels.id"]),
        sa.UniqueConstraint("medicine_id", "observed_on", name="uq_medicine_daily_records_medicine_date"),
    )
    op.create_index("ix_medicine_daily_records_id", "medicine_daily_records", ["id"])
    op.create_index("ix_medicine_daily_records_observed_on", "medicine_daily_records", ["observed_on"])
    op.create_index("ix_medicine_daily_records_import_id", "medicine_daily_records", ["dataset_import_id"])


def downgrade() -> None:
    op.drop_index("ix_medicine_daily_records_import_id", table_name="medicine_daily_records")
    op.drop_index("ix_medicine_daily_records_observed_on", table_name="medicine_daily_records")
    op.drop_index("ix_medicine_daily_records_id", table_name="medicine_daily_records")
    op.drop_table("medicine_daily_records")
    op.drop_index("ix_dataset_supplier_labels_id", table_name="dataset_supplier_labels")
    op.drop_table("dataset_supplier_labels")
    op.drop_index("ix_dataset_imports_id", table_name="dataset_imports")
    op.drop_table("dataset_imports")
    op.drop_column("inventory", "observed_on")
    op.drop_column("inventory", "record_source")
    op.drop_index("ix_medicines_source_dataset_id", table_name="medicines")
    op.drop_column("medicines", "storage_requirements")
    op.drop_column("medicines", "source_dataset_id")
