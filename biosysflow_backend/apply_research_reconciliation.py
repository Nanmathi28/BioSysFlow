"""Apply the forward-only research-schema reconciliation outside Alembic.

This runner deliberately preserves the database's unknown Alembic revision.
It requires the observed production revision and schema, applies additive DDL
inside one PostgreSQL transaction, and records its own idempotency marker.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url

from recovery_database import (
    ALEMBIC_BASE_REVISION,
    RECONCILIATION_ID,
    create_engine_with_process_dns,
    research_schema_is_ready,
    verify_database_identity,
)


REQUIRED_EXISTING_TABLES = {
    "alembic_version", "alerts", "forecast_evaluations", "forecast_model_runs",
    "inventory", "medicine_external_mappings", "medicine_sales_transactions",
    "medicines", "order_items", "orders", "prescriptions", "restock_requests",
    "suppliers", "users", "weekly_demand_forecasts",
}
REQUIRED_PRODUCTION_COLUMNS = {
    "medicines": {"supplier_id"},
    "suppliers": {"lead_time_days"},
    "inventory": {"manufacturing_date"},
}

DDL = (
    "CREATE TABLE IF NOT EXISTS biosysflow_recovery_migrations ("
    "migration_id varchar(80) PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())",
    "ALTER TABLE medicines ADD COLUMN IF NOT EXISTS source_dataset_id integer",
    "ALTER TABLE medicines ADD COLUMN IF NOT EXISTS storage_requirements varchar",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_medicines_source_dataset_id ON medicines (source_dataset_id)",
    "ALTER TABLE inventory ADD COLUMN IF NOT EXISTS record_source varchar NOT NULL DEFAULT 'operational'",
    "ALTER TABLE inventory ADD COLUMN IF NOT EXISTS observed_on date",
    "CREATE TABLE IF NOT EXISTS dataset_imports ("
    "id serial PRIMARY KEY, dataset_name varchar NOT NULL, version varchar NOT NULL, "
    "source_file varchar NOT NULL, source_sha256 varchar(64) NOT NULL, date_start date NOT NULL, "
    "date_end date NOT NULL, record_count integer NOT NULL, imported_at timestamptz NOT NULL DEFAULT now(), "
    "CONSTRAINT uq_dataset_import_name_sha256 UNIQUE (dataset_name, source_sha256))",
    "CREATE INDEX IF NOT EXISTS ix_dataset_imports_id ON dataset_imports (id)",
    "CREATE TABLE IF NOT EXISTS dataset_supplier_labels ("
    "id serial PRIMARY KEY, dataset_import_id integer NOT NULL, supplier_name varchar NOT NULL, "
    "CONSTRAINT fk_dataset_supplier_labels_import FOREIGN KEY (dataset_import_id) REFERENCES dataset_imports(id), "
    "CONSTRAINT uq_dataset_supplier_import_name UNIQUE (dataset_import_id, supplier_name))",
    "CREATE INDEX IF NOT EXISTS ix_dataset_supplier_labels_id ON dataset_supplier_labels (id)",
    "CREATE TABLE IF NOT EXISTS medicine_daily_records ("
    "id serial PRIMARY KEY, medicine_id integer NOT NULL, dataset_import_id integer NOT NULL, "
    "supplier_label_id integer NOT NULL, observed_on date NOT NULL, current_stock integer NOT NULL, "
    "quantity_sold integer NOT NULL, supplier_lead_time integer NOT NULL, batch_number varchar NOT NULL, "
    "manufacturing_date date NOT NULL, expiry_date date NOT NULL, days_to_expiry integer NOT NULL, "
    "season varchar NOT NULL, month integer NOT NULL, is_festival integer NOT NULL, "
    "avg_last_7_days_sales double precision NOT NULL, avg_last_30_days_sales double precision NOT NULL, "
    "safety_stock integer NOT NULL, reorder_level integer NOT NULL, future_demand integer NOT NULL, "
    "stock_status varchar NOT NULL, expiry_risk varchar NOT NULL, reorder_required varchar NOT NULL, "
    "recommended_reorder_qty integer NOT NULL, demand_level varchar NOT NULL, stock_cover_days double precision NOT NULL, "
    "criticality_level varchar NOT NULL, "
    "CONSTRAINT fk_medicine_daily_records_medicine FOREIGN KEY (medicine_id) REFERENCES medicines(id), "
    "CONSTRAINT fk_medicine_daily_records_import FOREIGN KEY (dataset_import_id) REFERENCES dataset_imports(id), "
    "CONSTRAINT fk_medicine_daily_records_supplier_label FOREIGN KEY (supplier_label_id) REFERENCES dataset_supplier_labels(id), "
    "CONSTRAINT uq_medicine_daily_records_medicine_date UNIQUE (medicine_id, observed_on))",
    "CREATE INDEX IF NOT EXISTS ix_medicine_daily_records_id ON medicine_daily_records (id)",
    "CREATE INDEX IF NOT EXISTS ix_medicine_daily_records_observed_on ON medicine_daily_records (observed_on)",
    "CREATE INDEX IF NOT EXISTS ix_medicine_daily_records_import_id ON medicine_daily_records (dataset_import_id)",
)


def target_configuration(target: str, allow_production_write: bool, environ: Any = None):
    environ = os.environ if environ is None else environ
    if target == "staging":
        values = (
            environ.get("BIOSYSFLOW_STAGING_DATABASE_URL"),
            environ.get("BIOSYSFLOW_STAGING_HOST"),
            environ.get("BIOSYSFLOW_STAGING_DATABASE_NAME"),
        )
        if not all(values) or environ.get("BIOSYSFLOW_STAGING_TARGET_ACK") != "verified-non-production":
            raise RuntimeError("Verified staging URL, host, database name, and acknowledgement are required")
        return values

    values = (
        environ.get("BIOSYSFLOW_APPROVED_PRODUCTION_DATABASE_URL"),
        environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_HOST"),
        environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_NAME"),
    )
    if (
        not allow_production_write
        or not all(values)
        or environ.get("BIOSYSFLOW_PRODUCTION_WRITE_ACK") != "authorized-by-owner"
    ):
        raise RuntimeError("Explicit production target, owner acknowledgement, and write flag are required")
    return values


def verify_production_preconditions(connection: Any) -> None:
    tables = set(inspect(connection).get_table_names(schema="public"))
    missing = REQUIRED_EXISTING_TABLES - tables
    if missing:
        raise RuntimeError("Production base schema is incomplete; reconciliation refused")
    revisions = connection.execute(text("SELECT version_num FROM public.alembic_version")).scalars().all()
    if revisions != [ALEMBIC_BASE_REVISION]:
        raise RuntimeError("Production Alembic revision is unexpected; reconciliation refused")
    for table, required_columns in REQUIRED_PRODUCTION_COLUMNS.items():
        actual = {column["name"] for column in inspect(connection).get_columns(table, schema="public")}
        if not required_columns <= actual:
            raise RuntimeError("Expected production-specific columns were not found; reconciliation refused")


def verify_research_schema(connection: Any) -> None:
    required = {
        "dataset_imports": {"id", "dataset_name", "version", "source_file", "source_sha256", "date_start", "date_end", "record_count", "imported_at"},
        "dataset_supplier_labels": {"id", "dataset_import_id", "supplier_name"},
        "medicine_daily_records": {
            "id", "medicine_id", "dataset_import_id", "supplier_label_id", "observed_on", "current_stock",
            "quantity_sold", "supplier_lead_time", "batch_number", "manufacturing_date", "expiry_date",
            "days_to_expiry", "season", "month", "is_festival", "avg_last_7_days_sales",
            "avg_last_30_days_sales", "safety_stock", "reorder_level", "future_demand", "stock_status",
            "expiry_risk", "reorder_required", "recommended_reorder_qty", "demand_level", "stock_cover_days",
            "criticality_level",
        },
    }
    for table, expected_columns in required.items():
        actual = {column["name"] for column in inspect(connection).get_columns(table, schema="public")}
        if actual != expected_columns:
            raise RuntimeError(f"Reconciled table {table} does not match the expected column set")
    for table, column in (("medicines", "source_dataset_id"), ("medicines", "storage_requirements"), ("inventory", "record_source"), ("inventory", "observed_on")):
        actual = {item["name"] for item in inspect(connection).get_columns(table, schema="public")}
        if column not in actual:
            raise RuntimeError("A required recovery column is missing")
    expected_fks = {
        ("dataset_supplier_labels", "dataset_import_id", "dataset_imports", "id"),
        ("medicine_daily_records", "medicine_id", "medicines", "id"),
        ("medicine_daily_records", "dataset_import_id", "dataset_imports", "id"),
        ("medicine_daily_records", "supplier_label_id", "dataset_supplier_labels", "id"),
    }
    actual_fks = set()
    for table in ("dataset_supplier_labels", "medicine_daily_records"):
        for foreign_key in inspect(connection).get_foreign_keys(table, schema="public"):
            actual_fks.add((table, foreign_key["constrained_columns"][0], foreign_key["referred_table"], foreign_key["referred_columns"][0]))
    if not expected_fks <= actual_fks:
        raise RuntimeError("A required research-schema foreign key is missing")
    unique_pairs = set()
    for constraint in inspect(connection).get_unique_constraints("medicine_daily_records", schema="public"):
        unique_pairs.add(tuple(constraint["column_names"]))
    if ("medicine_id", "observed_on") not in unique_pairs:
        raise RuntimeError("The unique medicine/date constraint is missing")
    marker = connection.execute(
        text("SELECT 1 FROM public.biosysflow_recovery_migrations WHERE migration_id = :id"),
        {"id": RECONCILIATION_ID},
    ).scalar_one_or_none()
    if marker is None:
        raise RuntimeError("Reconciliation marker was not recorded")


def apply_reconciliation(engine: Any, apply: bool) -> bool:
    """Return True if applied now; an existing valid marker is an idempotent no-op."""
    with engine.begin() as connection:
        verify_production_preconditions(connection)
        tables = set(inspect(connection).get_table_names(schema="public"))
        if "biosysflow_recovery_migrations" in tables:
            marker = connection.execute(
                text("SELECT 1 FROM public.biosysflow_recovery_migrations WHERE migration_id = :id"),
                {"id": RECONCILIATION_ID},
            ).scalar_one_or_none()
            if marker is not None:
                verify_research_schema(connection)
                return False
        if not apply:
            return False
        for statement in DDL:
            connection.exec_driver_sql(statement)
        connection.execute(
            text("INSERT INTO public.biosysflow_recovery_migrations (migration_id) VALUES (:id) ON CONFLICT DO NOTHING"),
            {"id": RECONCILIATION_ID},
        )
        verify_research_schema(connection)
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("staging", "production"), default="staging")
    parser.add_argument("--apply", action="store_true", help="apply additive reconciliation DDL")
    parser.add_argument("--allow-production-write", action="store_true")
    args = parser.parse_args()
    engine = None
    try:
        database_url, expected_host, expected_database = target_configuration(args.target, args.allow_production_write)
        engine = create_engine_with_process_dns(database_url)
        verify_database_identity(engine, expected_host, expected_database)
        if args.apply:
            applied = apply_reconciliation(engine, apply=True)
        else:
            with engine.connect() as connection:
                verify_production_preconditions(connection)
            applied = False
        print(json.dumps({
            "target": args.target,
            "host_verified": True,
            "database_verified": True,
            "revision_preserved": ALEMBIC_BASE_REVISION,
            "migration_id": RECONCILIATION_ID,
            "applied_now": applied,
            "dry_run": not args.apply,
        }, indent=2))
        return 0
    except Exception as exc:
        print(f"Reconciliation refused or failed ({type(exc).__name__}); no credentials were printed.")
        return 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
