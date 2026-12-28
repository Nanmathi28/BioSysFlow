"""Validate and optionally import the research CSV into the research tables.

The default invocation is a local CSV validation only. Database writes require
both BIOSYSFLOW_STAGING_DATABASE_URL and an explicit non-production ack.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any


DATASET_NAME = "pharmacy_dataset"
EXPECTED_COLUMNS = (
    "Date",
    "Medicine_ID",
    "Medicine_Name",
    "Category",
    "Manufacturer",
    "Medicine_Form",
    "Price",
    "Current_Stock",
    "Quantity_Sold",
    "Supplier_Name",
    "Supplier_Lead_Time",
    "Batch_Number",
    "Manufacturing_Date",
    "Expiry_Date",
    "Days_To_Expiry",
    "Season",
    "Month",
    "Is_Festival",
    "Avg_Last_7_Days_Sales",
    "Avg_Last_30_Days_Sales",
    "Safety_Stock",
    "Reorder_Level",
    "Future_Demand",
    "Stock_Status",
    "Expiry_Risk",
    "Reorder_Required",
    "Recommended_Reorder_Qty",
    "Demand_Level",
    "Stock_Cover_Days",
    "Criticality_Level",
    "Storage_Requirements",
)

INTEGER_COLUMNS = (
    "Medicine_ID", "Current_Stock", "Quantity_Sold", "Supplier_Lead_Time",
    "Days_To_Expiry", "Month", "Is_Festival", "Safety_Stock", "Reorder_Level",
    "Future_Demand", "Recommended_Reorder_Qty",
)
FLOAT_COLUMNS = (
    "Price", "Avg_Last_7_Days_Sales", "Avg_Last_30_Days_Sales", "Stock_Cover_Days",
)
DATE_COLUMNS = ("Date", "Manufacturing_Date", "Expiry_Date")
CATALOGUE_COLUMNS = (
    "Medicine_Name", "Category", "Manufacturer", "Medicine_Form", "Price",
    "Supplier_Name", "Storage_Requirements",
)
DAILY_FIELD_MAP = {
    "Current_Stock": "current_stock",
    "Quantity_Sold": "quantity_sold",
    "Supplier_Lead_Time": "supplier_lead_time",
    "Batch_Number": "batch_number",
    "Manufacturing_Date": "manufacturing_date",
    "Expiry_Date": "expiry_date",
    "Days_To_Expiry": "days_to_expiry",
    "Season": "season",
    "Month": "month",
    "Is_Festival": "is_festival",
    "Avg_Last_7_Days_Sales": "avg_last_7_days_sales",
    "Avg_Last_30_Days_Sales": "avg_last_30_days_sales",
    "Safety_Stock": "safety_stock",
    "Reorder_Level": "reorder_level",
    "Future_Demand": "future_demand",
    "Stock_Status": "stock_status",
    "Expiry_Risk": "expiry_risk",
    "Reorder_Required": "reorder_required",
    "Recommended_Reorder_Qty": "recommended_reorder_qty",
    "Demand_Level": "demand_level",
    "Stock_Cover_Days": "stock_cover_days",
    "Criticality_Level": "criticality_level",
}


class DatasetValidationError(ValueError):
    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("CSV validation failed: " + "; ".join(issues[:12]))


class ImportConflict(RuntimeError):
    def __init__(self, conflicts: list[str]):
        self.conflicts = conflicts
        super().__init__("Import conflicts require manual review: " + "; ".join(conflicts[:12]))


@dataclass(frozen=True)
class ValidatedDataset:
    path: Path
    source_sha256: str
    rows: list[dict[str, Any]]
    medicines: dict[int, dict[str, Any]]
    supplier_names: tuple[str, ...]
    dates: tuple[date, ...]


@dataclass(frozen=True)
class ImportSummary:
    records_read: int
    records_validated: int
    records_inserted: int
    records_skipped_identical: int
    conflicting_records: int
    medicines_inserted: int
    medicines_mapped: int
    supplier_labels_inserted: int
    inventory_snapshots_inserted: int
    failed_records: int
    final_table_counts: dict[str, int]


def _parse_date(value: str, column: str, line: int) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"line {line}: {column} must be YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"line {line}: {column} must be YYYY-MM-DD")
    return parsed


def _parse_int(value: str, column: str, line: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"line {line}: {column} must be an integer") from exc


def _parse_float(value: str, column: str, line: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"line {line}: {column} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"line {line}: {column} must be finite")
    return result


def read_and_validate(path: str | Path, strict_reference_counts: bool = True) -> ValidatedDataset:
    path = Path(path)
    payload = path.read_bytes()
    source_sha256 = hashlib.sha256(payload).hexdigest()
    issues: list[str] = []
    rows: list[dict[str, Any]] = []
    medicine_catalogue: dict[int, dict[str, Any]] = {}
    id_to_name: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    seen_keys: set[tuple[int, date]] = set()
    all_dates: set[date] = set()
    rows_per_medicine: dict[int, set[date]] = defaultdict(set)
    suppliers: set[str] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise DatasetValidationError([
                "CSV columns do not exactly match the expected 31-column schema"
            ])

        for line, raw in enumerate(reader, start=2):
            if None in raw:
                issues.append(f"line {line}: extra column value")
                continue
            if any(raw.get(column) is None or not raw[column].strip() for column in EXPECTED_COLUMNS):
                issues.append(f"line {line}: required value is blank")
                continue
            try:
                row: dict[str, Any] = {column: raw[column].strip() for column in EXPECTED_COLUMNS}
                for column in DATE_COLUMNS:
                    row[column] = _parse_date(row[column], column, line)
                for column in INTEGER_COLUMNS:
                    row[column] = _parse_int(row[column], column, line)
                for column in FLOAT_COLUMNS:
                    row[column] = _parse_float(row[column], column, line)
                if row["Is_Festival"] not in (0, 1):
                    raise ValueError(f"line {line}: Is_Festival must be 0 or 1")
                if row["Month"] < 1 or row["Month"] > 12:
                    raise ValueError(f"line {line}: Month must be 1 through 12")
                for column in (
                    "Current_Stock", "Quantity_Sold", "Supplier_Lead_Time", "Safety_Stock",
                    "Reorder_Level", "Future_Demand", "Recommended_Reorder_Qty",
                ):
                    if row[column] < 0:
                        raise ValueError(f"line {line}: {column} must be non-negative")
                for column in ("Price", "Avg_Last_7_Days_Sales", "Avg_Last_30_Days_Sales", "Stock_Cover_Days"):
                    if row[column] < 0:
                        raise ValueError(f"line {line}: {column} must be non-negative")
                if row["Stock_Status"].casefold() not in {"green", "yellow", "red"}:
                    raise ValueError(f"line {line}: Stock_Status is not a recognized category")
                if row["Expiry_Risk"].casefold() not in {"low", "medium", "high"}:
                    raise ValueError(f"line {line}: Expiry_Risk is not a recognized category")
                if row["Reorder_Required"].casefold() not in {"yes", "no"}:
                    raise ValueError(f"line {line}: Reorder_Required must be Yes or No")
                for column in ("Demand_Level", "Criticality_Level"):
                    if row[column].casefold() not in {"low", "medium", "high"}:
                        raise ValueError(f"line {line}: {column} is not a recognized category")
                if row["Medicine_ID"] <= 0:
                    raise ValueError(f"line {line}: Medicine_ID must be positive")
                if row["Month"] != row["Date"].month:
                    raise ValueError(f"line {line}: Month does not match Date")
                if (row["Expiry_Date"] - row["Date"]).days != row["Days_To_Expiry"]:
                    raise ValueError(f"line {line}: Days_To_Expiry does not match Expiry_Date and Date")
            except ValueError as exc:
                issues.append(str(exc))
                continue

            source_id = row["Medicine_ID"]
            name = row["Medicine_Name"]
            if source_id in id_to_name and id_to_name[source_id] != name:
                issues.append(f"line {line}: Medicine_ID {source_id} maps to multiple names")
                continue
            if name in name_to_id and name_to_id[name] != source_id:
                issues.append(f"line {line}: Medicine_Name {name!r} maps to multiple IDs")
                continue
            id_to_name[source_id] = name
            name_to_id[name] = source_id

            catalogue = {column: row[column] for column in CATALOGUE_COLUMNS}
            if source_id in medicine_catalogue and medicine_catalogue[source_id] != catalogue:
                issues.append(f"line {line}: catalogue fields change for Medicine_ID {source_id}")
                continue
            medicine_catalogue[source_id] = catalogue

            key = (source_id, row["Date"])
            if key in seen_keys:
                issues.append(f"line {line}: duplicate medicine/date key {source_id}/{row['Date']}")
                continue
            seen_keys.add(key)
            rows_per_medicine[source_id].add(row["Date"])
            all_dates.add(row["Date"])
            suppliers.add(row["Supplier_Name"])
            rows.append(row)

    if strict_reference_counts:
        if len(rows) != 20_000:
            issues.append(f"expected 20000 rows, found {len(rows)}")
        if len(medicine_catalogue) != 100:
            issues.append(f"expected 100 medicine IDs, found {len(medicine_catalogue)}")
        if len(all_dates) != 200:
            issues.append(f"expected 200 dates, found {len(all_dates)}")
        if all_dates and (min(all_dates), max(all_dates)) != (date(2025, 1, 1), date(2025, 7, 19)):
            issues.append("date range does not match 2025-01-01 through 2025-07-19")
        if len(suppliers) != 5:
            issues.append(f"expected five supplier-name labels, found {len(suppliers)}")
        if any(len(observations) != 200 for observations in rows_per_medicine.values()):
            issues.append("each medicine must have exactly 200 unique observation dates")

    if issues:
        raise DatasetValidationError(issues)

    return ValidatedDataset(
        path=path,
        source_sha256=source_sha256,
        rows=rows,
        medicines=medicine_catalogue,
        supplier_names=tuple(sorted(suppliers)),
        dates=tuple(sorted(all_dates)),
    )


def _catalogue_matches(medicine: Any, source_id: int, catalogue: dict[str, Any]) -> bool:
    existing = {
        "Medicine_Name": medicine.medicine_name,
        "Category": medicine.category,
        "Manufacturer": medicine.manufacturer,
        "Medicine_Form": medicine.medicine_form,
        "Price": medicine.price,
        "Supplier_Name": getattr(medicine, "_dataset_supplier_name", None),
        "Storage_Requirements": medicine.storage_requirements,
    }
    if existing["Medicine_Name"] != catalogue["Medicine_Name"]:
        return False
    for field in ("Category", "Manufacturer", "Medicine_Form"):
        if existing[field] != catalogue[field]:
            return False
    if existing["Price"] is None or not math.isclose(float(existing["Price"]), catalogue["Price"], abs_tol=1e-7):
        return False
    if existing["Storage_Requirements"] not in (None, catalogue["Storage_Requirements"]):
        return False
    return source_id > 0


def _history_values(row: dict[str, Any]) -> dict[str, Any]:
    values = {"observed_on": row["Date"]}
    for csv_name, model_name in DAILY_FIELD_MAP.items():
        values[model_name] = row[csv_name]
    return values


def _same_history(existing: Any, row: dict[str, Any]) -> bool:
    for field, value in _history_values(row).items():
        if getattr(existing, field) != value:
            return False
    return existing.supplier_label.supplier_name == row["Supplier_Name"]


def verify_staging_identity(engine: Any, staging_url: str, expected_host: str, expected_database: str) -> None:
    """Refuse staging work unless the configured host and connected DB match explicit expectations."""
    from sqlalchemy import text
    from sqlalchemy.engine import make_url

    if engine.dialect.name != "postgresql":
        raise RuntimeError("staging target must be PostgreSQL")
    configured_host = make_url(staging_url).host
    if not expected_host or configured_host != expected_host:
        raise RuntimeError("staging host identity check failed")
    if not expected_database:
        raise RuntimeError("staging database identity is required")
    with engine.connect() as connection:
        connected_database = connection.execute(text("SELECT current_database()")).scalar_one()
    if connected_database != expected_database:
        raise RuntimeError("connected staging database identity check failed")


def import_dataset(dataset: ValidatedDataset, session: Any, create_demo_inventory_snapshots: bool = False) -> ImportSummary:
    """Insert catalogue mappings and history in one transaction; never update operational inventory."""
    from app.models.dataset import DatasetImport, DatasetSupplierLabel, MedicineDailyRecord
    from app.models.inventory import Inventory
    from app.models.medicine import Medicine

    inserted = skipped = medicine_inserted = medicine_mapped = labels_inserted = snapshots_inserted = 0
    conflicts: list[str] = []

    with session.begin():
        batch = (
            session.query(DatasetImport)
            .filter(
                DatasetImport.dataset_name == DATASET_NAME,
                DatasetImport.source_sha256 == dataset.source_sha256,
            )
            .first()
        )
        if batch is None:
            batch = DatasetImport(
                dataset_name=DATASET_NAME,
                version=f"sha256:{dataset.source_sha256}",
                source_file=dataset.path.name,
                source_sha256=dataset.source_sha256,
                date_start=min(dataset.dates),
                date_end=max(dataset.dates),
                record_count=len(dataset.rows),
            )
            session.add(batch)
            session.flush()

        source_ids = list(dataset.medicines)
        mapped = {
            med.source_dataset_id: med
            for med in session.query(Medicine).filter(Medicine.source_dataset_id.in_(source_ids)).all()
        }
        catalogue_names = [item["Medicine_Name"] for item in dataset.medicines.values()]
        same_names = session.query(Medicine).filter(Medicine.medicine_name.in_(catalogue_names)).all()
        by_name: dict[str, list[Any]] = defaultdict(list)
        for med in same_names:
            by_name[med.medicine_name].append(med)

        for source_id, catalogue in dataset.medicines.items():
            existing = mapped.get(source_id)
            if existing is not None:
                if not _catalogue_matches(existing, source_id, catalogue):
                    conflicts.append(f"source medicine {source_id}: mapped catalogue values differ")
                    continue
                if existing.storage_requirements is None:
                    existing.storage_requirements = catalogue["Storage_Requirements"]
                medicine_mapped += 1
                continue

            candidates = []
            for candidate in by_name.get(catalogue["Medicine_Name"], []):
                if (
                    candidate.category == catalogue["Category"]
                    and candidate.manufacturer == catalogue["Manufacturer"]
                    and candidate.medicine_form == catalogue["Medicine_Form"]
                    and candidate.price is not None
                    and math.isclose(float(candidate.price), catalogue["Price"], abs_tol=1e-7)
                    and candidate.storage_requirements in (None, catalogue["Storage_Requirements"])
                ):
                    candidates.append(candidate)

            if len(candidates) > 1:
                conflicts.append(f"source medicine {source_id}: ambiguous exact catalogue match")
            elif candidates:
                candidate = candidates[0]
                if candidate.source_dataset_id not in (None, source_id):
                    conflicts.append(f"source medicine {source_id}: catalogue match is mapped to another source ID")
                else:
                    candidate.source_dataset_id = source_id
                    if candidate.storage_requirements is None:
                        candidate.storage_requirements = catalogue["Storage_Requirements"]
                    mapped[source_id] = candidate
                    medicine_mapped += 1
            else:
                med = Medicine(
                    source_dataset_id=source_id,
                    medicine_name=catalogue["Medicine_Name"],
                    category=catalogue["Category"],
                    manufacturer=catalogue["Manufacturer"],
                    medicine_form=catalogue["Medicine_Form"],
                    price=catalogue["Price"],
                    storage_requirements=catalogue["Storage_Requirements"],
                )
                session.add(med)
                mapped[source_id] = med
                medicine_inserted += 1

        if conflicts:
            raise ImportConflict(conflicts)

        session.flush()
        supplier_labels = {
            label.supplier_name: label
            for label in session.query(DatasetSupplierLabel)
            .filter(DatasetSupplierLabel.dataset_import_id == batch.id)
            .all()
        }
        for name in dataset.supplier_names:
            if name not in supplier_labels:
                label = DatasetSupplierLabel(dataset_import_id=batch.id, supplier_name=name)
                session.add(label)
                supplier_labels[name] = label
                labels_inserted += 1
        session.flush()

        medicine_db_ids = [mapped[source_id].id for source_id in source_ids]
        min_date, max_date = min(dataset.dates), max(dataset.dates)
        existing_rows = (
            session.query(MedicineDailyRecord)
            .filter(
                MedicineDailyRecord.medicine_id.in_(medicine_db_ids),
                MedicineDailyRecord.observed_on >= min_date,
                MedicineDailyRecord.observed_on <= max_date,
            )
            .all()
        )
        existing_by_key = {(record.medicine_id, record.observed_on): record for record in existing_rows}
        for row in dataset.rows:
            key = (mapped[row["Medicine_ID"]].id, row["Date"])
            current = existing_by_key.get(key)
            if current is None:
                continue
            if _same_history(current, row):
                skipped += 1
            else:
                conflicts.append(f"medicine {row['Medicine_ID']} on {row['Date']}: stored observation differs")

        if conflicts:
            raise ImportConflict(conflicts)

        for row in dataset.rows:
            medicine_id = mapped[row["Medicine_ID"]].id
            if (medicine_id, row["Date"]) in existing_by_key:
                continue
            values = _history_values(row)
            values.update(
                medicine_id=medicine_id,
                dataset_import_id=batch.id,
                supplier_label_id=supplier_labels[row["Supplier_Name"]].id,
            )
            session.add(MedicineDailyRecord(**values))
            inserted += 1

        if create_demo_inventory_snapshots:
            latest_by_source: dict[int, dict[str, Any]] = {}
            for row in dataset.rows:
                previous = latest_by_source.get(row["Medicine_ID"])
                if previous is None or row["Date"] > previous["Date"]:
                    latest_by_source[row["Medicine_ID"]] = row
            existing_inventory_ids = {
                item.medicine_id
                for item in session.query(Inventory)
                .filter(Inventory.medicine_id.in_(medicine_db_ids))
                .all()
            }
            for source_id, row in latest_by_source.items():
                medicine_id = mapped[source_id].id
                if medicine_id in existing_inventory_ids:
                    continue
                status = row["Stock_Status"].upper()
                session.add(Inventory(
                    medicine_id=medicine_id,
                    current_stock=row["Current_Stock"],
                    reorder_level=row["Reorder_Level"],
                    safety_stock=row["Safety_Stock"],
                    stock_status=status,
                    batch_number=row["Batch_Number"],
                    expiry_date=datetime.combine(row["Expiry_Date"], time.min),
                    record_source="dataset_snapshot",
                    observed_on=row["Date"],
                ))
                snapshots_inserted += 1

        session.flush()
        final_counts = {
            "medicines": session.query(Medicine).count(),
            "medicine_daily_records": session.query(MedicineDailyRecord).count(),
            "dataset_supplier_labels": session.query(DatasetSupplierLabel).count(),
            "inventory": session.query(Inventory).count(),
        }

    return ImportSummary(
        records_read=len(dataset.rows),
        records_validated=len(dataset.rows),
        records_inserted=inserted,
        records_skipped_identical=skipped,
        conflicting_records=0,
        medicines_inserted=medicine_inserted,
        medicines_mapped=medicine_mapped,
        supplier_labels_inserted=labels_inserted,
        inventory_snapshots_inserted=snapshots_inserted,
        failed_records=0,
        final_table_counts=final_counts,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).parent / "data" / "pharmacy_dataset.csv")
    parser.add_argument("--apply", action="store_true", help="write to the explicitly designated database target")
    parser.add_argument("--target", choices=("staging", "production"), default="staging")
    parser.add_argument("--allow-production-write", action="store_true")
    parser.add_argument(
        "--create-demo-inventory-snapshots",
        action="store_true",
        help="insert only missing, clearly labeled July 2025 dataset snapshots",
    )
    args = parser.parse_args()

    try:
        dataset = read_and_validate(args.csv)
    except (OSError, DatasetValidationError) as exc:
        print(f"Validation failed: {exc}")
        return 2

    print(json.dumps({
        "mode": "apply" if args.apply else "dry_run",
        "target": args.target,
        "dataset_name": DATASET_NAME,
        "source_file": dataset.path.name,
        "source_sha256": dataset.source_sha256,
        "records_read": len(dataset.rows),
        "medicines": len(dataset.medicines),
        "dates": len(dataset.dates),
        "date_start": dataset.dates[0].isoformat(),
        "date_end": dataset.dates[-1].isoformat(),
        "supplier_name_labels": len(dataset.supplier_names),
    }, indent=2))

    if not args.apply:
        return 0

    if args.target == "staging":
        target_url = os.environ.get("BIOSYSFLOW_STAGING_DATABASE_URL")
        expected_host = os.environ.get("BIOSYSFLOW_STAGING_HOST")
        expected_database = os.environ.get("BIOSYSFLOW_STAGING_DATABASE_NAME")
        acknowledgement = os.environ.get("BIOSYSFLOW_STAGING_TARGET_ACK")
        if (
            not target_url
            or not expected_host
            or not expected_database
            or acknowledgement != "verified-non-production"
        ):
            print("Import refused: verified staging URL, host, database name, and acknowledgement are required.")
            return 3
    else:
        target_url = os.environ.get("BIOSYSFLOW_APPROVED_PRODUCTION_DATABASE_URL")
        expected_host = os.environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_HOST")
        expected_database = os.environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_NAME")
        acknowledgement = os.environ.get("BIOSYSFLOW_PRODUCTION_WRITE_ACK")
        if (
            not args.allow_production_write
            or not target_url
            or not expected_host
            or not expected_database
            or acknowledgement != "authorized-by-owner"
            or args.create_demo_inventory_snapshots
        ):
            print("Import refused: production writes require an approved URL, expected host/database, owner acknowledgement, write flag, and no demo snapshots.")
            return 3

    from recovery_database import create_engine_with_process_dns, research_schema_is_ready, verify_database_identity
    from sqlalchemy import inspect
    from sqlalchemy.orm import sessionmaker

    engine = None
    try:
        engine = create_engine_with_process_dns(target_url)
        verify_database_identity(engine, expected_host, expected_database)
        if args.target == "staging":
            verify_staging_identity(
                engine,
                target_url,
                os.environ.get("BIOSYSFLOW_STAGING_HOST", ""),
                os.environ.get("BIOSYSFLOW_STAGING_DATABASE_NAME", ""),
            )
        table_names = set(inspect(engine).get_table_names())
        required_tables = {
            "alembic_version", "medicines", "inventory", "dataset_imports",
            "dataset_supplier_labels", "medicine_daily_records",
        }
        missing_tables = required_tables - table_names
        if missing_tables:
            raise RuntimeError("staging schema is missing required tables")
        with engine.connect() as connection:
            if not research_schema_is_ready(connection):
                raise RuntimeError("database has not passed the research-schema migration check")
        os.environ["DATABASE_URL"] = target_url
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
        with SessionLocal() as session:
            summary = import_dataset(
                dataset,
                session,
                create_demo_inventory_snapshots=args.create_demo_inventory_snapshots,
            )
    except ImportConflict as exc:
        print(f"Import aborted and rolled back: {exc}")
        return 4
    except Exception as exc:
        print(f"Import refused or failed ({type(exc).__name__}). Database details were not printed.")
        return 5
    finally:
        if engine is not None:
            engine.dispose()

    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
