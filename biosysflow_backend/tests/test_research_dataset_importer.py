import csv
import os
import pandas as pd
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite:///unused-test-engine.db")
os.environ.setdefault("SECRET_KEY", "unit-test-only")
os.environ.setdefault("CLOUDINARY_CLOUD_NAME", "unit-test")
os.environ.setdefault("CLOUDINARY_API_KEY", "unit-test")
os.environ.setdefault("CLOUDINARY_API_SECRET", "unit-test")

from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from app.database.connection import Base
from app.models.dataset import DatasetImport, DatasetSupplierLabel, MedicineDailyRecord
from app.models.alert import Alert, AlertStatus, AlertType
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.models.restock_request import RestockRequest
from app.models.supplier import Supplier
from import_research_dataset import (
    EXPECTED_COLUMNS,
    DatasetValidationError,
    ImportConflict,
    import_dataset,
    read_and_validate,
)
import seed_database


def sample_row(**overrides):
    row = {
        "Date": "2025-01-01",
        "Medicine_ID": "7001",
        "Medicine_Name": "Sample Medicine",
        "Category": "Pain Relief",
        "Manufacturer": "Example Manufacturer",
        "Medicine_Form": "Tablet",
        "Price": "12.50",
        "Current_Stock": "40",
        "Quantity_Sold": "4",
        "Supplier_Name": "Dataset Supplier",
        "Supplier_Lead_Time": "5",
        "Batch_Number": "B-7001-1",
        "Manufacturing_Date": "2024-01-01",
        "Expiry_Date": "2026-01-06",
        "Days_To_Expiry": "370",
        "Season": "Winter",
        "Month": "1",
        "Is_Festival": "0",
        "Avg_Last_7_Days_Sales": "3.5",
        "Avg_Last_30_Days_Sales": "4.0",
        "Safety_Stock": "10",
        "Reorder_Level": "15",
        "Future_Demand": "5",
        "Stock_Status": "Green",
        "Expiry_Risk": "Low",
        "Reorder_Required": "No",
        "Recommended_Reorder_Qty": "0",
        "Demand_Level": "Medium",
        "Stock_Cover_Days": "10.0",
        "Criticality_Level": "Medium",
        "Storage_Requirements": "Room Temperature",
    }
    row.update(overrides)
    return row


class ResearchDatasetImporterTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.engine = create_engine("sqlite:///:memory:")
        self.addCleanup(self.engine.dispose)
        self.tables = [
            Medicine.__table__, Inventory.__table__, DatasetImport.__table__,
            DatasetSupplierLabel.__table__, MedicineDailyRecord.__table__, Supplier.__table__, Alert.__table__,
            RestockRequest.__table__,
        ]
        Base.metadata.create_all(self.engine, tables=self.tables)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def write_csv(self, rows, name="fixture.csv"):
        path = Path(self.tempdir.name) / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=EXPECTED_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_original_dataset_validates_against_expected_characteristics(self):
        path = Path(__file__).parents[1] / "data" / "pharmacy_dataset.csv"
        dataset = read_and_validate(path)
        self.assertEqual(len(dataset.rows), 20_000)
        self.assertEqual(len(dataset.medicines), 100)
        self.assertEqual(len(dataset.dates), 200)
        self.assertEqual(dataset.dates[0], date(2025, 1, 1))
        self.assertEqual(dataset.dates[-1], date(2025, 7, 19))
        self.assertEqual(len(dataset.supplier_names), 5)

    def test_repeated_import_skips_identical_rows_and_keeps_provenance(self):
        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            first = import_dataset(dataset, session)
            second = import_dataset(dataset, session)
            self.assertEqual(first.records_inserted, 1)
            self.assertEqual(second.records_inserted, 0)
            self.assertEqual(second.records_skipped_identical, 1)
            self.assertEqual(session.query(func.count(MedicineDailyRecord.id)).scalar(), 1)
            self.assertEqual(session.query(func.count(DatasetImport.id)).scalar(), 1)
            self.assertEqual(session.query(func.count(DatasetSupplierLabel.id)).scalar(), 1)

    def test_existing_operational_inventory_is_never_overwritten(self):
        row = sample_row()
        dataset = read_and_validate(self.write_csv([row]), strict_reference_counts=False)
        with self.Session() as session:
            medicine = Medicine(
                medicine_name=row["Medicine_Name"],
                category=row["Category"],
                manufacturer=row["Manufacturer"],
                medicine_form=row["Medicine_Form"],
                price=float(row["Price"]),
                storage_requirements=row["Storage_Requirements"],
            )
            session.add(medicine)
            session.flush()
            inventory = Inventory(
                medicine_id=medicine.id,
                current_stock=999,
                reorder_level=100,
                safety_stock=50,
                stock_status="GREEN",
                record_source="operational",
            )
            session.add(inventory)
            session.commit()

            summary = import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            saved = session.query(Inventory).filter(Inventory.medicine_id == medicine.id).one()
            self.assertEqual(saved.current_stock, 999)
            self.assertEqual(saved.record_source, "operational")
            self.assertEqual(summary.inventory_snapshots_inserted, 0)
            self.assertEqual(medicine.source_dataset_id, 7001)

    def test_snapshot_is_explicitly_labeled_and_idempotent(self):
        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            first = import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            second = import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            snapshot = session.query(Inventory).one()
            self.assertEqual(first.inventory_snapshots_inserted, 1)
            self.assertEqual(second.inventory_snapshots_inserted, 0)
            self.assertEqual(snapshot.record_source, "dataset_snapshot")
            self.assertEqual(snapshot.observed_on, date(2025, 1, 1))
            self.assertEqual(snapshot.current_stock, 40)

    def test_conflicting_existing_history_rolls_back_catalogue_changes(self):
        initial = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(initial, session)
            changed_row = sample_row(Quantity_Sold="8")
            changed_path = self.write_csv([changed_row], name="conflicting.csv")
            changed = read_and_validate(changed_path, strict_reference_counts=False)
            changed = replace(changed, source_sha256=initial.source_sha256)
            with self.assertRaises(ImportConflict):
                import_dataset(changed, session)
            self.assertEqual(session.query(func.count(MedicineDailyRecord.id)).scalar(), 1)
            self.assertEqual(session.query(func.count(DatasetImport.id)).scalar(), 1)
            saved = session.query(MedicineDailyRecord).one()
            self.assertEqual(saved.quantity_sold, 4)

    def test_bad_schema_or_value_is_rejected_before_database_use(self):
        bad = sample_row(Month="not-an-int")
        with self.assertRaises(DatasetValidationError):
            read_and_validate(self.write_csv([bad]), strict_reference_counts=False)

    def test_duplicate_medicine_date_is_rejected(self):
        with self.assertRaises(DatasetValidationError):
            read_and_validate(self.write_csv([sample_row(), sample_row()]), strict_reference_counts=False)

    def test_forecast_features_use_foreign_key_mapped_database_history(self):
        from app.api.forecast import build_medicine_features, load_historical_lookup

        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(dataset, session)
            medicine = session.query(Medicine).one()
            inventory = Inventory(
                medicine_id=medicine.id,
                current_stock=40,
                reorder_level=15,
                safety_stock=10,
                stock_status="GREEN",
                record_source="operational",
            )
            session.add(inventory)
            session.commit()
            history = load_historical_lookup(session, [medicine.id])
            features = build_medicine_features(medicine, inventory, history.get(medicine.id))
            self.assertEqual(features["Quantity_Sold"], 4.0)
            self.assertEqual(features["Supplier_Name"], "Dataset Supplier")
            self.assertEqual(features["Current_Stock"], 40)
            self.assertEqual(features["Storage_Requirements"], "Room Temperature")

    def test_analytics_monthly_trend_is_historical_and_ignores_snapshot_inventory(self):
        from app.api.analytics import get_analytics

        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            response = get_analytics(session)
            self.assertEqual(len(response.monthly_trends), 1)
            self.assertEqual(response.monthly_trends[0].month, "Jan 2025")
            self.assertEqual(response.monthly_trends[0].value, 4)
            self.assertEqual(response.monthly_trends[0].data_type, "historical_observation")
            self.assertEqual(response.stock_status_distribution[0].value, 0)
            self.assertEqual(response.category_distribution, [])

    def test_forecast_endpoint_uses_dataset_snapshot_with_historical_date(self):
        import app.api.forecast as forecast_api

        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            original = forecast_api.predict_demand_for_medicine
            forecast_api.predict_demand_for_medicine = lambda features: 6
            try:
                response = forecast_api.get_forecast(db=session)
            finally:
                forecast_api.predict_demand_for_medicine = original
            self.assertEqual(len(response.forecasts), 1)
            self.assertEqual(response.forecasts[0].inventory_source, "dataset_snapshot")
            self.assertEqual(response.forecasts[0].inventory_as_of, date(2025, 1, 1))
            self.assertEqual(response.forecasts[0].predicted_demand, 6)
            self.assertIsNone(response.model_accuracy)

    def test_inventory_and_restocking_do_not_present_snapshot_as_live_stock(self):
        from app.api.inventory import get_dataset_inventory_snapshots, get_inventory
        from app.api.restocking import get_restocking_recommendations

        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(dataset, session, create_demo_inventory_snapshots=True)
            snapshot = session.query(Inventory).filter(Inventory.record_source == "dataset_snapshot").one()
            snapshot.current_stock = 8
            session.commit()
            self.assertEqual(get_inventory(db=session), [])
            historical_rows = get_dataset_inventory_snapshots(db=session)
            self.assertEqual(len(historical_rows), 1)
            self.assertEqual(historical_rows[0].record_source, "dataset_snapshot")
            import app.api.forecast as forecast_api
            original = forecast_api.predict_demand_for_medicine
            forecast_api.predict_demand_for_medicine = lambda features: 6
            try:
                recommendations = get_restocking_recommendations(db=session)
            finally:
                forecast_api.predict_demand_for_medicine = original
            self.assertTrue(recommendations.recommendations)
            self.assertEqual(recommendations.recommendations[0].inventory_source, "dataset_snapshot")
            self.assertEqual(recommendations.recommendations[0].inventory_as_of, date(2025, 1, 1))

    def test_alert_generation_preserves_existing_alerts(self):
        from app.api.alerts import generate_alerts

        dataset = read_and_validate(self.write_csv([sample_row()]), strict_reference_counts=False)
        with self.Session() as session:
            import_dataset(dataset, session)
            medicine = session.query(Medicine).one()
            session.add(Inventory(
                medicine_id=medicine.id,
                current_stock=2,
                reorder_level=15,
                safety_stock=10,
                stock_status="RED",
                record_source="operational",
            ))
            previous_alert = Alert(
                medicine_id=medicine.id,
                alert_type=AlertType.LOW_STOCK,
                message="Existing alert to preserve",
                status=AlertStatus.ACTIVE,
            )
            session.add(previous_alert)
            session.commit()
            previous_id = previous_alert.id

            generate_alerts(session)
            alerts = session.query(Alert).order_by(Alert.id).all()
            preserved = session.query(Alert).filter(Alert.id == previous_id).one()
            self.assertEqual(len(alerts), 2)
            self.assertEqual(preserved.message, "Existing alert to preserve")
            self.assertEqual(preserved.status, AlertStatus.RESOLVED)
            self.assertTrue(any(alert.alert_type == AlertType.CRITICAL_STOCK for alert in alerts))

    def test_seed_reruns_preserve_contacts_and_inventory_snapshots(self):
        source = Path(__file__).parents[1] / "data" / "pharmacy_dataset.csv"
        frame = pd.read_csv(source)

        with self.Session() as session:
            self.assertEqual(seed_database.seed_suppliers(session, frame), 5)
            self.assertEqual(seed_database.seed_medicines(session, frame), 100)
            self.assertEqual(seed_database.seed_inventory(session, frame), 100)

            supplier = session.query(Supplier).order_by(Supplier.id).first()
            saved_contact = (supplier.contact_person, supplier.phone, supplier.email, supplier.address)
            snapshots = session.query(Inventory).all()
            self.assertEqual(len(snapshots), 100)
            self.assertTrue(all(item.record_source == "dataset_snapshot" for item in snapshots))
            self.assertEqual({item.observed_on for item in snapshots}, {date(2025, 7, 19)})

            snapshot = snapshots[0]
            snapshot.current_stock = 9876
            session.commit()

            self.assertEqual(seed_database.seed_suppliers(session, frame), 0)
            self.assertEqual(seed_database.seed_medicines(session, frame), 0)
            self.assertEqual(seed_database.seed_inventory(session, frame), 0)
            session.expire_all()

            self.assertEqual(session.query(Supplier).count(), 5)
            self.assertEqual(session.query(Medicine).count(), 100)
            self.assertEqual(session.query(Inventory).count(), 100)
            self.assertEqual(
                (session.query(Supplier).order_by(Supplier.id).first().contact_person,
                 session.query(Supplier).order_by(Supplier.id).first().phone,
                 session.query(Supplier).order_by(Supplier.id).first().email,
                 session.query(Supplier).order_by(Supplier.id).first().address),
                saved_contact,
            )
            preserved = session.query(Inventory).filter(Inventory.id == snapshot.id).one()
            self.assertEqual(preserved.current_stock, 9876)
            self.assertEqual(preserved.record_source, "dataset_snapshot")
            self.assertEqual(preserved.observed_on, date(2025, 7, 19))

    def test_seed_staging_configuration_requires_exact_ack_and_target(self):
        with self.assertRaises(RuntimeError):
            seed_database.staging_configuration({})

        config = {
            "BIOSYSFLOW_STAGING_DATABASE_URL": "postgresql://stage.example.invalid/stage_db",
            "BIOSYSFLOW_STAGING_HOST": "stage.example.invalid",
            "BIOSYSFLOW_STAGING_DATABASE_NAME": "stage_db",
            "BIOSYSFLOW_STAGING_TARGET_ACK": "verified-non-production",
        }
        self.assertEqual(
            seed_database.staging_configuration(config),
            (config["BIOSYSFLOW_STAGING_DATABASE_URL"], "stage.example.invalid", "stage_db"),
        )
        config["BIOSYSFLOW_STAGING_TARGET_ACK"] = "wrong"
        with self.assertRaises(RuntimeError):
            seed_database.staging_configuration(config)

    def test_seed_never_overwrites_existing_operational_inventory(self):
        frame = pd.DataFrame([sample_row()])
        with self.Session() as session:
            medicine = Medicine(
                medicine_name="Sample Medicine", category="Pain Relief",
                manufacturer="Example Manufacturer", medicine_form="Tablet", price=12.5,
            )
            session.add(medicine)
            session.flush()
            existing = Inventory(
                medicine_id=medicine.id, current_stock=432, reorder_level=30,
                safety_stock=12, stock_status="GREEN", record_source="operational",
            )
            session.add(existing)
            session.commit()

            self.assertEqual(seed_database.seed_inventory(session, frame), 0)
            preserved = session.query(Inventory).filter(Inventory.id == existing.id).one()
            self.assertEqual(preserved.current_stock, 432)
            self.assertEqual(preserved.record_source, "operational")
            self.assertIsNone(preserved.observed_on)
            self.assertEqual(session.query(Inventory).count(), 1)

    def test_dataset_snapshot_inventory_view_is_separate_from_operational_inventory(self):
        from app.api.inventory import get_dataset_inventory_snapshots, get_inventory

        with self.Session() as session:
            medicine = Medicine(
                medicine_name="Snapshot view medicine", category="Other",
                manufacturer="Example", medicine_form="Tablet", price=10,
            )
            session.add(medicine)
            session.flush()
            operational = Inventory(
                medicine_id=medicine.id, current_stock=20, reorder_level=5,
                safety_stock=2, record_source="operational",
            )
            snapshot = Inventory(
                medicine_id=medicine.id, current_stock=80, reorder_level=10,
                safety_stock=5, record_source="dataset_snapshot", observed_on=date(2025, 7, 19),
            )
            session.add_all([operational, snapshot])
            session.commit()

            self.assertEqual(
                [item.id for item in get_inventory(db=session)],
                [operational.id],
            )
            historical = get_dataset_inventory_snapshots(db=session)
            self.assertEqual([item.id for item in historical], [snapshot.id])
            self.assertEqual(historical[0].observed_on, date(2025, 7, 19))


if __name__ == "__main__":
    unittest.main()
