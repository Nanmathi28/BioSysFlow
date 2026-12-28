"""Opt-in PostgreSQL integration test for a dedicated, empty staging database.

This suite skips unless all staging identity variables and an explicit
non-production acknowledgement are set. It never falls back to DATABASE_URL.
"""

import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

# Prevent model imports from constructing an engine from any ambient/local URL.
# The integration suite creates its own engine only from the verified staging URL.
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["SECRET_KEY"] = "integration-test-only"
os.environ["CLOUDINARY_CLOUD_NAME"] = "integration-test"
os.environ["CLOUDINARY_API_KEY"] = "integration-test"
os.environ["CLOUDINARY_API_SECRET"] = "integration-test"

from sqlalchemy import create_engine, func, inspect, text
from sqlalchemy.orm import sessionmaker

from app.models.alert import Alert, AlertStatus, AlertType
from app.models.dataset import DatasetImport, DatasetSupplierLabel, MedicineDailyRecord
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.models.supplier import Supplier
from import_research_dataset import ImportConflict, import_dataset, read_and_validate, verify_staging_identity


BASE_REVISION = "c652e47acb4d"
NEW_REVISION = "b7d9f15a6c20"
REPO_ROOT = Path(__file__).parents[2]


class PostgreSQLRecoveryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.staging_url = os.environ.get("BIOSYSFLOW_STAGING_DATABASE_URL")
        cls.expected_host = os.environ.get("BIOSYSFLOW_STAGING_HOST")
        cls.expected_database = os.environ.get("BIOSYSFLOW_STAGING_DATABASE_NAME")
        if (
            not cls.staging_url
            or not cls.expected_host
            or not cls.expected_database
            or os.environ.get("BIOSYSFLOW_STAGING_TARGET_ACK") != "verified-non-production"
        ):
            raise unittest.SkipTest("verified PostgreSQL staging configuration is not present")

        cls.engine = create_engine(cls.staging_url, pool_pre_ping=True)
        try:
            verify_staging_identity(
                cls.engine,
                cls.staging_url,
                cls.expected_host,
                cls.expected_database,
            )
            tables = set(inspect(cls.engine).get_table_names())
            if "alembic_version" not in tables:
                raise unittest.SkipTest("staging database is not at the required c652 base revision")
            with cls.engine.connect() as connection:
                revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
                if revision != BASE_REVISION:
                    raise unittest.SkipTest("staging migration revision is not the required c652 base")
                required_empty_tables = (
                    "users", "medicines", "inventory", "suppliers", "orders",
                    "order_items", "alerts", "restock_requests", "prescriptions",
                )
                for table_name in required_empty_tables:
                    if table_name not in tables:
                        raise unittest.SkipTest("staging base schema is incomplete")
                    count = connection.execute(text(f'SELECT count(*) FROM "{table_name}"')).scalar_one()
                    if count:
                        raise unittest.SkipTest("staging database is not empty; use a new isolated staging database")

            migration_env = os.environ.copy()
            migration_env["DATABASE_URL"] = cls.staging_url
            migration_code = (
                "import os; from alembic import command; from alembic.config import Config; "
                "os.chdir('biosysflow_backend'); command.upgrade(Config('alembic.ini'), 'b7d9f15a6c20')"
            )
            migration = subprocess.run(
                [sys.executable, "-c", migration_code],
                cwd=REPO_ROOT,
                env=migration_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if migration.returncode != 0:
                raise RuntimeError("staging forward migration failed; command output was suppressed")

            with cls.engine.connect() as connection:
                revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            if revision != NEW_REVISION:
                raise RuntimeError("staging migration did not reach the expected head")
        except Exception:
            cls.engine.dispose()
            raise

        cls.Session = sessionmaker(bind=cls.engine, expire_on_commit=False)

    @classmethod
    def tearDownClass(cls):
        engine = getattr(cls, "engine", None)
        if engine is not None:
            engine.dispose()

    def test_migration_import_idempotency_integrity_and_read_queries(self):
        csv_path = REPO_ROOT / "biosysflow_backend" / "data" / "pharmacy_dataset.csv"
        dataset = read_and_validate(csv_path)
        first_source = dataset.medicines[1]

        # Seed sentinel business records before the research import. The importer
        # must map the matching medicine and leave stock, alert, and supplier intact.
        with self.Session() as session:
            unrelated = Medicine(
                medicine_name="Existing operations medicine",
                category="Other",
                manufacturer="Existing manufacturer",
                medicine_form="Tablet",
                price=77.0,
            )
            session.add(unrelated)
            session.flush()
            existing_medicine = Medicine(
                medicine_name=first_source["Medicine_Name"],
                category=first_source["Category"],
                manufacturer=first_source["Manufacturer"],
                medicine_form=first_source["Medicine_Form"],
                price=first_source["Price"],
            )
            supplier = Supplier(
                supplier_name="Existing operational supplier",
                contact_person="Preserved Person",
                phone="preserved-phone",
                email="preserved@example.invalid",
                address="Preserved address",
            )
            session.add_all([existing_medicine, supplier])
            session.flush()
            session.add_all([
                Inventory(
                    medicine_id=unrelated.id,
                    current_stock=777,
                    reorder_level=20,
                    safety_stock=10,
                    stock_status="GREEN",
                    record_source="operational",
                ),
                Inventory(
                    medicine_id=existing_medicine.id,
                    current_stock=321,
                    reorder_level=20,
                    safety_stock=10,
                    stock_status="GREEN",
                    record_source="operational",
                ),
                Alert(
                    medicine_id=existing_medicine.id,
                    alert_type=AlertType.LOW_STOCK,
                    message="Existing alert sentinel",
                    status=AlertStatus.ACTIVE,
                ),
            ])
            session.commit()
            existing_medicine_id = existing_medicine.id
            self.assertNotEqual(existing_medicine_id, 1)

        with self.Session() as session:
            summary = import_dataset(dataset, session)
            self.assertEqual(summary.records_read, 20_000)
            self.assertEqual(summary.records_validated, 20_000)
            self.assertEqual(summary.records_inserted, 20_000)
            self.assertEqual(summary.records_skipped_identical, 0)
            self.assertEqual(summary.inventory_snapshots_inserted, 0)

        with self.Session() as session:
            mapped = session.query(Medicine).filter(Medicine.source_dataset_id == 1).one()
            self.assertEqual(mapped.id, existing_medicine_id)
            self.assertNotEqual(mapped.id, mapped.source_dataset_id)
            self.assertEqual(session.query(func.count(MedicineDailyRecord.id)).scalar(), 20_000)
            self.assertEqual(session.query(func.count(DatasetSupplierLabel.id)).scalar(), 5)
            self.assertEqual(session.query(func.count(DatasetImport.id)).scalar(), 1)

            missing_medicine_fk = (
                session.query(func.count(MedicineDailyRecord.id))
                .outerjoin(Medicine, MedicineDailyRecord.medicine_id == Medicine.id)
                .filter(Medicine.id.is_(None))
                .scalar()
            )
            missing_supplier_fk = (
                session.query(func.count(MedicineDailyRecord.id))
                .outerjoin(DatasetSupplierLabel, MedicineDailyRecord.supplier_label_id == DatasetSupplierLabel.id)
                .filter(DatasetSupplierLabel.id.is_(None))
                .scalar()
            )
            self.assertEqual(missing_medicine_fk, 0)
            self.assertEqual(missing_supplier_fk, 0)
            self.assertEqual(
                session.query(MedicineDailyRecord.observed_on)
                .filter(MedicineDailyRecord.medicine_id == existing_medicine_id)
                .distinct()
                .count(),
                200,
            )

            inventory = session.query(Inventory).filter(Inventory.medicine_id == existing_medicine_id).one()
            self.assertEqual(inventory.current_stock, 321)
            self.assertEqual(inventory.record_source, "operational")
            preserved_alert = session.query(Alert).filter(Alert.message == "Existing alert sentinel").one()
            self.assertEqual(preserved_alert.status, AlertStatus.ACTIVE)
            preserved_supplier = session.query(Supplier).filter(
                Supplier.supplier_name == "Existing operational supplier"
            ).one()
            self.assertEqual(preserved_supplier.contact_person, "Preserved Person")
            self.assertEqual(preserved_supplier.phone, "preserved-phone")

        with self.Session() as session:
            repeated = import_dataset(dataset, session)
            self.assertEqual(repeated.records_inserted, 0)
            self.assertEqual(repeated.records_skipped_identical, 20_000)

        changed_rows = list(dataset.rows)
        changed_rows[0] = {**changed_rows[0], "Quantity_Sold": changed_rows[0]["Quantity_Sold"] + 1}
        conflicting_dataset = replace(dataset, rows=changed_rows)
        with self.Session() as session:
            with self.assertRaises(ImportConflict):
                import_dataset(conflicting_dataset, session)
        with self.Session() as session:
            self.assertEqual(session.query(func.count(MedicineDailyRecord.id)).scalar(), 20_000)
            first_record = session.query(MedicineDailyRecord).filter(
                MedicineDailyRecord.medicine_id == existing_medicine_id,
                MedicineDailyRecord.observed_on == dataset.dates[0],
            ).one()
            source_first = next(row for row in dataset.rows if row["Medicine_ID"] == 1 and row["Date"] == dataset.dates[0])
            self.assertEqual(first_record.quantity_sold, source_first["Quantity_Sold"])

        # Historical forecast features and analytics are queried through mapped
        # database foreign keys, not by equating CSV IDs with database IDs.
        import app.api.forecast as forecast_api
        from app.api.analytics import get_analytics

        with self.Session() as session:
            medicine = session.query(Medicine).filter(Medicine.source_dataset_id == 1).one()
            history = forecast_api.load_historical_lookup(session, [medicine.id])
            self.assertIn(medicine.id, history)
            self.assertEqual(history[medicine.id]["observed_on"], dataset.dates[-1])
            original_predictor = forecast_api.run_prediction
            forecast_api.run_prediction = lambda features: 12
            try:
                forecasts = forecast_api.get_forecast(db=session)
            finally:
                forecast_api.run_prediction = original_predictor
            result = next(item for item in forecasts.forecasts if item.medicine_id == medicine.id)
            self.assertEqual(result.current_stock, 321)
            self.assertIsNone(forecasts.model_accuracy)

            analytics = get_analytics(session)
            self.assertEqual(len(analytics.monthly_trends), 7)
            self.assertEqual(
                sum(item.value for item in analytics.monthly_trends),
                sum(row["Quantity_Sold"] for row in dataset.rows),
            )
            self.assertTrue(all(item.data_type == "historical_observation" for item in analytics.monthly_trends))


if __name__ == "__main__":
    unittest.main()
