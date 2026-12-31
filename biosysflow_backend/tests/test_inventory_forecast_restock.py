"""Local SQLite coverage for demo inventory, forecast, and restock behavior."""

import os
import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite:///unused-test-engine.db")
os.environ.setdefault("SECRET_KEY", "unit-test-only")
os.environ.setdefault("CLOUDINARY_CLOUD_NAME", "unit-test")
os.environ.setdefault("CLOUDINARY_API_KEY", "unit-test")
os.environ.setdefault("CLOUDINARY_API_SECRET", "unit-test")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.connection import Base
from app.models.dataset import DatasetImport, DatasetSupplierLabel, MedicineDailyRecord
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.models.restock_request import RestockRequest
from app.models.supplier import Supplier
from app.api.forecast import get_forecast, run_prediction_with_method
from app.api.analytics import get_analytics
from app.api.expiry import get_dataset_expiry_snapshots
from app.api.inventory import create_inventory, get_dataset_inventory_snapshots, get_inventory, update_inventory
from app.api.restocking import get_restocking_recommendations
from app.api.restock_requests import (
    accept_restock_request,
    complete_restock_request,
    create_restock_request,
    update_restock_request,
)
from app.schemas.inventory import InventoryCreate, InventoryUpdate
from app.schemas.restock_request import RestockRequestCreate, RestockRequestUpdate
from fastapi import HTTPException
from import_research_dataset import EXPECTED_COLUMNS, import_dataset, read_and_validate
from seed_demo_operational_inventory import seed_demo_operational_inventory
from recovery_database import database_target_configuration


class InventoryForecastRestockTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        self.addCleanup(self.engine.dispose)
        tables = [
            Medicine.__table__, Inventory.__table__, DatasetImport.__table__,
            DatasetSupplierLabel.__table__, MedicineDailyRecord.__table__,
            Supplier.__table__, RestockRequest.__table__,
        ]
        Base.metadata.create_all(self.engine, tables=tables)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _medicine(self, session):
        medicine = Medicine(
            medicine_name="Demo medicine", category="Pain Relief",
            manufacturer="Example Manufacturer", medicine_form="Tablet",
            price=12.5, storage_requirements="Room Temperature",
        )
        session.add(medicine)
        session.flush()
        return medicine

    def _sample_dataset(self):
        row = {
            "Date": "2025-01-01", "Medicine_ID": "7001",
            "Medicine_Name": "Demo medicine", "Category": "Pain Relief",
            "Manufacturer": "Example Manufacturer", "Medicine_Form": "Tablet",
            "Price": "12.50", "Current_Stock": "40", "Quantity_Sold": "4",
            "Supplier_Name": "Dataset Supplier", "Supplier_Lead_Time": "5",
            "Batch_Number": "B-7001-1", "Manufacturing_Date": "2024-01-01",
            "Expiry_Date": "2026-01-06", "Days_To_Expiry": "370",
            "Season": "Winter", "Month": "1", "Is_Festival": "0",
            "Avg_Last_7_Days_Sales": "3.5", "Avg_Last_30_Days_Sales": "4.0",
            "Safety_Stock": "10", "Reorder_Level": "15", "Future_Demand": "5",
            "Stock_Status": "Green", "Expiry_Risk": "Low", "Reorder_Required": "No",
            "Recommended_Reorder_Qty": "0", "Demand_Level": "Medium",
            "Stock_Cover_Days": "10", "Criticality_Level": "Medium",
            "Storage_Requirements": "Room Temperature",
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "fixture.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=EXPECTED_COLUMNS)
                writer.writeheader()
                writer.writerow(row)
            # Validation reads the content immediately, before the temporary
            # directory is removed.
            return read_and_validate(path, strict_reference_counts=False)

    def test_demo_seed_is_idempotent_and_preserves_snapshots_and_real_stock(self):
        with self.Session() as session:
            medicine_with_snapshot = self._medicine(session)
            snapshot = Inventory(
                medicine_id=medicine_with_snapshot.id, current_stock=40,
                reorder_level=15, safety_stock=10, record_source="dataset_snapshot",
                observed_on=date(2025, 7, 19), batch_number="CSV-BATCH",
            )
            medicine_with_live_stock = self._medicine(session)
            live = Inventory(
                medicine_id=medicine_with_live_stock.id, current_stock=777,
                reorder_level=20, safety_stock=8, record_source="operational",
            )
            session.add_all([snapshot, live])
            session.commit()

            self.assertEqual(seed_demo_operational_inventory(session, date(2026, 12, 28)), (1, 1))
            session.commit()
            self.assertEqual(seed_demo_operational_inventory(session, date(2026, 12, 29)), (0, 2))
            session.commit()

            self.assertEqual(snapshot.current_stock, 40)
            self.assertEqual(snapshot.observed_on, date(2025, 7, 19))
            self.assertEqual(live.current_stock, 777)
            demo_rows = session.query(Inventory).filter(Inventory.record_source == "demo_operational").all()
            self.assertEqual(len(demo_rows), 1)
            self.assertEqual(demo_rows[0].medicine_id, medicine_with_snapshot.id)
            self.assertEqual(demo_rows[0].observed_on, date(2026, 12, 28))
            self.assertTrue(demo_rows[0].batch_number.startswith("DEMO-"))
            with self.assertRaises(HTTPException) as error:
                update_inventory(
                    demo_rows[0].id,
                    InventoryUpdate(current_stock=1),
                    db=session,
                )
            self.assertEqual(error.exception.status_code, 409)

    def test_demo_seed_target_requires_explicit_staging_identity(self):
        with self.assertRaisesRegex(RuntimeError, "staging"):
            database_target_configuration("staging", environ={})

    def test_create_operational_inventory_allows_a_historical_snapshot_for_same_medicine(self):
        with self.Session() as session:
            medicine = self._medicine(session)
            snapshot = Inventory(
                medicine_id=medicine.id, current_stock=40, reorder_level=15,
                safety_stock=10, record_source="dataset_snapshot",
                observed_on=date(2025, 7, 19),
            )
            session.add(snapshot)
            session.commit()

            created = create_inventory(
                InventoryCreate(
                    medicine_id=medicine.id, current_stock=35,
                    reorder_level=15, safety_stock=10,
                ),
                db=session,
            )
            self.assertEqual(created.record_source, "operational")
            self.assertEqual(created.medicine_id, snapshot.medicine_id)
            self.assertEqual(snapshot.current_stock, 40)
            self.assertEqual(len(get_inventory(db=session)), 1)
            self.assertEqual(len(get_dataset_inventory_snapshots(db=session)), 1)

    def test_demo_only_inventory_cannot_create_a_real_restock_request(self):
        with self.Session() as session:
            medicine = self._medicine(session)
            session.add(Inventory(
                medicine_id=medicine.id, current_stock=4, reorder_level=15,
                safety_stock=8, record_source="demo_operational",
            ))
            session.commit()

            with self.assertRaises(HTTPException) as error:
                create_restock_request(
                    RestockRequestCreate(medicine_id=medicine.id, requested_quantity=10),
                    db=session,
                )
            self.assertEqual(error.exception.status_code, 409)
            self.assertEqual(session.query(RestockRequest).count(), 0)

            existing = RestockRequest(
                medicine_id=medicine.id, requested_quantity=10, status="pending",
            )
            session.add(existing)
            session.commit()
            for operation in (
                lambda: update_restock_request(
                    existing.id, RestockRequestUpdate(status="ordered"), db=session,
                ),
                lambda: accept_restock_request(existing.id, db=session),
                lambda: complete_restock_request(existing.id, db=session),
            ):
                with self.assertRaises(HTTPException) as blocked:
                    operation()
                self.assertEqual(blocked.exception.status_code, 409)
            session.refresh(existing)
            self.assertEqual(existing.status, "pending")

    def test_forecast_and_restock_use_demo_stock_and_disclose_prediction_method(self):
        import app.api.forecast as forecast_api

        dataset = self._sample_dataset()
        with self.Session() as session:
            import_dataset(dataset, session)
            medicine = session.query(Medicine).one()
            inserted, _ = seed_demo_operational_inventory(session, date(2026, 12, 28))
            self.assertEqual(inserted, 1)
            session.commit()

            original = forecast_api.predict_demand_for_medicine
            forecast_api.predict_demand_for_medicine = lambda features: 8
            try:
                forecast = get_forecast(db=session)
                restock = get_restocking_recommendations(db=session)
            finally:
                forecast_api.predict_demand_for_medicine = original

            self.assertEqual(len(forecast.forecasts), 1)
            self.assertEqual(forecast.forecasts[0].predicted_demand, 8)
            self.assertEqual(forecast.forecasts[0].prediction_method, "model")
            self.assertEqual(forecast.forecasts[0].inventory_source, "demo_operational")
            self.assertIsNone(forecast.horizon_months)
            self.assertEqual(restock.evaluated_medicines, 1)
            self.assertGreaterEqual(len(restock.recommendations), 1)
            self.assertEqual(restock.recommendations[0].inventory_source, "demo_operational")
            self.assertEqual(restock.recommendations[0].prediction_method, "model")

    def test_dataset_snapshot_drives_labelled_forecast_and_advisory_restock_only(self):
        import app.api.forecast as forecast_api

        dataset = self._sample_dataset()
        with self.Session() as session:
            import_dataset(dataset, session)
            medicine = session.query(Medicine).one()
            snapshot = Inventory(
                medicine_id=medicine.id, current_stock=8, reorder_level=15,
                safety_stock=10, batch_number="CSV-BATCH",
                expiry_date=__import__("datetime").datetime(2026, 1, 6),
                record_source="dataset_snapshot", observed_on=date(2025, 7, 19),
            )
            session.add(snapshot)
            session.commit()

            original = forecast_api.predict_demand_for_medicine
            forecast_api.predict_demand_for_medicine = lambda features: 8
            try:
                forecast = get_forecast(db=session)
                restock = get_restocking_recommendations(db=session)
            finally:
                forecast_api.predict_demand_for_medicine = original

            self.assertEqual(get_inventory(db=session), [])
            self.assertEqual(len(get_dataset_inventory_snapshots(db=session)), 1)
            self.assertEqual(forecast.forecasts[0].inventory_source, "dataset_snapshot")
            self.assertEqual(forecast.forecasts[0].inventory_as_of, date(2025, 7, 19))
            self.assertEqual(forecast.forecasts[0].predicted_demand, 8)
            self.assertEqual(restock.evaluated_medicines, 1)
            self.assertEqual(restock.recommendations[0].inventory_source, "dataset_snapshot")
            self.assertEqual(restock.recommendations[0].inventory_as_of, date(2025, 7, 19))

            with self.assertRaises(HTTPException) as error:
                create_restock_request(
                    RestockRequestCreate(medicine_id=medicine.id, requested_quantity=10),
                    db=session,
                )
            self.assertEqual(error.exception.status_code, 409)
            self.assertEqual(session.query(RestockRequest).count(), 0)
            self.assertEqual(snapshot.current_stock, 8)

            expiry_rows = get_dataset_expiry_snapshots(db=session)
            self.assertEqual(expiry_rows[0]["days_to_expiry_at_observation"], 171)
            analytics = get_analytics(db=session)
            self.assertEqual(analytics.dataset_snapshot_summary.observation_count, 1)
            self.assertEqual(analytics.dataset_snapshot_summary.as_of, "2025-07-19")
            self.assertEqual(analytics.dataset_snapshot_summary.stock_units, 8)

    def test_model_failure_returns_only_labelled_observed_baseline(self):
        import app.api.forecast as forecast_api

        original = forecast_api.predict_demand_for_medicine
        forecast_api.predict_demand_for_medicine = lambda features: (_ for _ in ()).throw(RuntimeError("test"))
        try:
            value, method = run_prediction_with_method({"Avg_Last_30_Days_Sales": 4.6})
        finally:
            forecast_api.predict_demand_for_medicine = original
        self.assertEqual(value, 5)
        self.assertEqual(method, "observed_30_day_mean")

    def test_predict_preprocessing_uses_saved_feature_order_and_checks_missing_inputs(self):
        import app.ml.predict as predictor

        class Model:
            def predict(self, frame):
                self.columns = list(frame.columns)
                return [9.0]

        class Encoder:
            classes_ = ["Pain Relief"]

            def transform(self, values):
                return [0 for _ in values]

        model = Model()
        feature_info = {
            "feature_columns": [
                "Category", "Current_Stock", "Safety_Stock",
                "Avg_Last_7_Days_Sales", "Stock_to_Safety_Ratio", "Sales_Velocity",
            ]
        }
        original = predictor.load_model
        predictor.load_model = lambda: (model, feature_info, {"Category": Encoder()})
        try:
            self.assertEqual(predictor.predict_demand({
                "Category": "Pain Relief", "Current_Stock": 20,
                "Safety_Stock": 4, "Avg_Last_7_Days_Sales": 3,
            }), [9.0])
            self.assertEqual(model.columns, feature_info["feature_columns"])
            with self.assertRaisesRegex(ValueError, "Missing required features"):
                predictor.predict_demand({"Category": "Pain Relief"})
        finally:
            predictor.load_model = original


if __name__ == "__main__":
    unittest.main()
