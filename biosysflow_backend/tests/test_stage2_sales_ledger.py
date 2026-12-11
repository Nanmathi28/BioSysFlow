"""
Stage 2 automated verification tests:
  1. Read-only live PostgreSQL schema & partial unique index verification (when DATABASE_URL is set).
  2. Isolated in-memory SQLite verification of `sales_ledger_service`:
     - Idempotent online order sync (confirmed/delivered recorded once; pending/cancelled excluded).
     - Counter POS batch recording with duplicate `external_tx_ref` protection and validation.
     - Weekly series loading into Stage 1 `forecast_medicine` fallback ladder.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def _load_env_if_missing() -> None:
    env_path = os.path.join(BACKEND_DIR, "env")
    if os.path.isfile(env_path) and not os.environ.get("DATABASE_URL"):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
    os.environ.setdefault("SECRET_KEY", "test-secret")
    os.environ.setdefault("CLOUDINARY_CLOUD_NAME", "test")
    os.environ.setdefault("CLOUDINARY_API_KEY", "test")
    os.environ.setdefault("CLOUDINARY_API_SECRET", "test")


_load_env_if_missing()

from app.database.connection import Base  # noqa: E402
from app.ml.production import FallbackTier, ForecastStatus, forecast_medicine  # noqa: E402
import app.models  # noqa: E402, F401
from app.models.forecasting import MedicineSalesTransaction  # noqa: E402
from app.models.medicine import Medicine  # noqa: E402
from app.models.order import Order, OrderItem, OrderStatus  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.services.sales_ledger_service import (  # noqa: E402
    CounterSaleItem,
    load_weekly_sales_series,
    record_counter_sale_batch,
    sync_fulfilled_order_to_ledger,
)


class TestStage2PostgresSchema(unittest.TestCase):
    """Read-only verification that Stage 2 Alembic tables and partial unique indexes exist in Neon."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.db_url = os.environ.get("DATABASE_URL", "")

    def test_stage2_tables_and_indexes_exist_in_postgres(self) -> None:
        if not self.db_url.startswith("postgresql"):
            self.skipTest("PostgreSQL DATABASE_URL not configured in environment.")
        engine = create_engine(self.db_url)
        try:
            insp = inspect(engine)
            tables = set(insp.get_table_names())
            expected_existing = {
                "users",
                "medicines",
                "inventory",
                "suppliers",
                "alerts",
                "orders",
                "order_items",
                "restock_requests",
                "prescriptions",
            }
            expected_new = {
                "medicine_sales_transactions",
                "forecast_model_runs",
                "weekly_demand_forecasts",
                "forecast_evaluations",
                "medicine_external_mappings",
            }
            self.assertTrue(expected_existing.issubset(tables), f"Missing existing tables: {expected_existing - tables}")
            self.assertTrue(expected_new.issubset(tables), f"Missing Stage 2 tables: {expected_new - tables}")

            with engine.connect() as conn:
                idx_rows = conn.execute(
                    text(
                        "SELECT tablename, indexname, indexdef FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename IN ("
                        "'medicine_sales_transactions', 'forecast_model_runs', "
                        "'weekly_demand_forecasts', 'forecast_evaluations', 'medicine_external_mappings')"
                    )
                ).fetchall()
                ver_row = conn.execute(text("SELECT version_num FROM alembic_version")).fetchone()
            idx_names = {r[1] for r in idx_rows}
            self.assertIn("uq_mst_source_order_med", idx_names)
            self.assertIn("uq_mst_external_tx_ref", idx_names)
            self.assertIn("idx_mst_med_date_std", idx_names)
            self.assertIn("uq_wdf_med_origin_horizon", idx_names)
            self.assertIsNotNone(ver_row)
            self.assertEqual(ver_row[0], "f2a9c4d81e30")
        finally:
            engine.dispose()


class TestStage2SalesLedgerService(unittest.TestCase):
    """Transactional unit & integration tests for unified sales ledger + Stage 1 TSB pipeline."""

    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.db = self.Session()

        self.user = User(
            full_name="Test Pharmacist",
            email="pharm@test.local",
            password_hash="hashed",
            role=UserRole.PHARMACIST,
        )
        self.med1 = Medicine(medicine_name="Amoxicillin 500mg", category="Antibiotics", manufacturer="BioLab", price=12.0)
        self.med2 = Medicine(medicine_name="Paracetamol 500mg", category="Analgesics", manufacturer="BioLab", price=5.0)
        self.med3 = Medicine(medicine_name="New Med Zero History", category="General", manufacturer="BioLab", price=8.0)
        self.db.add_all([self.user, self.med1, self.med2, self.med3])
        self.db.commit()
        for obj in (self.user, self.med1, self.med2, self.med3):
            self.db.refresh(obj)

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def test_sync_fulfilled_order_idempotency_and_status_filtering(self) -> None:
        ts = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
        pending_order = Order(
            user_id=self.user.id,
            order_number="ORD-PEND-1",
            total_amount=24.0,
            status=OrderStatus.PENDING.value,
            created_at=ts,
            updated_at=ts,
        )
        cancelled_order = Order(
            user_id=self.user.id,
            order_number="ORD-CANC-1",
            total_amount=12.0,
            status=OrderStatus.CANCELLED.value,
            created_at=ts,
            updated_at=ts,
        )
        confirmed_order = Order(
            user_id=self.user.id,
            order_number="ORD-CONF-1",
            total_amount=34.0,
            status=OrderStatus.CONFIRMED.value,
            created_at=ts,
            updated_at=ts,
        )
        self.db.add_all([pending_order, cancelled_order, confirmed_order])
        self.db.flush()

        # Duplicate medicine line inside the same confirmed order should aggregate cleanly to qty=3
        self.db.add_all([
            OrderItem(order_id=pending_order.id, medicine_id=self.med1.id, quantity=2, price=12.0, subtotal=24.0),
            OrderItem(order_id=cancelled_order.id, medicine_id=self.med1.id, quantity=1, price=12.0, subtotal=12.0),
            OrderItem(order_id=confirmed_order.id, medicine_id=self.med1.id, quantity=2, price=12.0, subtotal=24.0),
            OrderItem(order_id=confirmed_order.id, medicine_id=self.med1.id, quantity=1, price=12.0, subtotal=12.0),
            OrderItem(order_id=confirmed_order.id, medicine_id=self.med2.id, quantity=2, price=5.0, subtotal=10.0),
        ])
        self.db.commit()

        self.assertEqual(sync_fulfilled_order_to_ledger(self.db, pending_order, self.user.id), 0)
        self.assertEqual(sync_fulfilled_order_to_ledger(self.db, cancelled_order, self.user.id), 0)

        first_sync = sync_fulfilled_order_to_ledger(self.db, confirmed_order, self.user.id, commit=True)
        second_sync = sync_fulfilled_order_to_ledger(self.db, confirmed_order, self.user.id, commit=True)
        self.assertEqual(first_sync, 2)
        self.assertEqual(second_sync, 0)

        rows = self.db.query(MedicineSalesTransaction).order_by(MedicineSalesTransaction.medicine_id).all()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].medicine_id, self.med1.id)
        self.assertEqual(rows[0].quantity_sold, 3.0)
        self.assertEqual(rows[0].source_channel, "online_order")
        self.assertEqual(rows[1].medicine_id, self.med2.id)
        self.assertEqual(rows[1].quantity_sold, 2.0)

    def test_counter_sale_batch_validation_and_duplicate_ref_protection(self) -> None:
        res1 = record_counter_sale_batch(
            self.db,
            [
                CounterSaleItem(
                    medicine_id=self.med1.id,
                    sale_date=date(2026, 11, 20),
                    quantity_sold=5.0,
                    unit_price=12.0,
                    source_channel="pos_counter",
                    external_tx_ref="POS-1001",
                ),
                CounterSaleItem(
                    medicine_id=self.med1.id,
                    sale_date=date(2026, 11, 20),
                    quantity_sold=5.0,
                    unit_price=12.0,
                    source_channel="pos_counter",
                    external_tx_ref="POS-1001",
                ),
            ],
            recorded_by_user_id=self.user.id,
        )
        self.assertEqual(res1["inserted"], 1)
        self.assertEqual(res1["skipped_duplicates"], 1)

        res2 = record_counter_sale_batch(
            self.db,
            [{"medicine_id": self.med1.id, "sale_date": date(2026, 11, 20), "quantity_sold": 5.0, "external_tx_ref": "POS-1001"}],
            recorded_by_user_id=self.user.id,
        )
        self.assertEqual(res2["inserted"], 0)
        self.assertEqual(res2["skipped_duplicates"], 1)

        with self.assertRaises(ValueError):
            record_counter_sale_batch(
                self.db,
                [{"medicine_id": 999999, "sale_date": date(2026, 11, 20), "quantity_sold": 2.0}],
            )
        with self.assertRaises(ValueError):
            record_counter_sale_batch(
                self.db,
                [{"medicine_id": self.med1.id, "sale_date": date(2026, 11, 20), "quantity_sold": 0.0}],
            )

    def test_load_weekly_sales_series_feeds_stage1_forecaster(self) -> None:
        origin_monday = date(2026, 11, 30)
        cutoff_sunday = date(2026, 12, 6)
        items: list[CounterSaleItem] = []
        for w in range(9):
            d = origin_monday - timedelta(days=7 * w)
            items.append(
                CounterSaleItem(
                    medicine_id=self.med1.id,
                    sale_date=d,
                    quantity_sold=10.0 + w,
                    source_channel="pos_import",
                    external_tx_ref=f"M1-W{w}",
                )
            )
        for w in range(5):
            d = origin_monday - timedelta(days=7 * w)
            items.append(
                CounterSaleItem(
                    medicine_id=self.med2.id,
                    sale_date=d,
                    quantity_sold=8.0,
                    source_channel="pos_counter",
                    external_tx_ref=f"M2-W{w}",
                )
            )
        items.append(
            CounterSaleItem(
                medicine_id=self.med1.id,
                sale_date=origin_monday,
                quantity_sold=-5.0,
                transaction_type="return_void",
                source_channel="pos_counter",
                external_tx_ref="RET-1",
            )
        )
        items.append(
            CounterSaleItem(
                medicine_id=self.med1.id,
                sale_date=cutoff_sunday + timedelta(days=1),
                quantity_sold=999.0,
                source_channel="pos_counter",
                external_tx_ref="FUT-1",
            )
        )
        record_counter_sale_batch(self.db, items, recorded_by_user_id=self.user.id)

        series_map = load_weekly_sales_series(self.db, cutoff_sunday)
        f1 = forecast_medicine(self.med1.id, series_map.get(self.med1.id, []), origin_monday, max_horizon_weeks=8)
        f2 = forecast_medicine(self.med2.id, series_map.get(self.med2.id, []), origin_monday, max_horizon_weeks=8)
        f3 = forecast_medicine(self.med3.id, series_map.get(self.med3.id, []), origin_monday, max_horizon_weeks=8)

        self.assertEqual(f1.observed_span_weeks, 9)
        self.assertEqual(f1.fallback_tier, FallbackTier.PRIMARY_TSB)
        self.assertEqual(f1.forecast_status, ForecastStatus.OK)
        self.assertIsNotNone(f1.predicted_demand_1w)

        self.assertEqual(f2.observed_span_weeks, 5)
        self.assertEqual(f2.fallback_tier, FallbackTier.MA4_SHORT_HISTORY)
        self.assertAlmostEqual(f2.predicted_demand_1w or 0.0, 8.0, places=9)

        self.assertEqual(f3.observed_span_weeks, 0)
        self.assertEqual(f3.fallback_tier, FallbackTier.NULL_INSUFFICIENT)
        self.assertIsNone(f3.predicted_demand_1w)


if __name__ == "__main__":
    unittest.main()
