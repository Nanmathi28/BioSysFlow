"""
Stage 3 automated verification tests:
  1. Role-based access control (`admin`, `pharmacist`, `customer`) and `X-Cron-Secret` auth.
  2. End-to-end `/api/v2/sales/*` + `/api/v2/forecasts/*` workflow across 0w, 1-3w, 4-7w, >=8w tiers,
     including idempotent `/generate` upsert and closed-week `/evaluate`.
  3. `/api/v2/research/benchmarks` verification against saved Phase 3D.1 outputs.
  4. Health checks on decoupled legacy routes (`/forecast`, `/forecast/chart-data`,
     `/restocking/recommendations`, `/analytics`, `/medicines`).

All HTTP tests execute in-process over FastAPI ASGI with an isolated in-memory SQLite DB
via `app.dependency_overrides[get_db]` (zero writes to Neon PostgreSQL).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def _ensure_test_env() -> None:
    os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
    os.environ.setdefault("SECRET_KEY", "stage3-unit-test-secret-key")
    os.environ.setdefault("CLOUDINARY_CLOUD_NAME", "test")
    os.environ.setdefault("CLOUDINARY_API_KEY", "test")
    os.environ.setdefault("CLOUDINARY_API_SECRET", "test")


_ensure_test_env()

import app.models  # noqa: E402, F401
from app.auth.jwt_handler import create_access_token  # noqa: E402
from app.database.connection import Base, get_db  # noqa: E402
from app.ml.production.forecast_service import latest_completed_week_start  # noqa: E402
from app.models.forecasting import (  # noqa: E402
    ForecastEvaluation,
    ForecastModelRun,
    MedicineSalesTransaction,
    WeeklyDemandForecast,
)
from app.models.inventory import Inventory  # noqa: E402
from app.models.medicine import Medicine  # noqa: E402
from app.models.order import Order, OrderItem, OrderStatus  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.services.sales_ledger_service import sync_fulfilled_order_to_ledger  # noqa: E402
from main import app  # noqa: E402


async def _asgi_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    json_body: dict | list | None = None,
) -> tuple[int, dict]:
    parsed = urlsplit(url)
    body_bytes = b""
    req_headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
        req_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parsed.path,
        "raw_path": parsed.path.encode("ascii"),
        "query_string": parsed.query.encode("ascii"),
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent = False
    status_code = 500
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw = b"".join(chunks).decode("utf-8") if chunks else "{}"
    return status_code, json.loads(raw) if raw else {}


def call_api(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    json_body: dict | list | None = None,
) -> tuple[int, dict]:
    return asyncio.run(_asgi_request(method, url, headers=headers, json_body=json_body))


class TestStage3ApiV2(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

        def _override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
        self._prev_cron_secret = os.environ.get("CRON_SECRET")
        os.environ["CRON_SECRET"] = "test-cron-secret-value"

        self._seed_users_and_catalog()

    def tearDown(self):
        app.dependency_overrides.clear()
        if self._prev_cron_secret is None:
            os.environ.pop("CRON_SECRET", None)
        else:
            os.environ["CRON_SECRET"] = self._prev_cron_secret
        self.engine.dispose()

    def _seed_users_and_catalog(self):
        db = self.SessionLocal()
        try:
            users = [
                User(
                    full_name="Admin One",
                    email="admin@biosysflow.test",
                    password_hash="hashed",
                    role=UserRole.ADMIN,
                ),
                User(
                    full_name="Pharma One",
                    email="pharmacist@biosysflow.test",
                    password_hash="hashed",
                    role=UserRole.PHARMACIST,
                ),
                User(
                    full_name="Cust One",
                    email="customer@biosysflow.test",
                    password_hash="hashed",
                    role=UserRole.CUSTOMER,
                ),
            ]
            db.add_all(users)
            db.flush()

            self.admin_token = create_access_token({"sub": "admin@biosysflow.test", "role": "admin"})
            self.pharmacist_token = create_access_token(
                {"sub": "pharmacist@biosysflow.test", "role": "pharmacist"}
            )
            self.customer_token = create_access_token(
                {"sub": "customer@biosysflow.test", "role": "customer"}
            )
            self.customer_id = int(users[2].id)

            med_names = [
                ("Zero History Med", "Analgesics", 25.0, 40, 15, 25),
                ("Two Week Med", "Antibiotics", 80.0, 12, 15, 30),
                ("Five Week Med", "Vitamins", 45.0, 22, 10, 25),
                ("Nine Week TSB Med", "Diabetes", 120.0, 50, 20, 40),
            ]
            self.med_ids: list[int] = []
            for name, cat, price, stock, safety, reorder in med_names:
                med = Medicine(
                    medicine_name=name,
                    category=cat,
                    manufacturer="BioLab India",
                    medicine_form="Tablet",
                    price=price,
                )
                db.add(med)
                db.flush()
                db.add(
                    Inventory(
                        medicine_id=med.id,
                        batch_number=f"B-{med.id}",
                        expiry_date=datetime.now(timezone.utc) + timedelta(days=180),
                        current_stock=stock,
                        safety_stock=safety,
                        reorder_level=reorder,
                    )
                )
                self.med_ids.append(int(med.id))
            db.commit()
        finally:
            db.close()

    def _auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def _seed_historical_sales(self, origin: date) -> None:
        """
        Seed multi-channel sales up to `origin + 6 days`:
          - med[0]: 0 weeks (new medicine, no sales)
          - med[1]: 2 weeks via counter POS (origin-7d, origin)
          - med[2]: 5 weeks via counter POS (origin-28d .. origin)
          - med[3]: 9 weeks combining fulfilled online order (origin-56d) + counter POS
        """
        db = self.SessionLocal()
        try:
            online_order = Order(
                user_id=self.customer_id,
                order_number="ORD-STAGE3-001",
                total_amount=360.0,
                status=OrderStatus.DELIVERED.value,
                created_at=datetime.combine(origin - timedelta(days=56), datetime.min.time()),
                updated_at=datetime.combine(origin - timedelta(days=56), datetime.min.time()),
            )
            db.add(online_order)
            db.flush()
            db.add(
                OrderItem(
                    order_id=online_order.id,
                    medicine_id=self.med_ids[3],
                    quantity=3,
                    price=120.0,
                    subtotal=360.0,
                )
            )
            db.flush()
            inserted_online = sync_fulfilled_order_to_ledger(db, online_order, commit=False)
            self.assertEqual(inserted_online, 1)
            db.commit()
        finally:
            db.close()

        pos_items = [
            {
                "medicine_id": self.med_ids[1],
                "sale_date": (origin - timedelta(days=7)).isoformat(),
                "quantity_sold": 6.0,
                "unit_price": 80.0,
                "source_channel": "pos_counter",
                "external_tx_ref": "POS-M1-W1",
            },
            {
                "medicine_id": self.med_ids[1],
                "sale_date": origin.isoformat(),
                "quantity_sold": 10.0,
                "unit_price": 80.0,
                "source_channel": "pos_counter",
                "external_tx_ref": "POS-M1-W2",
            },
        ]
        for idx, wk_off in enumerate(range(4, -1, -1)):
            pos_items.append(
                {
                    "medicine_id": self.med_ids[2],
                    "sale_date": (origin - timedelta(days=7 * wk_off)).isoformat(),
                    "quantity_sold": float(8 + idx * 2),
                    "unit_price": 45.0,
                    "source_channel": "pos_counter",
                    "external_tx_ref": f"POS-M2-W{wk_off}",
                }
            )
        # Weeks 2..9 for med[3] (week 1 came from fulfilled online order at origin - 56d)
        for idx, wk_off in enumerate(range(7, -1, -1)):
            pos_items.append(
                {
                    "medicine_id": self.med_ids[3],
                    "sale_date": (origin - timedelta(days=7 * wk_off)).isoformat(),
                    "quantity_sold": float(10 + idx) if wk_off % 2 == 0 else 6.0,
                    "unit_price": 120.0,
                    "source_channel": "pos_counter",
                    "external_tx_ref": f"POS-M3-W{wk_off}",
                }
            )

        status_code, payload = call_api(
            "POST",
            "/api/v2/sales/record",
            headers=self._auth(self.pharmacist_token),
            json_body={"items": pos_items},
        )
        self.assertEqual(status_code, 200)
        self.assertEqual(payload["inserted"], len(pos_items))
        self.assertEqual(payload["skipped_duplicates"], 0)

        # Duplicate replay check via API
        status_dup, payload_dup = call_api(
            "POST",
            "/api/v2/sales/record",
            headers=self._auth(self.pharmacist_token),
            json_body={"items": pos_items[:2]},
        )
        self.assertEqual(status_dup, 200)
        self.assertEqual(payload_dup["inserted"], 0)
        self.assertEqual(payload_dup["skipped_duplicates"], 2)

    def test_rbac_matrix_and_cron_secret(self):
        # Unauthenticated rejected
        code, _ = call_api("GET", "/api/v2/forecasts/summary")
        self.assertEqual(code, 401)
        code, _ = call_api("POST", "/api/v2/forecasts/generate", json_body={})
        self.assertEqual(code, 401)

        # Customer receives 403 across all v2 operational/sales/research endpoints
        cust_headers = self._auth(self.customer_token)
        for method, path, body in [
            ("GET", "/api/v2/forecasts/summary", None),
            ("GET", f"/api/v2/forecasts/medicine/{self.med_ids[0]}", None),
            ("POST", "/api/v2/forecasts/generate", {}),
            ("POST", "/api/v2/forecasts/evaluate", {}),
            ("GET", "/api/v2/sales/recent", None),
            (
                "POST",
                "/api/v2/sales/record",
                {
                    "items": [
                        {
                            "medicine_id": self.med_ids[0],
                            "sale_date": date.today().isoformat(),
                            "quantity_sold": 1,
                        }
                    ]
                },
            ),
            ("GET", "/api/v2/research/benchmarks", None),
        ]:
            code, _ = call_api(method, path, headers=cust_headers, json_body=body)
            self.assertEqual(code, 403, f"Expected 403 for customer on {method} {path}, got {code}")

        # Pharmacist can read forecasts/research & record sales, but CANNOT trigger generate/evaluate
        ph_headers = self._auth(self.pharmacist_token)
        code, _ = call_api("GET", "/api/v2/forecasts/summary", headers=ph_headers)
        self.assertEqual(code, 200)
        code, _ = call_api("GET", "/api/v2/sales/recent", headers=ph_headers)
        self.assertEqual(code, 200)
        code, _ = call_api("POST", "/api/v2/forecasts/generate", headers=ph_headers, json_body={})
        self.assertEqual(code, 403)
        code, _ = call_api("POST", "/api/v2/forecasts/evaluate", headers=ph_headers, json_body={})
        self.assertEqual(code, 403)

        # Invalid X-Cron-Secret rejected with 401
        code, _ = call_api(
            "POST",
            "/api/v2/forecasts/generate",
            headers={"X-Cron-Secret": "wrong-secret"},
            json_body={},
        )
        self.assertEqual(code, 401)

        # Valid X-Cron-Secret succeeds on generate & evaluate
        code, gen_cron = call_api(
            "POST",
            "/api/v2/forecasts/generate",
            headers={"X-Cron-Secret": "test-cron-secret-value"},
            json_body={},
        )
        self.assertEqual(code, 200)
        self.assertEqual(gen_cron["run"]["trigger_source"], "render_cron_weekly")

    def test_end_to_end_forecast_lifecycle_and_legacy_decoupling(self):
        # Empty state checks on decoupled legacy routes before any transactions exist
        code, empty_analytics = call_api("GET", "/analytics")
        self.assertEqual(code, 200)
        self.assertEqual(empty_analytics["monthly_trends"], [])

        code, empty_legacy_fc = call_api("GET", "/forecast")
        self.assertEqual(code, 200)
        self.assertEqual(empty_legacy_fc["model_accuracy"], 0.0)
        self.assertNotEqual(empty_legacy_fc["model_accuracy"], 96.8)

        # Pick an origin 4 weeks prior to latest_completed_week_start so h=1 week is already closed
        origin = latest_completed_week_start() - timedelta(days=28)
        self._seed_historical_sales(origin)

        # Verify recent sales show both online_order and pos_counter channels
        code, recent = call_api("GET", "/api/v2/sales/recent?limit=50", headers=self._auth(self.pharmacist_token))
        self.assertEqual(code, 200)
        channels = {row["source_channel"] for row in recent["items"]}
        self.assertEqual(channels, {"online_order", "pos_counter"})

        # Generate forecasts twice for identical origin -> idempotent upsert on (medicine_id, origin, horizon)
        admin_headers = self._auth(self.admin_token)
        code, gen1 = call_api(
            "POST",
            "/api/v2/forecasts/generate",
            headers=admin_headers,
            json_body={"origin_week_start": origin.isoformat(), "max_horizon_weeks": 8},
        )
        self.assertEqual(code, 200)
        self.assertEqual(gen1["forecasts_upserted"], 32)
        self.assertEqual(gen1["run"]["trigger_source"], "admin_manual")
        self.assertEqual(gen1["run"]["tsb_primary_count"], 1)
        self.assertEqual(gen1["run"]["fallback_count"], 2)
        self.assertEqual(gen1["run"]["insufficient_history_count"], 1)

        code, gen2 = call_api(
            "POST",
            "/api/v2/forecasts/generate",
            headers=admin_headers,
            json_body={"origin_week_start": origin.isoformat(), "max_horizon_weeks": 8},
        )
        self.assertEqual(code, 200)

        db = self.SessionLocal()
        try:
            self.assertEqual(db.query(ForecastModelRun).count(), 2)
            self.assertEqual(db.query(WeeklyDemandForecast).count(), 32)
        finally:
            db.close()

        # Verify summary breakdown & per-medicine tiers
        code, summary = call_api("GET", "/api/v2/forecasts/summary", headers=self._auth(self.pharmacist_token))
        self.assertEqual(code, 200)
        self.assertEqual(summary["currency"], "INR")
        self.assertEqual(summary["breakdown"]["tsb_primary_count"], 1)
        self.assertEqual(summary["breakdown"]["fallback_count"], 2)
        self.assertEqual(summary["breakdown"]["insufficient_history_count"], 1)

        by_id = {item["medicine_id"]: item for item in summary["items"]}
        self.assertIsNone(by_id[self.med_ids[0]]["predicted_qty"])
        self.assertEqual(by_id[self.med_ids[0]]["model_used"], "none")
        self.assertEqual(by_id[self.med_ids[1]]["model_used"], "short_history_mean")
        self.assertAlmostEqual(by_id[self.med_ids[1]]["predicted_qty"], 8.0, places=6)
        self.assertEqual(by_id[self.med_ids[2]]["model_used"], "moving_avg_4w")
        self.assertEqual(by_id[self.med_ids[3]]["model_used"], "tsb")
        self.assertGreater(by_id[self.med_ids[3]]["predicted_qty"], 0.0)

        # Medicine detail view for TSB medicine
        code, detail = call_api(
            "GET",
            f"/api/v2/forecasts/medicine/{self.med_ids[3]}",
            headers=self._auth(self.pharmacist_token),
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(detail["historical_weekly_sales"]), 9)
        self.assertIsNotNone(detail["operational_forecast_1w"])
        self.assertEqual(len(detail["planning_forecasts_2_to_8w"]), 7)
        self.assertIn("38.05%", detail["planning_limitation_notice"])

        # Record realized sales in h=1 target week (origin + 7 days), then evaluate closed weeks
        target_h1_date = (origin + timedelta(days=7)).isoformat()
        code, _ = call_api(
            "POST",
            "/api/v2/sales/record",
            headers=self._auth(self.pharmacist_token),
            json_body={
                "items": [
                    {
                        "medicine_id": self.med_ids[3],
                        "sale_date": target_h1_date,
                        "quantity_sold": 11.0,
                        "unit_price": 120.0,
                        "external_tx_ref": "POS-EVAL-M3-H1",
                    }
                ]
            },
        )
        self.assertEqual(code, 200)

        # Evaluate at as_of_date = origin + 20 days -> h=1 (ends origin+13) is closed
        eval_as_of = (origin + timedelta(days=20)).isoformat()
        code, ev1 = call_api(
            "POST",
            "/api/v2/forecasts/evaluate",
            headers=admin_headers,
            json_body={"as_of_date": eval_as_of},
        )
        self.assertEqual(code, 200)
        self.assertEqual(ev1["newly_evaluated"], 3)  # 3 non-null h=1 medicines; 0w med excluded
        self.assertEqual(ev1["total_evaluations"], 3)
        self.assertIsNotNone(ev1["h1_wape_pct"])

        # Repeat evaluate -> strictly idempotent
        code, ev2 = call_api(
            "POST",
            "/api/v2/forecasts/evaluate",
            headers=admin_headers,
            json_body={"as_of_date": eval_as_of},
        )
        self.assertEqual(code, 200)
        self.assertEqual(ev2["newly_evaluated"], 0)

        # Verify evaluation surfaces inside medicine detail
        code, detail_after = call_api(
            "GET",
            f"/api/v2/forecasts/medicine/{self.med_ids[3]}",
            headers=self._auth(self.pharmacist_token),
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(detail_after["evaluations"]), 1)
        self.assertEqual(detail_after["evaluations"][0]["actual_qty"], 11.0)

        # Verify decoupled legacy endpoints operate on real DB data cleanly
        code, legacy_fc = call_api("GET", "/forecast")
        self.assertEqual(code, 200)
        self.assertEqual(len(legacy_fc["forecasts"]), 4)
        self.assertNotEqual(legacy_fc["model_accuracy"], 96.8)

        code, chart = call_api("GET", "/forecast/chart-data")
        self.assertEqual(code, 200)
        self.assertGreater(len(chart["monthly_sales_trend"]), 0)

        code, restock = call_api("GET", "/restocking/recommendations")
        self.assertEqual(code, 200)
        self.assertGreater(len(restock["recommendations"]), 0)

        code, analytics = call_api("GET", "/analytics")
        self.assertEqual(code, 200)
        self.assertGreater(len(analytics["monthly_trends"]), 0)

        code, meds = call_api("GET", "/medicines")
        self.assertEqual(code, 200)
        self.assertEqual(len(meds), 4)
        get_med_routes = [
            r for r in app.routes if getattr(r, "path", None) == "/medicines" and "GET" in getattr(r, "methods", set())
        ]
        self.assertEqual(len(get_med_routes), 1)

    def test_research_benchmarks_endpoint(self):
        code, res = call_api(
            "GET",
            "/api/v2/research/benchmarks",
            headers=self._auth(self.pharmacist_token),
        )
        self.assertEqual(code, 200)
        self.assertFalse(res["is_live_production_data"])
        self.assertEqual(res["benchmark_currency"], "IDR")
        self.assertEqual(res["production_currency"], "INR")
        self.assertEqual(len(res["models"]), 16)
        self.assertAlmostEqual(res["selected_production_model"]["cv_wape_pct"], 33.9623, places=3)
        self.assertAlmostEqual(res["best_ml_challenger"]["cv_wape_pct"], 35.1507, places=3)
        self.assertEqual(res["copras_winner"]["model"], "croston_classic")
        self.assertEqual(res["statistical_summary"]["friedman_p_value"], "8.44e-408")
        self.assertEqual(res["statistical_summary"]["tsb_wilcoxon_holm_wins"], 15)
        self.assertEqual(
            res["statistical_summary"]["tsb_vs_random_forest"]["holm_p_value"], "4.22e-10"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
