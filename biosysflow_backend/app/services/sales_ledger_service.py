"""
Stage 2 unified sales ledger service (`medicine_sales_transactions`).

Combines:
  1. Idempotent sync of fulfilled/confirmed online customer orders (`orders` / `order_items`),
     excluding `pending` and `cancelled` orders.
  2. Validated batch recording of counter POS sales (`pos_counter` / `pos_import`) keyed
     strictly by `medicines.id` (`INTEGER`) with optional `external_tx_ref` idempotency.
  3. Chronological complete Monday-Sunday ISO-week series loading for Stage 1 TSB forecasting.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import numpy as np
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ml.production.forecast_service import SalesTransactionRecord, aggregate_weekly_sales
from app.models.forecasting import MedicineSalesTransaction
from app.models.medicine import Medicine
from app.models.order import Order, OrderStatus

FULFILLED_ORDER_STATUSES: frozenset[str] = frozenset(
    {
        OrderStatus.CONFIRMED.value,
        OrderStatus.PROCESSING.value,
        OrderStatus.SHIPPED.value,
        OrderStatus.DELIVERED.value,
    }
)
COUNTER_CHANNELS: frozenset[str] = frozenset({"pos_counter", "pos_import"})
VALID_TX_TYPES: frozenset[str] = frozenset({"sale_standard", "return_void", "adjustment"})


@dataclass(frozen=True)
class CounterSaleItem:
    """Validated counter POS / import line item."""

    medicine_id: int
    sale_date: date
    quantity_sold: float
    unit_price: float | None = None
    transaction_type: str = "sale_standard"
    source_channel: str = "pos_counter"
    external_tx_ref: str | None = None


def _normalize_status(status_val: Any) -> str:
    if hasattr(status_val, "value"):
        return str(status_val.value).strip().lower()
    return str(status_val or "").strip().lower()


def sync_fulfilled_order_to_ledger(
    db: Session,
    order: Order,
    recorded_by_user_id: int | None = None,
    commit: bool = False,
) -> int:
    """
    Idempotently record items from a fulfilled/confirmed customer order into
    `medicine_sales_transactions`. Excludes `pending` and `cancelled` orders.
    Returns the number of newly inserted ledger rows.
    """
    status_str = _normalize_status(order.status)
    if status_str not in FULFILLED_ORDER_STATUSES:
        return 0

    # Aggregate order items by medicine_id so multi-line identical items never violate
    # the partial unique constraint on (source_order_id, medicine_id).
    grouped: dict[int, dict[str, float]] = {}
    for item in order.order_items:
        if item.medicine_id is None or item.quantity is None or float(item.quantity) <= 0.0:
            continue
        mid = int(item.medicine_id)
        entry = grouped.setdefault(mid, {"qty": 0.0, "subtotal": 0.0})
        entry["qty"] += float(item.quantity)
        entry["subtotal"] += float(item.subtotal) if item.subtotal is not None else float(item.quantity) * float(item.price or 0.0)

    if not grouped:
        return 0

    existing_meds = {
        int(row[0])
        for row in db.query(MedicineSalesTransaction.medicine_id)
        .filter(MedicineSalesTransaction.source_order_id == order.id)
        .all()
    }
    ts_ref = order.updated_at or order.created_at or datetime.now(timezone.utc)
    sale_dt = ts_ref.date() if isinstance(ts_ref, datetime) else ts_ref

    inserted = 0
    for mid, agg in grouped.items():
        if mid in existing_meds:
            continue
        qty = agg["qty"]
        unit_price = agg["subtotal"] / qty if qty > 0 else None
        tx = MedicineSalesTransaction(
            medicine_id=mid,
            sale_date=sale_dt,
            quantity_sold=qty,
            unit_price=unit_price,
            transaction_type="sale_standard",
            source_channel="online_order",
            source_order_id=order.id,
            external_tx_ref=None,
            recorded_by_user_id=recorded_by_user_id,
        )
        try:
            with db.begin_nested():
                db.add(tx)
                db.flush()
            inserted += 1
        except IntegrityError:
            # Concurrent/duplicate sync for the same (source_order_id, medicine_id)
            continue

    if commit and inserted > 0:
        db.commit()
    return inserted


def _coerce_counter_item(raw: CounterSaleItem | Mapping[str, Any]) -> CounterSaleItem:
    if isinstance(raw, CounterSaleItem):
        item = raw
    else:
        item = CounterSaleItem(
            medicine_id=int(raw["medicine_id"]),
            sale_date=raw["sale_date"],
            quantity_sold=float(raw["quantity_sold"]),
            unit_price=float(raw["unit_price"]) if raw.get("unit_price") is not None else None,
            transaction_type=str(raw.get("transaction_type", "sale_standard")),
            source_channel=str(raw.get("source_channel", "pos_counter")),
            external_tx_ref=str(raw["external_tx_ref"]).strip() if raw.get("external_tx_ref") else None,
        )

    if item.source_channel not in COUNTER_CHANNELS:
        raise ValueError(f"source_channel must be one of {sorted(COUNTER_CHANNELS)}; got {item.source_channel!r}.")
    if item.transaction_type not in VALID_TX_TYPES:
        raise ValueError(f"transaction_type must be one of {sorted(VALID_TX_TYPES)}; got {item.transaction_type!r}.")
    if not isinstance(item.sale_date, date) or isinstance(item.sale_date, datetime):
        raise ValueError(f"sale_date must be a datetime.date; got {item.sale_date!r}.")
    if not np.isfinite(item.quantity_sold):
        raise ValueError(f"quantity_sold must be finite; got {item.quantity_sold!r}.")
    if item.transaction_type == "sale_standard" and item.quantity_sold <= 0.0:
        raise ValueError(f"sale_standard requires quantity_sold > 0; got {item.quantity_sold!r}.")
    if item.transaction_type != "sale_standard" and item.quantity_sold == 0.0:
        raise ValueError("return_void and adjustment require non-zero quantity_sold.")
    if item.unit_price is not None and (not np.isfinite(item.unit_price) or item.unit_price < 0.0):
        raise ValueError(f"unit_price must be finite and >= 0; got {item.unit_price!r}.")
    return item


def record_counter_sale_batch(
    db: Session,
    items: Sequence[CounterSaleItem | Mapping[str, Any]],
    recorded_by_user_id: int | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    """
    Validate and insert a batch of counter POS or CSV-imported sales lines into
    `medicine_sales_transactions` with duplicate `external_tx_ref` protection.
    """
    coerced = [_coerce_counter_item(raw) for raw in items]
    if not coerced:
        return {"inserted": 0, "skipped_duplicates": 0, "transaction_ids": []}

    med_ids = {c.medicine_id for c in coerced}
    found_meds = {
        int(row[0])
        for row in db.query(Medicine.id).filter(Medicine.id.in_(med_ids)).all()
    }
    missing = sorted(med_ids - found_meds)
    if missing:
        raise ValueError(f"Unknown medicine_id(s) in sales batch: {missing}.")

    ext_refs = {c.external_tx_ref for c in coerced if c.external_tx_ref is not None}
    existing_refs: set[str] = set()
    if ext_refs:
        existing_refs = {
            str(row[0])
            for row in db.query(MedicineSalesTransaction.external_tx_ref)
            .filter(MedicineSalesTransaction.external_tx_ref.in_(ext_refs))
            .all()
            if row[0] is not None
        }

    seen_refs_in_batch: set[str] = set()
    inserted_ids: list[int] = []
    skipped = 0

    for c in coerced:
        if c.external_tx_ref is not None:
            if c.external_tx_ref in existing_refs or c.external_tx_ref in seen_refs_in_batch:
                skipped += 1
                continue
            seen_refs_in_batch.add(c.external_tx_ref)

        tx = MedicineSalesTransaction(
            medicine_id=c.medicine_id,
            sale_date=c.sale_date,
            quantity_sold=c.quantity_sold,
            unit_price=c.unit_price,
            transaction_type=c.transaction_type,
            source_channel=c.source_channel,
            source_order_id=None,
            external_tx_ref=c.external_tx_ref,
            recorded_by_user_id=recorded_by_user_id,
        )
        try:
            with db.begin_nested():
                db.add(tx)
                db.flush()
            inserted_ids.append(int(tx.id))
        except IntegrityError:
            skipped += 1

    if commit and inserted_ids:
        db.commit()
    return {
        "inserted": len(inserted_ids),
        "skipped_duplicates": skipped,
        "transaction_ids": inserted_ids,
    }


def load_weekly_sales_series(
    db: Session,
    up_to_complete_sunday: date,
    medicine_ids: Sequence[int] | None = None,
) -> dict[int, np.ndarray]:
    """
    Load `sale_standard` sales up to `up_to_complete_sunday` and aggregate into complete
    Monday-Sunday ISO-week arrays compatible with `app.ml.production.forecast_service`.
    """
    if up_to_complete_sunday.weekday() != 6:
        raise ValueError(
            f"up_to_complete_sunday must be a Sunday (weekday == 6); got {up_to_complete_sunday}."
        )
    origin_week_start = up_to_complete_sunday - timedelta(days=6)

    query = db.query(
        MedicineSalesTransaction.medicine_id,
        MedicineSalesTransaction.sale_date,
        MedicineSalesTransaction.quantity_sold,
        MedicineSalesTransaction.transaction_type,
    ).filter(
        MedicineSalesTransaction.transaction_type == "sale_standard",
        MedicineSalesTransaction.sale_date <= up_to_complete_sunday,
    )
    if medicine_ids is not None:
        id_list = [int(m) for m in medicine_ids]
        if not id_list:
            return {}
        query = query.filter(MedicineSalesTransaction.medicine_id.in_(id_list))

    records = [
        SalesTransactionRecord(
            medicine_id=int(mid),
            sale_date=sdate,
            quantity_sold=float(qty),
            transaction_type=str(tx_type),
        )
        for mid, sdate, qty, tx_type in query.all()
    ]
    return aggregate_weekly_sales(records, origin_week_start)
