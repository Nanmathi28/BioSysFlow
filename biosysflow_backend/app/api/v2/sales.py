"""Stage 3 FastAPI router for `/api/v2/sales/*` counter POS ledger endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.auth.dependencies import require_roles
from app.database.connection import get_db
from app.models.forecasting import MedicineSalesTransaction
from app.models.medicine import Medicine
from app.schemas.v2_forecasting import (
    CounterSaleRecordRequest,
    CounterSaleRecordResponse,
    RecentSaleItem,
    RecentSalesResponse,
)
from app.services.sales_ledger_service import CounterSaleItem, record_counter_sale_batch

router = APIRouter(prefix="/api/v2/sales", tags=["Sales Ledger v2"])

_VALID_CHANNELS = frozenset({"online_order", "pos_counter", "pos_import"})


@router.post("/record", response_model=CounterSaleRecordResponse)
def record_counter_sales(
    req: CounterSaleRecordRequest,
    current_user=Depends(require_roles("admin", "pharmacist")),
    db: Session = Depends(get_db),
):
    """Record counter POS dispensing or imported sales into `medicine_sales_transactions`."""
    batch_items = [
        CounterSaleItem(
            medicine_id=line.medicine_id,
            sale_date=line.sale_date,
            quantity_sold=line.quantity_sold,
            unit_price=line.unit_price,
            transaction_type=line.transaction_type,
            source_channel=line.source_channel,
            external_tx_ref=line.external_tx_ref,
        )
        for line in req.items
    ]
    try:
        res = record_counter_sale_batch(
            db,
            batch_items,
            recorded_by_user_id=int(current_user.id),
            commit=True,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return CounterSaleRecordResponse(
        inserted=int(res["inserted"]),
        skipped_duplicates=int(res["skipped_duplicates"]),
        transaction_ids=[int(tid) for tid in res["transaction_ids"]],
    )


@router.get("/recent", response_model=RecentSalesResponse)
def list_recent_sales(
    limit: int = Query(default=50, ge=1, le=200),
    medicine_id: Optional[int] = Query(default=None, gt=0),
    source_channel: Optional[str] = Query(default=None),
    _user=Depends(require_roles("admin", "pharmacist")),
    db: Session = Depends(get_db),
):
    """List recent unified sales ledger entries with channel provenance."""
    if source_channel is not None and source_channel not in _VALID_CHANNELS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"source_channel must be one of {sorted(_VALID_CHANNELS)}.",
        )

    query = (
        db.query(MedicineSalesTransaction, Medicine.medicine_name)
        .join(Medicine, MedicineSalesTransaction.medicine_id == Medicine.id)
    )
    if medicine_id is not None:
        query = query.filter(MedicineSalesTransaction.medicine_id == medicine_id)
    if source_channel is not None:
        query = query.filter(MedicineSalesTransaction.source_channel == source_channel)

    rows = (
        query.order_by(MedicineSalesTransaction.sale_date.desc(), MedicineSalesTransaction.id.desc())
        .limit(limit)
        .all()
    )

    items = [
        RecentSaleItem(
            id=int(tx.id),
            medicine_id=int(tx.medicine_id),
            medicine_name=str(med_name),
            sale_date=tx.sale_date,
            quantity_sold=float(tx.quantity_sold),
            unit_price=float(tx.unit_price) if tx.unit_price is not None else None,
            transaction_type=str(tx.transaction_type),
            source_channel=str(tx.source_channel),
            source_order_id=int(tx.source_order_id) if tx.source_order_id is not None else None,
            external_tx_ref=str(tx.external_tx_ref) if tx.external_tx_ref is not None else None,
            recorded_by_user_id=(
                int(tx.recorded_by_user_id) if tx.recorded_by_user_id is not None else None
            ),
            created_at=tx.created_at,
        )
        for tx, med_name in rows
    ]

    return RecentSalesResponse(
        total_returned=len(items),
        items=items,
    )
