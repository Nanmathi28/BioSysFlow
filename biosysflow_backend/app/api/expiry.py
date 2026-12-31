from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List
from app.database.connection import get_db
from app.models.inventory import Inventory
from app.models.medicine import Medicine
from app.schemas.inventory import DatasetExpiryItemResponse, ExpiryItemResponse

router = APIRouter(prefix="/expiry", tags=["Expiry"])


def build_expiry_items(inventories: list[Inventory]) -> list[dict]:
    return [
        {
            "id": inventory.id,
            "medicine_id": inventory.medicine_id,
            "medicine_name": inventory.medicine.medicine_name,
            "category": inventory.medicine.category,
            "batch_number": inventory.batch_number,
            "expiry_date": inventory.expiry_date,
            "stock_status": inventory.stock_status,
            "updated_at": inventory.updated_at,
        }
        for inventory in inventories
        if inventory.medicine is not None
    ]


@router.get("", response_model=List[ExpiryItemResponse])
def get_all_expiry_medicines(db: Session = Depends(get_db)):
    inventories = db.query(Inventory).join(Inventory.medicine).filter(
        Inventory.record_source == "operational"
    ).all()
    return build_expiry_items(inventories)


@router.get("/critical", response_model=List[ExpiryItemResponse])
def get_critical_expiry_medicines(db: Session = Depends(get_db)):
    critical_date = datetime.now() + timedelta(days=30)
    inventories = db.query(Inventory).join(Inventory.medicine).filter(
        Inventory.expiry_date != None,
        Inventory.record_source == "operational",
        Inventory.expiry_date <= critical_date
    ).all()
    return build_expiry_items(inventories)


@router.get("/warning", response_model=List[ExpiryItemResponse])
def get_warning_expiry_medicines(db: Session = Depends(get_db)):
    warning_start = datetime.now() + timedelta(days=31)
    warning_end = datetime.now() + timedelta(days=90)
    inventories = db.query(Inventory).join(Inventory.medicine).filter(
        Inventory.expiry_date != None,
        Inventory.record_source == "operational",
        Inventory.expiry_date >= warning_start,
        Inventory.expiry_date <= warning_end
    ).all()
    return build_expiry_items(inventories)


@router.get("/safe", response_model=List[ExpiryItemResponse])
def get_safe_expiry_medicines(db: Session = Depends(get_db)):
    safe_date = datetime.now() + timedelta(days=90)
    inventories = db.query(Inventory).join(Inventory.medicine).filter(
        Inventory.expiry_date != None,
        Inventory.record_source == "operational",
        Inventory.expiry_date > safe_date
    ).all()
    return build_expiry_items(inventories)


@router.get("/dataset-snapshots", response_model=List[DatasetExpiryItemResponse])
def get_dataset_expiry_snapshots(db: Session = Depends(get_db)):
    """Historical expiry details measured against each snapshot's own date."""
    inventories = db.query(Inventory).join(Inventory.medicine).filter(
        Inventory.record_source == "dataset_snapshot"
    ).order_by(Inventory.observed_on.desc(), Inventory.id.asc()).all()
    results = []
    for item in inventories:
        expiry_date = item.expiry_date.date() if item.expiry_date else None
        days = (expiry_date - item.observed_on).days if expiry_date and item.observed_on else None
        results.append({
            "id": item.id,
            "medicine_id": item.medicine_id,
            "medicine_name": item.medicine.medicine_name,
            "category": item.medicine.category,
            "batch_number": item.batch_number,
            "expiry_date": item.expiry_date,
            "observed_on": item.observed_on,
            "days_to_expiry_at_observation": days,
            "record_source": item.record_source,
        })
    return results
