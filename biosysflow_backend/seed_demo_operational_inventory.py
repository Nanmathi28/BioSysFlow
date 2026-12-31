"""Create clearly labelled demo operational stock without altering existing rows.

The command is restricted to the explicitly verified non-production staging
database. Historical ``dataset_snapshot`` rows are deliberately ignored.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import date, datetime, time, timedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def seed_demo_operational_inventory(db, observed_on: date | None = None) -> tuple[int, int]:
    """Insert one deterministic demo row per medicine lacking demo stock.

    Existing operational rows, prior demo rows, and historical snapshots are
    preserved. Repeated sequential calls therefore insert no duplicates.
    Returns ``(inserted, skipped)``.
    """
    from app.models.inventory import Inventory, StockStatus
    from app.models.medicine import Medicine

    observed_on = observed_on or date.today()
    # Lock catalogue rows so simultaneous PostgreSQL invocations serialize
    # before checking whether a demo row already exists.
    medicines = db.query(Medicine).order_by(Medicine.id.asc()).with_for_update().all()
    inserted = 0
    skipped = 0

    for medicine in medicines:
        already_seeded = (
            db.query(Inventory.id)
            .filter(
                Inventory.medicine_id == medicine.id,
                Inventory.record_source.in_(("operational", "demo_operational")),
            )
            .first()
        )
        if already_seeded:
            skipped += 1
            continue

        safety_stock = 10 + (medicine.id % 6)
        reorder_level = safety_stock + 12
        pattern = medicine.id % 4
        if pattern == 0:
            current_stock = max(0, safety_stock - 1)
        elif pattern == 1:
            current_stock = reorder_level - 1
        else:
            current_stock = reorder_level + 15 + (medicine.id % 18)

        status = (
            StockStatus.RED if current_stock <= safety_stock
            else StockStatus.YELLOW if current_stock <= reorder_level
            else StockStatus.GREEN
        )
        db.add(Inventory(
            medicine_id=medicine.id,
            current_stock=current_stock,
            reorder_level=reorder_level,
            safety_stock=safety_stock,
            stock_status=status,
            batch_number=f"DEMO-{medicine.id:05d}",
            expiry_date=datetime.combine(observed_on + timedelta(days=180 + medicine.id % 365), time.min),
            record_source="demo_operational",
            observed_on=observed_on,
        ))
        inserted += 1

    db.flush()
    return inserted, skipped


def main() -> int:
    """Connect only to an acknowledged staging target, then seed demo stock."""
    engine = None
    try:
        from recovery_database import create_engine_with_process_dns, database_target_configuration

        target_url, expected_host, expected_database = database_target_configuration("staging", False)
        engine = create_engine_with_process_dns(target_url)

        # Keep model imports until after the explicit target is selected. The
        # application engine is then configured to the same staging URL only.
        os.environ["DATABASE_URL"] = target_url
        from sqlalchemy.orm import sessionmaker
        from seed_database import verify_staging_target

        verify_staging_target(engine, expected_host, expected_database)
        session = sessionmaker(bind=engine, expire_on_commit=False)()
        try:
            inserted, skipped = seed_demo_operational_inventory(session)
            session.commit()
            logger.info("Demo operational inventory complete: inserted=%s, already seeded=%s", inserted, skipped)
            return 0
        except Exception:
            session.rollback()
            logger.exception("Demo operational inventory failed; transaction rolled back.")
            return 1
        finally:
            session.close()
    except Exception as exc:
        logger.error("Staging target verification failed (%s); no demo inventory was written.", type(exc).__name__)
        return 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
