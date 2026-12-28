import pandas as pd
import os
import sys
import argparse
from datetime import datetime
import random
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add app to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sqlalchemy.orm import Session

# Paths
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'pharmacy_dataset.csv')


def staging_configuration(environ=None):
    """Return an explicitly acknowledged staging target without exposing its URL."""
    from sqlalchemy.engine import make_url

    environ = os.environ if environ is None else environ
    required = (
        'BIOSYSFLOW_STAGING_DATABASE_URL',
        'BIOSYSFLOW_STAGING_HOST',
        'BIOSYSFLOW_STAGING_DATABASE_NAME',
        'BIOSYSFLOW_STAGING_TARGET_ACK',
    )
    if any(not environ.get(name) for name in required):
        raise RuntimeError('Staging URL, host, database name, and acknowledgement are required')
    if environ['BIOSYSFLOW_STAGING_TARGET_ACK'] != 'verified-non-production':
        raise RuntimeError('Explicit non-production staging acknowledgement is required')

    url = make_url(environ['BIOSYSFLOW_STAGING_DATABASE_URL'])
    expected_host = environ['BIOSYSFLOW_STAGING_HOST'].rstrip('.').casefold()
    expected_database = environ['BIOSYSFLOW_STAGING_DATABASE_NAME']
    if (
        url.get_backend_name() != 'postgresql'
        or not url.host
        or url.host.rstrip('.').casefold() != expected_host
        or url.database != expected_database
    ):
        raise RuntimeError('Configured database URL does not match the expected PostgreSQL staging identity')
    return environ['BIOSYSFLOW_STAGING_DATABASE_URL'], expected_host, expected_database


def verify_staging_target(engine, expected_host, expected_database):
    """Verify a staging target is on a supported research-schema path."""
    from recovery_database import research_schema_is_ready, verify_database_identity
    from sqlalchemy import text

    verify_database_identity(engine, expected_host, expected_database)
    with engine.connect() as connection:
        if not research_schema_is_ready(connection):
            raise RuntimeError('Database has not passed the research-schema migration check')

def generate_supplier_contact_info(supplier_name):
    """Generate realistic contact information for a supplier."""
    # Generate realistic contact person name
    first_names = ['John', 'Jane', 'Michael', 'Sarah', 'Robert', 'Emily', 'David', 'Lisa', 'James', 'Maria', 'William', 'Jennifer', 'Richard', 'Patricia', 'Joseph']
    last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis', 'Rodriguez', 'Martinez', 'Wilson', 'Anderson', 'Taylor', 'Thomas', 'Moore']
    contact_person = f"{random.choice(first_names)} {random.choice(last_names)}"
    
    # Generate phone number
    phone = f"+1-{random.randint(200, 999)}-{random.randint(200, 999)}-{random.randint(1000, 9999)}"
    
    # Generate email
    email = f"{contact_person.lower().replace(' ', '.')}@{supplier_name.lower().replace(' ', '')}.com"
    
    # Generate address
    streets = ['Main St', 'Oak Ave', 'Pine Rd', 'Elm Blvd', 'Maple Dr', 'Cedar Ln', 'Washington Ave', 'Jefferson St', 'Madison Ave', 'Jackson Blvd']
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose']
    address = f"{random.randint(100, 9999)} {random.choice(streets)}, {random.choice(cities)}, USA"
    
    return {
        'contact_person': contact_person,
        'phone': phone,
        'email': email,
        'address': address
    }

def seed_suppliers(db: Session, df: pd.DataFrame):
    from app.models.supplier import Supplier

    """Seed suppliers table with unique suppliers from CSV."""
    logger.info("Starting supplier seeding...")
    
    # Get unique suppliers from CSV
    unique_suppliers = df['Supplier_Name'].unique()
    logger.info(f"Found {len(unique_suppliers)} unique suppliers in CSV")
    
    suppliers_inserted = 0
    suppliers_skipped = 0
    
    for supplier_name in unique_suppliers:
        # Check if supplier already exists
        existing = db.query(Supplier).filter(Supplier.supplier_name == supplier_name).first()
        if existing:
            logger.info(f"Supplier '{supplier_name}' already exists, skipping")
            suppliers_skipped += 1
            continue
        
        # Generate contact info
        contact_info = generate_supplier_contact_info(supplier_name)
        
        # Create supplier
        supplier = Supplier(
            supplier_name=supplier_name,
            contact_person=contact_info['contact_person'],
            phone=contact_info['phone'],
            email=contact_info['email'],
            address=contact_info['address']
        )
        
        db.add(supplier)
        suppliers_inserted += 1
        logger.info(f"Inserted supplier: {supplier_name}")
    
    db.commit()
    logger.info(f"Supplier seeding complete. Inserted: {suppliers_inserted}, Skipped: {suppliers_skipped}")
    
    return suppliers_inserted

def seed_medicines(db: Session, df: pd.DataFrame):
    from app.models.medicine import Medicine

    """Seed medicines table with unique medicines from CSV."""
    logger.info("Starting medicine seeding...")
    
    # Get unique medicines from CSV
    unique_medicines = df[['Medicine_Name', 'Category', 'Manufacturer', 'Medicine_Form', 'Price']].drop_duplicates()
    logger.info(f"Found {len(unique_medicines)} unique medicines in CSV")
    
    medicines_inserted = 0
    medicines_skipped = 0
    
    for _, row in unique_medicines.iterrows():
        medicine_name = row['Medicine_Name']
        
        # Check if medicine already exists
        existing = db.query(Medicine).filter(Medicine.medicine_name == medicine_name).first()
        if existing:
            logger.info(f"Medicine '{medicine_name}' already exists, skipping")
            medicines_skipped += 1
            continue
        
        # Create medicine (batch_number and expiry_date moved to inventory)
        medicine = Medicine(
            medicine_name=medicine_name,
            category=row['Category'],
            manufacturer=row['Manufacturer'],
            medicine_form=row['Medicine_Form'],
            price=float(row['Price']),
            description=f"{row['Category']} medicine manufactured by {row['Manufacturer']}"
        )
        
        db.add(medicine)
        medicines_inserted += 1
        logger.info(f"Inserted medicine: {medicine_name}")
    
    db.commit()
    logger.info(f"Medicine seeding complete. Inserted: {medicines_inserted}, Skipped: {medicines_skipped}")
    
    return medicines_inserted

def seed_inventory(db: Session, df: pd.DataFrame):
    from app.models.inventory import Inventory
    from app.models.medicine import Medicine

    """Seed inventory table with inventory records from CSV."""
    logger.info("Starting inventory seeding...")
    
    # Get unique medicine-inventory combinations
    # Use the latest inventory record for each medicine
    df["Date"] = pd.to_datetime(df["Date"])

    latest_inventory = (
        df.sort_values("Date")
          .groupby("Medicine_Name", as_index=False)
          .last()
    )

    logger.info(f"Found {len(latest_inventory)} latest inventory records in CSV")
    inventory_inserted = 0
    inventory_skipped = 0
    
    for _, row in latest_inventory.iterrows():
        medicine_name = row['Medicine_Name']
        
        # Get medicine from database
        medicine = db.query(Medicine).filter(Medicine.medicine_name == medicine_name).first()
        if not medicine:
            logger.warning(f"Medicine '{medicine_name}' not found in database, skipping inventory record")
            inventory_skipped += 1
            continue
        
        # Check if inventory already exists for this medicine
        existing = db.query(Inventory).filter(Inventory.medicine_id == medicine.id).first()
        if existing:
            logger.info(f"Inventory for medicine '{medicine_name}' already exists, skipping")
            inventory_skipped += 1
            continue
        
        # Calculate stock status
        current_stock = int(row['Current_Stock'])
        safety_stock = int(row['Safety_Stock'])
        reorder_level = int(row['Reorder_Level'])
        
        if current_stock <= safety_stock:
            stock_status = "RED"
        elif current_stock <= reorder_level:
            stock_status = "YELLOW"
        else:
            stock_status = "GREEN"
        
        # Create inventory
        expiry_date = pd.to_datetime(row['Expiry_Date'])
        inventory = Inventory(
            medicine_id=medicine.id,
            current_stock=current_stock,
            reorder_level=reorder_level,
            safety_stock=safety_stock,
            stock_status=stock_status,
            batch_number=row['Batch_Number'],
            expiry_date=expiry_date,
            record_source='dataset_snapshot',
            observed_on=pd.to_datetime(row['Date']).date(),
        )
        
        db.add(inventory)
        inventory_inserted += 1
        logger.info(f"Inserted inventory for medicine: {medicine_name} (Stock: {current_stock}, Status: {stock_status})")
    
    db.commit()
    logger.info(f"Inventory seeding complete. Inserted: {inventory_inserted}, Skipped: {inventory_skipped}")
    
    return inventory_inserted

def main():
    """Main seeding function."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=('staging', 'production'), default='staging')
    parser.add_argument('--allow-production-write', action='store_true')
    args = parser.parse_args()
    logger.info("=" * 60)
    logger.info("DATABASE SEEDING STARTED")
    logger.info("=" * 60)
    
    # Check if CSV file exists
    if not os.path.exists(CSV_PATH):
        logger.error(f"CSV file not found at: {CSV_PATH}")
        return
    
    # Load CSV data
    logger.info(f"Loading data from: {CSV_PATH}")
    target_engine = None
    try:
        df = pd.read_csv(CSV_PATH)
        logger.info(f"Loaded {len(df)} rows from CSV")
    except Exception as e:
        logger.error(f"Error loading CSV: {e}")
        return
    
    # Verify the explicitly configured staging target before loading the
    # application database module or opening a session. Never use DATABASE_URL
    # as a fallback.
    try:
        from recovery_database import create_engine_with_process_dns, database_target_configuration

        target_url, expected_host, expected_database = database_target_configuration(
            args.target, args.allow_production_write
        )
        target_engine = create_engine_with_process_dns(target_url)
        verify_staging_target(target_engine, expected_host, expected_database)
    except Exception as e:
        if target_engine is not None:
            target_engine.dispose()
        logger.error("Database target verification failed (%s); no seed writes were made.", type(e).__name__)
        return 1

    os.environ['DATABASE_URL'] = target_url
    from sqlalchemy.orm import sessionmaker

    db = sessionmaker(bind=target_engine, expire_on_commit=False)()
    
    try:
        # Seed in order: suppliers -> medicines -> inventory
        suppliers_count = seed_suppliers(db, df)
        medicines_count = seed_medicines(db, df)
        inventory_count = seed_inventory(db, df)
        
        logger.info("=" * 60)
        logger.info("DATABASE SEEDING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total suppliers inserted: {suppliers_count}")
        logger.info(f"Total medicines inserted: {medicines_count}")
        logger.info(f"Total inventory records inserted: {inventory_count}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Error during seeding: {e}")
        db.rollback()
        raise
    finally:
        db.close()
        target_engine.dispose()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
