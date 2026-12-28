# BioSysFlow Recovery Runbook

## Production diagnosis status

Production was not contacted. The workspace contains no Render deployment binding, no Neon database binding, and no retained production logs. The local `.env` files are not evidence of deployed settings; their values were not inspected or printed.

Before any production change, a read-only review must verify:

1. The Render service, deployed commit, and service URL used by Vercel.
2. That Render's `DATABASE_URL` identifies the intended Neon project, `production` branch, and `neondb` database. Compare the target without sharing credentials.
3. The presence and row counts of core tables, including `medicines`, `inventory`, `suppliers`, `users`, `orders`, `order_items`, `alerts`, `restock_requests`, and `prescriptions`.
4. The current Alembic revision and whether the deployed API code matches the expected service.
5. The Vercel build's `VITE_API_URL` target.

Do not infer missing tables or deleted rows from the repository. A read-only production review needs separate explicit authorization.

## Implemented data model

- `Medicine.source_dataset_id` is a nullable unique mapping to the CSV ID; the application medicine primary key remains independent.
- `Medicine.storage_requirements` preserves the catalogue attribute.
- `DatasetImport` stores dataset name, file name, SHA-256 version, date range, row count, and import timestamp.
- `DatasetSupplierLabel` stores dataset-provided supplier names separately from operational suppliers.
- `MedicineDailyRecord` stores one dated observation per medicine, with all supplied daily values and a unique `(medicine_id, observed_on)` constraint.
- Inventory records now carry `record_source` and `observed_on`. Existing rows default to `operational`; optional demo snapshots are marked `dataset_snapshot`.

The historical importer never writes operational suppliers, users, orders, order items, prescriptions, alerts, or restock requests. It never updates existing inventory. Demo snapshots are optional and read-only through inventory update/delete routes. Operational dashboard, expiry, export, forecast, alert generation, and restocking queries exclude dataset snapshots.

The existing initial and order migrations are preserved as released. Both contain upgrade-time `DROP TYPE ... CASCADE` statements; their production application status is unknown. No migration was executed during this work. Do not use those historical upgrades on a populated database without a reviewed base revision and explicit safety review.

## Local validation

Default importer invocation validates the CSV and performs no database access:

```powershell
Set-Location biosysflow_backend
..\venv\Scripts\python.exe import_research_dataset.py
```

## PostgreSQL staging setup and test

Provision a new, dedicated PostgreSQL staging database in a separate Neon project (or another isolated PostgreSQL service). Do not use a production project, branch, database, or copied production URL. Record the staging host and database name from the staging provider. Configure these values privately in the current shell or a secret manager; never echo them or paste them into logs:

- `BIOSYSFLOW_STAGING_DATABASE_URL`: staging-only PostgreSQL connection URL.
- `BIOSYSFLOW_STAGING_HOST`: hostname from that staging URL.
- `BIOSYSFLOW_STAGING_DATABASE_NAME`: expected database name.
- `BIOSYSFLOW_STAGING_TARGET_ACK`: exact literal `verified-non-production`.
- `SECRET_KEY`, `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, and `CLOUDINARY_API_SECRET`: required by backend settings when Alembic imports the application. Use staging-only credentials or dummy values if these integrations are not used by the migration.

The staging URL must be provisioned independently. Do not set it by copying `DATABASE_URL` from Render or a local production `.env`. If a staging URL is already present, verify its provider project, host, branch, and database name in the provider console before running any command. The integration test also checks the configured host, connected `current_database()`, and exact base revision. It refuses non-PostgreSQL, wrong-identity, wrong-revision, or non-empty core tables.

The historical chain includes the released `001_initial_schema.py` and `003_add_orders.py` files, both of which contain upgrade-time enum `DROP TYPE ... CASCADE`. Apply that legacy chain only to a newly created, empty staging database. Never use this setup command against an existing or populated database. From the repository root, prepare the empty staging database at the base revision:

```powershell
$env:DATABASE_URL = $env:BIOSYSFLOW_STAGING_DATABASE_URL
.\venv\Scripts\python.exe -c "import os; from alembic import command; from alembic.config import Config; os.chdir('biosysflow_backend'); command.upgrade(Config('alembic.ini'), 'c652e47acb4d')"
```

Then run the opt-in PostgreSQL integration test from the repository root. It verifies staging identity and base revision, upgrades only the new forward migration to `b7d9f15a6c20`, imports all 20,000 observations, checks repeated import and conflict rollback, and validates foreign keys, preservation, forecast history, and analytics. It leaves data in the staging database; use a fresh isolated staging database for another full run.

```powershell
Set-Location biosysflow_backend
..\venv\Scripts\python.exe -m unittest discover -s tests -p test_postgres_recovery_integration.py -v
```

The normal local test suite can run without staging; the PostgreSQL integration test skips unless all staging identity variables are set. No production command is provided here. Production remains outside this runbook and must not be targeted by changing the staging variables.
