"""Database helpers for explicitly targeted, process-scoped recovery commands."""

from __future__ import annotations

import ipaddress
import os
from typing import Any

from sqlalchemy import create_engine, text
ALEMBIC_BASE_REVISION = "a7b3c9e12f40"
LOCAL_ALEMBIC_HEAD = "b7d9f15a6c20"
RECONCILIATION_ID = "research-history-reconciliation-v1"


def create_engine_with_process_dns(database_url: str) -> Any:
    """Resolve public hostnames with dnspython and pass hostaddr only to this engine.

    The SQLAlchemy URL retains its original hostname, which libpq uses for TLS
    hostname handling. DNS answers are resolved afresh for every invocation.
    """
    from sqlalchemy.engine import make_url

    url = make_url(database_url)
    if url.get_backend_name() != "postgresql" or not url.host:
        raise RuntimeError("Recovery target must be a PostgreSQL URL with a host")

    try:
        ipaddress.ip_address(url.host)
        addresses = [url.host]
    except ValueError:
        if url.host.casefold() == "localhost":
            addresses = [None]
        else:
            import dns.resolver

            resolver = dns.resolver.Resolver(configure=False)
            resolver.nameservers = ["8.8.8.8", "1.1.1.1"]
            resolver.timeout = 4
            resolver.lifetime = 8
            addresses = sorted({answer.address for answer in resolver.resolve(url.host, "A")})

    last_error: Exception | None = None
    for address in addresses:
        connect_args = {"hostaddr": address} if address is not None else {}
        engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return engine
        except Exception as exc:
            last_error = exc
            engine.dispose()
    raise RuntimeError("Could not connect to the verified PostgreSQL target through resolved addresses") from last_error


def database_target_configuration(target: str, allow_production_write: bool = False, environ: Any = None):
    environ = os.environ if environ is None else environ
    if target == "staging":
        values = (
            environ.get("BIOSYSFLOW_STAGING_DATABASE_URL"),
            environ.get("BIOSYSFLOW_STAGING_HOST"),
            environ.get("BIOSYSFLOW_STAGING_DATABASE_NAME"),
        )
        if not all(values) or environ.get("BIOSYSFLOW_STAGING_TARGET_ACK") != "verified-non-production":
            raise RuntimeError("Verified staging URL, host, database name, and acknowledgement are required")
        return values
    values = (
        environ.get("BIOSYSFLOW_APPROVED_PRODUCTION_DATABASE_URL"),
        environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_HOST"),
        environ.get("BIOSYSFLOW_PRODUCTION_DATABASE_NAME"),
    )
    if (
        not allow_production_write
        or not all(values)
        or environ.get("BIOSYSFLOW_PRODUCTION_WRITE_ACK") != "authorized-by-owner"
    ):
        raise RuntimeError("Explicit production target, owner acknowledgement, and write flag are required")
    return values


def verify_database_identity(engine: Any, expected_host: str, expected_database: str) -> None:
    from sqlalchemy.engine import make_url

    url = make_url(engine.url)
    if engine.dialect.name != "postgresql":
        raise RuntimeError("Recovery target is not PostgreSQL")
    if not expected_host or not url.host or url.host.rstrip(".").casefold() != expected_host.rstrip(".").casefold():
        raise RuntimeError("Configured database host does not match the expected target")
    if not expected_database or url.database != expected_database:
        raise RuntimeError("Configured database name does not match the expected target")
    with engine.connect() as connection:
        actual_database = connection.execute(text("SELECT current_database()")).scalar_one()
        if actual_database != expected_database:
            raise RuntimeError("Connected database name does not match the expected target")


def research_schema_is_ready(connection: Any) -> bool:
    """Accept the regular local Alembic head or this guarded standalone recovery."""
    tables = set(connection.execute(text(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
    )).scalars())
    if "alembic_version" not in tables:
        return False
    revisions = connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
    if revisions == [LOCAL_ALEMBIC_HEAD]:
        return all(name in tables for name in (
            "dataset_imports", "dataset_supplier_labels", "medicine_daily_records"
        ))
    if revisions != [ALEMBIC_BASE_REVISION] or "biosysflow_recovery_migrations" not in tables:
        return False
    marker = connection.execute(
        text("SELECT 1 FROM biosysflow_recovery_migrations WHERE migration_id = :migration_id"),
        {"migration_id": RECONCILIATION_ID},
    ).scalar_one_or_none()
    return marker is not None and all(name in tables for name in (
        "dataset_imports", "dataset_supplier_labels", "medicine_daily_records"
    ))
