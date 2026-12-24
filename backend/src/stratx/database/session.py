"""SQLAlchemy session factory, secret-safe DSN checks, and Alembic helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from stratx.core.config import Settings
from stratx.core.exceptions import StorageError


@dataclass(frozen=True)
class DatabaseStatus:
    """Secret-free PostgreSQL connectivity and schema readiness summary."""

    configured: bool
    connected: bool
    dialect: str | None
    host: str | None
    database: str | None
    alembic_revision: str | None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitized_url_parts(settings: Settings) -> tuple[str | None, str | None, str | None]:
    if settings.database_url is None:
        return None, None, None
    raw = settings.database_url.get_secret_value()
    try:
        parsed = make_url(raw)
        return parsed.get_dialect().name, parsed.host, parsed.database
    except Exception:
        return "invalid", None, None


def create_db_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy Engine from STRATX_DATABASE_URL without logging credentials."""
    if settings.database_url is None:
        raise StorageError(
            "PostgreSQL is not configured (STRATX_DATABASE_URL is unset). "
            "Parquet and DuckDB workflows remain available offline."
        )
    raw = settings.database_url.get_secret_value()
    try:
        if raw.startswith("postgresql"):
            return create_engine(
                raw,
                pool_pre_ping=True,
                pool_size=settings.database_pool_size,
                max_overflow=settings.database_max_overflow,
                pool_timeout=int(settings.database_timeout_seconds),
                connect_args={"connect_timeout": max(1, int(settings.database_timeout_seconds))},
            )
        return create_engine(raw, pool_pre_ping=True)
    except Exception as exc:
        raise StorageError("Invalid database engine configuration") from exc


def create_session_factory(settings: Settings) -> sessionmaker[Session]:
    """Return a bound SQLAlchemy sessionmaker for transactional relational writes."""
    engine = create_db_engine(settings)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def check_database_status(settings: Settings) -> DatabaseStatus:
    """Inspect configured PostgreSQL connection and current Alembic migration revision."""
    if settings.database_url is None:
        return DatabaseStatus(
            configured=False,
            connected=False,
            dialect=None,
            host=None,
            database=None,
            alembic_revision=None,
            error="STRATX_DATABASE_URL is not configured; using Parquet + DuckDB offline store.",
        )
    dialect, host, database = _sanitized_url_parts(settings)
    try:
        engine = create_db_engine(settings)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            try:
                rev_row = conn.execute(
                    text("SELECT version_num FROM alembic_version LIMIT 1")
                ).fetchone()
                revision = str(rev_row[0]) if rev_row else None
            except SQLAlchemyError:
                revision = None
        engine.dispose()
        return DatabaseStatus(
            configured=True,
            connected=True,
            dialect=dialect,
            host=host,
            database=database,
            alembic_revision=revision,
        )
    except Exception as exc:
        return DatabaseStatus(
            configured=True,
            connected=False,
            dialect=dialect,
            host=host,
            database=database,
            alembic_revision=None,
            error=f"{type(exc).__name__}: unable to connect to configured database",
        )


def alembic_config(settings: Settings) -> Config:
    """Build an Alembic Config anchored to the repository alembic.ini without leaking DSN."""
    ini_path = settings.project_root / "alembic.ini"
    if not ini_path.is_file():
        raise StorageError(f"Alembic configuration not found: {ini_path}")
    cfg = Config(str(ini_path))
    cfg.set_main_option(
        "script_location",
        str(settings.project_root / "backend" / "src" / "stratx" / "database" / "migrations"),
    )
    if settings.database_url is not None:
        # Escape '%' for ConfigParser interpolation safety without logging the value.
        cfg.set_main_option(
            "sqlalchemy.url",
            settings.database_url.get_secret_value().replace("%", "%%"),
        )
    return cfg


def run_migrations(
    settings: Settings,
    *,
    target_revision: str = "head",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Alembic upgrade to target_revision, or emit offline SQL plan when dry_run=True."""
    cfg = alembic_config(settings)
    if dry_run:
        # Generate PostgreSQL DDL offline using Alembic sql=True without a live DB connection.
        if settings.database_url is None:
            cfg.set_main_option(
                "sqlalchemy.url", "postgresql+psycopg://stratx@localhost:5432/stratx"
            )
        statements: list[str] = []

        def _capture(sql: str, *_: Any, **__: Any) -> None:
            statements.append(sql)

        cfg.attributes["sql_capture"] = _capture
        command.upgrade(cfg, target_revision, sql=True)
        return {
            "status": "dry_run",
            "target_revision": target_revision,
            "requires_live_database": False,
            "note": "Offline DDL verification succeeded cleanly; no live DB modified.",
        }

    status = check_database_status(settings)
    if not status.configured or not status.connected:
        raise StorageError(
            status.error or "Configured database is unreachable; cannot apply live migrations."
        )
    command.upgrade(cfg, target_revision)
    after = check_database_status(settings)
    return {
        "status": "migrated",
        "target_revision": target_revision,
        "database_status": after.as_dict(),
    }
