"""Alembic migration environment configured for STRAT-X SQLAlchemy metadata."""

from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

import stratx.agents.memory.orm  # noqa: F401 - register Phase 8 tables with Base.metadata
import stratx.auth.orm  # noqa: F401 - register Phase 9 auth & audit tables with Base.metadata
import stratx.jobs.orm  # noqa: F401 - register Phase 9 jobs, workflows & reports with Base.metadata
import stratx.knowledge.storage.orm  # noqa: F401 - register Phase 7 tables with Base.metadata
from stratx.database.models import Base

config = context.config
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL DDL without opening a live PostgreSQL connection."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live configured SQLAlchemy engine."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
