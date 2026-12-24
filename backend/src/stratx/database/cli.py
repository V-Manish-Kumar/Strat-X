"""CLI commands for PostgreSQL / Alembic database status and migrations (`stratx db`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from stratx.core.config import load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.database.session import check_database_status, run_migrations
from stratx.repositories.relational import sync_snapshot_metadata_to_db


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratx db",
        description="Inspect optional PostgreSQL readiness and run Alembic schema migrations.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    status = commands.add_parser(
        "status",
        help="check PostgreSQL configuration, reachability, and Alembic revision",
    )
    status.add_argument("--json", action="store_true", dest="json_output")

    migrate = commands.add_parser(
        "migrate",
        help="apply Alembic schema migrations (or inspect offline DDL with --dry-run)",
    )
    migrate.add_argument("--revision", default="head")
    migrate.add_argument("--dry-run", action="store_true")
    migrate.add_argument("--json", action="store_true", dest="json_output")

    sync = commands.add_parser(
        "sync",
        help="idempotently synchronize canonical Parquet metadata and match tables to PostgreSQL",
    )
    sync.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute `stratx db status|migrate` cleanly with safe offline error handling."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2

    try:
        if args.command == "status":
            status = check_database_status(settings)
            _emit(status.as_dict(), json_output=args.json_output)
            return 0 if status.connected else 3

        if args.command == "migrate":
            result = run_migrations(
                settings,
                target_revision=args.revision,
                dry_run=args.dry_run,
            )
            _emit(result, json_output=args.json_output)
            return 0

        if args.command == "sync":
            synced = sync_snapshot_metadata_to_db(settings)
            _emit(
                {"status": "synchronized", "tables": synced},
                json_output=args.json_output,
            )
            return 0
    except StratXError as exc:
        _emit({"status": "unavailable", "detail": str(exc)}, json_output=args.json_output)
        return 3
    return 0


def _emit(payload: Any, *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return
    for key, val in payload.items():
        print(f"{key}: {val}")
