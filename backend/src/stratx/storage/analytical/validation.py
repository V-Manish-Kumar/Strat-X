"""Analytical Parquet & DuckDB store validation and reconciliation checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    refresh_duckdb_views,
)
from stratx.storage.analytical.schema import TABLE_DEFINITIONS


@dataclass(frozen=True)
class AnalyticalValidationReport:
    """Structural, uniqueness, referential, and accounting validation result."""

    valid: bool
    populated_tables: tuple[str, ...]
    empty_tables: tuple[str, ...]
    duplicate_key_counts: dict[str, int] = field(default_factory=dict)
    orphan_counts: dict[str, int] = field(default_factory=dict)
    cast_invariant_failures: int = 0
    supplement_accounting_failures: int = 0
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "populated_tables": list(self.populated_tables),
            "empty_tables": list(self.empty_tables),
            "duplicate_key_counts": self.duplicate_key_counts,
            "orphan_counts": self.orphan_counts,
            "cast_invariant_failures": self.cast_invariant_failures,
            "supplement_accounting_failures": self.supplement_accounting_failures,
            "errors": list(self.errors),
        }


def validate_analytical_store(
    paths: AnalyticalStorePaths,
    *,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> AnalyticalValidationReport:
    """Verify Parquet readability, primary key uniqueness, referential links, and invariants."""
    populated, empty = refresh_duckdb_views(
        paths,
        memory_limit_mb=memory_limit_mb,
        threads=threads,
    )
    duplicate_key_counts: dict[str, int] = {}
    orphan_counts: dict[str, int] = {}
    errors: list[str] = []
    cast_invariant_failures = 0
    supplement_accounting_failures = 0

    with open_duckdb_connection(
        paths,
        read_only=True,
        memory_limit_mb=memory_limit_mb,
        threads=threads,
    ) as conn:
        for table_name, spec in TABLE_DEFINITIONS.items():
            if not spec.primary_keys:
                continue
            pk_expr = ", ".join(spec.primary_keys)
            row = conn.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT ({pk_expr})) FROM {table_name}"
            ).fetchone()
            dup_count = int(row[0]) if row is not None else 0
            duplicate_key_counts[table_name] = dup_count
            if dup_count > 0:
                errors.append(f"Table {table_name} has {dup_count} duplicate primary key(s)")

        orphan_queries = {
            "games_without_series": (
                "SELECT COUNT(*) FROM games g LEFT JOIN series s ON g.series_id = s.series_id "
                "WHERE s.series_id IS NULL"
            ),
            "rounds_without_game": (
                "SELECT COUNT(*) FROM rounds r LEFT JOIN games g ON r.game_id = g.game_id "
                "WHERE g.game_id IS NULL"
            ),
            "combat_events_without_round": (
                "SELECT COUNT(*) FROM combat_events ce "
                "LEFT JOIN rounds r ON ce.round_id = r.round_id WHERE r.round_id IS NULL"
            ),
            "ability_casts_without_game": (
                "SELECT COUNT(*) FROM ability_casts ac "
                "LEFT JOIN games g ON ac.game_id = g.game_id WHERE g.game_id IS NULL"
            ),
        }
        for name, sql in orphan_queries.items():
            row = conn.execute(sql).fetchone()
            count = int(row[0]) if row is not None else 0
            orphan_counts[name] = count
            if count > 0:
                errors.append(f"Referential check {name} found {count} orphan row(s)")

        inv_row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN NOT cast_invariant_match THEN 1 ELSE 0 END),
                SUM(CASE WHEN NOT supplement_accounted_match THEN 1 ELSE 0 END)
            FROM quality_reports
            """
        ).fetchone()
        if inv_row is not None and inv_row[0] is not None:
            cast_invariant_failures = int(inv_row[0])
            supplement_accounting_failures = int(inv_row[1] or 0)
            if cast_invariant_failures > 0:
                errors.append(
                    f"Quality reports show {cast_invariant_failures} cast invariant failure(s)"
                )
            if supplement_accounting_failures > 0:
                errors.append(
                    "Quality reports show "
                    f"{supplement_accounting_failures} supplement accounting failure(s)"
                )

    return AnalyticalValidationReport(
        valid=not errors,
        populated_tables=tuple(populated),
        empty_tables=tuple(empty),
        duplicate_key_counts=duplicate_key_counts,
        orphan_counts=orphan_counts,
        cast_invariant_failures=cast_invariant_failures,
        supplement_accounting_failures=supplement_accounting_failures,
        errors=tuple(errors),
    )
