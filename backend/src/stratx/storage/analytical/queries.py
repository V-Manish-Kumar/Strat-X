"""Parameterized read-only DuckDB analytical queries over Parquet storage."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from stratx.core.exceptions import DataValidationError
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    refresh_duckdb_views,
)
from stratx.storage.analytical.schema import TABLE_DEFINITIONS

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/'-]*$")


def _validate_identifier(value: str, *, field_name: str = "identifier") -> str:
    cleaned = value.strip()
    if not cleaned or not _IDENTIFIER_PATTERN.fullmatch(cleaned):
        raise DataValidationError(f"Invalid {field_name}: {value!r}")
    return cleaned


class AnalyticalQueryService:
    """Safe parameterized query facade over DuckDB analytical views and Parquet storage."""

    def __init__(
        self,
        paths: AnalyticalStorePaths,
        *,
        memory_limit_mb: int = 1024,
        threads: int = 2,
    ) -> None:
        self._paths = paths
        self._memory_limit_mb = memory_limit_mb
        self._threads = threads

    def ensure_views(self) -> tuple[list[str], list[str]]:
        """Ensure DuckDB views reflect currently available Parquet files."""
        return refresh_duckdb_views(
            self._paths,
            memory_limit_mb=self._memory_limit_mb,
            threads=self._threads,
        )

    def _fetchall_dicts(
        self,
        sql: str,
        params: list[Any] | tuple[Any, ...] = (),
    ) -> list[dict[str, Any]]:
        with open_duckdb_connection(
            self._paths,
            read_only=True,
            memory_limit_mb=self._memory_limit_mb,
            threads=self._threads,
        ) as conn:
            cursor = conn.execute(sql, list(params))
            columns = [desc[0] for desc in cursor.description or ()]
            rows = cursor.fetchall()
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def corpus_summary(self) -> dict[str, Any]:
        """Return overall table row counts and storage footprint metrics."""
        start = time.perf_counter()
        counts: dict[str, int] = {}
        with open_duckdb_connection(
            self._paths,
            read_only=True,
            memory_limit_mb=self._memory_limit_mb,
            threads=self._threads,
        ) as conn:
            for table_name in TABLE_DEFINITIONS:
                row = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
                counts[table_name] = int(row[0]) if row is not None else 0
        query_ms = round((time.perf_counter() - start) * 1000.0, 2)
        storage = self.storage_inventory()
        return {
            "table_counts": counts,
            "query_latency_ms": query_ms,
            "storage": storage,
        }

    def storage_inventory(self) -> dict[str, Any]:
        """Measure Parquet file counts and compressed disk bytes per table."""
        table_sizes: dict[str, dict[str, int]] = {}
        total_bytes = 0
        total_files = 0
        for table_name in TABLE_DEFINITIONS:
            table_dir = self._paths.parquet_dir / table_name
            files = list(table_dir.rglob("*.parquet")) if table_dir.is_dir() else []
            size_bytes = sum(path.stat().st_size for path in files if path.is_file())
            table_sizes[table_name] = {"files": len(files), "bytes": size_bytes}
            total_bytes += size_bytes
            total_files += len(files)
        duckdb_bytes = (
            self._paths.duckdb_path.stat().st_size if self._paths.duckdb_path.is_file() else 0
        )
        manifest_bytes = (
            self._paths.manifest_db_path.stat().st_size
            if self._paths.manifest_db_path.is_file()
            else 0
        )
        return {
            "restricted_root": str(self._paths.root),
            "parquet_files": total_files,
            "parquet_bytes": total_bytes,
            "parquet_mib": round(total_bytes / (1024 * 1024), 3),
            "duckdb_bytes": duckdb_bytes,
            "manifest_sqlite_bytes": manifest_bytes,
            "tables": table_sizes,
        }

    def team_performance(
        self,
        *,
        team_id: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Query aggregated valid-session team performance."""
        bounded_limit = max(1, min(limit, 500))
        if team_id is not None:
            cleaned = _validate_identifier(team_id, field_name="team_id")
            return self._fetchall_dicts(
                "SELECT * FROM v_team_historical_performance WHERE team_id = ? LIMIT ?",
                (cleaned, bounded_limit),
            )
        return self._fetchall_dicts(
            "SELECT * FROM v_team_historical_performance "
            "ORDER BY series_played DESC, round_win_rate DESC LIMIT ?",
            (bounded_limit,),
        )

    def player_performance(
        self,
        *,
        player_id: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Query aggregated valid-session player performance."""
        bounded_limit = max(1, min(limit, 500))
        if player_id is not None:
            cleaned = _validate_identifier(player_id, field_name="player_id")
            return self._fetchall_dicts(
                "SELECT * FROM v_player_historical_performance WHERE player_id = ? LIMIT ?",
                (cleaned, bounded_limit),
            )
        return self._fetchall_dicts(
            "SELECT * FROM v_player_historical_performance "
            "ORDER BY games_played DESC, total_kills DESC LIMIT ?",
            (bounded_limit,),
        )

    def map_tendencies(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Query map-level round outcomes and side balance."""
        return self._fetchall_dicts(
            "SELECT * FROM v_map_tendencies ORDER BY games_count DESC LIMIT ?",
            (max(1, min(limit, 100)),),
        )

    def quality_summary(self, *, series_id: str | None = None) -> dict[str, Any]:
        """Return corpus-wide quality breakdown or a specific series report."""
        if series_id is not None:
            cleaned = _validate_identifier(series_id, field_name="series_id")
            reports = self._fetchall_dicts(
                """
                SELECT
                    series_id,
                    overall_status,
                    eligible_for_analytics,
                    exclusion_reason,
                    supplement_accounted_match,
                    cast_invariant_match,
                    low_rate_fraction,
                    out_of_bounds_count,
                    unknown_weapon_kills,
                    joined_grid_events,
                    grid_only_casts,
                    supplement_only_casts,
                    total_unique_accepted_casts,
                    excluded_rolled_back_casts,
                    excluded_invalid_session_casts,
                    excluded_unmatched_map_casts,
                    unmatched_in_grid,
                    mismatched_in_grid,
                    duplicate_grid_links,
                    CAST(evaluated_at AS TIMESTAMP) AS evaluated_at,
                    source_label,
                    dataset_commit_sha,
                    schema_version,
                    season
                FROM quality_reports
                WHERE series_id = ?
                """,
                (cleaned,),
            )
            checks = self._fetchall_dicts(
                "SELECT * FROM quality_checks WHERE series_id = ? ORDER BY check_name",
                (cleaned,),
            )
            return {
                "series_id": cleaned,
                "report": reports[0] if reports else None,
                "checks": checks,
            }
        breakdown = self._fetchall_dicts(
            "SELECT * FROM v_data_quality_summary ORDER BY series_count DESC"
        )
        totals = self._fetchall_dicts(
            """
            SELECT
                COUNT(*) AS evaluated_series,
                SUM(CASE WHEN eligible_for_analytics THEN 1 ELSE 0 END) AS eligible_series,
                SUM(CASE WHEN NOT eligible_for_analytics THEN 1 ELSE 0 END) AS excluded_series,
                SUM(CASE WHEN NOT supplement_accounted_match THEN 1 ELSE 0 END)
                    AS supplement_accounting_failures,
                SUM(CASE WHEN NOT cast_invariant_match THEN 1 ELSE 0 END)
                    AS cast_invariant_failures,
                SUM(total_unique_accepted_casts) AS total_unique_accepted_casts,
                SUM(joined_grid_events) AS joined_grid_events,
                SUM(grid_only_casts) AS grid_only_casts,
                SUM(supplement_only_casts) AS supplement_only_casts,
                SUM(excluded_rolled_back_casts) AS excluded_rolled_back_casts,
                SUM(unknown_weapon_kills) AS unknown_weapon_kills
            FROM quality_reports
            """
        )
        return {
            "totals": totals[0] if totals else {},
            "breakdown": breakdown,
        }

    def utility_cast_summary(
        self,
        *,
        team_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query cast-origin ability telemetry summary without claiming landing coordinates."""
        bounded_limit = max(1, min(limit, 500))
        if team_id is not None:
            cleaned = _validate_identifier(team_id, field_name="team_id")
            return self._fetchall_dicts(
                "SELECT * FROM v_utility_cast_summary WHERE team_id = ? "
                "ORDER BY cast_count DESC LIMIT ?",
                (cleaned, bounded_limit),
            )
        return self._fetchall_dicts(
            "SELECT * FROM v_utility_cast_summary ORDER BY cast_count DESC LIMIT ?",
            (bounded_limit,),
        )

    def operator_summary(
        self,
        *,
        team_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query explicit Operator purchase/possession/damage/kill observations."""
        bounded_limit = max(1, min(limit, 500))
        if team_id is not None:
            cleaned = _validate_identifier(team_id, field_name="team_id")
            return self._fetchall_dicts(
                "SELECT * FROM v_operator_summary WHERE team_id = ? "
                "ORDER BY observation_count DESC LIMIT ?",
                (cleaned, bounded_limit),
            )
        return self._fetchall_dicts(
            "SELECT * FROM v_operator_summary ORDER BY observation_count DESC LIMIT ?",
            (bounded_limit,),
        )

    def export_query_benchmark(self) -> dict[str, Any]:
        """Run representative read benchmarks on DuckDB views for telemetry reporting."""
        benchmarks: dict[str, float] = {}
        queries: list[tuple[str, str]] = [
            ("series_count_ms", "SELECT COUNT(*) FROM series"),
            ("team_perf_ms", "SELECT COUNT(*) FROM v_team_historical_performance"),
            ("utility_summary_ms", "SELECT COUNT(*) FROM v_utility_cast_summary"),
            ("operator_summary_ms", "SELECT COUNT(*) FROM v_operator_summary"),
        ]
        with open_duckdb_connection(
            self._paths,
            read_only=True,
            memory_limit_mb=self._memory_limit_mb,
            threads=self._threads,
        ) as conn:
            for label, sql in queries:
                t0 = time.perf_counter()
                conn.execute(sql).fetchone()
                benchmarks[label] = round((time.perf_counter() - t0) * 1000.0, 2)
        return benchmarks


def file_size_bytes(path: Path) -> int:
    """Return file byte size or zero if absent."""
    return path.stat().st_size if path.is_file() else 0
