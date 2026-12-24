"""DuckDB connection management, safe path layout, and Parquet-backed view registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow as pa

from stratx.core.config import Settings
from stratx.storage.analytical.schema import ANALYTICAL_VIEW_DEFINITIONS, TABLE_DEFINITIONS


@dataclass(frozen=True)
class AnalyticalStorePaths:
    """Resolved restricted analytical storage locations."""

    root: Path
    manifests_dir: Path
    checkpoints_dir: Path
    parquet_dir: Path
    features_dir: Path
    quality_dir: Path
    analytics_dir: Path
    tmp_dir: Path
    duckdb_path: Path
    manifest_db_path: Path

    def ensure_directories(self) -> None:
        """Create restricted subdirectories without touching tracked git directories."""
        for directory in (
            self.root,
            self.manifests_dir,
            self.checkpoints_dir,
            self.parquet_dir,
            self.features_dir,
            self.quality_dir,
            self.analytics_dir,
            self.tmp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def resolve_analytical_paths(settings: Settings) -> AnalyticalStorePaths:
    """Resolve restricted analytical storage directories from settings."""
    root = settings.resolve_path(settings.stl_restricted_dir)
    return AnalyticalStorePaths(
        root=root,
        manifests_dir=root / "manifests",
        checkpoints_dir=root / "checkpoints",
        parquet_dir=root / "parquet",
        features_dir=root / "features",
        quality_dir=root / "quality",
        analytics_dir=root / "analytics",
        tmp_dir=root / "tmp",
        duckdb_path=root / "stratx.duckdb",
        manifest_db_path=root / "manifests" / "processing.sqlite",
    )


def _arrow_to_duckdb_type(arrow_type: pa.DataType) -> str:
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "VARCHAR"
    if pa.types.is_boolean(arrow_type):
        return "BOOLEAN"
    if pa.types.is_int32(arrow_type):
        return "INTEGER"
    if pa.types.is_int64(arrow_type):
        return "BIGINT"
    if pa.types.is_float64(arrow_type) or pa.types.is_float32(arrow_type):
        return "DOUBLE"
    if pa.types.is_timestamp(arrow_type):
        return "TIMESTAMPTZ"
    return "VARCHAR"


def _sql_literal_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def open_duckdb_connection(
    paths: AnalyticalStorePaths,
    *,
    read_only: bool = False,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> duckdb.DuckDBPyConnection:
    """Open a bounded DuckDB connection against the analytical database file."""
    paths.ensure_directories()
    if read_only and not paths.duckdb_path.exists():
        # Initialize an empty database first so read-only queries work on a fresh workspace.
        init_conn = duckdb.connect(str(paths.duckdb_path))
        init_conn.close()
    conn = duckdb.connect(str(paths.duckdb_path), read_only=read_only)
    conn.execute(f"SET memory_limit = '{int(memory_limit_mb)}MB'")
    conn.execute(f"SET threads = {max(1, int(threads))}")
    if not read_only:
        conn.execute(f"SET temp_directory = '{_sql_literal_path(paths.tmp_dir)}'")
    return conn


def ensure_duckdb_views_ready(
    paths: AnalyticalStorePaths,
    *,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> bool:
    """Verify existing DuckDB views read-only first; refresh read-write only when missing."""
    expected = set(TABLE_DEFINITIONS) | set(ANALYTICAL_VIEW_DEFINITIONS)
    if paths.duckdb_path.is_file():
        try:
            with open_duckdb_connection(
                paths,
                read_only=True,
                memory_limit_mb=memory_limit_mb,
                threads=threads,
            ) as conn:
                rows = conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            existing = {str(r[0]) for r in rows}
            if expected.issubset(existing):
                return False
        except Exception:
            pass
    refresh_duckdb_views(paths, memory_limit_mb=memory_limit_mb, threads=threads)
    return True


def refresh_duckdb_views(
    paths: AnalyticalStorePaths,
    *,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> tuple[list[str], list[str]]:
    """Register zero-copy DuckDB views directly over partitioned Parquet files."""
    paths.ensure_directories()
    populated_tables: list[str] = []
    empty_tables: list[str] = []
    with open_duckdb_connection(
        paths,
        read_only=False,
        memory_limit_mb=memory_limit_mb,
        threads=threads,
    ) as conn:
        for table_name, spec in TABLE_DEFINITIONS.items():
            table_dir = paths.parquet_dir / table_name
            parquet_files = list(table_dir.rglob("*.parquet")) if table_dir.is_dir() else []
            if parquet_files:
                glob_pattern = (
                    f"{_sql_literal_path(table_dir)}/*/*.parquet"
                    if spec.partition_by_season
                    else f"{_sql_literal_path(table_dir)}/*.parquet"
                )
                hive_clause = ", hive_partitioning = true" if spec.partition_by_season else ""
                conn.execute(
                    f"CREATE OR REPLACE VIEW {table_name} AS "
                    f"SELECT * FROM read_parquet('{glob_pattern}'{hive_clause})"
                )
                populated_tables.append(table_name)
            else:
                cols_sql = ", ".join(
                    f"CAST(NULL AS {_arrow_to_duckdb_type(field.type)}) AS {field.name}"
                    for field in spec.schema
                )
                conn.execute(
                    f"CREATE OR REPLACE VIEW {table_name} AS SELECT {cols_sql} WHERE FALSE"
                )
                empty_tables.append(table_name)

        for view_name, select_sql in ANALYTICAL_VIEW_DEFINITIONS.items():
            conn.execute(f"CREATE OR REPLACE VIEW {view_name} AS {select_sql.strip()}")
    return populated_tables, empty_tables
