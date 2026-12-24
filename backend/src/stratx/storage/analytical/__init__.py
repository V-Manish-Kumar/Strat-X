"""DuckDB and Apache Parquet analytical storage layer for processed GRID datasets."""

from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    refresh_duckdb_views,
    resolve_analytical_paths,
)
from stratx.storage.analytical.parquet_writer import (
    ParquetBatchResult,
    ParquetBatchWriter,
    cleanup_stale_temp_files,
)
from stratx.storage.analytical.queries import AnalyticalQueryService
from stratx.storage.analytical.schema import (
    SCHEMA_VERSION,
    TABLE_DEFINITIONS,
    TableSpec,
    build_catalog_snapshot_tables,
    build_series_table_rows,
)
from stratx.storage.analytical.validation import (
    AnalyticalValidationReport,
    validate_analytical_store,
)

__all__ = [
    "AnalyticalQueryService",
    "AnalyticalStorePaths",
    "AnalyticalValidationReport",
    "ParquetBatchResult",
    "ParquetBatchWriter",
    "SCHEMA_VERSION",
    "TABLE_DEFINITIONS",
    "TableSpec",
    "build_catalog_snapshot_tables",
    "build_series_table_rows",
    "cleanup_stale_temp_files",
    "open_duckdb_connection",
    "refresh_duckdb_views",
    "resolve_analytical_paths",
    "validate_analytical_store",
]
