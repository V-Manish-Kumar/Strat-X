"""Atomic Parquet batch writer with compression, staging, and footer verification."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from stratx.core.exceptions import StorageError
from stratx.storage.analytical.connection import AnalyticalStorePaths
from stratx.storage.analytical.schema import TABLE_DEFINITIONS, rows_to_arrow_table


@dataclass(frozen=True)
class ParquetBatchResult:
    """Write summary for one batch or snapshot Parquet flush."""

    files_written: tuple[str, ...]
    rows_by_table: dict[str, int]
    bytes_written: int


def cleanup_stale_temp_files(parquet_dir: Path) -> int:
    """Remove leftover temporary Parquet files from interrupted writes."""
    if not parquet_dir.is_dir():
        return 0
    removed = 0
    for tmp_file in parquet_dir.rglob("*.parquet.tmp*"):
        try:
            tmp_file.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _write_table_atomically(
    table: pa.Table,
    target_path: Path,
    *,
    compression: str,
) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(
            table,
            str(tmp_path),
            compression=None if compression == "none" else compression,
            use_dictionary=True,
            write_statistics=True,
        )
        # Validate written Parquet footer before replacing the target file.
        metadata = pq.read_metadata(str(tmp_path))
        if metadata.num_rows != table.num_rows:
            raise StorageError(
                f"Parquet row count mismatch for {target_path.name}: "
                f"expected {table.num_rows}, wrote {metadata.num_rows}"
            )
        os.replace(tmp_path, target_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, StorageError):
            raise
        raise StorageError(f"Failed atomic Parquet write for {target_path.name}") from exc
    return target_path.stat().st_size


class ParquetBatchWriter:
    """Writes catalog snapshots and season-partitioned batch Parquet shards atomically."""

    def __init__(
        self,
        paths: AnalyticalStorePaths,
        *,
        compression: str = "zstd",
    ) -> None:
        self._paths = paths
        self._compression = compression
        self._paths.ensure_directories()

    def write_snapshot_tables(
        self,
        tables_rows: dict[str, list[dict[str, Any]]],
    ) -> ParquetBatchResult:
        """Write unpartitioned metadata snapshot tables to snapshot.parquet files."""
        files_written: list[str] = []
        rows_by_table: dict[str, int] = {}
        bytes_written = 0
        for table_name, rows in tables_rows.items():
            spec = TABLE_DEFINITIONS[table_name]
            if spec.partition_by_season:
                raise StorageError(f"Table {table_name} requires season-partitioned batch writes")
            table = rows_to_arrow_table(table_name, rows)
            target_path = self._paths.parquet_dir / table_name / "snapshot.parquet"
            bytes_written += _write_table_atomically(
                table,
                target_path,
                compression=self._compression,
            )
            files_written.append(str(target_path))
            rows_by_table[table_name] = len(rows)
        return ParquetBatchResult(
            files_written=tuple(files_written),
            rows_by_table=rows_by_table,
            bytes_written=bytes_written,
        )

    def next_batch_id(self) -> int:
        """Determine the next sequential batch shard index across existing Parquet files."""
        max_batch = 0
        if not self._paths.parquet_dir.is_dir():
            return 1
        for path in self._paths.parquet_dir.rglob("batch_*.parquet"):
            stem = path.stem
            if stem.startswith("batch_"):
                suffix = stem.removeprefix("batch_")
                if suffix.isdigit():
                    max_batch = max(max_batch, int(suffix))
        return max_batch + 1

    def write_season_batch(
        self,
        tables_rows: dict[str, list[dict[str, Any]]],
        *,
        batch_id: int | None = None,
    ) -> ParquetBatchResult:
        """Write one multi-series batch grouped by season into atomic Parquet shards."""
        resolved_batch_id = batch_id if batch_id is not None else self.next_batch_id()
        files_written: list[str] = []
        rows_by_table: dict[str, int] = {}
        bytes_written = 0
        staged_targets: list[Path] = []
        try:
            for table_name, rows in tables_rows.items():
                spec = TABLE_DEFINITIONS[table_name]
                if not spec.partition_by_season:
                    raise StorageError(
                        f"Table {table_name} is snapshot-only and cannot use season batching"
                    )
                if not rows:
                    rows_by_table[table_name] = 0
                    continue
                rows_by_season: dict[int, list[dict[str, Any]]] = {}
                for row in rows:
                    season = int(row["season"])
                    rows_by_season.setdefault(season, []).append(row)
                total_rows = 0
                for season, season_rows in sorted(rows_by_season.items()):
                    table = rows_to_arrow_table(table_name, season_rows)
                    target_path = (
                        self._paths.parquet_dir
                        / table_name
                        / f"season={season}"
                        / f"batch_{resolved_batch_id:06d}.parquet"
                    )
                    bytes_written += _write_table_atomically(
                        table,
                        target_path,
                        compression=self._compression,
                    )
                    staged_targets.append(target_path)
                    files_written.append(str(target_path))
                    total_rows += len(season_rows)
                rows_by_table[table_name] = total_rows
        except Exception:
            for written in staged_targets:
                written.unlink(missing_ok=True)
            raise
        return ParquetBatchResult(
            files_written=tuple(files_written),
            rows_by_table=rows_by_table,
            bytes_written=bytes_written,
        )
