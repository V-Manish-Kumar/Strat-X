"""SQLite provenance manifest for GRID collection and downloaded files."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast


@dataclass(frozen=True)
class ManifestRecord:
    """One provider file record without credentials, headers, or signed URLs."""

    provider: str
    api_source: str
    game_title_id: str | None
    tournament_id: str | None
    series_id: str
    provider_file_id: str
    original_filename: str
    local_path: str | None
    file_format: str | None
    file_size: int | None
    sha256: str | None
    download_status: str
    validation_status: str
    collection_run_id: str
    error: str | None = None
    provider_timestamp: str | None = None
    collected_at: str | None = None


class CollectionManifest:
    """Persist file and series outcomes in a local SQLite database."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, timeout=30)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        """Close the SQLite connection."""
        self._connection.close()

    def __enter__(self) -> CollectionManifest:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_file(self, record: ManifestRecord) -> None:
        """Insert or update a file's provenance/status without persisting its signed URL."""
        collected = record.collected_at or datetime.now(UTC).isoformat()
        with self._connection:
            self._connection.execute(
                """INSERT INTO files (
                    provider, api_source, game_title_id, tournament_id, series_id,
                    provider_file_id, original_filename, local_path, file_format,
                    file_size, sha256, collected_at, provider_timestamp, download_status,
                    validation_status, collection_run_id, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(series_id, provider_file_id) DO UPDATE SET
                    provider=excluded.provider, api_source=excluded.api_source,
                    game_title_id=excluded.game_title_id, tournament_id=excluded.tournament_id,
                    original_filename=excluded.original_filename, local_path=excluded.local_path,
                    file_format=excluded.file_format, file_size=excluded.file_size,
                    sha256=excluded.sha256, collected_at=excluded.collected_at,
                    provider_timestamp=excluded.provider_timestamp,
                    download_status=excluded.download_status,
                    validation_status=excluded.validation_status,
                    collection_run_id=excluded.collection_run_id, error=excluded.error""",
                (
                    record.provider,
                    record.api_source,
                    record.game_title_id,
                    record.tournament_id,
                    record.series_id,
                    record.provider_file_id,
                    record.original_filename,
                    record.local_path,
                    record.file_format,
                    record.file_size,
                    record.sha256,
                    collected,
                    record.provider_timestamp,
                    record.download_status,
                    record.validation_status,
                    record.collection_run_id,
                    _safe_error(record.error),
                ),
            )

    def find_file(self, series_id: str, provider_file_id: str) -> sqlite3.Row | None:
        """Return existing provenance for duplicate-download checks."""
        result = self._connection.execute(
            "SELECT * FROM files WHERE series_id = ? AND provider_file_id = ?",
            (series_id, provider_file_id),
        ).fetchone()
        return cast(sqlite3.Row | None, result)

    def incomplete_files(self) -> list[sqlite3.Row]:
        """List file records that were not successfully downloaded and validated."""
        return list(
            self._connection.execute(
                "SELECT * FROM files WHERE download_status != 'downloaded' "
                "OR validation_status != 'valid'"
            )
        )

    def file_inventory(self) -> dict[str, int]:
        """Return file status counts and recorded bytes without exposing source payloads."""
        counts = self._connection.execute(
            "SELECT download_status, COUNT(*) AS count FROM files GROUP BY download_status"
        )
        result = {str(row["download_status"]): int(row["count"]) for row in counts}
        row = self._connection.execute(
            "SELECT COALESCE(SUM(file_size), 0) AS bytes FROM files "
            "WHERE download_status = 'downloaded'"
        ).fetchone()
        result["downloaded_bytes"] = int(row["bytes"])
        result["file_count"] = sum(
            count for key, count in result.items() if key != "downloaded_bytes"
        )
        return result

    def file_records(self) -> list[sqlite3.Row]:
        """Return file provenance for local integrity validation."""
        return list(
            self._connection.execute("SELECT * FROM files ORDER BY series_id, provider_file_id")
        )

    def record_series_status(
        self,
        *,
        series_id: str,
        collection_run_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        """Record complete, partial, failed, or skipped series outcomes."""
        with self._connection:
            self._connection.execute(
                """INSERT INTO series_runs(series_id, collection_run_id, status, error, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(series_id, collection_run_id) DO UPDATE SET
                    status=excluded.status, error=excluded.error, updated_at=excluded.updated_at""",
                (
                    series_id,
                    collection_run_id,
                    status,
                    _safe_error(error),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def summary(self) -> dict[str, int]:
        """Return status counts without data or secret values."""
        rows = self._connection.execute(
            "SELECT status, COUNT(*) AS count FROM series_runs GROUP BY status"
        )
        return {str(row["status"]): int(row["count"]) for row in rows}

    def _initialize(self) -> None:
        with self._connection:
            self._connection.executescript(
                """CREATE TABLE IF NOT EXISTS files (
                    provider TEXT NOT NULL, api_source TEXT NOT NULL,
                    game_title_id TEXT, tournament_id TEXT, series_id TEXT NOT NULL,
                    provider_file_id TEXT NOT NULL, original_filename TEXT NOT NULL,
                    local_path TEXT, file_format TEXT, file_size INTEGER, sha256 TEXT,
                    collected_at TEXT NOT NULL, provider_timestamp TEXT,
                    download_status TEXT NOT NULL, validation_status TEXT NOT NULL,
                    collection_run_id TEXT NOT NULL, error TEXT,
                    UNIQUE(series_id, provider_file_id)
                );
                CREATE TABLE IF NOT EXISTS series_runs (
                    series_id TEXT NOT NULL, collection_run_id TEXT NOT NULL,
                    status TEXT NOT NULL, error TEXT, updated_at TEXT NOT NULL,
                    PRIMARY KEY(series_id, collection_run_id)
                );"""
            )


def _safe_error(error: str | None) -> str | None:
    if not error:
        return None
    return " ".join(error.split())[:1000]
