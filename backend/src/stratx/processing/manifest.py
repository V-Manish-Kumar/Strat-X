"""SQLite processing manifest and resumability state tracking."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlSeriesIndexEntry
from stratx.storage.analytical.schema import SCHEMA_VERSION

PROCESSING_VERSION = "2.2.0"


class ProcessingStatus(StrEnum):
    """Per-series corpus processing states."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class SeriesManifestRecord:
    """Persistent provenance, quality, and checkpoint state for one series."""

    series_id: str
    dataset_commit_sha: str
    source_file_sha256: str | None
    supplement_sha256: str | None
    status: ProcessingStatus
    processing_version: str
    schema_version: str
    started_at: str | None
    completed_at: str | None
    duration_seconds: float | None
    valid_session_count: int
    invalid_session_count: int
    games_processed: int
    rounds_processed: int
    events_processed: int
    ability_casts_processed: int
    batch_id: int | None
    parquet_files: tuple[str, ...]
    quality_status: str | None
    eligible_for_analytics: bool
    exclusion_reason: str | None
    failure_reason: str | None
    retry_count: int

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["parquet_files"] = list(self.parquet_files)
        return payload


class ProcessingManifestStore:
    """SQLite manifest store coordinating resumable, duplicate-safe corpus ingestion."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS series_manifest (
                    series_id TEXT PRIMARY KEY,
                    dataset_commit_sha TEXT NOT NULL,
                    source_file_sha256 TEXT,
                    supplement_sha256 TEXT,
                    status TEXT NOT NULL,
                    processing_version TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_seconds REAL,
                    valid_session_count INTEGER NOT NULL DEFAULT 0,
                    invalid_session_count INTEGER NOT NULL DEFAULT 0,
                    games_processed INTEGER NOT NULL DEFAULT 0,
                    rounds_processed INTEGER NOT NULL DEFAULT 0,
                    events_processed INTEGER NOT NULL DEFAULT 0,
                    ability_casts_processed INTEGER NOT NULL DEFAULT 0,
                    batch_id INTEGER,
                    parquet_files_json TEXT NOT NULL DEFAULT '[]',
                    quality_status TEXT,
                    eligible_for_analytics INTEGER NOT NULL DEFAULT 0,
                    exclusion_reason TEXT,
                    failure_reason TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def recover_stale_processing(self) -> int:
        """Reset any interrupted PROCESSING records back to PENDING."""
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE series_manifest SET status = ? WHERE status = ?",
                (ProcessingStatus.PENDING.value, ProcessingStatus.PROCESSING.value),
            )
            conn.commit()
            return int(cursor.rowcount)

    def sync_catalog_inventory(
        self,
        catalog: StlCatalog,
        *,
        mark_invalid_only: bool = True,
    ) -> dict[str, int]:
        """Register unseen catalog series and flag catalog-confirmed invalid-only series."""
        commit_sha = catalog.commit_sha or "unknown"
        existing = {rec.series_id: rec for rec in self.list_records()}
        inserted = 0
        invalid_marked = 0
        with self._connect() as conn:
            for entry in catalog.series_entries:
                if entry.series_id in existing:
                    continue
                has_valid = catalog.series_has_valid_session(entry.series_id)
                if mark_invalid_only and not has_valid:
                    status = ProcessingStatus.INVALID.value
                    exclusion_reason = "invalid_session_only"
                    quality_status = "FAIL"
                    invalid_marked += 1
                else:
                    status = ProcessingStatus.PENDING.value
                    exclusion_reason = None
                    quality_status = None
                conn.execute(
                    """
                    INSERT INTO series_manifest (
                        series_id, dataset_commit_sha, status, processing_version,
                        schema_version, quality_status, eligible_for_analytics, exclusion_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        entry.series_id,
                        commit_sha,
                        status,
                        PROCESSING_VERSION,
                        SCHEMA_VERSION,
                        quality_status,
                        exclusion_reason,
                    ),
                )
                inserted += 1
            conn.commit()
        return {"inserted": inserted, "invalid_marked": invalid_marked}

    def get_record(self, series_id: str) -> SeriesManifestRecord | None:
        """Fetch a single series manifest record if registered."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM series_manifest WHERE series_id = ?",
                (series_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_records(self, *, status: ProcessingStatus | None = None) -> list[SeriesManifestRecord]:
        """Return manifest records ordered deterministically by series_id."""
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM series_manifest WHERE status = ? ORDER BY series_id",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM series_manifest ORDER BY series_id").fetchall()
        return [self._row_to_record(row) for row in rows]

    def needs_processing(
        self,
        entry: StlSeriesIndexEntry,
        *,
        dataset_commit_sha: str,
        retry_failed: bool = False,
        force: bool = False,
        source_sha_override: str | None = None,
    ) -> tuple[bool, str]:
        """Decide whether a series should run or can be safely skipped."""
        if force:
            return True, "forced"
        rec = self.get_record(entry.series_id)
        if rec is None:
            return True, "unregistered"
        if rec.status is ProcessingStatus.INVALID and rec.dataset_commit_sha == dataset_commit_sha:
            return False, "invalid_excluded"
        if rec.status in {ProcessingStatus.PENDING, ProcessingStatus.PARTIAL}:
            return True, f"status_{rec.status.value.lower()}"
        if rec.status is ProcessingStatus.FAILED:
            if retry_failed:
                return True, "retry_failed"
            return False, "previous_failure_not_retried"
        if rec.dataset_commit_sha != dataset_commit_sha:
            return True, "dataset_commit_changed"
        if rec.processing_version != PROCESSING_VERSION or rec.schema_version != SCHEMA_VERSION:
            return True, "version_changed"
        if (
            source_sha_override is not None
            and rec.source_file_sha256 is not None
            and rec.source_file_sha256 != source_sha_override
        ):
            return True, "source_checksum_changed"
        if rec.status in {ProcessingStatus.COMPLETED, ProcessingStatus.SKIPPED}:
            return False, "already_completed_compatible"
        return True, "pending_review"

    def mark_processing(self, series_ids: list[str], *, dataset_commit_sha: str) -> None:
        """Record batch members as PROCESSING before dispatching workers."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            for sid in series_ids:
                conn.execute(
                    """
                    INSERT INTO series_manifest (
                        series_id, dataset_commit_sha, status, processing_version,
                        schema_version, started_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(series_id) DO UPDATE SET
                        dataset_commit_sha = excluded.dataset_commit_sha,
                        status = excluded.status,
                        processing_version = excluded.processing_version,
                        schema_version = excluded.schema_version,
                        started_at = excluded.started_at
                    """,
                    (
                        sid,
                        dataset_commit_sha,
                        ProcessingStatus.PROCESSING.value,
                        PROCESSING_VERSION,
                        SCHEMA_VERSION,
                        now,
                    ),
                )
            conn.commit()

    def commit_batch_records(self, records: list[SeriesManifestRecord]) -> None:
        """Persist a batch of final manifest statuses atomically after Parquet commit."""
        with self._connect() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO series_manifest (
                        series_id, dataset_commit_sha, source_file_sha256, supplement_sha256,
                        status, processing_version, schema_version, started_at, completed_at,
                        duration_seconds, valid_session_count, invalid_session_count,
                        games_processed, rounds_processed, events_processed,
                        ability_casts_processed, batch_id, parquet_files_json, quality_status,
                        eligible_for_analytics, exclusion_reason, failure_reason, retry_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(series_id) DO UPDATE SET
                        dataset_commit_sha = excluded.dataset_commit_sha,
                        source_file_sha256 = excluded.source_file_sha256,
                        supplement_sha256 = excluded.supplement_sha256,
                        status = excluded.status,
                        processing_version = excluded.processing_version,
                        schema_version = excluded.schema_version,
                        started_at = COALESCE(excluded.started_at, series_manifest.started_at),
                        completed_at = excluded.completed_at,
                        duration_seconds = excluded.duration_seconds,
                        valid_session_count = excluded.valid_session_count,
                        invalid_session_count = excluded.invalid_session_count,
                        games_processed = excluded.games_processed,
                        rounds_processed = excluded.rounds_processed,
                        events_processed = excluded.events_processed,
                        ability_casts_processed = excluded.ability_casts_processed,
                        batch_id = excluded.batch_id,
                        parquet_files_json = excluded.parquet_files_json,
                        quality_status = excluded.quality_status,
                        eligible_for_analytics = excluded.eligible_for_analytics,
                        exclusion_reason = excluded.exclusion_reason,
                        failure_reason = excluded.failure_reason,
                        retry_count = excluded.retry_count
                    """,
                    (
                        rec.series_id,
                        rec.dataset_commit_sha,
                        rec.source_file_sha256,
                        rec.supplement_sha256,
                        rec.status.value,
                        rec.processing_version,
                        rec.schema_version,
                        rec.started_at,
                        rec.completed_at,
                        rec.duration_seconds,
                        rec.valid_session_count,
                        rec.invalid_session_count,
                        rec.games_processed,
                        rec.rounds_processed,
                        rec.events_processed,
                        rec.ability_casts_processed,
                        rec.batch_id,
                        json.dumps(list(rec.parquet_files)),
                        rec.quality_status,
                        1 if rec.eligible_for_analytics else 0,
                        rec.exclusion_reason,
                        rec.failure_reason,
                        rec.retry_count,
                    ),
                )
            conn.commit()

    def status_summary(self) -> dict[str, Any]:
        """Aggregate counts across statuses and processed record totals."""
        with self._connect() as conn:
            counts_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM series_manifest GROUP BY status"
            ).fetchall()
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_series,
                    SUM(CASE WHEN eligible_for_analytics = 1 THEN 1 ELSE 0 END)
                        AS eligible_processed,
                    SUM(games_processed) AS total_games,
                    SUM(rounds_processed) AS total_rounds,
                    SUM(events_processed) AS total_events,
                    SUM(ability_casts_processed) AS total_ability_casts
                FROM series_manifest
                """
            ).fetchone()
            excl_rows = conn.execute(
                """
                SELECT COALESCE(exclusion_reason, 'NONE') AS reason, COUNT(*) AS cnt
                FROM series_manifest
                WHERE status IN ('INVALID', 'SKIPPED', 'FAILED')
                GROUP BY COALESCE(exclusion_reason, 'NONE')
                """
            ).fetchall()
        status_counts = {str(r["status"]): int(r["cnt"]) for r in counts_rows}
        exclusion_counts = {str(r["reason"]): int(r["cnt"]) for r in excl_rows}
        return {
            "db_path": str(self._db_path),
            "status_counts": status_counts,
            "exclusion_counts": exclusion_counts,
            "total_series": int(totals_row["total_series"] or 0) if totals_row else 0,
            "eligible_processed": (int(totals_row["eligible_processed"] or 0) if totals_row else 0),
            "total_games": int(totals_row["total_games"] or 0) if totals_row else 0,
            "total_rounds": int(totals_row["total_rounds"] or 0) if totals_row else 0,
            "total_events": int(totals_row["total_events"] or 0) if totals_row else 0,
            "total_ability_casts": (
                int(totals_row["total_ability_casts"] or 0) if totals_row else 0
            ),
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SeriesManifestRecord:
        parquet_raw = row["parquet_files_json"] or "[]"
        return SeriesManifestRecord(
            series_id=str(row["series_id"]),
            dataset_commit_sha=str(row["dataset_commit_sha"]),
            source_file_sha256=(
                str(row["source_file_sha256"]) if row["source_file_sha256"] else None
            ),
            supplement_sha256=(str(row["supplement_sha256"]) if row["supplement_sha256"] else None),
            status=ProcessingStatus(str(row["status"])),
            processing_version=str(row["processing_version"]),
            schema_version=str(row["schema_version"]),
            started_at=str(row["started_at"]) if row["started_at"] else None,
            completed_at=str(row["completed_at"]) if row["completed_at"] else None,
            duration_seconds=(
                float(row["duration_seconds"]) if row["duration_seconds"] is not None else None
            ),
            valid_session_count=int(row["valid_session_count"]),
            invalid_session_count=int(row["invalid_session_count"]),
            games_processed=int(row["games_processed"]),
            rounds_processed=int(row["rounds_processed"]),
            events_processed=int(row["events_processed"]),
            ability_casts_processed=int(row["ability_casts_processed"]),
            batch_id=int(row["batch_id"]) if row["batch_id"] is not None else None,
            parquet_files=tuple(str(item) for item in json.loads(parquet_raw)),
            quality_status=str(row["quality_status"]) if row["quality_status"] else None,
            eligible_for_analytics=bool(row["eligible_for_analytics"]),
            exclusion_reason=(str(row["exclusion_reason"]) if row["exclusion_reason"] else None),
            failure_reason=str(row["failure_reason"]) if row["failure_reason"] else None,
            retry_count=int(row["retry_count"]),
        )
