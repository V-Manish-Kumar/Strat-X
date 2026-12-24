"""Safe invalid-record quarantine persistence without exposing raw restricted payloads."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from stratx.processing.manifest import ProcessingManifestStore, ProcessingStatus


class QuarantineSeverity(StrEnum):
    """Severity levels for quarantined data issues."""

    INFO = "INFO"
    WARNING = "WARNING"
    RECOVERABLE_ERROR = "RECOVERABLE_ERROR"
    CRITICAL_ERROR = "CRITICAL_ERROR"


@dataclass(frozen=True)
class QuarantineRecord:
    """One safe quarantine entry storing reason codes and lineage, never raw JSON lines."""

    quarantine_id: str
    series_id: str
    reason_code: str
    severity: QuarantineSeverity
    detail: str
    source_sha256: str | None
    recorded_at: str

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "severity": self.severity.value}


class QuarantineStore:
    """Persists rejected series/record metadata atomically outside tracked Git paths."""

    def __init__(self, quarantine_dir: Path) -> None:
        self._dir = quarantine_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "quarantine.jsonl"

    @property
    def path(self) -> Path:
        return self._path

    def write_records(self, records: list[QuarantineRecord]) -> int:
        """Replace quarantine log atomically with deterministic sorted records."""
        sorted_records = sorted(
            records,
            key=lambda r: (r.series_id, r.reason_code, r.quarantine_id),
        )
        tmp = self._path.with_name(f".{self._path.name}.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for rec in sorted_records:
                handle.write(json.dumps(rec.as_dict(), sort_keys=True) + "\n")
        os.replace(tmp, self._path)
        return len(sorted_records)

    def read_records(self) -> list[dict[str, Any]]:
        """Read quarantined issue summaries if present."""
        if not self._path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    def sync_from_manifest(self, manifest: ProcessingManifestStore) -> dict[str, Any]:
        """Materialize safe quarantine entries for all INVALID and FAILED corpus series."""
        now = datetime.now(UTC).isoformat()
        records: list[QuarantineRecord] = []
        for item in manifest.list_records():
            if item.status is ProcessingStatus.INVALID:
                records.append(
                    QuarantineRecord(
                        quarantine_id=f"{item.series_id}:invalid_session",
                        series_id=item.series_id,
                        reason_code=item.exclusion_reason or "invalid_session_only",
                        severity=QuarantineSeverity.CRITICAL_ERROR,
                        detail=(
                            f"Excluded from analytical and ML fact tables "
                            f"(valid_sessions={item.valid_session_count}, "
                            f"invalid_sessions={item.invalid_session_count})"
                        ),
                        source_sha256=item.source_file_sha256,
                        recorded_at=item.completed_at or now,
                    )
                )
            elif item.status is ProcessingStatus.FAILED:
                records.append(
                    QuarantineRecord(
                        quarantine_id=f"{item.series_id}:processing_failed",
                        series_id=item.series_id,
                        reason_code="processing_exception",
                        severity=QuarantineSeverity.RECOVERABLE_ERROR,
                        detail=item.failure_reason or "unknown processing failure",
                        source_sha256=item.source_file_sha256,
                        recorded_at=item.completed_at or now,
                    )
                )
        written = self.write_records(records)
        by_reason: dict[str, int] = {}
        for rec in records:
            by_reason[rec.reason_code] = by_reason.get(rec.reason_code, 0) + 1
        return {"quarantined_series": written, "by_reason": by_reason, "path": str(self._path)}
