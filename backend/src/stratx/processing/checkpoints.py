"""Atomic run checkpoint persistence for resumable full-corpus execution."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunCheckpoint:
    """Point-in-time batch progress snapshot for a corpus processing run."""

    run_id: str
    stage: str
    dataset_commit_sha: str
    processing_version: str
    schema_version: str
    started_at: str
    updated_at: str
    target_series_count: int
    processed_in_run: int
    completed_in_run: int
    partial_in_run: int
    failed_in_run: int
    skipped_in_run: int
    excluded_in_run: int
    last_batch_id: int | None
    interrupted: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_run_checkpoint(checkpoints_dir: Path, checkpoint: RunCheckpoint) -> Path:
    """Persist the latest run checkpoint atomically."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoints_dir / "latest_run.json"
    tmp_path = checkpoints_dir / f".latest_run.json.tmp.{os.getpid()}"
    payload = json.dumps(checkpoint.as_dict(), indent=2)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, target)
    return target


def load_run_checkpoint(checkpoints_dir: Path) -> RunCheckpoint | None:
    """Load the most recent checkpoint snapshot if available."""
    target = checkpoints_dir / "latest_run.json"
    if not target.is_file():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    return RunCheckpoint(
        run_id=str(raw["run_id"]),
        stage=str(raw["stage"]),
        dataset_commit_sha=str(raw["dataset_commit_sha"]),
        processing_version=str(raw["processing_version"]),
        schema_version=str(raw["schema_version"]),
        started_at=str(raw["started_at"]),
        updated_at=str(raw["updated_at"]),
        target_series_count=int(raw["target_series_count"]),
        processed_in_run=int(raw["processed_in_run"]),
        completed_in_run=int(raw["completed_in_run"]),
        partial_in_run=int(raw["partial_in_run"]),
        failed_in_run=int(raw["failed_in_run"]),
        skipped_in_run=int(raw["skipped_in_run"]),
        excluded_in_run=int(raw["excluded_in_run"]),
        last_batch_id=int(raw["last_batch_id"]) if raw.get("last_batch_id") is not None else None,
        interrupted=bool(raw.get("interrupted", False)),
    )


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()
