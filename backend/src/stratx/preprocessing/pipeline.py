"""Deterministic local profile artifact generation with source lineage."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from stratx.preprocessing import PROFILE_SCHEMA_VERSION
from stratx.preprocessing.profile import ProfileLimits, profile_dataset


def process_profiles(
    raw_root: Path,
    output_root: Path,
    *,
    limits: ProfileLimits | None = None,
    file_limit: int | None = 5,
    record_limit: int | None = None,
    series_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Persist safe structural profiles; unchanged source checksums are idempotent."""
    effective_limits = limits or ProfileLimits()
    if record_limit is not None:
        effective_limits = ProfileLimits(
            max_source_bytes=effective_limits.max_source_bytes,
            max_json_bytes=effective_limits.max_json_bytes,
            max_record_bytes=effective_limits.max_record_bytes,
            max_records=record_limit,
            max_archive_uncompressed_bytes=effective_limits.max_archive_uncompressed_bytes,
            max_archive_entries=effective_limits.max_archive_entries,
            max_fields=effective_limits.max_fields,
            max_observations=effective_limits.max_observations,
        )
    report = profile_dataset(
        raw_root,
        limits=effective_limits,
        file_limit=file_limit,
        series_id=series_id,
    )
    artifacts: list[dict[str, str]] = []
    if report["status"] == "blocked_no_manifest" or report["status"] == "blocked_no_verified_files":
        report["artifacts"] = artifacts
        report["dry_run"] = dry_run
        return report

    profiles_dir = (
        output_root.expanduser().resolve() / "profiles" / f"schema-v{PROFILE_SCHEMA_VERSION}"
    )
    for item in report["files"]:
        identity = f"{item['source_file']}\0{item['source_sha256']}\0{PROFILE_SCHEMA_VERSION}"
        artifact_name = f"{sha256(identity.encode()).hexdigest()}.json"
        artifact_path = profiles_dir / artifact_name
        if dry_run:
            status = "planned"
        elif artifact_path.is_file():
            status = "unchanged"
        else:
            artifact = {
                "profile_schema_version": PROFILE_SCHEMA_VERSION,
                "processed_at": datetime.now(UTC).isoformat(),
                "lineage": {
                    "provider": "GRID",
                    "series_id": item["series_id"],
                    "provider_file_id": item["provider_file_id"],
                    "source_file": item["source_file"],
                    "source_sha256": item["source_sha256"],
                    "transformation_version": PROFILE_SCHEMA_VERSION,
                },
                "profile": item,
            }
            _write_json_atomically(artifact_path, artifact)
            status = "written"
        artifacts.append({"source_file": item["source_file"], "status": status})
    report["artifacts"] = artifacts
    report["dry_run"] = dry_run
    return report


def _write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, suffix=".part", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
