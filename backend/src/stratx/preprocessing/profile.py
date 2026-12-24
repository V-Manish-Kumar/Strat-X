"""Bounded structural profiling of checksum-verified local source files.

Profiles contain field paths, types, and counts only; source values are never retained.
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from stratx.core.exceptions import DataValidationError
from stratx.ingestion.stl_dataset.catalog import StlCatalog
from stratx.ingestion.stl_dataset.stream_reader import open_zstd_binary
from stratx.ingestion.storage.archive import inspect_zip
from stratx.ingestion.storage.raw_storage import sha256_file
from stratx.preprocessing import PROFILE_SCHEMA_VERSION


@dataclass(frozen=True)
class ProfileLimits:
    """Hard bounds for input files, records, ZIP members, and structural fields."""

    max_source_bytes: int = 1_073_741_824
    max_json_bytes: int = 67_108_864
    max_record_bytes: int = 16_777_216
    max_records: int = 100_000
    max_archive_uncompressed_bytes: int = 2_147_483_648
    max_archive_entries: int = 10_000
    max_fields: int = 10_000
    max_observations: int = 1_000_000

    def __post_init__(self) -> None:
        if (
            min(
                self.max_source_bytes,
                self.max_json_bytes,
                self.max_record_bytes,
                self.max_records,
                self.max_archive_uncompressed_bytes,
                self.max_archive_entries,
                self.max_fields,
                self.max_observations,
            )
            < 1
        ):
            raise ValueError("All profiling limits must be positive")


@dataclass(frozen=True)
class VerifiedSource:
    """A local file whose location, size, and manifest checksum were verified."""

    path: Path
    relative_path: str
    series_id: str
    provider_file_id: str
    expected_sha256: str
    size_bytes: int


@dataclass
class _ShapeAccumulator:
    max_fields: int
    max_observations: int
    records: int = 0
    observations: int = 0
    type_counts: dict[str, Counter[str]] = field(default_factory=dict)
    present_records: Counter[str] = field(default_factory=Counter)
    null_values: Counter[str] = field(default_factory=Counter)
    truncated_fields: bool = False

    def add_record(self, value: Any) -> None:
        record_paths: set[str] = set()

        def visit(item: Any, path: str, depth: int) -> None:
            if self.observations >= self.max_observations:
                self.truncated_fields = True
                return
            if path not in self.type_counts and len(self.type_counts) >= self.max_fields:
                self.truncated_fields = True
                return
            self.observations += 1
            record_paths.add(path)
            kind = _value_type(item)
            self.type_counts.setdefault(path, Counter())[kind] += 1
            if item is None:
                self.null_values[path] += 1
            if depth >= 32:
                return
            if isinstance(item, dict):
                for key, child in item.items():
                    visit(child, _field_path(path, str(key)), depth + 1)
            elif isinstance(item, list):
                for child in item:
                    visit(child, f"{path}[]", depth + 1)

        visit(value, "$", 0)
        self.records += 1
        self.present_records.update(record_paths)

    def fields(self) -> dict[str, dict[str, Any]]:
        return {
            path: {
                "types": dict(sorted(counts.items())),
                "present_records": self.present_records[path],
                "missing_records": max(0, self.records - self.present_records[path]),
                "null_values": self.null_values[path],
            }
            for path, counts in sorted(self.type_counts.items())
        }


def read_verified_sources(
    raw_root: Path,
    *,
    limit: int | None = None,
    series_id: str | None = None,
    max_source_bytes: int | None = None,
) -> dict[str, Any]:
    """Read the existing collection manifest without creating or changing it.

    Only completed, valid file records contained below ``raw_root`` are eligible. The
    returned records include no source values, URLs, credentials, or error payloads.
    """
    root = raw_root.expanduser().resolve()
    manifest_path = root / "manifests" / "collection.sqlite"
    if not manifest_path.is_file():
        return {
            "manifest_found": False,
            "manifest_records": 0,
            "verified_source_count": 0,
            "sources": [],
            "issues": [],
        }
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    connection: sqlite3.Connection | None = None
    issues: list[dict[str, str]] = []
    sources: list[VerifiedSource] = []
    records_seen = 0
    try:
        connection = sqlite3.connect(f"{manifest_path.as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        records_seen = int(connection.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        query = (
            "SELECT series_id, provider_file_id, local_path, file_size, sha256, "
            "download_status, validation_status FROM files "
        )
        parameters: tuple[str, ...] = ()
        if series_id is not None:
            query += "WHERE series_id = ? "
            parameters = (series_id,)
        rows = connection.execute(query + "ORDER BY series_id, provider_file_id", parameters)
        for row in rows:
            if row["download_status"] != "downloaded" or row["validation_status"] != "valid":
                issues.append(_issue("manifest_record_incomplete"))
                continue
            local_path_value = row["local_path"]
            if not isinstance(local_path_value, str) or not local_path_value:
                issues.append(_issue("missing_local_path"))
                continue
            recorded_path = Path(local_path_value)
            path = recorded_path if recorded_path.is_absolute() else root / recorded_path
            path = path.resolve()
            try:
                relative_path = path.relative_to(root).as_posix()
            except ValueError:
                issues.append(_issue("path_outside_raw_root"))
                continue
            if not path.is_file():
                issues.append(_issue("source_file_missing", relative_path))
                continue
            try:
                size = path.stat().st_size
                expected_size = row["file_size"]
                expected_checksum = row["sha256"]
                if max_source_bytes is not None and size > max_source_bytes:
                    issues.append(_issue("source_size_limit_exceeded", relative_path))
                    continue
                if expected_size is not None and size != int(expected_size):
                    issues.append(_issue("size_mismatch", relative_path))
                    continue
                if not isinstance(expected_checksum, str) or len(expected_checksum) != 64:
                    issues.append(_issue("missing_or_invalid_checksum", relative_path))
                    continue
                if sha256_file(path).casefold() != expected_checksum.casefold():
                    issues.append(_issue("checksum_mismatch", relative_path))
                    continue
            except (OSError, ValueError):
                issues.append(_issue("source_integrity_check_failed", relative_path))
                continue
            sources.append(
                VerifiedSource(
                    path=path,
                    relative_path=relative_path,
                    series_id=str(row["series_id"]),
                    provider_file_id=str(row["provider_file_id"]),
                    expected_sha256=expected_checksum.casefold(),
                    size_bytes=size,
                )
            )
            if limit is not None and len(sources) >= limit:
                break
    except sqlite3.Error as exc:
        raise DataValidationError("The local collection manifest could not be read safely") from exc
    finally:
        if connection is not None:
            connection.close()
    return {
        "manifest_found": True,
        "manifest_records": records_seen,
        "verified_source_count": len(sources),
        "sources": sources,
        "issues": issues,
    }


def profile_dataset(
    raw_root: Path,
    *,
    limits: ProfileLimits | None = None,
    file_limit: int | None = 5,
    series_id: str | None = None,
) -> dict[str, Any]:
    """Profile eligible manifest files and return safe, machine-readable metadata."""
    effective_limits = limits or ProfileLimits()
    inventory = read_verified_sources(
        raw_root,
        limit=file_limit,
        series_id=series_id,
        max_source_bytes=effective_limits.max_source_bytes,
    )
    if not inventory["manifest_found"]:
        return {
            "status": "blocked_no_manifest",
            "schema_version": PROFILE_SCHEMA_VERSION,
            "file_limit": file_limit,
            "series_filter": series_id,
            "manifest_found": False,
            "manifest_records": 0,
            "verified_source_count": 0,
            "profiled_files": 0,
            "files": [],
            "integrity_issues": [],
        }

    sources: list[VerifiedSource] = inventory["sources"]
    files = [profile_file(source, effective_limits) for source in sources]
    if not files:
        status = "blocked_no_verified_files"
    elif any(item["status"] != "profiled" for item in files) or inventory["issues"]:
        status = "partial"
    else:
        status = "profiled"
    return {
        "status": status,
        "schema_version": PROFILE_SCHEMA_VERSION,
        "file_limit": file_limit,
        "series_filter": series_id,
        "manifest_found": True,
        "manifest_records": inventory["manifest_records"],
        "verified_source_count": inventory["verified_source_count"],
        "profiled_files": sum(item["status"] == "profiled" for item in files),
        "files": files,
        "integrity_issues": inventory["issues"],
    }


def profile_file(source: VerifiedSource, limits: ProfileLimits) -> dict[str, Any]:
    """Profile one verified file without returning any source values."""
    result: dict[str, Any] = {
        "source_file": source.relative_path,
        "source_sha256": source.expected_sha256,
        "size_bytes": source.size_bytes,
        "series_id": source.series_id,
        "provider_file_id": source.provider_file_id,
        "format": _format_for(source.path.name),
        "status": "unsupported_format",
        "records_seen": 0,
        "valid_records": 0,
        "invalid_records": 0,
        "truncated": False,
        "fields": {},
        "issues": [],
    }
    accumulator = _ShapeAccumulator(
        max_fields=limits.max_fields,
        max_observations=limits.max_observations,
    )
    issue_counts: Counter[str] = Counter()
    try:
        if source.size_bytes > limits.max_source_bytes:
            raise DataValidationError("Source file exceeds the configured profile size limit")
        suffix = source.path.name.casefold()
        if suffix.endswith(".json"):
            result["format"] = "json"
            with source.path.open("rb") as stream:
                _profile_json_stream(stream, source.size_bytes, accumulator, issue_counts, limits)
        elif suffix.endswith(".jsonl") or suffix.endswith(".ndjson"):
            result["format"] = suffix.rsplit(".", maxsplit=1)[-1]
            with source.path.open("rb") as stream:
                _profile_lines(stream, accumulator, issue_counts, limits)
        elif suffix.endswith(".jsonl.zst") or suffix.endswith(".zst"):
            result["format"] = "jsonl.zst" if suffix.endswith(".jsonl.zst") else "zst"
            zst_stream, zst_errors = open_zstd_binary(source.path)
            try:
                with zst_stream:
                    _profile_lines(zst_stream, accumulator, issue_counts, limits)
            except zst_errors as exc:
                raise DataValidationError("Compressed .zst stream is malformed") from exc
        elif suffix.endswith(".zip"):
            result["format"] = "zip"
            _profile_archive(source.path, accumulator, issue_counts, limits)
        else:
            return result
        if sha256_file(source.path).casefold() != source.expected_sha256.casefold():
            result["status"] = "invalid"
            result["issues"] = ["Source checksum changed during profiling"]
            return result
    except (
        OSError,
        UnicodeDecodeError,
        zipfile.BadZipFile,
        RuntimeError,
        DataValidationError,
    ) as exc:
        result["status"] = "invalid"
        result["issues"] = [_safe_failure_message(exc)]
        return result

    invalid_records = issue_counts["invalid_json"] + issue_counts["record_too_large"]
    result["records_seen"] = accumulator.records + invalid_records
    result["valid_records"] = accumulator.records
    result["invalid_records"] = invalid_records
    result["fields"] = accumulator.fields()
    result["truncated"] = accumulator.truncated_fields or bool(issue_counts.get("record_limit"))
    if issue_counts:
        result["issues"] = [
            {"code": code, "count": count} for code, count in sorted(issue_counts.items())
        ]
    if accumulator.truncated_fields:
        result["issues"].append({"code": "field_limit", "count": 1})
    result["status"] = "profiled" if accumulator.records or not issue_counts else "invalid"
    return result


def _profile_json_stream(
    stream: IO[bytes],
    size_bytes: int,
    accumulator: _ShapeAccumulator,
    issues: Counter[str],
    limits: ProfileLimits,
) -> None:
    if size_bytes > limits.max_json_bytes:
        raise DataValidationError("JSON source exceeds the configured JSON size limit")
    content = stream.read(limits.max_json_bytes + 1)
    if len(content) > limits.max_json_bytes:
        raise DataValidationError("JSON source exceeds the configured JSON size limit")
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataValidationError("Source JSON is malformed") from exc
    records = value if isinstance(value, list) else [value]
    _add_bounded_records(records, accumulator, issues, limits.max_records)


def _profile_lines(
    stream: IO[bytes],
    accumulator: _ShapeAccumulator,
    issues: Counter[str],
    limits: ProfileLimits,
) -> None:
    reached_limit = False
    while True:
        line = stream.readline(limits.max_record_bytes + 1)
        if not line:
            break
        if not line.strip():
            continue
        if accumulator.records >= limits.max_records:
            issues["record_limit"] += 1
            reached_limit = True
            break
        if len(line) > limits.max_record_bytes:
            issues["record_too_large"] += 1
            if not line.endswith(b"\n"):
                _discard_line(stream)
            continue
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            issues["invalid_json"] += 1
            continue
        accumulator.add_record(value)
    if reached_limit:
        return


def _profile_archive(
    path: Path,
    accumulator: _ShapeAccumulator,
    issues: Counter[str],
    limits: ProfileLimits,
) -> None:
    entries = inspect_zip(
        path,
        max_uncompressed_bytes=limits.max_archive_uncompressed_bytes,
        max_entries=limits.max_archive_entries,
    )
    supported = [
        entry
        for entry in entries
        if not entry.is_directory and _format_for(entry.name) in {"json", "jsonl", "ndjson"}
    ]
    if not supported:
        raise DataValidationError("Archive contains no supported JSON or JSON Lines members")
    with zipfile.ZipFile(path) as archive:
        for entry in supported:
            if accumulator.records >= limits.max_records:
                issues["record_limit"] += 1
                break
            with archive.open(entry.name) as stream:
                if entry.name.casefold().endswith(".json"):
                    if entry.uncompressed_size > limits.max_json_bytes:
                        issues["json_member_too_large"] += 1
                        continue
                    _profile_json_stream(
                        stream, entry.uncompressed_size, accumulator, issues, limits
                    )
                else:
                    _profile_lines(stream, accumulator, issues, limits)


def _add_bounded_records(
    records: list[Any],
    accumulator: _ShapeAccumulator,
    issues: Counter[str],
    max_records: int,
) -> None:
    remaining = max_records - accumulator.records
    for record in records[:remaining]:
        accumulator.add_record(record)
    if len(records) > remaining:
        issues["record_limit"] += 1


def _discard_line(stream: IO[bytes]) -> None:
    while chunk := stream.readline(64 * 1024):
        if chunk.endswith(b"\n"):
            break


def _format_for(name: str) -> str:
    lowered = name.casefold()
    if lowered.endswith(".json"):
        return "json"
    if lowered.endswith(".jsonl"):
        return "jsonl"
    if lowered.endswith(".jsonl.zst"):
        return "jsonl.zst"
    if lowered.endswith(".zst"):
        return "zst"
    if lowered.endswith(".ndjson"):
        return "ndjson"
    if lowered.endswith(".zip"):
        return "zip"
    return "unsupported"


def profile_stl_dataset(
    dataset_dir: Path,
    *,
    limits: ProfileLimits | None = None,
    file_limit: int = 5,
    series_id: str | None = None,
) -> dict[str, Any]:
    """Stream-profile official Cloud9 STL .jsonl.zst event feeds and supplements safely."""
    effective_limits = limits or ProfileLimits()
    catalog = StlCatalog.from_directory(dataset_dir)
    entries = catalog.discover_series(
        series_ids=(series_id,) if series_id else (),
        valid_only=False,
        limit=max(1, file_limit),
    )
    sources: list[VerifiedSource] = []
    for entry in entries:
        if entry.feed_path.is_file():
            sources.append(
                VerifiedSource(
                    path=entry.feed_path,
                    relative_path=entry.file_rel,
                    series_id=entry.series_id,
                    provider_file_id=f"stl-feed-{entry.series_id}",
                    expected_sha256=sha256_file(entry.feed_path),
                    size_bytes=entry.feed_path.stat().st_size,
                )
            )
    files = [profile_file(src, effective_limits) for src in sources]
    status = "profiled" if files and all(f["status"] == "profiled" for f in files) else "partial"
    return {
        "status": status,
        "source_label": "GRID_STL_OFFICIAL",
        "dataset_commit_sha": catalog.commit_sha,
        "schema_version": PROFILE_SCHEMA_VERSION,
        "file_limit": file_limit,
        "series_filter": series_id,
        "profiled_files": sum(f["status"] == "profiled" for f in files),
        "files": files,
        "integrity_issues": [],
    }


def _value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "unsupported"


def _field_path(parent: str, key: str) -> str:
    if key.isidentifier():
        return f"{parent}.{key}"
    encoded = json.dumps(key, ensure_ascii=True)
    return f"{parent}[{encoded}]"


def _issue(code: str, source_file: str | None = None) -> dict[str, str]:
    result = {"code": code}
    if source_file is not None:
        result["source_file"] = source_file
    return result


def _safe_issue(message: str) -> str:
    return " ".join(message.split())[:300]


def _safe_failure_message(error: Exception) -> str:
    if isinstance(error, DataValidationError):
        return _safe_issue(str(error))
    if isinstance(error, zipfile.BadZipFile):
        return "Archive is malformed or unreadable"
    if isinstance(error, UnicodeDecodeError):
        return "Source text is not valid UTF-8"
    return "Source file could not be read safely"
