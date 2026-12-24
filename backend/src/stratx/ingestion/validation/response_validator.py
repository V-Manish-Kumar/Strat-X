"""Validate downloaded file integrity and summarize structure without exposing values."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from stratx.core.exceptions import DataValidationError
from stratx.ingestion.storage.archive import inspect_zip


def validate_download(
    path: Path,
    *,
    max_extract_bytes: int,
    max_archive_entries: int,
    max_json_bytes: int = 67_108_864,
) -> str:
    """Validate integrity of a documented JSON or JSONL ZIP file without transformation."""
    if not path.is_file():
        raise DataValidationError("Downloaded GRID file is missing")
    if path.name.casefold().endswith(".json"):
        if path.stat().st_size > max_json_bytes:
            return "format_unverified_size_limit"
        try:
            with path.open(encoding="utf-8") as source:
                value = json.load(source)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataValidationError("Downloaded GRID JSON file is invalid") from exc
        if not isinstance(value, (dict, list)):
            raise DataValidationError("Downloaded GRID JSON root must be an object or array")
        return "valid"
    if path.name.casefold().endswith(".jsonl.zip"):
        entries = inspect_zip(
            path,
            max_uncompressed_bytes=max_extract_bytes,
            max_entries=max_archive_entries,
        )
        if not any(
            not entry.is_directory and entry.name.casefold().endswith(".jsonl") for entry in entries
        ):
            raise DataValidationError("GRID event archive contains no JSON Lines file")
        return "valid"
    return "format_unverified"


def inspect_file_shape(
    path: Path,
    *,
    max_extract_bytes: int,
    max_archive_entries: int,
    max_json_bytes: int = 67_108_864,
    max_records: int = 1000,
) -> dict[str, Any]:
    """Report keys/types/counts only; no source values are included in output."""
    if path.name.casefold().endswith(".jsonl.zip"):
        entries = inspect_zip(
            path,
            max_uncompressed_bytes=max_extract_bytes,
            max_entries=max_archive_entries,
        )
        shapes: Counter[str] = Counter()
        records = 0
        with zipfile.ZipFile(path) as archive:
            for entry in entries:
                if entry.is_directory or not entry.name.casefold().endswith(".jsonl"):
                    continue
                with archive.open(entry.name) as source:
                    while line := source.readline(16 * 1024 * 1024 + 1):
                        if not line.strip():
                            continue
                        if len(line) > 16 * 1024 * 1024:
                            raise DataValidationError(
                                "GRID JSONL record exceeds the inspection size limit"
                            )
                        if records >= max_records:
                            break
                        try:
                            value = json.loads(line)
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            raise DataValidationError(
                                "GRID event archive contains invalid JSONL"
                            ) from exc
                        _collect_shape(value, "$", shapes)
                        records += 1
        return {
            "source_file": path.name,
            "format": "jsonl.zip",
            "sampled_records": records,
            "paths_and_types": dict(sorted(shapes.items())),
        }
    if path.suffix.casefold() == ".json":
        if path.stat().st_size > max_json_bytes:
            return {
                "source_file": path.name,
                "format": "json",
                "sampled_records": 0,
                "paths_and_types": {},
                "inspection": "skipped because file exceeds configured JSON inspection limit",
            }
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataValidationError("GRID JSON file is invalid") from exc
        shapes = Counter()
        _collect_shape(value, "$", shapes)
        return {
            "source_file": path.name,
            "format": "json",
            "sampled_records": 1,
            "paths_and_types": dict(sorted(shapes.items())),
        }
    return {
        "source_file": path.name,
        "format": "unknown",
        "sampled_records": 0,
        "paths_and_types": {},
    }


def _collect_shape(value: Any, path: str, shapes: Counter[str], depth: int = 0) -> None:
    if len(shapes) >= 10_000:
        shapes["$:truncated"] += 1
        return
    if depth > 12:
        shapes[f"{path} (max depth)"] += 1
        return
    if isinstance(value, dict):
        shapes[f"{path}:object"] += 1
        for key, child in value.items():
            _collect_shape(child, f"{path}.{key}", shapes, depth + 1)
    elif isinstance(value, list):
        shapes[f"{path}:array"] += 1
        for child in value[:1]:
            _collect_shape(child, f"{path}[]", shapes, depth + 1)
    else:
        kind = (
            "null"
            if value is None
            else "boolean"
            if isinstance(value, bool)
            else "number"
            if isinstance(value, (int, float))
            else "string"
        )
        shapes[f"{path}:{kind}"] += 1
