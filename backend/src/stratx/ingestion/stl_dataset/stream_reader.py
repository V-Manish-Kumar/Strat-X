"""Memory-efficient Zstandard JSONL streaming and integrity helpers."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from stratx.core.exceptions import DataValidationError

_CHUNK_BYTES = 1024 * 1024


def open_zstd_binary(path: Path) -> tuple[IO[bytes], tuple[type[BaseException], ...]]:
    """Open a .zst file as a binary stream via stdlib (3.14+) or zstandard."""
    try:
        stdlib_zstd = importlib.import_module("compression.zstd")
    except ImportError:
        stdlib_zstd = None
    if stdlib_zstd is not None and hasattr(stdlib_zstd, "open"):
        handle: IO[bytes] = stdlib_zstd.open(path, "rb")
        zstd_error = getattr(stdlib_zstd, "ZstdError", OSError)
        return handle, (zstd_error, EOFError, OSError)

    try:
        zstd_pkg = importlib.import_module("zstandard")
    except ImportError as exc:  # pragma: no cover - environment dependency guard
        raise DataValidationError(
            "Zstandard support requires Python 3.14+ or the 'zstandard' package."
        ) from exc
    zstd_error = getattr(zstd_pkg, "ZstdError", OSError)
    raw_stream = zstd_pkg.open(path, "rb")
    handle = io.BufferedReader(raw_stream)
    return handle, (zstd_error, EOFError, OSError)


def _open_zstd_text(path: Path) -> tuple[IO[str], tuple[type[BaseException], ...]]:
    """Open a .zst file as a UTF-8 text stream via stdlib (3.14+) or zstandard."""
    try:
        stdlib_zstd = importlib.import_module("compression.zstd")
    except ImportError:
        stdlib_zstd = None
    if stdlib_zstd is not None and hasattr(stdlib_zstd, "open"):
        handle: IO[str] = stdlib_zstd.open(path, "rt", encoding="utf-8")
        zstd_error = getattr(stdlib_zstd, "ZstdError", OSError)
        return handle, (zstd_error, EOFError, OSError, UnicodeDecodeError)

    try:
        zstd_pkg = importlib.import_module("zstandard")
    except ImportError as exc:  # pragma: no cover - environment dependency guard
        raise DataValidationError(
            "Zstandard support requires Python 3.14+ or the 'zstandard' package."
        ) from exc
    zstd_error = getattr(zstd_pkg, "ZstdError", OSError)
    handle = zstd_pkg.open(path, "rt", encoding="utf-8")
    return handle, (zstd_error, EOFError, OSError, UnicodeDecodeError)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file without loading it completely into memory."""
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as source:
            while chunk := source.read(_CHUNK_BYTES):
                hasher.update(chunk)
    except OSError as exc:
        raise DataValidationError(
            f"Unable to read compressed file for checksum: {path.name}"
        ) from exc
    return hasher.hexdigest()


def stream_jsonl_zst(
    path: Path,
    *,
    max_lines: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line by line from a Zstandard-compressed JSONL file."""
    if max_lines is not None and max_lines < 1:
        raise ValueError("max_lines must be positive when provided")
    if not path.is_file():
        raise DataValidationError(f"Compressed dataset file does not exist: {path.name}")

    try:
        handle, stream_errors = _open_zstd_text(path)
    except DataValidationError:
        raise
    except OSError as exc:
        raise DataValidationError(f"Unable to open Zstandard file: {path.name}") from exc

    count = 0
    try:
        with handle:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise DataValidationError(
                        f"Malformed JSON in {path.name} at line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise DataValidationError(
                        f"Expected JSON object in {path.name} at line {line_number}"
                    )
                yield record
                count += 1
                if max_lines is not None and count >= max_lines:
                    break
    except DataValidationError:
        raise
    except stream_errors as exc:
        raise DataValidationError(
            f"Corrupted or incomplete Zstandard stream in {path.name}"
        ) from exc


def validate_zst_stream(path: Path, *, max_lines: int | None = None) -> tuple[int, str]:
    """Stream-verify a .jsonl.zst file and return (record_count, sha256)."""
    checksum = sha256_file(path)
    records = 0
    for _ in stream_jsonl_zst(path, max_lines=max_lines):
        records += 1
    if records == 0:
        raise DataValidationError(f"Zstandard JSONL file is empty: {path.name}")
    return records, checksum
