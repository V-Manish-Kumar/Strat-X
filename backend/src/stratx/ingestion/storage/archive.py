"""Safe inspection and bounded extraction of GRID-provided ZIP archives."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from stratx.core.exceptions import DataValidationError


@dataclass(frozen=True)
class ArchiveEntry:
    """Safe archive metadata without exposing extracted content."""

    name: str
    compressed_size: int
    uncompressed_size: int
    is_directory: bool


def inspect_zip(
    archive_path: Path,
    *,
    max_uncompressed_bytes: int,
    max_entries: int,
) -> list[ArchiveEntry]:
    """Validate ZIP names and aggregate expansion bounds without extracting files."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            if len(infos) > max_entries:
                raise DataValidationError("GRID archive exceeds the configured entry limit")
            total_size = 0
            names: set[str] = set()
            result: list[ArchiveEntry] = []
            for info in infos:
                _validate_member(info)
                if info.filename in names:
                    raise DataValidationError("GRID archive contains duplicate member paths")
                names.add(info.filename)
                total_size += info.file_size
                if total_size > max_uncompressed_bytes:
                    raise DataValidationError(
                        "GRID archive exceeds the configured extraction limit"
                    )
                result.append(
                    ArchiveEntry(
                        name=info.filename,
                        compressed_size=info.compress_size,
                        uncompressed_size=info.file_size,
                        is_directory=info.is_dir(),
                    )
                )
            return result
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise DataValidationError("GRID archive is malformed or unreadable") from exc


def extract_zip_safely(
    archive_path: Path,
    destination: Path,
    *,
    max_uncompressed_bytes: int,
    max_entries: int,
) -> list[Path]:
    """Extract a validated ZIP atomically without overwriting an existing destination."""
    inspect_zip(
        archive_path,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_entries=max_entries,
    )
    destination = destination.resolve()
    if destination.exists():
        raise DataValidationError("Refusing to overwrite an existing GRID extraction directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".grid-extract-", dir=destination.parent))
    extracted: list[Path] = []
    total = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                _validate_member(info)
                target = (staging / Path(*PurePosixPath(info.filename).parts)).resolve()
                try:
                    target.relative_to(staging.resolve())
                except ValueError as exc:
                    raise DataValidationError(
                        "GRID archive member escapes its extraction directory"
                    ) from exc
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output:
                    while chunk := source.read(1024 * 1024):
                        total += len(chunk)
                        if total > max_uncompressed_bytes:
                            raise DataValidationError("GRID archive exceeded its extraction limit")
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                extracted.append(target)
        os.replace(staging, destination)
        return [destination / path.relative_to(staging) for path in extracted]
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise DataValidationError("GRID archive extraction failed safely") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    mode = info.external_attr >> 16
    if (
        not name
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or any(part in {"..", ""} for part in posix.parts)
        or "\\" in name
        or stat.S_ISLNK(mode)
    ):
        raise DataValidationError("GRID archive contains an unsafe member path")
