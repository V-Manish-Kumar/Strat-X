"""Safe, snapshot-preserving storage for raw GRID payloads and downloaded files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from stratx.core.exceptions import StorageError

_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_component(value: str) -> str:
    """Validate one provider-controlled path segment for Windows and POSIX."""
    if (
        value in {".", ".."}
        or not _SAFE_COMPONENT.fullmatch(value)
        or value.endswith((".", " "))
        or value.split(".", maxsplit=1)[0].upper() in _WINDOWS_RESERVED
    ):
        raise StorageError("Provider identifier or filename is not a safe path component")
    return value


def sha256_file(path: Path) -> str:
    """Calculate a file checksum in bounded-memory chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RawStorage:
    """Write immutable JSON snapshots and provider files below a configured data root."""

    def __init__(self, root: Path, *, game_title: str = "valorant") -> None:
        self._root = root.expanduser().resolve()
        self._title = safe_component(game_title.casefold())

    @property
    def root(self) -> Path:
        """Return the resolved title-specific raw-data root."""
        return self._root / self._title

    def series_directory(self, series_id: str) -> Path:
        """Return the validated series directory, creating it only when requested by a write."""
        return self.root / "series" / safe_component(series_id)

    def write_catalog(
        self, collection: str, identifier: str, file_name: str, payload: Any
    ) -> tuple[Path, str]:
        """Persist documented discovery responses outside per-series directories."""
        collection_dir = safe_component(collection)
        identifier = safe_component(identifier)
        name = safe_component(file_name)
        destination = (self.root / collection_dir / identifier / name).resolve()
        self._ensure_contained(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if destination.exists() and sha256_file(destination) == digest:
            return destination, digest
        final_path = (
            self._versioned_path(destination, digest) if destination.exists() else destination
        )
        self._atomic_write(final_path, encoded)
        return final_path, digest

    def file_path(self, series_id: str, file_name: str) -> Path:
        """Return a safe provider filename path below a series files directory."""
        directory = self.series_directory(series_id) / "files"
        path = (directory / safe_component(file_name)).resolve()
        self._ensure_contained(path)
        return path

    def write_json(self, series_id: str, file_name: str, payload: Any) -> tuple[Path, str]:
        """Persist a JSON payload atomically; changed versions receive a hash suffix."""
        directory = self.series_directory(series_id)
        destination = (directory / safe_component(file_name)).resolve()
        self._ensure_contained(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if destination.exists() and sha256_file(destination) == digest:
            return destination, digest
        final_path = (
            self._versioned_path(destination, digest) if destination.exists() else destination
        )
        self._atomic_write(final_path, encoded)
        return final_path, digest

    def new_download_temp_path(self, series_id: str, file_name: str) -> Path:
        """Create a unique temporary path adjacent to the final download destination."""
        destination = self.file_path(series_id, file_name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        return destination.with_name(f".{destination.name}.{uuid4().hex}.part")

    def finalize_download(
        self,
        series_id: str,
        file_name: str,
        temporary_path: Path,
        checksum: str,
    ) -> tuple[Path, bool]:
        """Atomically finalize a downloaded file and preserve any different prior version."""
        destination = self.file_path(series_id, file_name)
        if not temporary_path.is_file():
            raise StorageError("Downloaded temporary file is missing")
        actual = sha256_file(temporary_path)
        if actual != checksum:
            temporary_path.unlink(missing_ok=True)
            raise StorageError("Downloaded file checksum changed before finalization")
        if destination.exists():
            if sha256_file(destination) == checksum:
                temporary_path.unlink(missing_ok=True)
                return destination, False
            destination = self._versioned_path(destination, checksum)
        self._ensure_contained(destination.resolve())
        os.replace(temporary_path, destination)
        return destination, True

    def _versioned_path(self, destination: Path, digest: str) -> Path:
        suffix = "".join(destination.suffixes)
        stem = destination.name[: -len(suffix)] if suffix else destination.name
        candidate = destination.with_name(f"{stem}.{digest[:12]}{suffix}")
        if candidate.exists() and sha256_file(candidate) != digest:
            candidate = destination.with_name(f"{stem}.{digest}{suffix}")
        return candidate

    def _atomic_write(self, destination: Path, content: bytes) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".part",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
        except OSError as exc:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise StorageError("Could not persist raw GRID data") from exc

    def _ensure_contained(self, path: Path) -> None:
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise StorageError("Resolved path escapes the configured GRID raw-data root") from exc
