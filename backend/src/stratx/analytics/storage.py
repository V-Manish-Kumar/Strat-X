"""Content-addressed local storage for normalized datasets and analytics artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from stratx.core.exceptions import DataValidationError, StorageError
from stratx.domain.models import Dataset, SourceLabel

_DATASET_ID = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_KIND = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class StoredReference:
    """Stable identifier and path for a content-addressed local artifact."""

    artifact_id: str
    path: Path
    source_label: SourceLabel


class DatasetStore:
    """Store validated JSON datasets and source-labelled derived results locally."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def save_dataset(self, dataset: Dataset) -> StoredReference:
        """Save a normalized dataset under its deterministic SHA-256 content version."""
        payload = dataset.model_dump(mode="json")
        dataset_id = _digest(payload)
        directory = self.root / "datasets" / dataset_id
        dataset_path = directory / "dataset.json"
        metadata_path = directory / "metadata.json"
        if dataset_path.exists():
            existing = self.load_dataset(dataset_id)
            if existing != dataset:
                raise StorageError("Stored dataset version conflicts with the requested content.")
        else:
            _write_json_atomically(dataset_path, payload)
        _write_json_atomically(
            metadata_path,
            {
                "dataset_id": dataset_id,
                "schema_version": dataset.schema_version,
                "source_label": dataset.source_label.value,
                "provider": dataset.provenance.provider,
            },
        )
        return StoredReference(dataset_id, dataset_path, dataset.source_label)

    def load_dataset(self, dataset_id: str) -> Dataset:
        """Load, validate, and checksum-check an existing normalized dataset."""
        if not _DATASET_ID.fullmatch(dataset_id):
            raise DataValidationError("Dataset id must be a lowercase SHA-256 content identifier.")
        path = self.root / "datasets" / dataset_id / "dataset.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            dataset = Dataset.model_validate(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
            raise DataValidationError(
                "Stored dataset is unreadable or fails domain validation."
            ) from exc
        if _digest(dataset.model_dump(mode="json")) != dataset_id:
            raise DataValidationError(
                "Stored dataset content does not match its version identifier."
            )
        return dataset

    def list_datasets(self) -> list[dict[str, Any]]:
        """List and validate stored versions without exposing source record values."""
        datasets_root = self.root / "datasets"
        if not datasets_root.is_dir():
            return []
        inventory: list[dict[str, Any]] = []
        for directory in sorted(datasets_root.iterdir()):
            if not directory.is_dir() or not _DATASET_ID.fullmatch(directory.name):
                continue
            dataset = self.load_dataset(directory.name)
            inventory.append(
                {
                    "dataset_id": directory.name,
                    "source_label": dataset.source_label.value,
                    "provider": dataset.provenance.provider,
                    "series_count": len(dataset.series),
                    "match_count": len(dataset.matches),
                    "round_count": len(dataset.rounds),
                }
            )
        return inventory

    def save_artifact(
        self,
        dataset_id: str,
        *,
        kind: str,
        payload: dict[str, Any],
        source_label: SourceLabel,
    ) -> StoredReference:
        """Persist a derived result only when its explicit source label matches the dataset."""
        if not _DATASET_ID.fullmatch(dataset_id):
            raise DataValidationError("Dataset id must be a lowercase SHA-256 content identifier.")
        if not _ARTIFACT_KIND.fullmatch(kind):
            raise DataValidationError("Artifact kind contains unsupported characters.")
        dataset = self.load_dataset(dataset_id)
        if dataset.source_label is not source_label:
            raise DataValidationError("Artifact source label does not match the stored dataset.")
        if payload.get("source_label") != source_label.value:
            raise DataValidationError("Artifact payload must carry the matching source label.")
        artifact = {
            "schema_version": "1",
            "artifact_kind": kind,
            "dataset_id": dataset_id,
            "source_label": source_label.value,
            "payload": payload,
        }
        artifact_id = _digest(artifact)
        path = self.root / "results" / dataset_id / kind / f"{artifact_id}.json"
        if not path.exists():
            _write_json_atomically(path, {**artifact, "artifact_id": artifact_id})
        return StoredReference(artifact_id, path, source_label)

    def load_artifact(self, dataset_id: str, kind: str, artifact_id: str) -> dict[str, Any]:
        """Retrieve and integrity-check a previously stored analytics result."""
        if not _DATASET_ID.fullmatch(dataset_id) or not _ARTIFACT_KIND.fullmatch(kind):
            raise DataValidationError("Dataset id or artifact kind is invalid.")
        if not _DATASET_ID.fullmatch(artifact_id):
            raise DataValidationError("Artifact id must be a lowercase SHA-256 content identifier.")
        path = self.root / "results" / dataset_id / kind / f"{artifact_id}.json"
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DataValidationError("Stored analytics artifact is unreadable.") from exc
        if not isinstance(document, dict):
            raise DataValidationError("Stored analytics artifact has an invalid envelope.")
        claimed_id = document.pop("artifact_id", None)
        if claimed_id != artifact_id or _digest(document) != artifact_id:
            raise DataValidationError("Stored analytics artifact failed its content check.")
        if document.get("dataset_id") != dataset_id or document.get("artifact_kind") != kind:
            raise DataValidationError("Stored analytics artifact has inconsistent provenance.")
        dataset = self.load_dataset(dataset_id)
        if document.get("source_label") != dataset.source_label.value:
            raise DataValidationError("Stored analytics artifact source label is inconsistent.")
        payload = document.get("payload")
        if not isinstance(payload, dict):
            raise DataValidationError("Stored analytics artifact payload is invalid.")
        return payload


def _digest(value: dict[str, Any]) -> str:
    canonical = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            suffix=".part",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise StorageError("Could not atomically write a local STRAT-X artifact.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
