"""Common provider contract and explicitly non-implemented GRID normalization boundary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import Dataset, SourceLabel


class DataProvider(Protocol):
    """Provider contract: return one validated dataset with one explicit source label."""

    source_label: SourceLabel

    def load_dataset(self) -> Dataset:
        """Load or generate one internally consistent dataset."""


class LocalFixtureProvider:
    """Load a canonical JSON fixture without changing its explicitly selected source label."""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        source_label: SourceLabel = SourceLabel.LOCAL_FIXTURE,
    ) -> None:
        if source_label not in {SourceLabel.LOCAL_FIXTURE, SourceLabel.SYNTHETIC}:
            raise ValueError("local fixtures cannot be used as a verified GRID provider")
        self.path = path
        self.max_bytes = max_bytes
        self.source_label = source_label

    def load_dataset(self) -> Dataset:
        """Parse a user-supplied canonical fixture; no GRID inference is performed."""
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        try:
            if self.path.stat().st_size > self.max_bytes:
                raise DataValidationError("Local fixture exceeds the configured size limit.")
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            dataset = Dataset.model_validate(payload)
        except DataValidationError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
            raise DataValidationError(
                "Local fixture is unreadable or does not match the canonical dataset contract."
            ) from exc
        if dataset.source_label is not self.source_label:
            raise DataValidationError(
                f"Local fixtures must use the {self.source_label.value} source label."
            )
        return dataset


class GridDataProvider:
    """Reserved provider boundary; GRID-to-domain mappings require verified source evidence."""

    source_label = SourceLabel.GRID_VERIFIED

    def load_dataset(self) -> Dataset:
        """Fail closed until an observed and approved GRID mapping is implemented."""
        raise DataValidationError(
            "GRID domain normalization is unavailable: no verified source-field mapping exists."
        )
