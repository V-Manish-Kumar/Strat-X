"""Phase 4.2 SHA-256-verified model registry, experiment tracker, and frozen test lock."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_meta
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from stratx.core.exceptions import DataValidationError, StorageError
from stratx.ml.corpus_models import CalibratedBundle
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,127}$")
LifecycleState = Literal[
    "EXPERIMENTAL",
    "CANDIDATE",
    "VALIDATED",
    "SELECTED",
    "APPROVED_FOR_INFERENCE",
    "REJECTED",
    "DEPRECATED",
    "INCOMPATIBLE",
]


def dependency_versions_snapshot() -> dict[str, str]:
    """Capture installed versions of numerical and ML runtime dependencies."""
    tracked = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "optuna",
        "shap",
        "duckdb",
        "pyarrow",
    )
    installed = {d.metadata["Name"].lower(): d.version for d in importlib_meta.distributions()}
    return {name: installed.get(name, "not_installed") for name in tracked}


class CorpusModelCard(BaseModel):
    """Full provenance, validation metrics, and lifecycle metadata for a Phase 4.2 model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    model_family: str
    prediction_task: Literal[
        "series",
        "map",
        "round",
        "economy",
        "utility_pattern",
        "operator_possession",
        "operator_kill",
        "anomaly_detection",
    ]
    prediction_context: Literal["PRE_SERIES", "PRE_MAP", "PRE_ROUND", "FREEZE_END"]
    model_version: str = "4.2.0"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    attribution_version: str = ATTRIBUTION_VERSION
    dataset_commit_sha: str
    split_manifest_sha256: str
    source_label: str
    training_config: dict[str, Any]
    random_seed: int
    trained_at: datetime
    lifecycle_state: LifecycleState = "VALIDATED"
    validation_metrics: dict[str, Any]
    calibration_configuration: dict[str, Any]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    dependency_versions: dict[str, str]
    artifact_filename: str
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    supported_capabilities: tuple[str, ...]
    limitations: tuple[str, ...]
    licensing_classification: str = "HACKATHON_ONLY_GRID_STL_OFFICIAL"


class CorpusModelRegistry:
    """Manages local gitignored Phase 4.2 model artifacts and experiment tracking."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def experiments_log_path(self) -> Path:
        return self.root / "experiments.jsonl"

    @property
    def test_evaluation_manifest_path(self) -> Path:
        return self.root / "independent_test_evaluations.json"

    def save_bundle(
        self,
        bundle: CalibratedBundle,
        card_fields: dict[str, Any],
    ) -> CorpusModelCard:
        """Persist calibrated joblib bundle atomically alongside SHA-256 verified JSON card."""
        model_id = str(card_fields["model_id"])
        if not _SAFE_ID.fullmatch(model_id):
            raise DataValidationError(f"Unsafe model_id: {model_id}")

        artifact_name = f"{model_id}.joblib"
        artifact_path = self.root / artifact_name
        tmp_art = self.root / f".{artifact_name}.tmp.{os.getpid()}"
        try:
            joblib.dump(bundle, tmp_art, compress=3)
            os.replace(tmp_art, artifact_path)
        except Exception as exc:
            if tmp_art.exists():
                tmp_art.unlink(missing_ok=True)
            raise StorageError(f"Failed saving model bundle {model_id}") from exc

        artifact_sha = _sha256_file(artifact_path)
        card = CorpusModelCard(
            **{
                **card_fields,
                "artifact_filename": artifact_name,
                "artifact_sha256": artifact_sha,
                "dependency_versions": dependency_versions_snapshot(),
            }
        )
        card_path = self.root / f"{model_id}.card.json"
        tmp_card = self.root / f".{model_id}.card.json.tmp.{os.getpid()}"
        tmp_card.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_card, card_path)
        return card

    def load_card(self, model_id: str) -> CorpusModelCard:
        if not _SAFE_ID.fullmatch(model_id):
            raise DataValidationError(f"Invalid model_id: {model_id}")
        card_path = self.root / f"{model_id}.card.json"
        if not card_path.is_file():
            raise DataValidationError(f"Unknown Phase 4.2 model_id: {model_id}")
        card = CorpusModelCard.model_validate_json(card_path.read_text(encoding="utf-8"))
        if card.feature_schema_version != FEATURE_SCHEMA_VERSION or (
            card.attribution_version != ATTRIBUTION_VERSION
        ):
            return card.model_copy(update={"lifecycle_state": "INCOMPATIBLE"})
        return card

    def load_bundle(
        self, model_id: str, *, allow_incompatible: bool = False
    ) -> tuple[CorpusModelCard, CalibratedBundle]:
        """Verify SHA-256 checksum & schema compatibility before loading serialized artifact."""
        card = self.load_card(model_id)
        if card.lifecycle_state == "INCOMPATIBLE" and not allow_incompatible:
            raise DataValidationError(
                f"Model {model_id} is INCOMPATIBLE with current schema "
                f"({card.feature_schema_version} != {FEATURE_SCHEMA_VERSION}) or attribution."
            )
        if card.lifecycle_state in {"REJECTED", "DEPRECATED"} and not allow_incompatible:
            raise DataValidationError(f"Model {model_id} is marked {card.lifecycle_state}.")
        artifact_path = self.root / card.artifact_filename
        if not artifact_path.is_file():
            raise DataValidationError(f"Model artifact file missing for {model_id}")
        actual_sha = _sha256_file(artifact_path)
        if actual_sha != card.artifact_sha256:
            raise DataValidationError(
                f"Checksum mismatch for model {model_id}: artifact may be corrupted or modified."
            )
        bundle = joblib.load(artifact_path)
        if not isinstance(bundle, CalibratedBundle):
            raise DataValidationError(f"Unexpected artifact payload type for {model_id}")
        return (card, bundle)

    def update_state(self, model_id: str, state: LifecycleState) -> CorpusModelCard:
        """Transition lifecycle state atomically on a saved card."""
        card_path = self.root / f"{model_id}.card.json"
        if not card_path.is_file():
            raise DataValidationError(f"Unknown model_id: {model_id}")
        raw = CorpusModelCard.model_validate_json(card_path.read_text(encoding="utf-8"))
        updated = raw.model_copy(update={"lifecycle_state": state})
        tmp = self.root / f".{model_id}.card.json.tmp.{os.getpid()}"
        tmp.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, card_path)
        return updated

    def list_cards(self) -> list[CorpusModelCard]:
        """List all Phase 4.2 model cards sorted newest first."""
        cards: list[CorpusModelCard] = []
        for path in sorted(self.root.glob("*.card.json")):
            mid = path.name.removesuffix(".card.json")
            if _SAFE_ID.fullmatch(mid):
                cards.append(self.load_card(mid))
        cards.sort(key=lambda c: (c.trained_at, c.model_id), reverse=True)
        return cards

    def log_experiment(self, entry: dict[str, Any]) -> None:
        """Append one local structured experiment tracking record without remote uploads."""
        record = {"logged_at": datetime.now(UTC).isoformat(), **entry}
        with self.experiments_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def read_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.experiments_log_path.is_file():
            return []
        lines = self.experiments_log_path.read_text(encoding="utf-8").splitlines()
        out = [json.loads(line) for line in lines if line.strip()]
        return out[-limit:]

    def record_independent_test_run(
        self,
        *,
        protocol_id: str,
        split_manifest_sha256: str,
        model_ids: tuple[str, ...],
        results: dict[str, Any],
    ) -> Path:
        """Persist controlled final independent evaluation record with timestamp."""
        existing = self.load_independent_test_history()
        existing.append(
            {
                "protocol_id": protocol_id,
                "evaluated_at": datetime.now(UTC).isoformat(),
                "split_manifest_sha256": split_manifest_sha256,
                "model_ids": list(model_ids),
                "results": results,
            }
        )
        tmp = self.root / f".independent_test_evaluations.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.test_evaluation_manifest_path)
        return self.test_evaluation_manifest_path

    def load_independent_test_history(self) -> list[dict[str, Any]]:
        if not self.test_evaluation_manifest_path.is_file():
            return []
        raw = json.loads(self.test_evaluation_manifest_path.read_text(encoding="utf-8"))
        return list(raw) if isinstance(raw, list) else []


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65_536):
            h.update(chunk)
    return h.hexdigest()
