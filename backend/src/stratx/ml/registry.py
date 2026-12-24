"""Atomic local registry for bounded, integrity-checked JSON model artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from stratx.core.exceptions import DataValidationError, StorageError
from stratx.ml.schemas import ModelCard

_MODEL_ID = re.compile(r"^[0-9a-f]{64}$")
_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
_MAX_TREES = 512
_MAX_TREE_NODES = 50_000
_MAX_TOTAL_TREE_NODES = 1_000_000


class ModelRegistry:
    """Store numeric model representations as JSON; never unpickle artifacts."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def save(self, card: ModelCard) -> Path:
        """Persist a model card atomically, refusing id collisions or bad checksums."""
        _validate_model_state(card)
        document = card.model_dump(mode="json")
        if _artifact_checksum(document) != card.artifact_sha256:
            raise DataValidationError("Model artifact checksum does not match its metadata.")
        path = self.root / f"{card.model_id}.json"
        if path.exists():
            existing = self.load(card.model_id)
            if existing != card:
                raise StorageError("Model id already exists with different content.")
            return path
        _write_atomically(path, document)
        return path

    def load(self, model_id: str) -> ModelCard:
        """Read and validate a JSON model without executing serialized code."""
        if not _MODEL_ID.fullmatch(model_id):
            raise DataValidationError("Model id must be a lowercase SHA-256 identifier.")
        path = self.root / f"{model_id}.json"
        try:
            if path.stat().st_size > _MAX_ARTIFACT_BYTES:
                raise DataValidationError("Model artifact exceeds the configured size limit.")
            document = json.loads(path.read_text(encoding="utf-8"))
            card = ModelCard.model_validate(document)
        except DataValidationError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
            raise DataValidationError("Model artifact is unreadable or invalid.") from exc
        _validate_model_state(card)
        if card.model_id != model_id or _artifact_checksum(document) != card.artifact_sha256:
            raise DataValidationError("Model artifact failed its identity or checksum check.")
        return card

    def list_models(self) -> list[ModelCard]:
        """Return validated model cards, rejecting malformed JSON candidates."""
        if not self.root.is_dir():
            return []
        return [
            self.load(path.stem)
            for path in sorted(self.root.glob("*.json"))
            if _MODEL_ID.fullmatch(path.stem)
        ]


def _validate_model_state(card: ModelCard) -> None:
    state = card.model_state
    if state.get("kind") != card.model_kind:
        raise DataValidationError("Model state kind does not match its model card.")
    if card.model_kind == "naive_baseline":
        if set(state) != {"kind", "probability_team_a"}:
            raise DataValidationError("Baseline model contains unsupported state fields.")
        probability = state.get("probability_team_a")
        if (
            not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not math.isfinite(float(probability))
            or not 0 <= probability <= 1
        ):
            raise DataValidationError("Baseline model contains an invalid probability.")
        return

    if state.get("feature_names") != list(card.feature_names):
        raise DataValidationError("Model state feature names do not match the model card.")
    feature_count = len(card.feature_names)
    imputation = _number_list(state.get("imputation_values"), feature_count, "imputation")
    if card.model_kind == "logistic_regression":
        if set(state) != {
            "kind",
            "feature_names",
            "imputation_values",
            "scaler_mean",
            "scaler_scale",
            "coefficients",
            "intercept",
        }:
            raise DataValidationError("Logistic regression contains unsupported state fields.")
        _number_list(state.get("scaler_mean"), feature_count, "scaler mean")
        scales = _number_list(state.get("scaler_scale"), feature_count, "scaler scale")
        if any(value <= 0 for value in scales):
            raise DataValidationError("Model scaler contains a non-positive scale.")
        _number_list(state.get("coefficients"), feature_count, "coefficients")
        if not _finite_number(state.get("intercept")):
            raise DataValidationError("Model intercept is invalid.")
        return

    if set(state) != {"kind", "feature_names", "imputation_values", "trees"}:
        raise DataValidationError("Random forest contains unsupported state fields.")
    trees = state.get("trees")
    if not isinstance(trees, list) or not 1 <= len(trees) <= _MAX_TREES:
        raise DataValidationError("Random forest tree count is outside supported bounds.")
    total_nodes = 0
    for tree in trees:
        if not isinstance(tree, dict) or set(tree) != {
            "children_left",
            "children_right",
            "features",
            "thresholds",
            "values",
        }:
            raise DataValidationError("Random forest contains an invalid tree representation.")
        left = tree.get("children_left")
        right = tree.get("children_right")
        features = tree.get("features")
        thresholds = tree.get("thresholds")
        values = tree.get("values")
        if not all(isinstance(part, list) for part in (left, right, features, thresholds, values)):
            raise DataValidationError("Random forest tree arrays are malformed.")
        left_values = cast(list[Any], left)
        right_values = cast(list[Any], right)
        feature_values = cast(list[Any], features)
        threshold_values = cast(list[Any], thresholds)
        node_values = cast(list[Any], values)
        node_count = len(left_values)
        total_nodes += node_count
        if (
            node_count < 1
            or node_count > _MAX_TREE_NODES
            or any(
                len(part) != node_count
                for part in (right_values, feature_values, threshold_values, node_values)
            )
        ):
            raise DataValidationError("Random forest tree arrays have inconsistent dimensions.")
        for node in range(node_count):
            feature = feature_values[node]
            if (
                not isinstance(feature, int)
                or isinstance(feature, bool)
                or (feature != -2 and not 0 <= feature < feature_count)
            ):
                raise DataValidationError("Random forest tree references an invalid feature.")
            if not _finite_number(threshold_values[node]):
                raise DataValidationError("Random forest tree contains an invalid threshold.")
            for child in (left_values[node], right_values[node]):
                if (
                    not isinstance(child, int)
                    or isinstance(child, bool)
                    or child < -1
                    or child >= node_count
                ):
                    raise DataValidationError("Random forest tree contains an invalid child index.")
            if feature == -2:
                if left_values[node] != -1 or right_values[node] != -1:
                    raise DataValidationError("Random forest leaf contains child nodes.")
            elif left_values[node] < 0 or right_values[node] < 0:
                raise DataValidationError("Random forest decision node is missing a child.")
            if not isinstance(node_values[node], list) or len(node_values[node]) != 2:
                raise DataValidationError("Random forest tree contains an invalid class count.")
            if any(not _finite_number(count) or count < 0 for count in node_values[node]):
                raise DataValidationError("Random forest tree contains invalid class values.")
    if total_nodes > _MAX_TOTAL_TREE_NODES:
        raise DataValidationError("Random forest artifact exceeds the total node limit.")
    if not imputation:
        raise DataValidationError("Random forest imputation values are missing.")


def _number_list(value: object, expected: int, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != expected:
        raise DataValidationError(f"Model {name} values do not match the feature count.")
    if any(not _finite_number(number) for number in value):
        raise DataValidationError(f"Model {name} contains a non-finite value.")
    return [float(number) for number in value]


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _artifact_checksum(document: dict[str, Any]) -> str:
    checksum_document = {key: value for key, value in document.items() if key != "artifact_sha256"}
    canonical = json.dumps(
        checksum_document, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_atomically(path: Path, document: dict[str, Any]) -> None:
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
            json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise StorageError("Could not atomically write model registry metadata.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
