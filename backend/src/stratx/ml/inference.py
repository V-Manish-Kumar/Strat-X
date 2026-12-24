"""Tasks 27-28: Standardized reusable inference service with schema & OOD safeguards."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.ml.config import resolve_task_spec
from stratx.ml.contracts import ExplanationReference, PromotionStatus, StandardizedPrediction
from stratx.ml.corpus_contexts import assert_supported_context
from stratx.ml.corpus_explain import explain_single_prediction
from stratx.ml.corpus_models import predict_calibrated_bundle
from stratx.ml.corpus_registry import CorpusModelRegistry
from stratx.ml.datasets import load_ml_dataset
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths

_TASK_TO_TABLE = {
    "series": ("series_features", "series_id", "PRE_SERIES"),
    "map": ("map_features", "game_id", "PRE_MAP"),
    "round": ("round_features", "round_id", "PRE_ROUND"),
    "economy": ("freeze_end_features", "round_id", "FREEZE_END"),
}


def predict_standardized(
    settings: Settings,
    *,
    model_id: str | None = None,
    task: str | None = None,
    target_id: str | None = None,
    feature_payload: dict[str, Any] | None = None,
    require_approved: bool = False,
    paths: AnalyticalStorePaths | None = None,
    registry_dir: Path | None = None,
    datasets_dir: Path | None = None,
    registry: CorpusModelRegistry | None = None,
    bundle_cache: dict[str, tuple[Any, Any]] | None = None,
) -> StandardizedPrediction:
    """Run standardized, validated inference or return explicit UNAVAILABLE contract."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    active_registry = registry or CorpusModelRegistry(
        registry_dir or (resolved_paths.root / "ml_registry")
    )
    now = datetime.now(UTC)

    # Fail closed cleanly on explicitly unsupported tasks without fabricating probabilities.
    if task is not None:
        try:
            spec = resolve_task_spec(task)
            if not spec.supported:
                return StandardizedPrediction(
                    prediction_id=_pred_id(task, target_id or "none", now),
                    prediction_task=spec.task_id,
                    prediction_timestamp=now,
                    prediction_horizon=spec.prediction_horizon,
                    target_definition=spec.target_label_source,
                    availability_status="UNSUPPORTED_TASK",
                    unavailable_reason="; ".join(spec.known_limitations),
                    known_limitations=spec.known_limitations,
                )
        except KeyError:
            pass
        if task.strip().upper() == "IN_ROUND":
            return StandardizedPrediction(
                prediction_id=_pred_id("in_round", target_id or "none", now),
                prediction_task="IN_ROUND",
                prediction_timestamp=now,
                prediction_horizon="N/A",
                target_definition="Unsupported mid-round snapshot target",
                availability_status="UNSUPPORTED_TASK",
                unavailable_reason=(
                    "IN_ROUND prediction is blocked: STL feeds lack uniform live mid-round ticks."
                ),
                known_limitations=("Uniform mid-round state snapshots unavailable in STL.",),
            )

    if model_id is None:
        return StandardizedPrediction(
            prediction_id=_pred_id(task or "unknown", target_id or "none", now),
            prediction_task=task or "unknown",
            prediction_timestamp=now,
            prediction_horizon="N/A",
            target_definition="N/A",
            availability_status="UNAVAILABLE",
            unavailable_reason="No model_id provided and no fallback probabilities generated.",
            known_limitations=("Unavailable models never emit silent fallback probabilities.",),
        )

    try:
        if bundle_cache is not None and model_id in bundle_cache:
            card, bundle = bundle_cache[model_id]
        else:
            card, bundle = active_registry.load_bundle(model_id)
            if bundle_cache is not None:
                bundle_cache[model_id] = (card, bundle)
    except DataValidationError as exc:
        return StandardizedPrediction(
            prediction_id=_pred_id(task or "unknown", target_id or "none", now),
            prediction_task=task or "unknown",
            model_id=model_id,
            prediction_timestamp=now,
            prediction_horizon="N/A",
            target_definition="N/A",
            availability_status="UNAVAILABLE",
            unavailable_reason=str(exc),
            known_limitations=("Model failed integrity, schema, or lifecycle validation.",),
        )

    if require_approved and card.lifecycle_state != "APPROVED_FOR_INFERENCE":
        return StandardizedPrediction(
            prediction_id=_pred_id(card.prediction_task, target_id or "input", now),
            prediction_task=card.prediction_task,
            model_id=card.model_id,
            model_version=card.model_version,
            model_family=card.model_family,
            promotion_status=card.lifecycle_state,
            prediction_timestamp=now,
            prediction_horizon=card.prediction_context,
            target_definition=str((card.training_config or {}).get("target_column") or "binary"),
            availability_status="UNAVAILABLE",
            unavailable_reason=(
                f"Model `{card.model_id}` has status `{card.lifecycle_state}`, not "
                "`APPROVED_FOR_INFERENCE`."
            ),
            known_limitations=card.limitations,
        )

    assert_supported_context(card.prediction_context)

    row: dict[str, Any] | None = None
    evidence_refs: list[str] = []
    if feature_payload is not None:
        row = dict(feature_payload)
        _validate_payload_features(row, bundle.numeric_features, bundle.categorical_features)
        evidence_refs.append("input:caller_payload")
    elif target_id is not None:
        row = _lookup_target_row(
            settings,
            task=card.prediction_task,
            target_id=target_id,
            paths=resolved_paths,
            datasets_dir=datasets_dir,
        )
        if row is None:
            return StandardizedPrediction(
                prediction_id=_pred_id(card.prediction_task, target_id, now),
                prediction_task=card.prediction_task,
                model_id=card.model_id,
                model_version=card.model_version,
                model_family=card.model_family,
                promotion_status=card.lifecycle_state,
                prediction_timestamp=now,
                prediction_horizon=card.prediction_context,
                target_definition="binary",
                availability_status="INSUFFICIENT_EVIDENCE",
                unavailable_reason=(
                    f"Target `{target_id}` was not found in store for `{card.prediction_task}`."
                ),
                known_limitations=card.limitations,
            )
        evidence_refs.append(f"series:{row.get('series_id')}")
        evidence_refs.append(f"target:{target_id}")
    else:
        return StandardizedPrediction(
            prediction_id=_pred_id(card.prediction_task, "missing", now),
            prediction_task=card.prediction_task,
            model_id=card.model_id,
            prediction_timestamp=now,
            prediction_horizon=card.prediction_context,
            target_definition="binary",
            availability_status="INSUFFICIENT_EVIDENCE",
            unavailable_reason="Provide either target_id or an explicit input feature payload.",
        )

    non_null = sum(1 for c in bundle.numeric_features if row.get(c) is not None)
    completeness = round(non_null / max(1, len(bundle.numeric_features)), 4)

    # Check unseen categories & OOD indicators
    unseen_cats: dict[str, str] = {}
    for col in bundle.categorical_features:
        raw_val = row.get(col)
        if raw_val is not None and str(raw_val) not in set(bundle.categories_map.get(col, ())):
            unseen_cats[col] = str(raw_val)

    prob = float(predict_calibrated_bundle(bundle, [row])[0])
    expl = explain_single_prediction(
        bundle,
        row,
        probability=prob,
        team1_label=str(row.get("team1_id") or row.get("team_id") or "Positive/Team1"),
        team2_label=str(row.get("team2_id") or "Negative/Team2"),
    )
    exp_refs = [
        ExplanationReference(
            feature_name=str(item["feature"]),
            feature_label=str(item["label"]),
            feature_value=item["value"],
            contribution=float(item["contribution"]),
            direction=str(item["direction"]),
            baseline_reference=f"train_positive_rate={bundle.train_positive_rate:.4f}",
            explanation_method=str(expl["attribution_method"]),
        )
        for item in (
            list(expl["supporting_team1_factors"][:4]) + list(expl["supporting_team2_factors"][:4])
        )
    ]

    cold_start = (
        card.prediction_task == "series"
        and not row.get("team1_has_history")
        and not row.get("team2_has_history")
    )
    avail_status = (
        "AVAILABLE_WITH_ABSTENTION_WARNING"
        if (cold_start or completeness < 0.5 or bool(unseen_cats))
        else "AVAILABLE"
    )

    class_labels = _class_labels(card.prediction_task, row)
    pred_class: str | int = class_labels[1] if prob >= 0.5 else class_labels[0]

    rel_vals = {
        c: row.get(c)
        for c in (list(bundle.categorical_features) + list(bundle.numeric_features[:12]))
        if row.get(c) is not None
    }

    promo_status: PromotionStatus = card.lifecycle_state
    return StandardizedPrediction(
        prediction_id=_pred_id(card.prediction_task, target_id or "payload", now),
        prediction_task=card.prediction_task,
        model_id=card.model_id,
        model_version=card.model_version,
        model_family=card.model_family,
        promotion_status=promo_status,
        source_label=card.source_label,
        dataset_version=card.dataset_commit_sha,
        feature_schema_version=card.feature_schema_version,
        prediction_timestamp=now,
        prediction_horizon=card.prediction_context,
        target_definition=str(
            (card.training_config or {}).get("target_column") or card.prediction_task
        ),
        predicted_class=pred_class,
        predicted_probabilities={
            str(class_labels[1]): round(prob, 4),
            str(class_labels[0]): round(1.0 - prob, 4),
        },
        calibration_status=(
            f"CALIBRATED ({bundle.calibration_method}, "
            f"val_ece={card.validation_metrics.get('ece_10bin')})"
            if bundle.calibration_method != "uncalibrated"
            else "UNCALIBRATED_SCORE"
        ),
        relevant_feature_values=rel_vals,
        explanation_references=tuple(exp_refs),
        historical_evidence_references=tuple(evidence_refs),
        data_completeness=completeness,
        out_of_distribution_indicators={
            "cold_start_missing_history": cold_start,
            "unseen_categorical_values": unseen_cats,
            "low_feature_completeness": completeness < 0.5,
        },
        known_limitations=card.limitations,
        availability_status=avail_status,  # type: ignore[arg-type]
    )


def _validate_payload_features(
    payload: dict[str, Any],
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
) -> None:
    if not any(col in payload for col in (*numeric_features, *categorical_features)):
        raise DataValidationError(
            "Input feature payload contains zero recognized model schema columns."
        )
    for col in numeric_features:
        val = payload.get(col)
        if val is None:
            continue
        if isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"Numeric feature `{col}` must be numeric; got {val!r}."
            ) from exc
        if not math.isfinite(fval):
            raise DataValidationError(f"Numeric feature `{col}` must be finite; got {val!r}.")


def _lookup_target_row(
    settings: Settings,
    *,
    task: str,
    target_id: str,
    paths: AnalyticalStorePaths,
    datasets_dir: Path | None,
) -> dict[str, Any] | None:
    if task in _TASK_TO_TABLE:
        table_name, id_col, _ = _TASK_TO_TABLE[task]
        manager = FeatureStoreManager(settings, paths=paths)
        return manager.load_table_row_by_id(table_name, id_col, target_id)
    if task == "utility_pattern":
        _, rows = load_ml_dataset(
            settings, task="utility-pattern", paths=paths, datasets_dir=datasets_dir
        )
        return next(
            (
                r
                for r in rows
                if str(r.get("observation_id")) == target_id or str(r.get("round_id")) == target_id
            ),
            None,
        )
    if task in {"operator_possession", "operator_kill"}:
        _, rows = load_ml_dataset(
            settings, task="operator-tendency", paths=paths, datasets_dir=datasets_dir
        )
        return next(
            (
                r
                for r in rows
                if str(r.get("observation_id")) == target_id or str(r.get("round_id")) == target_id
            ),
            None,
        )
    return None


def _class_labels(task: str, row: dict[str, Any]) -> tuple[str, str]:
    if task in {"series", "map", "round", "economy"}:
        t1 = str(row.get("team1_id") or "team1")
        t2 = str(row.get("team2_id") or "team2")
        return (t2, t1)
    if task == "utility_pattern":
        return ("no_early_cast_20s", "early_cast_20s")
    if task == "operator_possession":
        return ("no_operator_possession", "operator_possession")
    if task == "operator_kill":
        return ("no_operator_kill", "operator_kill")
    return ("0", "1")


def _pred_id(task: str, target: str, ts: datetime) -> str:
    raw = f"{task}:{target}:{ts.isoformat()}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]
