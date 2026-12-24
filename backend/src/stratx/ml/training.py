"""Reproducible chronological model comparison and safe model-state export."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import log_loss, roc_auc_score  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import Dataset, SourceLabel
from stratx.ml.dataset import MODEL_FEATURES, MatchupExample, build_matchup_examples
from stratx.ml.schemas import (
    CalibrationBin,
    CandidateEvaluation,
    EvaluationMetrics,
    ModelCard,
    TrainingReport,
)

_CANDIDATE_RANK = {"logistic_regression": 0, "random_forest": 1, "naive_baseline": 2}


class ModelTrainer:
    """Train candidates, select on validation, and report a later independent test."""

    def __init__(
        self,
        *,
        random_seed: int = 17,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.2,
    ) -> None:
        if not 0 <= random_seed <= 4_294_967_295:
            raise ValueError("random_seed must be in the unsigned 32-bit range")
        if not 0.1 <= test_fraction <= 0.5:
            raise ValueError("test_fraction must be between 0.1 and 0.5")
        if not 0.1 <= validation_fraction <= 0.5:
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        if validation_fraction + test_fraction >= 0.7:
            raise ValueError("validation and test fractions must leave at least 30% for training")
        self.random_seed = random_seed
        self.test_fraction = test_fraction
        self.validation_fraction = validation_fraction

    def train(self, dataset: Dataset, *, dataset_id: str) -> tuple[ModelCard, TrainingReport]:
        """Fit from an earlier series prefix without using final-test outcomes for selection."""
        if dataset.source_label is SourceLabel.GRID_VERIFIED:
            raise DataValidationError(
                "GRID model training remains disabled until training and "
                "derived-data rights are verified."
            )
        return self._train_examples(build_matchup_examples(dataset), dataset_id=dataset_id)

    def _train_examples(
        self,
        examples: tuple[MatchupExample, ...],
        *,
        dataset_id: str,
    ) -> tuple[ModelCard, TrainingReport]:
        """Internal dataset-independent training seam used for deterministic tests."""
        if not examples:
            raise DataValidationError("no completed, timestamped matchup examples are available")
        source_label = examples[0].source_label
        if any(row.source_label is not source_label for row in examples):
            raise DataValidationError("model training cannot mix dataset source labels")
        if source_label is SourceLabel.GRID_VERIFIED:
            raise DataValidationError(
                "GRID model training remains disabled until training and "
                "derived-data rights are verified."
            )
        if len(examples) < 8:
            raise DataValidationError(
                "at least eight completed, timestamped series are required for "
                "three-period chronological evaluation"
            )
        train_rows, validation_rows, test_rows = _chronological_partitions(
            examples,
            validation_fraction=self.validation_fraction,
            test_fraction=self.test_fraction,
        )
        y_train = np.asarray([_require_label(row) for row in train_rows], dtype=int)
        y_validation = np.asarray([_require_label(row) for row in validation_rows], dtype=int)
        y_test = np.asarray([_require_label(row) for row in test_rows], dtype=int)
        if len(set(y_train.tolist())) < 2:
            raise DataValidationError(
                "chronological training prefix contains one outcome class; add earlier data"
            )

        x_train = _matrix(train_rows)
        x_validation = _matrix(validation_rows)
        final_fit_rows = (*train_rows, *validation_rows)
        x_final_fit = _matrix(final_fit_rows)
        x_test = _matrix(test_rows)
        y_final_fit = np.asarray([_require_label(row) for row in final_fit_rows], dtype=int)

        selection_prevalence = float(np.mean(y_train))
        candidate_scores: list[CandidateEvaluation] = [
            CandidateEvaluation(
                model_kind="naive_baseline",
                metrics=_evaluate(
                    y_validation,
                    np.full(len(validation_rows), selection_prevalence, dtype=float),
                ),
                note="Training-prefix prevalence evaluated on validation; no feature use.",
            )
        ]
        for kind in ("logistic_regression", "random_forest"):
            pipeline = _candidate_pipeline(kind, self.random_seed)
            pipeline.fit(x_train, y_train)
            probabilities = pipeline.predict_proba(x_validation)[:, 1]
            candidate_scores.append(
                CandidateEvaluation(
                    model_kind=kind,
                    metrics=_evaluate(y_validation, probabilities),
                    note="Candidate selection metric on the chronological validation period.",
                )
            )
        selected = min(
            candidate_scores,
            key=lambda score: (
                score.metrics.log_loss if score.metrics.log_loss is not None else math.inf,
                _CANDIDATE_RANK[score.model_kind],
            ),
        )
        selected_kind = selected.model_kind
        final_prevalence = float(np.mean(y_final_fit))
        if selected_kind == "naive_baseline":
            model_state: dict[str, Any] = {
                "kind": "naive_baseline",
                "probability_team_a": final_prevalence,
            }
            test_probabilities = np.full(len(test_rows), final_prevalence, dtype=float)
            importance: dict[str, float] = {}
            hyperparameters: dict[str, int | float | str | bool] = {
                "training_prevalence": final_prevalence
            }
        else:
            final_pipeline = _candidate_pipeline(selected_kind, self.random_seed)
            final_pipeline.fit(x_final_fit, y_final_fit)
            test_probabilities = final_pipeline.predict_proba(x_test)[:, 1]
            model_state = _export_state(selected_kind, final_pipeline, tuple(MODEL_FEATURES))
            importance = _global_importance(selected_kind, final_pipeline, tuple(MODEL_FEATURES))
            hyperparameters = _hyperparameters(selected_kind, self.random_seed)

        final_test_metrics = _evaluate(y_test, test_probabilities)
        selected_validation_metrics = selected.metrics
        timestamp = datetime.now(UTC)
        selection_training_ids = tuple(row.target_series_id for row in train_rows)
        validation_ids = tuple(row.target_series_id for row in validation_rows)
        training_ids = tuple(row.target_series_id for row in final_fit_rows)
        evaluation_ids = tuple(row.target_series_id for row in test_rows)
        fit_outcome_times = [row.outcome_available_at for row in final_fit_rows]
        if any(value is None for value in fit_outcome_times):
            raise DataValidationError("model fitting outcomes require recorded end times")
        model_data_cutoff = max(value for value in fit_outcome_times if value is not None)
        model_id = _digest(
            {
                "kind": selected_kind,
                "dataset_id": dataset_id,
                "trained_at": timestamp.isoformat(),
                "selection_training_series_ids": selection_training_ids,
                "validation_series_ids": validation_ids,
                "evaluation_series_ids": evaluation_ids,
                "state": model_state,
            }
        )
        candidate_scores = [
            score.model_copy(update={"selected": score.model_kind == selected_kind})
            for score in candidate_scores
        ]
        limitations = [
            "Candidates are selected by validation-period log loss; the later test period is "
            "evaluated once and does not influence candidate selection.",
            "The final artifact is refit on the combined training and validation periods; its "
            "recorded data cutoff is the latest outcome used for that fit.",
            "Small chronological partitions can produce unstable metrics; no cross-validation "
            "or calibration is performed.",
            "Probabilities are not calibrated; Brier score and calibration bins are "
            "descriptive only.",
            "Model features exclude time-varying roster/catalog fields and use aggregate "
            "pre-match history only.",
        ]
        if source_label is SourceLabel.SYNTHETIC:
            limitations.insert(
                0, "SYNTHETIC functional demonstration only; not real-world model validation."
            )
            limitations.append(
                "No real GRID data or professional match outcomes were used or validated."
            )
        elif source_label is SourceLabel.GRID_STL_OFFICIAL:
            limitations.insert(
                0,
                "Official Cloud9 STL 2026 GRID starter dataset: permitted for project-scoped "
                "hackathon ML evaluation only; no external publication or post-hackathon use.",
            )
        else:
            limitations.append(
                "No real GRID data or professional match outcomes were used or validated."
            )
        card_without_checksum = {
            "model_id": model_id,
            "model_version": "3",
            "lifecycle_stage": "EXPERIMENTAL",
            "model_kind": selected_kind,
            "source_label": source_label.value,
            "training_dataset_id": dataset_id,
            "feature_schema_version": "1",
            "feature_names": list(MODEL_FEATURES),
            "training_series_ids": list(training_ids),
            "evaluation_series_ids": list(evaluation_ids),
            "selection_training_series_ids": list(selection_training_ids),
            "validation_series_ids": list(validation_ids),
            "trained_at": timestamp.isoformat(),
            "model_data_cutoff": model_data_cutoff.isoformat(),
            "evaluation": final_test_metrics.model_dump(mode="json"),
            "validation_evaluation": selected_validation_metrics.model_dump(mode="json"),
            "candidate_evaluations": [score.model_dump(mode="json") for score in candidate_scores],
            "hyperparameters": hyperparameters,
            "global_feature_importance": importance,
            "model_state": model_state,
            "limitations": limitations,
        }
        unsigned_card = ModelCard.model_validate(
            {**card_without_checksum, "artifact_sha256": "0" * 64}
        )
        checksum = _digest(unsigned_card.model_dump(mode="json", exclude={"artifact_sha256"}))
        card = unsigned_card.model_copy(update={"artifact_sha256": checksum})
        report = TrainingReport(
            model_id=model_id,
            selected_model_kind=selected_kind,
            source_label=source_label,
            training_dataset_id=dataset_id,
            candidate_evaluations=tuple(candidate_scores),
            selected_evaluation=final_test_metrics,
            training_series_ids=training_ids,
            evaluation_series_ids=evaluation_ids,
            selection_training_series_ids=selection_training_ids,
            validation_series_ids=validation_ids,
            validation_evaluation=selected_validation_metrics,
            limitations=tuple(limitations),
        )
        return card, report


def _candidate_pipeline(kind: str, random_seed: int) -> Pipeline:
    """Create a fresh candidate pipeline so each fit owns its preprocessing state."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if kind == "logistic_regression":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(random_state=random_seed, max_iter=1000, solver="lbfgs"),
                ),
            ]
        )
    elif kind == "random_forest":
        steps.append(
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=4,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=random_seed,
                    n_jobs=1,
                ),
            )
        )
    else:
        raise ValueError(f"unsupported model candidate: {kind}")
    return Pipeline(steps)


def _chronological_partitions(
    examples: tuple[MatchupExample, ...],
    *,
    validation_fraction: float,
    test_fraction: float,
) -> tuple[
    tuple[MatchupExample, ...],
    tuple[MatchupExample, ...],
    tuple[MatchupExample, ...],
]:
    """Assign complete target series to train, validation, and final-test periods."""
    if (
        not 0.1 <= validation_fraction <= 0.5
        or not 0.1 <= test_fraction <= 0.5
        or validation_fraction + test_fraction >= 0.7
    ):
        raise ValueError("validation and test fractions must leave at least 30% for training")
    ordered = tuple(sorted(examples, key=lambda row: (row.target_cutoff, row.target_series_id)))
    series_ids = [row.target_series_id for row in ordered]
    if len(set(series_ids)) != len(series_ids):
        raise DataValidationError("each target series must appear exactly once in model data")
    if len({row.source_label for row in ordered}) != 1:
        raise DataValidationError("model partitions cannot mix dataset source labels")
    if len(ordered) < 3:
        raise DataValidationError("three chronological periods each require at least one series")
    labels = [_require_label(row) for row in ordered]
    test_start = min(len(ordered) - 1, max(2, int(len(ordered) * (1.0 - test_fraction))))
    train_end = max(
        2,
        min(
            test_start - 1,
            int(len(ordered) * (1.0 - validation_fraction - test_fraction)),
        ),
    )
    while train_end < test_start - 1 and len(set(labels[:train_end])) < 2:
        train_end += 1
    if len(set(labels[:train_end])) < 2:
        raise DataValidationError(
            "chronological training prefix contains one outcome class while preserving "
            "non-empty validation and test periods"
        )
    train_rows = ordered[:train_end]
    validation_rows = ordered[train_end:test_start]
    test_rows = ordered[test_start:]
    if not train_rows or not validation_rows or not test_rows:
        raise DataValidationError("three chronological periods each require at least one series")
    if any(
        row.outcome_available_at is None
        or row.outcome_available_at >= validation_rows[0].target_cutoff
        for row in train_rows
    ):
        raise DataValidationError(
            "training outcomes must be available strictly before validation begins"
        )
    if any(
        row.outcome_available_at is None or row.outcome_available_at >= test_rows[0].target_cutoff
        for row in validation_rows
    ):
        raise DataValidationError(
            "validation outcomes must be available strictly before final testing begins"
        )
    return train_rows, validation_rows, test_rows


def _chronological_split(
    examples: tuple[MatchupExample, ...], test_fraction: float
) -> tuple[tuple[MatchupExample, ...], tuple[MatchupExample, ...]]:
    ordered = sorted(examples, key=lambda row: (row.target_cutoff, row.target_series_id))
    labels = [_require_label(row) for row in ordered]
    split = max(3, min(len(ordered) - 1, int(len(ordered) * (1.0 - test_fraction))))
    while split < len(ordered) and len(set(labels[:split])) < 2:
        split += 1
    if split >= len(ordered):
        raise DataValidationError(
            "no chronological prefix contains both outcome classes while leaving a later holdout"
        )
    if any(
        row.outcome_available_at is None or row.outcome_available_at >= ordered[split].target_cutoff
        for row in ordered[:split]
    ):
        raise DataValidationError(
            "training outcomes must be available strictly before the first holdout series starts"
        )
    return tuple(ordered[:split]), tuple(ordered[split:])


def _require_label(example: MatchupExample) -> int:
    if example.team_a_won not in (0, 1):
        raise DataValidationError("training examples must have a binary completed-series outcome")
    return example.team_a_won


def _matrix(rows: Sequence[MatchupExample]) -> np.ndarray[Any, Any]:
    return np.asarray(
        [
            [
                np.nan if row.feature_values[name] is None else row.feature_values[name]
                for name in MODEL_FEATURES
            ]
            for row in rows
        ],
        dtype=float,
    )


def _evaluate(
    labels: np.ndarray[Any, Any], probabilities: np.ndarray[Any, Any]
) -> EvaluationMetrics:
    probabilities = np.clip(probabilities.astype(float), 1e-12, 1.0 - 1e-12)
    predicted = (probabilities >= 0.5).astype(int)
    true_positive = int(np.sum((labels == 1) & (predicted == 1)))
    true_negative = int(np.sum((labels == 0) & (predicted == 0)))
    false_positive = int(np.sum((labels == 0) & (predicted == 1)))
    false_negative = int(np.sum((labels == 1) & (predicted == 0)))
    precision = _safe_ratio(true_positive, true_positive + false_positive)
    recall = _safe_ratio(true_positive, true_positive + false_negative)
    f1 = None
    if precision is not None and recall is not None:
        f1 = (
            0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))
        )
    roc_auc = (
        float(roc_auc_score(labels, probabilities)) if len(set(labels.tolist())) == 2 else None
    )
    brier = float(np.mean((probabilities - labels) ** 2))
    return EvaluationMetrics(
        sample_count=len(labels),
        accuracy=float(np.mean(predicted == labels)),
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        log_loss=float(log_loss(labels, probabilities, labels=[0, 1])),
        brier_score=brier,
        confusion_matrix=((true_negative, false_positive), (false_negative, true_positive)),
        calibration_bins=_calibration_bins(labels, probabilities),
        calibration_status="NOT_CALIBRATED; bins and proper scores are descriptive only",
    )


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _calibration_bins(
    labels: np.ndarray[Any, Any], probabilities: np.ndarray[Any, Any], *, bins: int = 5
) -> tuple[CalibrationBin, ...]:
    result: list[CalibrationBin] = []
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == bins - 1 else probabilities < upper
        )
        if bool(np.any(mask)):
            result.append(
                CalibrationBin(
                    lower_bound=lower,
                    upper_bound=upper,
                    mean_probability=float(np.mean(probabilities[mask])),
                    observed_frequency=float(np.mean(labels[mask])),
                    sample_count=int(np.sum(mask)),
                )
            )
    return tuple(result)


def _global_importance(
    kind: str, pipeline: Pipeline, feature_names: tuple[str, ...]
) -> dict[str, float]:
    if kind == "logistic_regression":
        raw: Any = np.abs(pipeline.named_steps["model"].coef_[0])
    else:
        raw = pipeline.named_steps["model"].feature_importances_
    return {name: float(raw[index]) for index, name in enumerate(feature_names)}


def _export_state(kind: str, pipeline: Pipeline, feature_names: tuple[str, ...]) -> dict[str, Any]:
    imputer = pipeline.named_steps["imputer"]
    imputation = [
        float(value) if math.isfinite(float(value)) else 0.0 for value in imputer.statistics_
    ]
    if kind == "logistic_regression":
        scaler = pipeline.named_steps["scaler"]
        estimator = pipeline.named_steps["model"]
        return {
            "kind": kind,
            "feature_names": list(feature_names),
            "imputation_values": imputation,
            "scaler_mean": [float(value) for value in scaler.mean_],
            "scaler_scale": [float(value) for value in scaler.scale_],
            "coefficients": [float(value) for value in estimator.coef_[0]],
            "intercept": float(estimator.intercept_[0]),
        }
    estimator = pipeline.named_steps["model"]
    exported_trees = []
    for tree_classifier in estimator.estimators_:
        tree = tree_classifier.tree_
        exported_trees.append(
            {
                "children_left": tree.children_left.astype(int).tolist(),
                "children_right": tree.children_right.astype(int).tolist(),
                "features": tree.feature.astype(int).tolist(),
                "thresholds": tree.threshold.astype(float).tolist(),
                "values": tree.value[:, 0, :].astype(float).tolist(),
            }
        )
    return {
        "kind": kind,
        "feature_names": list(feature_names),
        "imputation_values": imputation,
        "trees": exported_trees,
    }


def _hyperparameters(kind: str, seed: int) -> dict[str, int | float | str | bool]:
    if kind == "logistic_regression":
        return {"solver": "lbfgs", "max_iter": 1000, "random_seed": seed}
    return {
        "n_estimators": 100,
        "max_depth": 4,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "random_seed": seed,
    }


def _digest(value: dict[str, Any]) -> str:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
