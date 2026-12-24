"""Typed model metadata, evaluation results, and prediction contracts."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratx.domain.models import SourceLabel

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class CalibrationBin(BaseModel):
    """Observed frequency and mean score in one descriptive calibration bin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lower_bound: float = Field(ge=0, le=1)
    upper_bound: float = Field(ge=0, le=1)
    mean_probability: float = Field(ge=0, le=1)
    observed_frequency: float = Field(ge=0, le=1)
    sample_count: int = Field(ge=1)


class EvaluationMetrics(BaseModel):
    """Binary evaluation metrics with nullable metrics when a denominator is absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_count: int = Field(ge=1)
    accuracy: float | None = Field(default=None, ge=0, le=1)
    precision: float | None = Field(default=None, ge=0, le=1)
    recall: float | None = Field(default=None, ge=0, le=1)
    f1: float | None = Field(default=None, ge=0, le=1)
    roc_auc: float | None = Field(default=None, ge=0, le=1)
    log_loss: float | None = Field(default=None, ge=0)
    brier_score: float | None = Field(default=None, ge=0, le=1)
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    calibration_bins: tuple[CalibrationBin, ...] = ()
    calibration_status: str = "NOT_CALIBRATED"


class CandidateEvaluation(BaseModel):
    """One candidate's validation-period evaluation used for model selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_kind: Literal["naive_baseline", "logistic_regression", "random_forest"]
    metrics: EvaluationMetrics
    selected: bool = False
    note: str | None = None


class ModelCard(BaseModel):
    """Safe JSON model artifact metadata; no executable serialized object is stored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: Digest
    model_version: str = "3"
    lifecycle_stage: Literal["EXPERIMENTAL"] = "EXPERIMENTAL"
    model_kind: Literal["naive_baseline", "logistic_regression", "random_forest"]
    source_label: SourceLabel
    training_dataset_id: Digest
    feature_schema_version: str = "1"
    feature_names: tuple[str, ...]
    training_series_ids: tuple[str, ...]
    evaluation_series_ids: tuple[str, ...]
    selection_training_series_ids: tuple[str, ...] = ()
    validation_series_ids: tuple[str, ...] = ()
    trained_at: datetime
    model_data_cutoff: datetime
    evaluation: EvaluationMetrics
    validation_evaluation: EvaluationMetrics | None = None
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    hyperparameters: dict[str, int | float | str | bool]
    global_feature_importance: dict[str, float]
    model_state: dict[str, Any]
    limitations: tuple[str, ...]
    artifact_sha256: Digest

    @model_validator(mode="after")
    def validate_metadata(self) -> ModelCard:
        if not self.feature_names or len(self.feature_names) > 128:
            raise ValueError("model must declare between one and 128 features")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("model feature names must be unique")
        if not self.training_series_ids or not self.evaluation_series_ids:
            raise ValueError("model metadata must include train and evaluation series ids")
        partitions = (
            set(self.selection_training_series_ids),
            set(self.validation_series_ids),
            set(self.evaluation_series_ids),
        )
        if (
            partitions[0] & partitions[1]
            or partitions[0] & partitions[2]
            or partitions[1] & partitions[2]
        ):
            raise ValueError("a series cannot appear in multiple model partitions")
        if self.model_version == "3" and (
            not self.selection_training_series_ids or not self.validation_series_ids
        ):
            raise ValueError("version 3 models require training and validation series ids")
        if self.selection_training_series_ids or self.validation_series_ids:
            if not self.selection_training_series_ids or not self.validation_series_ids:
                raise ValueError("version 3 models require training and validation series ids")
            if set(self.training_series_ids) != partitions[0] | partitions[1]:
                raise ValueError("final-fit series must equal training plus validation series")
            if self.validation_evaluation is None:
                raise ValueError("version 3 models require validation evaluation metrics")
        elif set(self.training_series_ids) & set(self.evaluation_series_ids):
            raise ValueError("a series cannot appear in both train and evaluation partitions")
        if self.trained_at.tzinfo is None or self.trained_at.utcoffset() is None:
            raise ValueError("model training timestamp must be timezone-aware")
        if self.model_data_cutoff.tzinfo is None or self.model_data_cutoff.utcoffset() is None:
            raise ValueError("model data cutoff must be timezone-aware")
        if set(self.global_feature_importance) - set(self.feature_names):
            raise ValueError("feature importance contains a feature outside the model schema")
        if any(
            not math.isfinite(value) or value < 0
            for value in self.global_feature_importance.values()
        ):
            raise ValueError("global feature importance must be finite and non-negative")
        if any(
            isinstance(value, float) and not math.isfinite(value)
            for value in self.hyperparameters.values()
        ):
            raise ValueError("model hyperparameters cannot contain non-finite numbers")
        return self


class FeatureContribution(BaseModel):
    """Local explanation value with an explicit interpretation boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_name: str
    contribution: float
    direction: Literal["TEAM_A", "TEAM_B", "NO_DIRECTION"]


class PredictionExplanation(BaseModel):
    """Global and individual explanation fields are kept explicitly distinct."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str
    method: str
    global_feature_importance: dict[str, float]
    individual_contributions: tuple[FeatureContribution, ...]
    limitations: tuple[str, ...]


class MatchPrediction(BaseModel):
    """Pre-match team win estimates and their data/model provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_series_id: str
    team_a_id: str
    team_b_id: str
    team_a_win_probability: float = Field(ge=0, le=1)
    team_b_win_probability: float = Field(ge=0, le=1)
    predicted_winner_team_id: str
    prediction_timestamp: datetime
    model_data_cutoff: datetime
    model_id: Digest
    model_version: str
    training_dataset_id: Digest
    inference_dataset_id: Digest
    source_label: SourceLabel
    feature_availability: dict[str, str]
    missing_features: tuple[str, ...]
    historical_source_series_ids: tuple[str, ...]
    explanation: PredictionExplanation
    limitations: tuple[str, ...]

    @model_validator(mode="after")
    def validate_probabilities(self) -> MatchPrediction:
        if abs(self.team_a_win_probability + self.team_b_win_probability - 1.0) > 1e-8:
            raise ValueError("team win probabilities must sum to one")
        if self.predicted_winner_team_id not in {self.team_a_id, self.team_b_id}:
            raise ValueError("predicted winner must be one of the two teams")
        if self.prediction_timestamp.tzinfo is None:
            raise ValueError("prediction timestamp must be timezone-aware")
        return self


class TrainingReport(BaseModel):
    """Model comparison report with separate selection and final-test partitions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: Digest
    selected_model_kind: str
    source_label: SourceLabel
    training_dataset_id: Digest
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    selected_evaluation: EvaluationMetrics
    training_series_ids: tuple[str, ...]
    evaluation_series_ids: tuple[str, ...]
    selection_training_series_ids: tuple[str, ...] = ()
    validation_series_ids: tuple[str, ...] = ()
    validation_evaluation: EvaluationMetrics | None = None
    limitations: tuple[str, ...]


class ModelMetadata(BaseModel):
    """Public model registry summary without executable model state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: Digest
    model_version: str
    lifecycle_stage: Literal["EXPERIMENTAL"] = "EXPERIMENTAL"
    model_kind: str
    source_label: SourceLabel
    training_dataset_id: Digest
    feature_names: tuple[str, ...]
    trained_at: datetime
    model_data_cutoff: datetime
    evaluation: EvaluationMetrics
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    validation_evaluation: EvaluationMetrics | None = None
    selection_training_series_ids: tuple[str, ...] = ()
    validation_series_ids: tuple[str, ...] = ()
    evaluation_series_ids: tuple[str, ...] = ()
    global_feature_importance: dict[str, float]
    artifact_sha256: Digest
    limitations: tuple[str, ...]
