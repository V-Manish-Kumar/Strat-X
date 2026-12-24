"""Standardized Phase 6 prediction, promotion, explanation, and monitoring contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.domain.models import SourceLabel

AvailabilityStatus = Literal[
    "AVAILABLE",
    "AVAILABLE_WITH_ABSTENTION_WARNING",
    "UNAVAILABLE",
    "INSUFFICIENT_EVIDENCE",
    "UNSUPPORTED_TASK",
]

PromotionStatus = Literal[
    "EXPERIMENTAL",
    "CANDIDATE",
    "VALIDATED",
    "SELECTED",
    "APPROVED_FOR_INFERENCE",
    "REJECTED",
    "DEPRECATED",
    "INCOMPATIBLE",
]


class ExplanationReference(BaseModel):
    """Structured local feature attribution record without causal claims."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_name: str
    feature_label: str
    feature_value: float | str | None = None
    contribution: float
    direction: str
    baseline_reference: str
    explanation_method: str


class StandardizedPrediction(BaseModel):
    """Unified Phase 6 inference output contract designed for CLI, API, RAG, and Agents."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: str
    prediction_task: str
    model_id: str | None = None
    model_version: str | None = None
    model_family: str | None = None
    promotion_status: PromotionStatus | None = None
    source_label: SourceLabel | str = SourceLabel.GRID_STL_OFFICIAL
    dataset_version: str | None = None
    feature_schema_version: str | None = None
    prediction_timestamp: datetime
    prediction_horizon: str
    target_definition: str
    predicted_class: str | int | None = None
    predicted_probabilities: dict[str, float] = Field(default_factory=dict)
    expected_value: float | None = None
    calibration_status: str = "UNAVAILABLE"
    relevant_feature_values: dict[str, Any] = Field(default_factory=dict)
    explanation_references: tuple[ExplanationReference, ...] = ()
    historical_evidence_references: tuple[str, ...] = ()
    data_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    out_of_distribution_indicators: dict[str, Any] = Field(default_factory=dict)
    known_limitations: tuple[str, ...] = ()
    availability_status: AvailabilityStatus = "AVAILABLE"
    unavailable_reason: str | None = None


class PromotionDecision(BaseModel):
    """Auditable gate decision for model promotion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    prediction_task: str
    previous_status: str
    new_status: PromotionStatus
    approved: bool
    checks: tuple[dict[str, Any], ...]
    blocking_reasons: tuple[str, ...]
    evaluated_at: datetime


class FeatureDriftMetric(BaseModel):
    """Statistical drift summary for one feature between reference and current data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_name: str
    reference_non_null_rate: float
    current_non_null_rate: float
    missingness_delta: float
    psi: float | None = None
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    drift_level: Literal["OK", "WARNING", "CRITICAL", "INSUFFICIENT_SAMPLE"]


class DriftReport(BaseModel):
    """Offline data drift and model health summary separating drift from performance drop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    prediction_task: str
    reference_partition: str
    evaluation_partition: str
    reference_count: int
    current_count: int
    data_drift_status: Literal["HEALTHY", "DRIFT_WARNING", "CRITICAL_DRIFT"]
    performance_degradation_status: Literal[
        "NOT_EVALUATED_NO_LABELS",
        "WITHIN_TOLERANCE",
        "DEGRADATION_DETECTED",
    ]
    feature_drifts: tuple[FeatureDriftMetric, ...]
    unseen_categorical_values: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    categorical_shifts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    prediction_distribution_shift: dict[str, Any] = Field(default_factory=dict)
    performance_comparison: dict[str, Any] = Field(default_factory=dict)
    human_review_required: bool = False
    recommendations: tuple[str, ...] = ()
    auto_retrain_triggered: bool = False
    generated_at: datetime
