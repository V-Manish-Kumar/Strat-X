"""Safe prediction, outcome-free explanation, and model inference validation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import Dataset
from stratx.ml.dataset import MODEL_FEATURES, MatchupExample, build_matchup_features_for_series
from stratx.ml.registry import _validate_model_state
from stratx.ml.schemas import (
    FeatureContribution,
    MatchPrediction,
    ModelCard,
    PredictionExplanation,
)
from stratx.preprocessing.features import InformationPhase


def predict_matchup(
    card: ModelCard,
    dataset: Dataset,
    *,
    inference_dataset_id: str,
    series_id: str,
) -> MatchPrediction:
    """Predict a target series using only its pre-match historical feature row."""
    _validate_model_state(card)
    if dataset.source_label is not card.source_label:
        raise DataValidationError("Model and inference dataset source labels must match.")
    example = build_matchup_features_for_series(dataset, series_id)
    if example.target_cutoff <= card.model_data_cutoff:
        raise DataValidationError(
            "target series must start strictly after the model data cutoff, "
            "including model selection"
        )
    if tuple(card.feature_names) != tuple(MODEL_FEATURES):
        raise DataValidationError("Model feature schema is incompatible with current inference.")
    probability_a = _predict_probability(card, example.feature_values)
    probability_b = 1.0 - probability_a
    explanation = _explain(card, example, probability_a)
    limitations = list(card.limitations)
    limitations.append("Target features and model selection use only earlier completed series.")
    if card.trained_at >= example.target_cutoff:
        limitations.append(
            "Retrospective simulation: the model was actually trained after this target started."
        )
    limitations.append("A model probability is not calibrated confidence or a guarantee.")
    if card.source_label.value == "SYNTHETIC":
        limitations.append("SYNTHETIC prediction demonstration only; not professional evidence.")
    return MatchPrediction(
        target_series_id=example.target_series_id,
        team_a_id=example.team_a_id,
        team_b_id=example.team_b_id,
        team_a_win_probability=probability_a,
        team_b_win_probability=probability_b,
        predicted_winner_team_id=(example.team_a_id if probability_a >= 0.5 else example.team_b_id),
        prediction_timestamp=datetime.now(UTC),
        model_data_cutoff=card.model_data_cutoff,
        model_id=card.model_id,
        model_version=card.model_version,
        training_dataset_id=card.training_dataset_id,
        inference_dataset_id=inference_dataset_id,
        source_label=dataset.source_label,
        feature_availability={name: InformationPhase.PRE_MATCH.name for name in MODEL_FEATURES},
        missing_features=tuple(
            name for name, value in example.feature_values.items() if value is None
        ),
        historical_source_series_ids=example.historical_source_series_ids,
        explanation=explanation,
        limitations=tuple(dict.fromkeys(limitations)),
    )


def _predict_probability(card: ModelCard, values: Mapping[str, float | None]) -> float:
    state = card.model_state
    if card.model_kind == "naive_baseline":
        return float(state["probability_team_a"])
    vector = [values.get(name) for name in card.feature_names]
    imputation = [float(value) for value in state["imputation_values"]]
    prepared = [
        imputation[index] if value is None else float(value) for index, value in enumerate(vector)
    ]
    if card.model_kind == "logistic_regression":
        means = [float(value) for value in state["scaler_mean"]]
        scales = [float(value) for value in state["scaler_scale"]]
        coefficients = [float(value) for value in state["coefficients"]]
        logit = float(state["intercept"]) + sum(
            coefficients[index] * (prepared[index] - means[index]) / scales[index]
            for index in range(len(prepared))
        )
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-min(logit, 700.0)))
        exp_value = math.exp(max(logit, -700.0))
        return exp_value / (1.0 + exp_value)
    tree_probabilities = [_tree_probability(tree, prepared) for tree in state["trees"]]
    return min(1.0, max(0.0, sum(tree_probabilities) / len(tree_probabilities)))


def _tree_probability(tree: dict[str, Any], features: list[float]) -> float:
    left = tree["children_left"]
    right = tree["children_right"]
    feature_indices = tree["features"]
    thresholds = tree["thresholds"]
    values = tree["values"]
    node = 0
    for _ in range(len(left)):
        feature = int(feature_indices[node])
        if feature < 0:
            counts = values[node]
            total = float(counts[0]) + float(counts[1])
            return float(counts[1]) / total if total else 0.5
        node = int(left[node] if features[feature] <= float(thresholds[node]) else right[node])
        if node < 0 or node >= len(left):
            break
    raise DataValidationError("Random forest tree did not terminate at a valid leaf.")


def _explain(
    card: ModelCard, example: MatchupExample, probability_a: float
) -> PredictionExplanation:
    contributions: list[FeatureContribution] = []
    method: str
    if card.model_kind == "logistic_regression":
        state = card.model_state
        imputation = [float(value) for value in state["imputation_values"]]
        means = [float(value) for value in state["scaler_mean"]]
        scales = [float(value) for value in state["scaler_scale"]]
        coefficients = [float(value) for value in state["coefficients"]]
        for index, name in enumerate(card.feature_names):
            raw_value = example.feature_values[name]
            prepared = imputation[index] if raw_value is None else raw_value
            contribution = coefficients[index] * (prepared - means[index]) / scales[index]
            contributions.append(_contribution(name, contribution))
        method = "Logistic regression standardized coefficient contributions (log-odds scale)."
        summary = (
            f"The logistic model assigns Team A a {probability_a:.3f} estimated probability; "
            "signed feature contributions indicate direction, not causation."
        )
    elif card.model_kind == "random_forest":
        state = card.model_state
        imputation = [float(value) for value in state["imputation_values"]]
        for name in card.feature_names:
            counterfactual = dict(example.feature_values)
            counterfactual[name] = imputation[card.feature_names.index(name)]
            contribution = probability_a - _predict_probability(card, counterfactual)
            contributions.append(_contribution(name, contribution))
        method = (
            "Prediction minus prediction with this feature replaced by its training median; "
            "not additive attribution and not causal."
        )
        summary = (
            f"The forest assigns Team A a {probability_a:.3f} estimated probability; "
            "local values show one-feature replacement sensitivity."
        )
    else:
        method = "Training-prefix prevalence baseline; features do not affect its probability."
        summary = (
            f"The naive baseline assigns Team A a {probability_a:.3f} estimate from the "
            "training-prefix outcome prevalence."
        )
    limitations = [
        "Global model importance is reported separately from this target-specific explanation.",
        "Explanations describe model behavior and do not establish tactical causes.",
    ]
    return PredictionExplanation(
        summary=summary,
        method=method,
        global_feature_importance=card.global_feature_importance,
        individual_contributions=tuple(contributions),
        limitations=tuple(limitations),
    )


def _contribution(name: str, value: float) -> FeatureContribution:
    return FeatureContribution(
        feature_name=name,
        contribution=float(value),
        direction="TEAM_A" if value > 0 else "TEAM_B" if value < 0 else "NO_DIRECTION",
    )
