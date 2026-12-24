"""Build one chronological, series-grouped binary outcome row per match series."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import Dataset, SourceLabel
from stratx.preprocessing.features import (
    FeatureDataset,
    FeatureRow,
    InformationPhase,
    build_pre_match_features,
)

# These stable aggregates are available before the target series and do not depend on
# a time-varying player roster or a target-map/agent catalog.
MODEL_FEATURES = (
    "historical_team_series_count",
    "historical_team_win_rate",
    "recent_form_win_rate",
    "historical_attack_round_win_rate",
    "historical_defence_round_win_rate",
    "historical_economy_average_spend",
    "historical_round_wins_per_10k_credits_spent",
)


class MatchupExample(BaseModel):
    """Team-A versus team-B feature deltas and their held-out series outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    target_series_id: str
    target_cutoff: datetime
    outcome_available_at: datetime | None = None
    team_a_id: str
    team_b_id: str
    team_a_won: int | None
    feature_values: dict[str, float | None]
    historical_source_series_ids: tuple[str, ...]


def build_matchup_examples(dataset: Dataset) -> tuple[MatchupExample, ...]:
    """Pair pre-match team features, retaining one indivisible row per completed series."""
    features: FeatureDataset = build_pre_match_features(dataset)
    rows_by_target: dict[str, dict[str, FeatureRow]] = {}
    for row in features.rows:
        if row.source_label is not dataset.source_label:
            raise DataValidationError("feature and dataset source labels do not match")
        if any(phase > InformationPhase.PRE_MATCH for phase in row.availability.values()):
            raise DataValidationError("post-cutoff feature found in a pre-match training row")
        rows_by_target.setdefault(row.target_series_id, {})[row.team_id] = row

    examples: list[MatchupExample] = []
    for series in sorted(
        (
            record
            for record in dataset.series
            if record.completed and record.starts_at is not None and record.ends_at is not None
        ),
        key=lambda record: (record.starts_at, record.id),
    ):
        team_a_id, team_b_id = sorted(series.team_ids)
        team_rows = rows_by_target.get(series.id, {})
        row_a = team_rows.get(team_a_id)
        row_b = team_rows.get(team_b_id)
        if row_a is None or row_b is None:
            continue
        values_a = row_a.features
        values_b = row_b.features
        source_ids_a = row_a.source_series_ids
        source_ids_b = row_b.source_series_ids
        if series.id in source_ids_a or series.id in source_ids_b:
            raise DataValidationError("target series appears in its own predictive feature lineage")
        historical_ids = tuple(sorted(set(source_ids_a) | set(source_ids_b)))
        delta_features: dict[str, float | None] = {}
        for name in MODEL_FEATURES:
            value_a = values_a.get(name)
            value_b = values_b.get(name)
            delta_features[name] = (
                float(value_a) - float(value_b)
                if isinstance(value_a, (int, float)) and isinstance(value_b, (int, float))
                else None
            )
        assert series.starts_at is not None
        assert series.winner_team_id is not None
        examples.append(
            MatchupExample(
                source_label=dataset.source_label,
                target_series_id=series.id,
                target_cutoff=series.starts_at,
                outcome_available_at=series.ends_at,
                team_a_id=team_a_id,
                team_b_id=team_b_id,
                team_a_won=int(series.winner_team_id == team_a_id),
                feature_values=delta_features,
                historical_source_series_ids=historical_ids,
            )
        )
    return tuple(examples)


def build_matchup_features_for_series(dataset: Dataset, series_id: str) -> MatchupExample:
    """Build outcome-free pre-match features for a known or scheduled series."""
    series = next((record for record in dataset.series if record.id == series_id), None)
    if series is None or series.starts_at is None:
        raise DataValidationError("target series is unknown or has no pre-match start time")
    features = build_pre_match_features(dataset)
    rows = {row.team_id: row for row in features.rows if row.target_series_id == series_id}
    team_a_id, team_b_id = sorted(series.team_ids)
    if team_a_id not in rows or team_b_id not in rows:
        raise DataValidationError("target series does not have both pre-match team feature rows")
    row_a, row_b = rows[team_a_id], rows[team_b_id]
    if series_id in row_a.source_series_ids or series_id in row_b.source_series_ids:
        raise DataValidationError("target series appears in its own predictive feature lineage")
    deltas: dict[str, float | None] = {}
    for name in MODEL_FEATURES:
        value_a, value_b = row_a.features.get(name), row_b.features.get(name)
        deltas[name] = (
            float(value_a) - float(value_b)
            if isinstance(value_a, (int, float)) and isinstance(value_b, (int, float))
            else None
        )
    return MatchupExample(
        source_label=dataset.source_label,
        target_series_id=series.id,
        target_cutoff=series.starts_at,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        team_a_won=None,
        feature_values=deltas,
        historical_source_series_ids=tuple(
            sorted(set(row_a.source_series_ids) | set(row_b.source_series_ids))
        ),
    )
