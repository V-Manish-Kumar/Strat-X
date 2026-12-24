"""Leakage guard and reproducible, strictly pre-match feature extraction."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
from enum import IntEnum

from pydantic import BaseModel, ConfigDict, field_serializer, field_validator, model_validator

from stratx.core.exceptions import DataValidationError
from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import Dataset, Match, Round, SourceLabel


class InformationPhase(IntEnum):
    """Coarse availability phases for leakage checks, not observed GRID fields."""

    PRE_MATCH = 0
    PRE_ROUND = 1
    IN_ROUND = 2
    POST_ROUND = 3


def validate_feature_availability(
    features: Mapping[str, InformationPhase],
    *,
    prediction_cutoff: InformationPhase,
) -> None:
    """Reject features available only after the prediction's information cutoff."""
    future = sorted(
        name for name, available_at in features.items() if available_at > prediction_cutoff
    )
    if future:
        names = ", ".join(future[:10])
        raise DataValidationError(f"Features are not available by the prediction cutoff: {names}")


class FeatureRow(BaseModel):
    """One team's pre-match feature vector with an auditable history boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    target_series_id: str
    team_id: str
    prediction_cutoff: datetime
    source_series_ids: tuple[str, ...]
    features: dict[str, float | int | None]
    availability: dict[str, InformationPhase]

    @field_validator("availability", mode="before")
    @classmethod
    def parse_availability(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        return {
            name: InformationPhase[phase] if isinstance(phase, str) else phase
            for name, phase in value.items()
        }

    @field_serializer("availability", when_used="json")
    def serialize_availability(self, value: dict[str, InformationPhase]) -> dict[str, str]:
        return {name: phase.name for name, phase in value.items()}

    @model_validator(mode="after")
    def validate_availability(self) -> FeatureRow:
        if self.prediction_cutoff.tzinfo is None or self.prediction_cutoff.utcoffset() is None:
            raise ValueError("feature prediction cutoff must be timezone-aware")
        if set(self.features) != set(self.availability):
            raise ValueError("each feature must have exactly one availability phase")
        validate_feature_availability(
            self.availability,
            prediction_cutoff=InformationPhase.PRE_MATCH,
        )
        if self.target_series_id in self.source_series_ids:
            raise ValueError("target series cannot appear in its own historical feature lineage")
        if len(set(self.source_series_ids)) != len(self.source_series_ids):
            raise ValueError("historical source series identifiers must be unique")
        return self


class PlayerFeatureRow(FeatureRow):
    """One previously observed player's strictly historical pre-match features."""

    player_id: str


class FeatureDataset(BaseModel):
    """Feature artifact with one explicit source label and schema version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "2"
    source_label: SourceLabel
    notice: str | None = None
    rows: tuple[FeatureRow, ...]
    player_rows: tuple[PlayerFeatureRow, ...] = ()

    @model_validator(mode="after")
    def validate_row_labels(self) -> FeatureDataset:
        if any(
            row.source_label is not self.source_label for row in (*self.rows, *self.player_rows)
        ):
            raise ValueError("feature dataset cannot mix source labels")
        return self


def build_pre_match_features(
    dataset: Dataset,
    *,
    recent_series_count: int = 3,
) -> FeatureDataset:
    """Build deterministic historical team/player/map/side/economy features.

    Every value comes only from completed series whose recorded end is strictly earlier
    than the target series start. Agent rates describe previous selections, not a
    prediction of the target lineup.
    """
    if recent_series_count < 1:
        raise ValueError("recent_series_count must be at least one")
    rows: list[FeatureRow] = []
    player_rows: list[PlayerFeatureRow] = []
    rounds_by_match: dict[str, list[Round]] = {}
    for round_record in dataset.rounds:
        rounds_by_match.setdefault(round_record.match_id, []).append(round_record)
    matches_by_series: dict[str, list[Match]] = {series.id: [] for series in dataset.series}
    for match in dataset.matches:
        matches_by_series[match.series_id].append(match)
    all_map_ids = sorted(map_record.id for map_record in dataset.maps)

    for target in sorted(
        (series for series in dataset.series if series.starts_at is not None),
        key=lambda series: (series.starts_at, series.id),
    ):
        assert target.starts_at is not None
        for team_id in target.team_ids:
            prior_series = sorted(
                (
                    series
                    for series in dataset.series
                    if series.id != target.id
                    and series.completed
                    and series.ends_at is not None
                    and series.ends_at < target.starts_at
                    and team_id in series.team_ids
                    and all(
                        match.completed
                        and match.ends_at is not None
                        and match.ends_at <= series.ends_at
                        for match in matches_by_series[series.id]
                    )
                ),
                key=lambda series: (series.ends_at, series.id),
            )
            prior_ids = {series.id for series in prior_series}
            prior_matches = [
                match
                for match in dataset.matches
                if match.series_id in prior_ids
                and match.completed
                and match.ends_at is not None
                and match.ends_at < target.starts_at
                and team_id in match.team_ids
            ]
            prior_match_ids = {match.id for match in prior_matches}
            prior_rounds = [
                round_record
                for match_id in prior_match_ids
                for round_record in rounds_by_match.get(match_id, [])
            ]
            won_series = sum(series.winner_team_id == team_id for series in prior_series)
            recent = prior_series[-recent_series_count:]
            recent_wins = sum(series.winner_team_id == team_id for series in recent)
            features: dict[str, float | int | None] = {
                "historical_team_series_count": len(prior_series),
                "historical_team_win_rate": _safe_ratio(won_series, len(prior_series)),
                "recent_form_win_rate": _safe_ratio(recent_wins, len(recent)),
            }

            for map_id in all_map_ids:
                map_matches = [match for match in prior_matches if match.map_id == map_id]
                map_wins = sum(match.winner_team_id == team_id for match in map_matches)
                features[f"map_win_rate:{map_id}"] = _safe_ratio(map_wins, len(map_matches))

            attack_rounds = [
                record for record in prior_rounds if record.team_sides[team_id].value == "ATTACK"
            ]
            defence_rounds = [
                record for record in prior_rounds if record.team_sides[team_id].value == "DEFENCE"
            ]
            features["historical_attack_round_win_rate"] = _safe_ratio(
                sum(record.winner_team_id == team_id for record in attack_rounds),
                len(attack_rounds),
            )
            features["historical_defence_round_win_rate"] = _safe_ratio(
                sum(record.winner_team_id == team_id for record in defence_rounds),
                len(defence_rounds),
            )

            prior_economy = [
                event
                for event in dataset.economy_events
                if event.team_id == team_id
                and event.round_id in {record.id for record in prior_rounds}
            ]
            features["historical_economy_average_spend"] = (
                sum(event.credits_spent for event in prior_economy) / len(prior_economy)
                if prior_economy
                else None
            )
            economy_round_ids = {event.round_id for event in prior_economy}
            economy_covered_rounds = [
                record for record in prior_rounds if record.id in economy_round_ids
            ]
            economy_covered_wins = sum(
                record.winner_team_id == team_id for record in economy_covered_rounds
            )
            features["historical_round_wins_per_10k_credits_spent"] = _safe_ratio(
                economy_covered_wins,
                sum(event.credits_spent for event in prior_economy),
                scale=10_000.0,
            )

            resolver = HistoricalTeamResolver(dataset)
            historical_performances = [
                performance
                for performance in dataset.player_performances
                if performance.match_id in prior_match_ids
                and resolver.resolve_team_id(
                    performance.player_id,
                    match_id=performance.match_id,
                    explicit_team_id=performance.team_id,
                )
                == team_id
            ]
            for player_id_key in sorted(
                {performance.player_id for performance in historical_performances}
            ):
                player_performances = [
                    performance
                    for performance in historical_performances
                    if performance.player_id == player_id_key
                ]
                if not player_performances:
                    continue
                player_match_ids = {performance.match_id for performance in player_performances}
                player_source_ids = tuple(
                    series.id
                    for series in prior_series
                    if any(match.id in player_match_ids for match in matches_by_series[series.id])
                )
                player_kills = _sum_if_known(row.kills for row in player_performances)
                player_deaths = _sum_if_known(row.deaths for row in player_performances)
                player_damage = _sum_if_known(row.damage for row in player_performances)
                player_features: dict[str, float | int | None] = {
                    "historical_match_count": len(player_performances),
                    "historical_kills": player_kills,
                    "historical_deaths": player_deaths,
                    "historical_assists": _sum_if_known(row.assists for row in player_performances),
                    "historical_kd_ratio": _safe_ratio(player_kills, player_deaths),
                    "historical_adr": _safe_ratio(
                        player_damage, sum(row.rounds_played for row in player_performances)
                    ),
                }
                player_rows.append(
                    PlayerFeatureRow(
                        source_label=dataset.source_label,
                        target_series_id=target.id,
                        team_id=team_id,
                        player_id=player_id_key,
                        prediction_cutoff=target.starts_at,
                        source_series_ids=player_source_ids,
                        features=player_features,
                        availability={name: InformationPhase.PRE_MATCH for name in player_features},
                    )
                )
            historical_kills = _sum_if_known(row.kills for row in historical_performances)
            historical_deaths = _sum_if_known(row.deaths for row in historical_performances)
            historical_damage = _sum_if_known(row.damage for row in historical_performances)
            historical_rounds = sum(row.rounds_played for row in historical_performances)
            features["historical_team_player_kd_ratio"] = _safe_ratio(
                historical_kills,
                historical_deaths,
            )
            features["historical_team_player_adr"] = _safe_ratio(
                historical_damage,
                historical_rounds,
            )

            agent_picks = Counter(row.agent_id for row in historical_performances)
            total_picks = sum(agent_picks.values())
            for agent in sorted(dataset.agents, key=lambda record: record.id):
                features[f"historical_agent_pick_rate:{agent.id}"] = _safe_ratio(
                    agent_picks[agent.id], total_picks
                )

            availability = {name: InformationPhase.PRE_MATCH for name in features}
            source_ids = tuple(series.id for series in prior_series)
            validate_feature_availability(
                availability,
                prediction_cutoff=InformationPhase.PRE_MATCH,
            )
            rows.append(
                FeatureRow(
                    source_label=dataset.source_label,
                    target_series_id=target.id,
                    team_id=team_id,
                    prediction_cutoff=target.starts_at,
                    source_series_ids=source_ids,
                    features=features,
                    availability=availability,
                )
            )
    if dataset.source_label is SourceLabel.SYNTHETIC:
        notice = "SYNTHETIC features only; not GRID data or evidence of predictive performance."
    elif dataset.source_label is SourceLabel.GRID_STL_OFFICIAL:
        notice = (
            "Official Cloud9 STL 2026 GRID starter dataset features; hackathon-scoped "
            "evaluation only."
        )
    else:
        notice = None
    return FeatureDataset(
        source_label=dataset.source_label,
        notice=notice,
        rows=tuple(rows),
        player_rows=tuple(player_rows),
    )


def _safe_ratio(
    numerator: float | int | None,
    denominator: float | int | None,
    *,
    scale: float = 1.0,
) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return round(float(numerator) / float(denominator) * scale, 6)


def _sum_if_known(values: Iterable[float | int | None]) -> float | int | None:
    items = tuple(values)
    if not items or any(value is None for value in items):
        return None
    return sum(value for value in items if value is not None)
