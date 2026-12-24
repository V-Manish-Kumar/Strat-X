"""Typed evidence, tactical pattern, scouting, and recommendation responses."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from stratx.analytics.engine import PlayerSummary
from stratx.domain.models import SourceLabel


class EvidenceMetric(BaseModel):
    """A descriptive value preserving its numerator, denominator, and sample count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: float | None
    numerator: float | None
    denominator: float | None
    formula: str
    sample_count: int
    unavailable_reason: str | None = None


class EvidenceReference(BaseModel):
    """Source identifiers that let a coach trace a summary to underlying records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str | None = None
    series_ids: tuple[str, ...] = ()
    match_ids: tuple[str, ...] = ()
    round_ids: tuple[str, ...] = ()


class TeamMapPerformance(BaseModel):
    """One team's historical map results and sides, with sample-size denominators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    team_id: str
    map_id: str
    map_name: str
    completed_maps: int
    map_win_rate: EvidenceMetric
    attack_round_win_rate: EvidenceMetric
    defence_round_win_rate: EvidenceMetric
    agent_present_map_win_rates: dict[str, EvidenceMetric]


class MapIntelligence(BaseModel):
    """Map-level descriptive results; rates are not estimated matchup probabilities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    map_id: str
    map_name: str
    teams: tuple[TeamMapPerformance, ...]
    evidence: EvidenceReference
    limitations: tuple[str, ...]


class MapMatchupComparison(BaseModel):
    """Historical map-rate contrast with a sample sufficiency marker, not a forecast."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    map_id: str
    map_name: str
    team_a: TeamMapPerformance
    team_b: TeamMapPerformance
    historical_rate_difference: EvidenceMetric
    comparison_status: Literal["INSUFFICIENT_EVIDENCE", "DESCRIPTIVE_COMPARISON"]
    evidence: EvidenceReference
    limitations: tuple[str, ...]


class PlayerSlice(BaseModel):
    """Player record grouped by map or selected agent, not a skill rating."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: str
    appearance_count: int
    kills: int | None
    deaths: int | None
    assists: int | None
    kill_death_ratio: EvidenceMetric
    average_damage_per_round: EvidenceMetric


class PlayerTrendPoint(BaseModel):
    """One completed, timestamped match's observed player performance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: str
    completed_at: datetime
    performance: PlayerSlice


class PlayerIntelligence(BaseModel):
    """Player summary with sample-size-aware slices and an explicit no-rating notice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    summary: PlayerSummary
    map_slices: tuple[PlayerSlice, ...]
    agent_slices: tuple[PlayerSlice, ...]
    recent_form: PlayerSlice
    historical_trend: tuple[PlayerTrendPoint, ...]
    kill_death_consistency_stddev: float | None
    consistency_sample_count: int
    evidence: EvidenceReference
    limitations: tuple[str, ...]


class TeamIntelligence(BaseModel):
    """Historical team overview, map/side metrics, player leaders, and agent selections."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    team_id: str
    team_name: str
    completed_series: int
    series_win_rate: EvidenceMetric
    recent_series_win_rate: EvidenceMetric
    attack_round_win_rate: EvidenceMetric
    defence_round_win_rate: EvidenceMetric
    economy_efficiency: EvidenceMetric
    agent_pick_rates: dict[str, EvidenceMetric]
    map_performance: tuple[TeamMapPerformance, ...]
    strongest_map_ids: tuple[str, ...]
    weakest_map_ids: tuple[str, ...]
    key_players_by_total_kills: tuple[tuple[str, int], ...]
    evidence: EvidenceReference
    limitations: tuple[str, ...]


class TacticalPattern(BaseModel):
    """A bounded rule finding with supporting values and source references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_id: str
    team_id: str
    description: str
    supporting_metrics: tuple[EvidenceMetric, ...]
    sample_size: int
    evidence_strength: Literal["INSUFFICIENT", "LIMITED", "MODERATE"]
    evidence: EvidenceReference
    limitations: tuple[str, ...]
    suggested_investigation: str


class CoachingRecommendation(BaseModel):
    """A human-review prompt linked to one detected pattern and its evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recommendation_id: str
    team_id: str
    priority: Literal["REVIEW", "PRACTICE_REVIEW"]
    category: str
    explanation: str
    suggested_action: str
    expected_area_of_improvement: str
    supporting_evidence: tuple[EvidenceMetric, ...]
    evidence: EvidenceReference
    limitations: tuple[str, ...]


class ScoutingReport(BaseModel):
    """Reproducible opponent summary grounded in computed, labelled analytics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    team: TeamIntelligence
    detected_patterns: tuple[TacticalPattern, ...]
    recommendations: tuple[CoachingRecommendation, ...]
    evidence: EvidenceReference
    limitations: tuple[str, ...]
