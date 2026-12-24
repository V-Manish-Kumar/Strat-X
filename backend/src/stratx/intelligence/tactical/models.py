"""Typed filters, metrics, and evidence envelopes for tactical analysis."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratx.domain.models import Side, SourceLabel


class TacticalFilters(BaseModel):
    """Unified tactical filter contract across internal JSON and full-corpus DuckDB/PG."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    team_id: str | None = None
    opponent_id: str | None = None
    player_id: str | None = None
    tournament_id: str | None = None
    series_id: str | None = None
    map_id: str | None = None
    season: int | None = Field(default=None, ge=2020, le=2035)
    patch: str | None = None
    starts_after: datetime | None = None
    starts_before: datetime | None = None
    ends_before: datetime | None = None
    last_series: int | None = Field(default=None, ge=1)
    side: Side | None = None
    round_winner_team_id: str | None = None
    round_type: Literal["ALL", "PISTOL", "REGULATION", "OVERTIME"] = "ALL"
    economy_spend_min: int | None = Field(default=None, ge=0)
    economy_spend_max: int | None = Field(default=None, ge=0)
    economy_category: Literal["PISTOL", "ECO", "FORCE_HALF", "FULL_BUY"] | None = None
    agent_ids: tuple[str, ...] = ()
    quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE"

    @model_validator(mode="after")
    def validate_filter_ranges(self) -> TacticalFilters:
        for value in (self.starts_after, self.starts_before, self.ends_before):
            if value is not None and value.utcoffset() is None:
                raise ValueError("date filters must include a timezone")
        if (
            self.starts_after is not None
            and self.starts_before is not None
            and self.starts_after > self.starts_before
        ):
            raise ValueError("starts_after must not be later than starts_before")
        if (
            self.starts_after is not None
            and self.ends_before is not None
            and self.starts_after >= self.ends_before
        ):
            raise ValueError("starts_after must be strictly earlier than ends_before")
        if (
            self.economy_spend_min is not None
            and self.economy_spend_max is not None
            and self.economy_spend_min > self.economy_spend_max
        ):
            raise ValueError("economy_spend_min must not exceed economy_spend_max")
        if len(self.agent_ids) != len(set(self.agent_ids)):
            raise ValueError("agent_ids must not contain duplicates")
        return self


class TacticalEvidence(BaseModel):
    """Bounded source-record references behind a calculated tactical metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    series_ids: tuple[str, ...] = ()
    match_ids: tuple[str, ...] = ()
    round_ids: tuple[str, ...] = ()
    event_ids: tuple[str, ...] = ()
    truncated: bool = False


class TacticalMetric(BaseModel):
    """A deterministic metric with denominator, interval, coverage, and evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: float | None
    numerator: float | None
    denominator: float | None
    formula: str
    sample_count: int = Field(ge=0)
    eligible_count: int = Field(ge=0)
    observation_coverage: float | None = Field(default=None, ge=0, le=1)
    wilson_95_interval: tuple[float, float] | None = None
    reliability: Literal["INSUFFICIENT_EVIDENCE", "DESCRIPTIVE_ONLY"]
    evidence: TacticalEvidence
    filters: TacticalFilters
    limitations: tuple[str, ...] = ()


class TacticalCapability(BaseModel):
    """Explicit status for a tactical capability against the internal contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    capability: str
    status: Literal[
        "SUPPORTED_INTERNAL_CONTRACT",
        "PARTIALLY_SUPPORTED_INTERNAL_CONTRACT",
        "BLOCKED_MISSING_DATA",
        "UNSUPPORTED_INTERNAL_CONTRACT",
    ]
    required_evidence: str
    limitation: str


class TacticalProfile(BaseModel):
    """Team summary whose values are always traceable to one labelled dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    team_id: str
    team_name: str
    filters: TacticalFilters
    completed_series_count: int
    completed_game_count: int
    included_round_count: int
    metrics: tuple[TacticalMetric, ...]
    capabilities: tuple[TacticalCapability, ...]
    limitations: tuple[str, ...]


class TimelineEvent(BaseModel):
    """One observed round boundary or recorded combat event; no interpolation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str | None = None
    kind: str
    occurred_at: datetime
    relative_seconds: float
    sequence: int
    actor_player_id: str | None = None
    target_player_id: str | None = None
    event_type: str | None = None


class RoundTimeline(BaseModel):
    """Available source events for one round, explicitly not a gameplay replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    series_id: str
    match_id: str
    round_id: str
    round_number: int
    winner_team_id: str
    events: tuple[TimelineEvent, ...]
    evidence: TacticalEvidence
    limitations: tuple[str, ...]


class TacticalComparison(BaseModel):
    """Side-by-side descriptive profiles using identical query filters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    team_a: TacticalProfile
    team_b: TacticalProfile
    comparable: bool
    limitations: tuple[str, ...]


class TacticalScoutingReport(BaseModel):
    """Deterministic report sections; unsupported areas remain explicit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    profile: TacticalProfile
    patterns: tuple[dict[str, object], ...]
    limitations: tuple[str, ...]


class EconomyThresholdConfig(BaseModel):
    """Configurable buy-tier thresholds applied strictly to freeze-time loadoutValue."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    eco_max_loadout: int = Field(default=7_500, ge=0)
    full_buy_min_loadout: int = Field(default=20_000, ge=1_000)
    advantage_delta: int = Field(default=6_000, ge=500)


class PhaseThresholdConfig(BaseModel):
    """Configurable analytical phase and trade-window timing conventions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    early_max_seconds: float = Field(default=30.0, gt=0)
    mid_max_seconds: float = Field(default=70.0, gt=0)
    trade_window_seconds: float = Field(default=5.0, gt=0, le=15.0)


class CorpusMetric(BaseModel):
    """Full-corpus statistical metric with clustered uncertainty, baseline, and evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: float | None
    numerator: float | None = None
    denominator: float | None = None
    formula: str
    sample_size: int = Field(ge=0)
    independent_series_count: int = Field(ge=0)
    wilson_95_interval: tuple[float, float] | None = None
    clustered_bootstrap_95_interval: tuple[float, float] | None = None
    baseline_value: float | None = None
    effect_size_h: float | None = None
    reliability: Literal["INSUFFICIENT_EVIDENCE", "DESCRIPTIVE_ONLY", "SUPPORTED"]
    evidence_series_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class CorpusMapBreakdown(BaseModel):
    """Per-map performance summary distinguishing participation from map picks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    map_id: str
    games_played: int
    games_won: int
    game_win_rate: float | None
    rounds_played: int
    rounds_won: int
    attack_rounds: int
    attack_wins: int
    attack_win_rate: float | None
    defence_rounds: int
    defence_wins: int
    defence_win_rate: float | None
    patches: tuple[str, ...] = ()


class CorpusCompositionSummary(BaseModel):
    """Observed five-player team agent composition results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    composition_key: str
    games_played: int
    games_won: int
    game_win_rate: float | None
    patches: tuple[str, ...] = ()


class CorpusOpponentSummary(BaseModel):
    """Opponent-specific historical matchup summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    opponent_team_id: str
    opponent_name: str
    series_played: int
    series_won: int
    series_win_rate: float | None
    games_played: int
    games_won: int


class CorpusTeamOverview(BaseModel):
    """Comprehensive opponent profile backed by Parquet/DuckDB + optional PostgreSQL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    team_id: str
    team_name: str
    effective_filters: TacticalFilters
    series_played: int
    series_won: int
    games_played: int
    games_won: int
    rounds_played: int
    rounds_won: int
    tournaments: tuple[str, ...]
    patches: tuple[str, ...]
    metrics: tuple[CorpusMetric, ...]
    map_breakdown: tuple[CorpusMapBreakdown, ...]
    top_compositions: tuple[CorpusCompositionSummary, ...]
    opponent_breakdown: tuple[CorpusOpponentSummary, ...]
    recent_series: tuple[dict[str, object], ...]
    quality_coverage: dict[str, object]
    pass_only_round_win_rate: float | None
    query_telemetry: tuple[dict[str, object], ...]
    limitations: tuple[str, ...]


class PlayerHistoricalStint(BaseModel):
    """Verified historical team stint from per-game rosters (`not latest_team_id`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    team_id: str
    team_name: str
    series_count: int
    games_count: int
    first_seen: str | None = None
    last_seen: str | None = None


class CorpusPlayerProfile(BaseModel):
    """Full-corpus player tactical statistics using per-match historical attribution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    player_id: str
    player_name: str
    effective_filters: TacticalFilters
    historical_stints: tuple[PlayerHistoricalStint, ...]
    series_played: int
    games_played: int
    rounds_played: int
    kills: int
    deaths: int
    assists: int
    kd_ratio: float | None
    damage: float
    damage_per_round: float | None
    opening_kills: int
    opening_deaths: int
    opening_duel_win_rate: float | None
    trade_kills: int
    trade_deaths: int
    trade_window_seconds: float
    attack_round_win_rate: float | None
    defence_round_win_rate: float | None
    pistol_rounds: int
    pistol_kills: int
    pistol_deaths: int
    pistol_kd: float | None
    operator_kills: int
    operator_damage: float
    operator_possessions: int
    total_ability_casts: int
    casts_per_round: float | None
    top_agents: tuple[dict[str, object], ...]
    top_maps: tuple[dict[str, object], ...]
    top_confirmed_weapons: tuple[dict[str, object], ...]
    recent_games: tuple[dict[str, object], ...]
    limitations: tuple[str, ...]


class EconomyTierSummary(BaseModel):
    """Observed freeze-time loadout/money and win-rate statistics per derived tier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: str
    rounds_count: int
    wins: int
    win_rate: float | None
    wilson_95_interval: tuple[float, float] | None = None
    mean_loadout_value: float | None = None
    mean_remaining_money: float | None = None
    mean_available_before: float | None = None


class CorpusEconomyAnalysis(BaseModel):
    """Freeze-time economy analytics distinguishing observed values from buy-tier heuristics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    thresholds: EconomyThresholdConfig
    total_scoped_rounds: int
    observed_economy_rounds: int
    missing_economy_rounds: int
    economy_coverage_fraction: float | None
    tiers: tuple[EconomyTierSummary, ...]
    matchup_contexts: tuple[EconomyTierSummary, ...]
    limitations: tuple[str, ...]


class CorpusPostPlantAndPhaseAnalysis(BaseModel):
    """Observed spike-plant conversion, post-plant defence outcomes, and phase timing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    thresholds: PhaseThresholdConfig
    attack_rounds: int
    attack_planted_rounds: int
    attack_plant_rate: float | None
    attack_post_plant_wins: int
    attack_post_plant_win_rate: float | None
    defence_rounds: int
    defence_opponent_planted_rounds: int
    defence_post_plant_wins: int
    defence_post_plant_defuses: int
    defence_post_plant_eliminations: int
    defence_post_plant_win_rate: float | None
    mean_time_to_plant_seconds: float | None
    mean_post_plant_duration_seconds: float | None
    mean_time_to_first_kill_seconds: float | None
    combat_kills_by_phase: dict[str, int]
    limitations: tuple[str, ...]


class SpatialGridCell(BaseModel):
    """One bounded coordinate-space density bin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_x: int
    bin_y: int
    x_min_cm: float
    x_max_cm: float
    y_min_cm: float
    y_max_cm: float
    count: int
    normalized_density: float


class CorpusSpatialDensity(BaseModel):
    """Coordinate-space density grid without unauthorized map assets or landing claims."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    layer: Literal["cast_origin", "weapon_possession"]
    map_id: str
    grid_size: int
    total_observations: int
    in_bounds_observations: int
    out_of_bounds_excluded: int
    low_rate_1hz_count: int
    supplement_only_count: int
    bounds_cm: dict[str, float]
    cells: tuple[SpatialGridCell, ...]
    unavailable_layers: dict[str, str]
    limitations: tuple[str, ...]


class CorpusPatternFinding(BaseModel):
    """Detected recurring statistical tendency against explicit historical baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_id: str
    title: str
    metric_name: str
    observed_value: float
    baseline_value: float
    effect_size_h: float
    sample_size: int
    independent_series_count: int
    wilson_95_interval: tuple[float, float] | None
    clustered_bootstrap_95_interval: tuple[float, float] | None
    p_value: float | None
    adjusted_p_value: float | None
    effective_filters: TacticalFilters
    evidence_series_ids: tuple[str, ...]
    quality_summary: dict[str, object]
    limitations: tuple[str, ...]


class CorpusWeaknessFinding(BaseModel):
    """Transparent FDR-controlled tactical vulnerability screening finding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weakness_id: str
    metric_name: str
    classification: Literal[
        "SUPPORTED_OBSERVATION",
        "POTENTIAL_VULNERABILITY",
        "INSUFFICIENT_EVIDENCE",
        "NOT_ASSESSABLE",
    ]
    observed_value: float | None
    baseline_value: float | None
    baseline_label: str
    effect_size_h: float | None
    sample_size: int
    independent_series_count: int
    wilson_95_interval: tuple[float, float] | None = None
    clustered_bootstrap_95_interval: tuple[float, float] | None = None
    p_value: float | None = None
    adjusted_p_value: float | None = None
    evidence_series_ids: tuple[str, ...] = ()
    rationale: str
    limitations: tuple[str, ...] = ()


class CorpusTeamComparison(BaseModel):
    """Matched-filter side-by-side comparison across two teams in DuckDB/Parquet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    team_a: CorpusTeamOverview
    team_b: CorpusTeamOverview
    comparable: bool
    coverage_warnings: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusScoutingReport(BaseModel):
    """Full-corpus evidence-grounded team scouting report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    generated_at: str
    executive_summary: str
    team_overview: CorpusTeamOverview
    player_profiles: tuple[CorpusPlayerProfile, ...]
    economy_analysis: CorpusEconomyAnalysis
    post_plant_analysis: CorpusPostPlantAndPhaseAnalysis
    spatial_summary: CorpusSpatialDensity | None
    patterns: tuple[CorpusPatternFinding, ...]
    weaknesses: tuple[CorpusWeaknessFinding, ...]
    unavailable_capabilities: tuple[dict[str, str], ...]
    chart_paths: tuple[str, ...] = ()
    predictive_intelligence: dict[str, object] | None = None
    limitations: tuple[str, ...] = ()
