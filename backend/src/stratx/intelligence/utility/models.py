"""Typed Phase 5 contracts for full-corpus utility analytics, timing, heatmaps & reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.domain.models import SourceLabel
from stratx.intelligence.tactical.models import TacticalFilters

CapabilitySupportStatus = Literal[
    "FULLY_SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "UNSUPPORTED",
    "REQUIRES_ADDITIONAL_DATA",
    "REQUIRES_EXTERNAL_VERIFIED_METADATA",
    "NOT_YET_VERIFIED",
]


class UtilityCapabilityItem(BaseModel):
    """Explicit verification status for one Phase 5 utility telemetry capability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    capability: str
    status: CapabilitySupportStatus
    observed_count: int = Field(ge=0)
    population_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    semantics_note: str
    limitation: str


class UtilityDataCapabilityMatrix(BaseModel):
    """Complete Task 1 verification audit of utility capabilities on the active store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    capabilities: tuple[UtilityCapabilityItem, ...]
    limitations: tuple[str, ...]


class UtilityTimingStats(BaseModel):
    """Exact non-fabricated timing quantiles and 10-second histogram bins."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamped_casts: int = Field(ge=0)
    missing_or_negative_offset_casts: int = Field(ge=0)
    mean_seconds_from_round_start: float | None = None
    median_seconds_from_round_start: float | None = None
    p25_seconds_from_round_start: float | None = None
    p75_seconds_from_round_start: float | None = None
    iqr_seconds: float | None = None
    median_inter_cast_seconds: float | None = None
    median_seconds_before_first_kill: float | None = None
    median_seconds_before_spike_plant: float | None = None
    histogram_10s_bins: tuple[dict[str, Any], ...] = ()


class AbilityUsageRow(BaseModel):
    """Aggregated usage statistics for one `(agent_id, ability_id)` entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str
    agent_name: str
    agent_role: str
    ability_id: str
    ability_name: str
    categories: tuple[str, ...]
    is_known: bool
    cast_count: int = Field(ge=0)
    rounds_with_cast: int = Field(ge=0)
    casts_per_eligible_round: float | None = None
    distinct_players: int = Field(ge=0)
    median_round_offset_s: float | None = None
    low_rate_1hz_count: int = Field(ge=0)
    grid_only_count: int = Field(ge=0)
    slot_notes: str | None = None


class PlayerUtilitySummary(BaseModel):
    """Player-level utility usage respecting historical team attribution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    player_id: str
    player_name: str
    team_ids: tuple[str, ...]
    total_casts: int = Field(ge=0)
    rounds_with_cast: int = Field(ge=0)
    eligible_rounds: int = Field(ge=0)
    casts_per_eligible_round: float | None = None
    ultimate_casts: int = Field(ge=0)
    top_abilities: tuple[dict[str, Any], ...] = ()


class CorpusUtilityUsageProfile(BaseModel):
    """Multi-level utility usage, category mix, contextual rates & timing summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    eligible_series_count: int = Field(ge=0)
    eligible_game_count: int = Field(ge=0)
    eligible_round_count: int = Field(ge=0)
    total_casts: int = Field(ge=0)
    total_charges_consumed: int = Field(ge=0)
    rounds_with_any_cast: int = Field(ge=0)
    casts_per_eligible_round: float | None = None
    low_rate_1hz_casts: int = Field(ge=0)
    out_of_bounds_casts: int = Field(ge=0)
    in_grid_casts: int = Field(ge=0)
    supplement_only_casts: int = Field(ge=0)
    timing: UtilityTimingStats
    by_category: dict[str, int]
    by_slot: dict[str, int]
    by_side: dict[str, dict[str, Any]]
    by_map: tuple[dict[str, Any], ...]
    by_round_phase: dict[str, int]
    by_economy_tier: dict[str, dict[str, Any]]
    pre_first_kill_casts: int = Field(ge=0)
    pre_plant_casts: int = Field(ge=0)
    post_plant_casts: int = Field(ge=0)
    chronological_trend: dict[str, Any] = Field(default_factory=dict)
    abilities: tuple[AbilityUsageRow, ...]
    players: tuple[PlayerUtilitySummary, ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class UtilityHeatmapCell(BaseModel):
    """One bounded activation-origin spatial grid cell in cm coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_x: int
    bin_y: int
    center_cm_x: float
    center_cm_y: float
    mean_aim_dx: float | None = None
    mean_aim_dy: float | None = None
    cast_count: int = Field(ge=1)
    fraction: float = Field(ge=0.0, le=1.0)
    low_rate_1hz_count: int = Field(ge=0)


class CorpusUtilityHeatmap(BaseModel):
    """Coordinate-space activation-origin density grid (strictly never landing density)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    layer: Literal["activation_origin"]
    map_id: str
    grid_size: int
    coordinate_system_id: str = "val_game_units_z_up_cm"
    bounds_cm: dict[str, float]
    total_casts: int = Field(ge=0)
    in_bounds_casts: int = Field(ge=0)
    out_of_bounds_excluded: int = Field(ge=0)
    low_rate_1hz_included: int = Field(ge=0)
    exclude_1hz_applied: bool
    cells: tuple[UtilityHeatmapCell, ...]
    unavailable_layers: dict[str, str]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class UtilityReferenceEntry(BaseModel):
    """Recurring historical utility activation region & timing reference (non-lineup)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_id: str
    map_id: str
    agent_id: str
    ability_id: str
    ability_name: str
    categories: tuple[str, ...]
    side: str
    round_phase: str
    time_bucket_s: str
    mean_origin_cm: tuple[float, float, float]
    mean_aim_direction: tuple[float, float, float] | None = None
    median_round_offset_s: float | None = None
    observation_count: int = Field(ge=1)
    distinct_series_count: int = Field(ge=1)
    distinct_round_count: int = Field(ge=1)
    low_rate_1hz_fraction: float = Field(ge=0.0, le=1.0)
    classification: Literal["OBSERVED_ACTIVATION_REFERENCE_NOT_EXACT_LINEUP"] = (
        "OBSERVED_ACTIVATION_REFERENCE_NOT_EXACT_LINEUP"
    )
    top_team_ids: tuple[str, ...] = ()
    evidence_series_ids: tuple[str, ...] = ()
    evidence_round_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class UtilityReferenceLibrary(BaseModel):
    """Searchable deterministic library of recurring historical cast-origin references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    spatial_tolerance_cm: float
    temporal_bucket_seconds: float
    min_observations: int
    entries: tuple[UtilityReferenceEntry, ...]
    limitations: tuple[str, ...]


class UtilitySequenceFinding(BaseModel):
    """Ordered ability activation pair (same-player vs multi-player coordination candidate)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_agent_id: str
    first_ability_id: str
    second_agent_id: str
    second_ability_id: str
    classification: Literal["OBSERVED_COORDINATION_CANDIDATE", "TEMPORAL_ASSOCIATION"]
    window_seconds: float
    occurrences: int = Field(ge=1)
    rounds_with_sequence: int = Field(ge=1)
    eligible_round_count: int = Field(ge=0)
    frequency_per_eligible_round: float | None = None
    distinct_player_pairs: int = Field(ge=0)
    median_gap_seconds: float | None = None
    mean_origin_distance_cm: float | None = None
    pre_first_kill_occurrences: int = Field(ge=0)
    post_plant_occurrences: int = Field(ge=0)
    round_win_rate_with_sequence: float | None = None
    evidence_series_ids: tuple[str, ...] = ()
    evidence_round_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class DirectAbilityDamageRow(BaseModel):
    """Verified direct damage and eliminations attributed via `weapon_observations`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ability_weapon_id: str
    agent_id: str | None = None
    ability_name: str | None = None
    damage_events: int = Field(ge=0)
    total_damage: float = Field(ge=0.0)
    confirmed_kills: int = Field(ge=0)


class UtilityOutcomeAssociationRow(BaseModel):
    """Non-causal round outcome association comparing utility-pattern vs baseline rounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_label: str
    ability_category: str | None = None
    side: str
    rounds_with_pattern: int = Field(ge=0)
    round_win_rate_with: float | None = None
    rounds_without_pattern: int = Field(ge=0)
    round_win_rate_without: float | None = None
    opening_kill_rate_with: float | None = None
    plant_rate_with: float | None = None
    post_plant_win_rate_with: float | None = None
    effect_size_h: float | None = None
    clustered_p_value: float | None = None
    adjusted_q_value: float | None = None
    design_effect: float | None = None
    independent_series_count: int = Field(ge=0)
    wilson_95_interval: tuple[float, float] | None = None
    limitations: tuple[str, ...] = ()


class CorpusUtilityOutcomeAnalysis(BaseModel):
    """Separates direct `AGENT_ABILITY` damage/kills from round outcome correlations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    direct_ability_damage: tuple[DirectAbilityDamageRow, ...]
    pattern_associations: tuple[UtilityOutcomeAssociationRow, ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class OpponentUtilityTendencySummary(BaseModel):
    """Statistically screened utility concentrations vs global corpus baselines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    team_id: str
    team_name: str
    shannon_entropy_bits: float | None = None
    normalized_diversity: float | None = None
    top_agents: tuple[dict[str, Any], ...]
    top_abilities: tuple[AbilityUsageRow, ...]
    timing: UtilityTimingStats
    top_references: tuple[UtilityReferenceEntry, ...]
    top_coordination_candidates: tuple[UtilitySequenceFinding, ...]
    chronological_shift: dict[str, Any]
    baseline_contrasts: tuple[dict[str, Any], ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusUtilityComparison(BaseModel):
    """Comparable denominator comparison across two teams/players/maps/periods."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    comparison_axis: str
    arm_a_label: str
    arm_b_label: str
    arm_a: CorpusUtilityUsageProfile
    arm_b: CorpusUtilityUsageProfile
    deltas: dict[str, float | None]
    comparable: bool
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class VisualizationDataset(BaseModel):
    """Reusable structured chart dataset for frontend & offline verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chart_id: str
    title: str
    chart_type: str
    metric_definition: str
    units: str
    sample_size: int = Field(ge=0)
    observation_category: str
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    data_points: tuple[dict[str, Any], ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusUtilityReport(BaseModel):
    """Complete 14-section deterministic Phase 5 Utility Intelligence report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    generated_at: str
    effective_filters: TacticalFilters
    dataset_coverage: dict[str, Any]
    agent_ability_overview: tuple[AbilityUsageRow, ...]
    usage_profile: CorpusUtilityUsageProfile
    timing_analysis: UtilityTimingStats
    activation_heatmap: CorpusUtilityHeatmap | None = None
    landing_effect_status: str
    sequences: tuple[UtilitySequenceFinding, ...]
    coordination_candidates: tuple[UtilitySequenceFinding, ...]
    outcome_analysis: CorpusUtilityOutcomeAnalysis
    reference_library: UtilityReferenceLibrary
    opponent_tendencies: OpponentUtilityTendencySummary | None = None
    visualization_datasets: tuple[VisualizationDataset, ...]
    chart_paths: tuple[str, ...] = ()
    evidence_series_ids: tuple[str, ...]
    statistical_limitations: tuple[str, ...]
    unsupported_capabilities: tuple[dict[str, str], ...]
