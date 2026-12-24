"""Typed Phase 5 contracts for full-corpus Operator profiling, economy & vulnerabilities."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.domain.models import SourceLabel
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.models import CapabilitySupportStatus, VisualizationDataset


class OperatorCapabilityItem(BaseModel):
    """Explicit verification status for one Phase 5 Operator telemetry capability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    capability: str
    status: CapabilitySupportStatus
    observed_count: int = Field(ge=0)
    population_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    semantics_note: str
    limitation: str


class OperatorDataCapabilityMatrix(BaseModel):
    """Complete Task 1 verification audit of Operator/weapon capabilities in DuckDB."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    capabilities: tuple[OperatorCapabilityItem, ...]
    limitations: tuple[str, ...]


class OperatorPlayerSummary(BaseModel):
    """One player's deduplicated Operator observation counts and recurring classification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    player_id: str
    player_name: str
    team_ids: tuple[str, ...]
    user_classification: Literal["RECURRING_OPERATOR_USER", "OCCASIONAL_OPERATOR_USER"]
    classification_rule: str
    series_played: int = Field(ge=0)
    eligible_rounds: int = Field(ge=0)
    possession_rounds: int = Field(ge=0)
    possession_rate: float | None = None
    action_rounds: int = Field(ge=0)
    damage_events: int = Field(ge=0)
    damage_total: float = Field(ge=0.0)
    kills: int = Field(ge=0)
    kills_per_possession_round: float | None = None
    opening_kills: int = Field(ge=0)
    multi_kill_rounds_2plus: int = Field(ge=0)
    round_win_rate_when_possessing: float | None = None
    overall_kills: int = Field(ge=0)
    operator_share_of_kills: float | None = None


class CorpusOperatorProfile(BaseModel):
    """Detailed team or player Operator profile over verified weapon_observations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    weapon_id: str = "operator"
    metadata_source: str
    metadata_version: str
    eligible_series_count: int = Field(ge=0)
    eligible_game_count: int = Field(ge=0)
    eligible_round_count: int = Field(ge=0)
    purchase_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    equip_count: int = Field(ge=0)
    firing_count: int = Field(ge=0)
    damage_event_count: int = Field(ge=0)
    damage_total: float = Field(ge=0.0)
    kill_count: int = Field(ge=0)
    death_while_possessing_count: int = Field(ge=0)
    rounds_with_confirmed_possession: int = Field(ge=0)
    rounds_with_confirmed_action: int = Field(ge=0)
    multi_kill_rounds_2plus: int = Field(ge=0)
    kills_by_map: dict[str, int]
    kills_by_side: dict[str, int]
    kills_by_round_phase: dict[str, int]
    possession_round_win_rate: float | None = None
    possession_wilson_95_ci: tuple[float, float] | None = None
    chronological_trend: dict[str, Any] = Field(default_factory=dict)
    player_leaders: tuple[OperatorPlayerSummary, ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusOperatorOpeningAnalysis(BaseModel):
    """Earliest recorded round kills & carrier first deaths involving the Operator."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    eligible_rounds_with_kill: int = Field(ge=0)
    operator_first_kills: int = Field(ge=0)
    share_of_opening_kills: float | None = None
    operator_fk_round_wins: int = Field(ge=0)
    operator_fk_conversion_rate: float | None = None
    operator_fk_wilson_95_ci: tuple[float, float] | None = None
    median_time_to_op_first_kill_s: float | None = None
    operator_carrier_first_deaths: int = Field(ge=0)
    operator_carrier_fd_recoveries: int = Field(ge=0)
    operator_carrier_fd_recovery_rate: float | None = None
    by_side: dict[str, dict[str, Any]]
    by_map: tuple[dict[str, Any], ...]
    engagement_distance_status: str
    line_of_sight_status: str
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class OperatorHeatmapCell(BaseModel):
    """One freeze-time Operator possession grid cell in cm coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_x: int
    bin_y: int
    center_cm_x: float
    center_cm_y: float
    observation_count: int = Field(ge=1)
    fraction: float = Field(ge=0.0, le=1.0)


class CorpusOperatorHeatmap(BaseModel):
    """Map-isolated freeze-time possession density grid (never continuous/kill movement)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    layer: Literal["freeze_time_possession"]
    map_id: str
    grid_size: int
    coordinate_system_id: str = "val_game_units_z_up_cm"
    bounds_cm: dict[str, float]
    total_observations: int = Field(ge=0)
    in_bounds_observations: int = Field(ge=0)
    out_of_bounds_excluded: int = Field(ge=0)
    cells: tuple[OperatorHeatmapCell, ...]
    unavailable_layers: dict[str, str]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class OperatorSetupTransition(BaseModel):
    """Consecutive-round freeze-end setup coordinate shift (NOT in-round movement)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_cell: tuple[int, int]
    to_cell: tuple[int, int]
    from_center_cm: tuple[float, float]
    to_center_cm: tuple[float, float]
    side: str
    occurrences: int = Field(ge=1)
    mean_displacement_cm: float = Field(ge=0.0)


class CorpusOperatorRepositioningAnalysis(BaseModel):
    """Explicitly gates missing in-round cadence while summarizing freeze-end setup shifts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    within_round_repositioning_status: Literal["INSUFFICIENT_POSITION_CADENCE_IN_STL"] = (
        "INSUFFICIENT_POSITION_CADENCE_IN_STL"
    )
    possession_observations_count: int = Field(ge=0)
    unique_player_round_count: int = Field(ge=0)
    consecutive_round_pairs_observed: int = Field(ge=0)
    setup_region_shift_count: int = Field(ge=0)
    setup_shift_rate: float | None = None
    top_setup_transitions: tuple[OperatorSetupTransition, ...]
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusOperatorEconomyAnalysis(BaseModel):
    """Freeze-time economy context, retention & investment on Operator possession rounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    possession_rounds: int = Field(ge=0)
    eligible_rounds: int = Field(ge=0)
    mean_team_loadout_with_operator: float | None = None
    mean_team_loadout_without_operator: float | None = None
    by_economy_tier: dict[str, dict[str, Any]]
    retention_after_round_win_count: int = Field(ge=0)
    retention_after_round_win_opportunities: int = Field(ge=0)
    retention_after_round_win_rate: float | None = None
    operator_after_round_loss_count: int = Field(ge=0)
    operator_after_round_loss_opportunities: int = Field(ge=0)
    operator_after_round_loss_rate: float | None = None
    operator_round_win_rate: float | None = None
    reference_unit_cost_credits: int = 4700
    evidence_series_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class OperatorPatternFinding(BaseModel):
    """Deterministic Operator behavioral tendency vs explicit corpus baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_id: str
    description: str
    metric_name: str
    observed_value: float
    baseline_value: float
    effect_size_h: float
    sample_size: int = Field(ge=0)
    independent_series_count: int = Field(ge=0)
    clustered_p_value: float | None = None
    adjusted_q_value: float | None = None
    design_effect: float | None = None
    wilson_95_ci: tuple[float, float] | None = None
    evidence_series_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class OperatorVulnerabilityFinding(BaseModel):
    """Rule-based historical Operator vulnerability screen (cluster-FDR qualified)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vulnerability_id: str
    metric_name: str
    classification: Literal[
        "SUPPORTED_OBSERVATION",
        "POTENTIAL_VULNERABILITY",
        "INSUFFICIENT_EVIDENCE",
        "NOT_ASSESSABLE",
    ]
    observed_value: float | None = None
    baseline_value: float | None = None
    effect_size_h: float | None = None
    sample_size: int = Field(ge=0)
    independent_series_count: int = Field(ge=0)
    clustered_p_value: float | None = None
    adjusted_q_value: float | None = None
    design_effect: float | None = None
    rationale: str
    evidence_series_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class CorpusOperatorComparison(BaseModel):
    """Side-by-side Operator comparison preserving separate contexts and warnings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    player_a_id: str
    player_b_id: str
    profile_a: CorpusOperatorProfile
    profile_b: CorpusOperatorProfile
    openings_a: CorpusOperatorOpeningAnalysis
    openings_b: CorpusOperatorOpeningAnalysis
    deltas: dict[str, float | None]
    comparable: bool
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]


class CorpusOperatorReport(BaseModel):
    """Complete 14-section deterministic Phase 5 Operator Profiling report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    generated_at: str
    effective_filters: TacticalFilters
    overview: dict[str, Any]
    dataset_coverage: dict[str, Any]
    profile: CorpusOperatorProfile
    purchase_and_possession_note: str
    engagements_summary: dict[str, Any]
    openings: CorpusOperatorOpeningAnalysis
    positioning_heatmap: CorpusOperatorHeatmap | None = None
    repositioning: CorpusOperatorRepositioningAnalysis
    economy: CorpusOperatorEconomyAnalysis
    patterns: tuple[OperatorPatternFinding, ...]
    vulnerabilities: tuple[OperatorVulnerabilityFinding, ...]
    visualization_datasets: tuple[VisualizationDataset, ...]
    chart_paths: tuple[str, ...] = ()
    evidence_series_ids: tuple[str, ...]
    statistical_limitations: tuple[str, ...]
    unsupported_capabilities: tuple[dict[str, str], ...]
