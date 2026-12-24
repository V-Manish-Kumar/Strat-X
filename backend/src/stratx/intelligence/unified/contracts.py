"""Unified Phase 4.3 Pydantic contracts for request context, evidence, scouting & decisions."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import Side, SourceLabel

AnalysisMode = Literal[
    "RETROSPECTIVE_DESCRIPTIVE",
    "HISTORICAL_AS_OF_SCOUTING",
    "PRE_SERIES",
    "PRE_MAP",
    "PRE_ROUND",
    "FREEZE_END",
]

EvidenceCategory = Literal[
    "DIRECT_OBSERVATION",
    "STATISTICALLY_DERIVED",
    "MODEL_PREDICTED",
    "HEURISTIC_INFERENCE",
    "UNSUPPORTED",
]

EvidenceSupportTier = Literal[
    "STRONGLY_SUPPORTED",
    "MODERATELY_SUPPORTED",
    "PRELIMINARY",
    "INSUFFICIENT_EVIDENCE",
    "NOT_ASSESSABLE",
]

MapPrepClassification = Literal[
    "POTENTIAL_ADVANTAGE",
    "COMPETITIVE_MATCHUP",
    "POTENTIAL_DISADVANTAGE",
    "INSUFFICIENT_EVIDENCE",
]

RecommendationCategory = Literal[
    "MAP_PREPARATION",
    "OPENING_DUEL_PREPARATION",
    "ECONOMY_PREPARATION",
    "PLAYER_FOCUSED_PREPARATION",
    "AGENT_COMPOSITION_REVIEW",
    "POST_PLANT_PREPARATION",
    "OPERATOR_AWARENESS",
    "HISTORICAL_UTILITY_PATTERN_REVIEW",
    "ADDITIONAL_SCOUTING_REQUIREMENTS",
]

ScenarioKind = Literal[
    "HISTORICAL_COMPARISON",
    "CONDITIONAL_PREDICTION",
    "HYPOTHETICAL_SCENARIO",
    "UNSUPPORTED_COUNTERFACTUAL",
]

UNSUPPORTED_INTELLIGENCE_CAPABILITIES: tuple[str, ...] = (
    "IN_ROUND",
    "SITE_PREDICTION",
    "UTILITY_LANDING_PREDICTION",
    "ROTATION_TRAJECTORIES",
    "MAP_CONTROL_RECONSTRUCTION",
    "MAP_VETO_PREFERENCES",
)


def assert_supported_intelligence_capability(name: str) -> None:
    """Fail closed on unsupported tactical/ML targets."""
    normalized = name.strip().upper()
    if normalized in UNSUPPORTED_INTELLIGENCE_CAPABILITIES:
        raise DataValidationError(
            f"Capability `{normalized}` is unsupported by verified STL/internal feeds "
            "(missing mid-round snapshots, A/B/C site IDs, projectile landings, or trajectories)."
        )


def _ensure_tz(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone (e.g. UTC)")
    return value.astimezone(UTC)


class IntelligenceRequestContext(BaseModel):
    """Standardized request context enforcing filters, source bounds & as-of cutoffs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    own_team_id: str | None = None
    opponent_team_id: str | None = None
    analysis_timestamp: datetime | None = None
    prediction_timestamp: datetime | None = None
    source: Literal["auto", "stl", "json"] = "auto"
    source_label: SourceLabel | None = None
    dataset_id: str | None = None
    tournament_id: str | None = None
    season: int | None = Field(default=None, ge=2020, le=2035)
    map_ids: tuple[str, ...] = ()
    side: Side | None = None
    player_ids: tuple[str, ...] = ()
    starts_after: datetime | None = None
    starts_before: datetime | None = None
    last_series: int | None = Field(default=None, ge=1, le=200)
    quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE"
    requested_capabilities: tuple[str, ...] = ()
    model_selection: str = "auto"
    analysis_mode: AnalysisMode = "RETROSPECTIVE_DESCRIPTIVE"
    best_of: int = Field(default=3, ge=1, le=5)

    @model_validator(mode="after")
    def validate_context(self) -> IntelligenceRequestContext:
        ts_an = _ensure_tz(self.analysis_timestamp, "analysis_timestamp")
        ts_pr = _ensure_tz(self.prediction_timestamp, "prediction_timestamp")
        sa = _ensure_tz(self.starts_after, "starts_after")
        sb = _ensure_tz(self.starts_before, "starts_before")

        for cap in self.requested_capabilities:
            assert_supported_intelligence_capability(cap)

        if sa is not None and sb is not None and sa > sb:
            raise ValueError("starts_after must not exceed starts_before")

        cutoff = ts_pr or ts_an
        if sa is not None and cutoff is not None and sa >= cutoff:
            raise ValueError("starts_after must be strictly earlier than cutoff timestamp")

        if self.own_team_id and self.opponent_team_id and self.own_team_id == self.opponent_team_id:
            raise ValueError("own_team_id and opponent_team_id must be distinct")

        if len(self.map_ids) != len(set(self.map_ids)):
            raise ValueError("map_ids must not contain duplicates")
        if len(self.player_ids) != len(set(self.player_ids)):
            raise ValueError("player_ids must not contain duplicates")
        return self

    @property
    def effective_cutoff(self) -> datetime | None:
        """Return active strict historical cutoff timestamp if specified."""
        return self.prediction_timestamp or self.analysis_timestamp


class StatisticalUncertainty(BaseModel):
    """Explicit separation of descriptive intervals, clustered tests, and FDR."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wilson_95_interval: tuple[float, float] | None = None
    clustered_bootstrap_95_interval: tuple[float, float] | None = None
    p_value: float | None = None
    adjusted_p_value_fdr: float | None = None
    design_effect: float | None = None
    clustered_series_aware: bool = False


class UnifiedFinding(BaseModel):
    """Standardized Phase 4.3 evidence contract linking every claim to verifiable records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    finding_id: str
    category: str
    statement: str
    evidence_type: EvidenceCategory
    support_tier: EvidenceSupportTier
    source_label: SourceLabel
    dataset_version: str
    metric_definition: str
    observed_value: float | str | None = None
    comparison_baseline: float | str | None = None
    sample_size: int = Field(ge=0)
    independent_series_count: int = Field(ge=0)
    effect_size: float | None = None
    statistical_uncertainty: StatisticalUncertainty | None = None
    data_quality: dict[str, Any] = Field(default_factory=dict)
    historical_cutoff: str | None = None
    evidence_references: tuple[str, ...] = ()
    model_identifier: str | None = None
    limitations: tuple[str, ...] = ()


class UncertaintyOverview(BaseModel):
    """Unified framework distinguishing statistical, predictive, quality & priority bounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    statistical_intervals_note: str
    model_probabilities_note: str
    calibration_limitations: tuple[str, ...]
    evidence_completeness_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    sample_reliability_tier: EvidenceSupportTier
    data_quality_summary: dict[str, Any]
    recommendation_priority_note: str
    support_tier_rules: dict[str, str]


class PredictionDriver(BaseModel):
    """Bounded local model factor without claiming causal tactical effect."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    label: str
    value: float | str | None = None
    contribution: float
    direction: str


class PredictiveOutlook(BaseModel):
    """Calibrated ML prediction outlook with compatibility, abstention & disclaimers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    available: bool
    context_name: str
    model_id: str | None = None
    model_family: str | None = None
    model_version: str | None = None
    source_label: SourceLabel
    team1_id: str
    team2_id: str
    team1_win_probability: float | None = None
    team2_win_probability: float | None = None
    predicted_winner_team_id: str | None = None
    abstain_recommended: bool = False
    abstain_reason: str | None = None
    feature_coverage: float | None = None
    historical_cutoff: str | None = None
    attribution_method: str | None = None
    supporting_factors: tuple[PredictionDriver, ...] = ()
    opposing_factors: tuple[PredictionDriver, ...] = ()
    missing_features: tuple[str, ...] = ()
    calibration_summary: dict[str, Any] = Field(default_factory=dict)
    unavailable_reason: str | None = None
    limitations: tuple[str, ...] = ()


class UnifiedTeamProfile(BaseModel):
    """Comprehensive team intelligence profile merging tactical, specialist & ML signals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_version: str
    team_id: str
    team_name: str
    historical_cutoff: str | None
    series_played: int
    series_won: int
    games_played: int
    games_won: int
    rounds_played: int
    rounds_won: int
    quality_coverage: dict[str, Any]
    pass_only_round_win_rate: float | None
    findings: tuple[UnifiedFinding, ...]
    top_compositions: tuple[dict[str, Any], ...]
    map_summary: tuple[dict[str, Any], ...]
    player_leaders: tuple[dict[str, Any], ...]
    utility_cast_summary: dict[str, Any]
    operator_summary: dict[str, Any]
    anomaly_summary: dict[str, Any]
    weaknesses: tuple[dict[str, Any], ...]
    patterns: tuple[dict[str, Any], ...]
    uncertainty: UncertaintyOverview
    unavailable_capabilities: tuple[dict[str, str], ...]
    limitations: tuple[str, ...]


class MapPreparationItem(BaseModel):
    """Per-map preparation summary combining history, sides, economy, utility & PRE_MAP ML."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    map_id: str
    classification: MapPrepClassification
    rationale: str
    own_games_played: int
    own_games_won: int
    own_game_win_rate: float | None
    own_attack_win_rate: float | None
    own_defence_win_rate: float | None
    own_recent_game_win_rate: float | None = None
    opponent_games_played: int = 0
    opponent_games_won: int = 0
    opponent_game_win_rate: float | None = None
    opponent_attack_win_rate: float | None = None
    opponent_defence_win_rate: float | None = None
    opponent_recent_game_win_rate: float | None = None
    own_top_compositions: tuple[dict[str, Any], ...] = ()
    opponent_top_compositions: tuple[dict[str, Any], ...] = ()
    own_opening_duel_rate: float | None = None
    opponent_opening_duel_rate: float | None = None
    own_full_buy_win_rate: float | None = None
    opponent_full_buy_win_rate: float | None = None
    utility_cast_summary: dict[str, Any] = Field(default_factory=dict)
    operator_observations: dict[str, Any] = Field(default_factory=dict)
    player_standouts: tuple[dict[str, Any], ...] = ()
    pre_map_prediction: PredictiveOutlook | None = None
    support_tier: EvidenceSupportTier
    evidence_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class PlayerThreatProfile(BaseModel):
    """Opponent in-game player threat profile preserving match-level team attribution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    player_id: str
    player_name: str
    team_id: str
    source_label: SourceLabel
    support_tier: EvidenceSupportTier
    series_played: int
    games_played: int
    rounds_played: int
    kills: int
    deaths: int
    kd_ratio: float | None
    damage_per_round: float | None
    opening_kills: int
    opening_deaths: int
    opening_duel_win_rate: float | None
    attack_round_win_rate: float | None
    defence_round_win_rate: float | None
    operator_kills: int
    operator_damage: float
    operator_possessions: int
    total_ability_casts: int
    casts_per_round: float | None
    recent_games_kd: float | None
    kd_consistency_stddev: float | None
    top_agents: tuple[dict[str, Any], ...]
    top_maps: tuple[dict[str, Any], ...]
    historical_stints: tuple[dict[str, Any], ...]
    threat_signals: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    limitations: tuple[str, ...]


class OpponentScoutingProfile(BaseModel):
    """Head-to-head and comparative opponent scouting profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_version: str
    own_team_id: str
    own_team_name: str
    opponent_team_id: str
    opponent_team_name: str
    historical_cutoff: str | None
    own_overview: UnifiedTeamProfile
    opponent_overview: UnifiedTeamProfile
    head_to_head_series: int
    head_to_head_own_wins: int
    head_to_head_games: int
    head_to_head_own_game_wins: int
    baseline_fallback_used: bool
    comparative_findings: tuple[UnifiedFinding, ...]
    map_preparation: tuple[MapPreparationItem, ...]
    player_threats: tuple[PlayerThreatProfile, ...]
    recent_form_shifts: tuple[str, ...]
    limitations: tuple[str, ...]


class PriorityScoreBreakdown(BaseModel):
    """Transparent heuristic priority decomposition (strictly NOT a probability)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_priority_score: float = Field(ge=0.0, le=100.0)
    evidence_strength_score: float
    effect_magnitude_score: float
    series_count_score: float
    sample_reliability_score: float
    recency_score: float
    opponent_relevance_score: float
    map_relevance_score: float
    data_quality_score: float
    practical_usefulness_score: float
    weights_used: dict[str, float]
    score_disclaimer: str


class UnifiedRecommendation(BaseModel):
    """Advisory, evidence-backed preparation recommendation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recommendation_id: str
    category: RecommendationCategory
    title: str
    suggested_action: str
    supporting_evidence_ids: tuple[str, ...]
    explanation_of_relevance: str
    applicable_opponent_id: str | None = None
    applicable_map_id: str | None = None
    applicable_side: Side | None = None
    evidence_strength: EvidenceSupportTier
    priority_breakdown: PriorityScoreBreakdown
    historical_cutoff: str | None = None
    limitations: tuple[str, ...]
    non_applicability_conditions: tuple[str, ...]


class ContradictionFinding(BaseModel):
    """Explicit signal conflict between analytical components."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contradiction_id: str
    conflict_type: str
    summary: str
    signal_a_label: str
    signal_a_value: str
    signal_b_label: str
    signal_b_value: str
    balanced_explanation: str
    evidence_ids: tuple[str, ...] = ()


class ScenarioComparisonItem(BaseModel):
    """One bounded arm inside a scenario comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    scenario_kind: ScenarioKind
    supported: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    predicted_probability: float | None = None
    sample_size: int = 0
    independent_series_count: int = 0
    support_tier: EvidenceSupportTier = "INSUFFICIENT_EVIDENCE"
    note: str = ""


class ScenarioComparisonResult(BaseModel):
    """Bounded scenario comparison distinguishing historical vs hypothetical contrasts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_type: str
    scenario_kind: ScenarioKind
    source_label: SourceLabel
    dataset_version: str
    historical_cutoff: str | None
    items: tuple[ScenarioComparisonItem, ...]
    summary: str
    limitations: tuple[str, ...]


class MatchPreparationBrief(BaseModel):
    """Structured 14-section pre-match preparation brief."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_context: dict[str, Any]
    own_team_profile: UnifiedTeamProfile
    opponent_profile: UnifiedTeamProfile
    series_prediction: PredictiveOutlook
    map_predictions: tuple[PredictiveOutlook, ...]
    supporting_prediction_factors: tuple[PredictionDriver, ...]
    opposing_prediction_factors: tuple[PredictionDriver, ...]
    historical_matchup_context: dict[str, Any]
    important_tactical_differences: tuple[UnifiedFinding, ...]
    player_threats: tuple[PlayerThreatProfile, ...]
    preparation_priorities: tuple[UnifiedRecommendation, ...]
    conflicting_evidence: tuple[ContradictionFinding, ...]
    uncertainty: UncertaintyOverview
    missing_information: tuple[str, ...]
    narrative_summary: str


class NarrativeSummarySet(BaseModel):
    """Deterministic offline evidence-grounded natural-language summaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    executive_summary: str
    team_scouting_summary: str
    opponent_scouting_summary: str
    match_preparation_summary: str
    map_preparation_summary: str
    player_threat_summary: str
    economy_summary: str
    prediction_explanation_summary: str
    recommendation_summary: str
    data_limitation_summary: str


class UnifiedScoutingReport(BaseModel):
    """Complete 21-section unified tactical & predictive scouting report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_version: str
    generated_at: str
    historical_cutoff: str | None
    executive_summary: str
    match_context: dict[str, Any]
    own_team_overview: UnifiedTeamProfile
    opponent_overview: UnifiedTeamProfile | None
    predictive_outlook: PredictiveOutlook | None
    prediction_explanations: dict[str, Any]
    map_preparation: tuple[MapPreparationItem, ...]
    player_threats: tuple[PlayerThreatProfile, ...]
    opening_duel_intelligence: dict[str, Any]
    economy_intelligence: dict[str, Any]
    post_plant_intelligence: dict[str, Any]
    agent_composition_intelligence: dict[str, Any]
    utility_cast_origin_summary: dict[str, Any]
    operator_summary: dict[str, Any]
    supported_vulnerabilities: tuple[dict[str, Any], ...]
    prioritized_recommendations: tuple[UnifiedRecommendation, ...]
    conflicting_evidence: tuple[ContradictionFinding, ...]
    data_quality: dict[str, Any]
    limitations: tuple[str, ...]
    methodology: dict[str, Any]
    evidence_references: tuple[UnifiedFinding, ...]
    narratives: NarrativeSummarySet
    uncertainty: UncertaintyOverview
    saved_report_paths: dict[str, str] = Field(default_factory=dict)


class IntelligenceCapabilityMatrix(BaseModel):
    """Capabilities & partial-support disclosures across tactical, specialist & ML layers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intelligence_version: str
    source_label: SourceLabel
    postgresql_connected: bool
    duckdb_parquet_ready: bool
    feature_store_ready: bool
    ml_models_available: dict[str, str]
    supported_capabilities: dict[str, str]
    partially_supported_capabilities: dict[str, str]
    unsupported_capabilities: dict[str, str]
    limitations: tuple[str, ...]


class IntelligenceBenchmarkReport(BaseModel):
    """Measured cold/warm latency, memory, query & artifact benchmarks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    team_id: str
    opponent_id: str | None
    operations: tuple[dict[str, Any], ...]
    cache_stats: dict[str, Any]
    peak_tracemalloc_mb: float
    report_json_bytes: int
    report_markdown_bytes: int


class IntelligenceUsefulnessEvaluation(BaseModel):
    """Automated correctness, traceability & degradation audit (not human coach approval)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fixture_label: str
    source_label: SourceLabel
    checks: tuple[dict[str, Any], ...]
    passed_count: int
    total_count: int
    all_passed: bool
    recommendation_count: int
    unique_recommendation_categories: int
    unsupported_claim_count: int
    traceable_finding_fraction: float
    distinction_note: str
