"""Phase 8 agent configuration, execution budgets, registry specs, and readiness audit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from stratx.core.config import Settings
from stratx.knowledge.generation.provider import describe_llm_configuration
from stratx.knowledge.sources.registry import assess_knowledge_readiness
from stratx.ml.corpus_service import CorpusMLService
from stratx.storage.analytical import resolve_analytical_paths


@dataclass(frozen=True)
class AgentPaths:
    """Resolved local paths for Phase 8 session memory, checkpoints, traces, and reports."""

    base_dir: Path
    sqlite_path: Path
    reports_dir: Path
    traces_dir: Path
    scope: str


def resolve_agent_paths(settings: Settings) -> AgentPaths:
    """Resolve Phase 8 persistence directories under gitignored restricted/processed roots."""
    analytical = resolve_analytical_paths(settings)
    if analytical.duckdb_path.is_file():
        base = analytical.root / "agents"
        scope = "GRID_STL_OFFICIAL"
    else:
        base = settings.resolve_path(settings.data_dir) / "processed" / "agents"
        scope = "LOCAL_SYNTHETIC_OR_EMPTY"
    base.mkdir(parents=True, exist_ok=True)
    return AgentPaths(
        base_dir=base,
        sqlite_path=base / "agent_state.sqlite3",
        reports_dir=base / "reports",
        traces_dir=base / "traces",
        scope=scope,
    )


class ExecutionBudget(BaseModel):
    """Hard resource bounds enforced outside the LLM during LangGraph execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_agents: int = Field(default=8, ge=1, le=20)
    max_tasks: int = Field(default=12, ge=1, le=30)
    max_tool_calls: int = Field(default=28, ge=1, le=100)
    max_retrieval_steps: int = Field(default=4, ge=1, le=12)
    max_revision_cycles: int = Field(default=2, ge=0, le=5)
    max_llm_calls: int = Field(default=4, ge=0, le=20)
    max_input_tokens: int = Field(default=16_000, ge=256, le=200_000)
    max_output_tokens: int = Field(default=4_000, ge=128, le=50_000)
    max_duration_seconds: float = Field(default=240.0, gt=1.0, le=600.0)
    max_concurrent_tasks: int = Field(default=3, ge=1, le=6)
    max_estimated_cost_usd: float = Field(default=0.25, ge=0.0, le=25.0)
    tool_timeout_seconds: float = Field(default=45.0, gt=0.5, le=180.0)
    max_tool_result_chars: int = Field(default=32_000, ge=1_000, le=200_000)


class AgentRegistryEntry(BaseModel):
    """Metadata and governance contract for one registered Phase 8 agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str
    role_title: str
    responsibilities: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    input_contract: str
    output_contract: str
    known_limitations: tuple[str, ...]


AGENT_REGISTRY: tuple[AgentRegistryEntry, ...] = (
    AgentRegistryEntry(
        agent_id="supervisor",
        role_title="Tactical Workflow Supervisor & Planner",
        responsibilities=(
            "Parse coaching objective, resolve canonical entities, validate safety/capabilities, "
            "build DAG plan (choosing single-tool fast path vs multi-agent parallel workflow), "
            "enforce budgets, and trigger bounded revision or human review.",
        ),
        required_capabilities=("entity_resolution",),
        allowed_tools=("resolve_entity", "get_metric_definition"),
        input_contract="WorkflowRequest + AgentSessionState",
        output_contract="ExecutionPlan + routing decision",
        known_limitations=("Does not fabricate statistics or permit unbounded loops.",),
    ),
    AgentRegistryEntry(
        agent_id="scouting_agent",
        role_title="Opponent Tactical Scouting Specialist",
        responsibilities=(
            "Analyze historical match, map, attack/defence side splits, opening duels, "
            "economy tiers, post-plant splits, and series-clustered pattern/weakness screens.",
        ),
        required_capabilities=("tactical_corpus",),
        allowed_tools=(
            "get_team_profile",
            "get_map_performance",
            "get_attack_tendencies",
            "get_defence_tendencies",
            "get_site_preferences",
            "get_opening_engagements",
            "get_economy_analysis",
            "compare_teams",
        ),
        input_contract="team_id, optional opponent_id, map_id, date/patch filters",
        output_contract="list[AgentFinding] + list[TacticalWeakness]",
        known_limitations=(
            "A/B/C site IDs and continuous rotations fail closed (`0` STL rows).",
            "Map counts reflect participation, not confirmed pick/ban vetoes.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="utility_agent",
        role_title="Utility Intelligence Specialist",
        responsibilities=(
            "Analyze ability activation frequency, round-phase timing, cast-origin clusters "
            "(500 cm x 15 s), recurring utility sequences, and pre-engagement utility casts.",
        ),
        required_capabilities=("utility_corpus",),
        allowed_tools=(
            "get_utility_findings",
            "get_utility_sequences",
            "get_utility_placements",
        ),
        input_contract="team_id / map_id / ability_id filters",
        output_contract="list[AgentFinding] preserving ACTIVATION_ORIGIN vs LANDING distinction",
        known_limitations=(
            "STL records caster activation_origin only (`0` projectile landing coordinates).",
        ),
    ),
    AgentRegistryEntry(
        agent_id="operator_agent",
        role_title="Operator Engagement & Positioning Profiler",
        responsibilities=(
            "Profile recurring Operator carriers, freeze-time possessions vs KILL/DAMAGE "
            "events, opening engagements, setup shifts, economy retention, and interactions.",
        ),
        required_capabilities=("operator_corpus",),
        allowed_tools=(
            "get_operator_profile",
            "get_operator_patterns",
            "get_utility_operator_interactions",
        ),
        input_contract="team_id or player_id + optional map_id/side filters",
        output_contract="list[AgentFinding] citing exact observation category",
        known_limitations=(
            "Zero FIRE/PURCHASE/EQUIP rows and zero KILL/DAMAGE coordinates in STL.",
            "Interactions represent TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT only.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="player_agent",
        role_title="Player Behaviour & Historical Attribution Specialist",
        responsibilities=(
            "Profile player stats using HistoricalTeamResolver across transfers, role/agent "
            "pool, opening participation, weapon breakdowns, comparisons, and cluster context.",
        ),
        required_capabilities=("tactical_corpus",),
        allowed_tools=("get_player_profile", "compare_players", "get_operator_profile"),
        input_contract="player_id(s) and historical filters",
        output_contract="list[AgentFinding] without psychological/permanent identity claims",
        known_limitations=(
            "Clusters reflect descriptive historical windows, not permanent traits.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="prediction_agent",
        role_title="Approved ML Inference & Baseline Comparison Agent",
        responsibilities=(
            "Check task support, execute standardized inference for APPROVED_FOR_INFERENCE models, "
            "compare against domain baselines, extract SHAP/log-odds contributions, or abstain.",
        ),
        required_capabilities=("ml_registry",),
        allowed_tools=("get_model_information", "get_approved_prediction", "explain_prediction"),
        input_contract="task, target_id or validated feature_payload",
        output_contract="list[AgentFinding] with model_id, calibration_status & limitations",
        known_limitations=(
            "site-prediction, supervised strategy-classification, IN_ROUND & landings abstain.",
            "Never alters computed probabilities or invokes LLMs to estimate odds.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="strategy_agent",
        role_title="Counter-Strategy, Composition & Scrim Planning Agent",
        responsibilities=(
            "Synthesize verified weaknesses, cohort scenario contrasts, and composition checks "
            "into evidence-grounded CounterRecommendations and PracticeObjectives.",
        ),
        required_capabilities=("verified_findings",),
        allowed_tools=("search_knowledge", "get_metric_definition"),
        input_contract="verified findings, weaknesses, user_composition, map/side context",
        output_contract="list[CounterRecommendation] + list[PracticeObjective]",
        known_limitations=(
            "Priority scores (0-100) are heuristic usefulness rankings, not win-rate gains.",
            "Optional external LLM narrative polish is blocked on restricted STL sources.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="evidence_agent",
        role_title="Evidence Verification, Conflict & Critic Agent",
        responsibilities=(
            "Verify every finding/recommendation claim against retrieved EvidenceContracts, "
            "detect cross-context conflicts, flag causal/overconfident wording, and qualify gaps.",
        ),
        required_capabilities=("evidence_verification",),
        allowed_tools=("verify_claim", "get_historical_evidence"),
        input_contract="findings, recommendations, scenarios, evidence contracts",
        output_contract="AgentVerificationReport + list[ConflictFinding]",
        known_limitations=(
            "Semantic checks supplement deterministic verification; no proof claim.",
        ),
    ),
    AgentRegistryEntry(
        agent_id="report_agent",
        role_title="Coaching Report & Markdown Synthesis Agent",
        responsibilities=(
            "Compile up to 20 structured coaching sections from verified outputs only, omitting "
            "unsupported components and attaching all evidence refs, limitations & follow-ups.",
        ),
        required_capabilities=("verified_findings",),
        allowed_tools=(),
        input_contract="Verified AgentGraphState",
        output_contract="CoachingReport (JSON, Markdown, plain text)",
        known_limitations=("Defer PDF export & React dashboard rendering to Phases 9-10.",),
    ),
)


def assess_agent_readiness(settings: Settings) -> dict[str, Any]:
    """Task 1 audit of available analytics, ML, RAG, LLM, and governance readiness."""
    paths = resolve_analytical_paths(settings)
    has_stl = paths.duckdb_path.is_file()
    knowledge_ready = assess_knowledge_readiness(settings)
    llm_info = describe_llm_configuration(settings)
    rag_docs = 0
    try:
        from stratx.knowledge.storage.store import KnowledgeStore

        rag_docs = int(KnowledgeStore(settings).status_summary().get("active_documents", 0))
    except Exception:
        rag_docs = 0

    approved_models: list[str] = []
    try:
        reg = CorpusMLService(settings).registry
        approved_models = [
            c.model_id for c in reg.list_cards() if c.lifecycle_state == "APPROVED_FOR_INFERENCE"
        ]
    except Exception:
        approved_models = []

    has_approved_ml = len(approved_models) > 0
    has_external_llm = bool(llm_info["configured"])
    has_local_llm = bool(llm_info["key_presence"].get("ollama_local"))

    agent_statuses = {
        "supervisor": "FULLY_SUPPORTED" if has_stl else "SUPPORTED_WITH_LIMITED_COVERAGE",
        "scouting_agent": ("PARTIALLY_SUPPORTED" if has_stl else "REQUIRES_ADDITIONAL_DATA"),
        "utility_agent": "PARTIALLY_SUPPORTED" if has_stl else "REQUIRES_ADDITIONAL_DATA",
        "operator_agent": "PARTIALLY_SUPPORTED" if has_stl else "REQUIRES_ADDITIONAL_DATA",
        "player_agent": "FULLY_SUPPORTED" if has_stl else "REQUIRES_ADDITIONAL_DATA",
        "prediction_agent": (
            "PARTIALLY_SUPPORTED" if has_approved_ml else "REQUIRES_ADDITIONAL_DATA"
        ),
        "strategy_agent": (
            "SUPPORTED_WITHOUT_PREDICTIVE_MODELS"
            if (has_stl and not has_approved_ml)
            else ("FULLY_SUPPORTED" if (has_stl and has_local_llm) else "PARTIALLY_SUPPORTED")
        ),
        "evidence_agent": "FULLY_SUPPORTED",
        "report_agent": "FULLY_SUPPORTED" if has_stl else "SUPPORTED_WITH_LIMITED_COVERAGE",
    }

    return {
        "assessed_at": datetime.now(UTC).isoformat(),
        "corpus_scope": "GRID_STL_OFFICIAL" if has_stl else "SYNTHETIC_OR_EMPTY",
        "duckdb_corpus_available": has_stl,
        "approved_ml_models": approved_models,
        "approved_ml_count": len(approved_models),
        "knowledge_active_documents": rag_docs,
        "knowledge_external_ai_sources": knowledge_ready["external_ai_allowed_sources"],
        "knowledge_local_only_sources": knowledge_ready["local_only_restricted_sources"],
        "knowledge_blocked_sources": knowledge_ready["blocked_or_unavailable_sources"],
        "llm_configuration": llm_info,
        "llm_mode_summary": (
            "local_ollama_active"
            if has_local_llm
            else (
                "cloud_llm_domain_only_extractive_on_stl"
                if has_external_llm
                else "deterministic_offline_synthesis"
            )
        ),
        "supported_capabilities": [
            "opponent_scouting_team_map_side_openings_economy_post_plant",
            "utility_activation_origins_timing_sequences_interactions",
            "operator_possession_kills_damage_economy_openings",
            "player_profiles_with_historical_team_transfers",
            "approved_ml_series_map_round_economy_utility_operator_inference",
            "hybrid_rag_search_and_deterministic_claim_verification",
        ],
        "blocked_or_unsupported_capabilities": [
            "bombsite_abc_preferences_missing_in_stl",
            "confirmed_utility_landing_coordinates_missing_in_stl",
            "operator_fire_purchase_equip_and_kill_coords_missing_in_stl",
            "continuous_rotation_paths_and_in_round_snapshots_missing_in_stl",
            "live_grid_file_download_403_forbidden",
        ],
        "agent_statuses": agent_statuses,
        "real_data_validation_classification": (
            "DETERMINISTIC_WORKFLOW_VERIFIED_LLM_OPTIONAL"
            if (has_stl and not has_local_llm)
            else ("FULLY_SUPPORTED" if has_stl else "REQUIRES_ADDITIONAL_DATA")
        ),
    }
