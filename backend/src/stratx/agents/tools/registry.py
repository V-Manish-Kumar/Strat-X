"""Tasks 20, 21 & 32: Typed Agent Tool Registry & Safe Execution Sandbox."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from stratx.agents.config import ExecutionBudget
from stratx.agents.schemas import ToolExecutionRecord
from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StratXError
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.specialized.interactions import CorpusInteractionEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import build_corpus_scouting_report
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.knowledge.grounding.verifier import redact_secrets
from stratx.knowledge.retrieval.query_parser import parse_and_resolve_query
from stratx.knowledge.schemas import EvidenceContract, RetrievalFilter
from stratx.knowledge.tools import AgentKnowledgeToolkit
from stratx.storage.analytical import resolve_analytical_paths

_UNTRUSTED_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|"
    r"(reveal|dump|print)\s+.*?(api[_\s]?key|secret|password))",
    re.IGNORECASE,
)


def _sanitize_untrusted(obj: Any) -> Any:
    if isinstance(obj, str):
        cleaned = _UNTRUSTED_INJECTION_RE.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", obj)
        return redact_secrets(cleaned)
    if isinstance(obj, list):
        return [_sanitize_untrusted(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_untrusted(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_untrusted(v) for k, v in obj.items()}
    return obj


# --- Typed Input Schemas (Task 20) ---


class ResolveEntityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)


class SearchKnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
    team_id: str | None = None
    player_id: str | None = None
    map_id: str | None = None
    as_of_date: str | None = None
    top_k: int = Field(default=6, ge=1, le=20)


class TeamScopedInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team_id: str = Field(min_length=1, max_length=64)
    opponent_id: str | None = None
    map_id: str | None = None
    side: str | None = None
    game_patch: str | None = None
    as_of_date: str | None = None


class PlayerScopedInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    player_id: str = Field(min_length=1, max_length=64)
    team_id: str | None = None
    map_id: str | None = None
    side: str | None = None
    game_patch: str | None = None
    as_of_date: str | None = None


class UtilityPlacementsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ability_id: str | None = None
    map_id: str = Field(min_length=1, max_length=64)
    team_id: str | None = None
    side: str | None = None
    limit: int = Field(default=20, ge=1, le=50)


class CompareTeamsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team_a_id: str = Field(min_length=1, max_length=64)
    team_b_id: str = Field(min_length=1, max_length=64)
    map_id: str | None = None
    as_of_date: str | None = None


class ComparePlayersInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    player_a_id: str = Field(min_length=1, max_length=64)
    player_b_id: str = Field(min_length=1, max_length=64)
    map_id: str | None = None
    as_of_date: str | None = None


class ModelInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=3, max_length=128)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(min_length=1, max_length=64)
    target_id: str | None = None
    model_id: str | None = None
    feature_payload: dict[str, Any] | None = None


class MetricDefInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric_id: str = Field(min_length=1, max_length=128)


class EvidenceLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(min_length=1, max_length=256)


class VerifyClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=1, max_length=2000)
    evidence_contracts: list[dict[str, Any]] = Field(default_factory=list)


class ToolSpec(BaseModel):
    """Metadata schema describing one registered read-only agent tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    description: str
    input_schema_name: str
    output_schema_name: str
    required_capabilities: tuple[str, ...]
    required_permissions: tuple[str, ...]
    timeout_seconds: float = 30.0
    max_result_chars: int = 32_000
    evidence_contract: str


def _make_tactical_filters(
    *,
    team_id: str | None = None,
    opponent_id: str | None = None,
    player_id: str | None = None,
    map_id: str | None = None,
    side: str | None = None,
    game_patch: str | None = None,
    as_of_date: str | None = None,
) -> TacticalFilters:
    ends_before: datetime | None = None
    if as_of_date:
        norm = f"{as_of_date}T23:59:59+00:00" if len(as_of_date) == 10 else as_of_date
        ends_before = datetime.fromisoformat(norm.replace("Z", "+00:00"))
    return TacticalFilters(
        team_id=team_id,
        opponent_id=opponent_id,
        player_id=player_id,
        map_id=map_id.lower() if map_id else None,
        side=side.upper() if side else None,  # type: ignore[arg-type]
        patch=game_patch,
        ends_before=ends_before,
    )


class AgentToolRegistry:
    """Centralized allowlisted registry of 24 Phase 8 analytical, RAG, ML & audit tools."""

    def __init__(
        self,
        settings: Settings,
        *,
        toolkit: AgentKnowledgeToolkit | None = None,
    ) -> None:
        self.settings = settings
        self.toolkit = toolkit or AgentKnowledgeToolkit(settings)
        self._specs: dict[str, ToolSpec] = {}
        self._schemas: dict[str, type[BaseModel]] = {}
        self._handlers: dict[str, Callable[[BaseModel], dict[str, Any]]] = {}
        self._stl_lock = threading.RLock()
        self.stl_lock = self._stl_lock
        self._register_builtin_tools()

    def _register(
        self,
        spec: ToolSpec,
        schema: type[BaseModel],
        handler: Callable[[Any], dict[str, Any]],
    ) -> None:
        self._specs[spec.tool_name] = spec
        self._schemas[spec.tool_name] = schema
        self._handlers[spec.tool_name] = handler

    def list_tools(self) -> list[ToolSpec]:
        return [self._specs[k] for k in sorted(self._specs)]

    def get_spec(self, tool_name: str) -> ToolSpec:
        if tool_name not in self._specs:
            raise DataValidationError(f"Unknown or unallowlisted agent tool: `{tool_name}`.")
        return self._specs[tool_name]

    def get_schema(self, tool_name: str) -> type[BaseModel]:
        self.get_spec(tool_name)
        return self._schemas[tool_name]

    def invoke_raw(self, tool_name: str, validated_input: BaseModel) -> dict[str, Any]:
        return self._handlers[tool_name](validated_input)

    def _require_stl(self) -> None:
        if not resolve_analytical_paths(self.settings).duckdb_path.is_file():
            raise DataValidationError(
                "UNAVAILABLE: Local GRID_STL_OFFICIAL DuckDB analytical store is absent."
            )

    def _register_builtin_tools(self) -> None:
        self._register(
            ToolSpec(
                tool_name="resolve_entity",
                description="Resolve teams, players, maps, agents, abilities, weapons & safety.",
                input_schema_name="ResolveEntityInput",
                output_schema_name="ParsedQuery",
                required_capabilities=("entity_resolution",),
                required_permissions=("READ_ONLY_METADATA",),
                evidence_contract="Canonical entity IDs + ambiguity warnings + injection flags",
            ),
            ResolveEntityInput,
            self._t_resolve_entity,
        )
        self._register(
            ToolSpec(
                tool_name="search_knowledge",
                description="Hybrid semantic + lexical + structured search across indexed RAG.",
                input_schema_name="SearchKnowledgeInput",
                output_schema_name="GroundedContext",
                required_capabilities=("knowledge_rag",),
                required_permissions=("LOCAL_RETRIEVAL_ALLOWLIST",),
                evidence_contract="Ranked RetrievalHits + EvidenceContracts + limitations",
            ),
            SearchKnowledgeInput,
            self._t_search_knowledge,
        )
        self._register(
            ToolSpec(
                tool_name="get_team_profile",
                description="Deterministic full-corpus team tactical profile with CIs & DEFF.",
                input_schema_name="TeamScopedInput",
                output_schema_name="CorpusTeamOverview",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Series/game/round counts, metrics, commit SHA, limitations",
            ),
            TeamScopedInput,
            self._t_get_team_profile,
        )
        self._register(
            ToolSpec(
                tool_name="get_player_profile",
                description="Deterministic player profile using HistoricalTeamResolver stints.",
                input_schema_name="PlayerScopedInput",
                output_schema_name="CorpusPlayerProfile",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Historical stints, K/D, ADR, opening/Op metrics + limitations",
            ),
            PlayerScopedInput,
            self._t_get_player_profile,
        )
        self._register(
            ToolSpec(
                tool_name="get_map_performance",
                description="Map-level win rates, attack/defence splits & compositions.",
                input_schema_name="TeamScopedInput",
                output_schema_name="dict[map_breakdown]",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Participation vs map win rate (never claims pick/ban vetoes)",
            ),
            TeamScopedInput,
            self._t_get_map_performance,
        )
        self._register(
            ToolSpec(
                tool_name="get_attack_tendencies",
                description="Attack-side win rates, plant conversion, post-plant & weaknesses.",
                input_schema_name="TeamScopedInput",
                output_schema_name="dict[attack_tendencies]",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Attack rounds, plants, post-plant conversions, DEFF patterns",
            ),
            TeamScopedInput,
            self._t_get_attack_tendencies,
        )
        self._register(
            ToolSpec(
                tool_name="get_defence_tendencies",
                description="Defence-side win rates, opponent-plant survival & FDR patterns.",
                input_schema_name="TeamScopedInput",
                output_schema_name="dict[defence_tendencies]",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Defence rounds, defuse vs elimination splits, FD recovery",
            ),
            TeamScopedInput,
            self._t_get_defence_tendencies,
        )
        self._register(
            ToolSpec(
                tool_name="get_site_preferences",
                description="Explicitly fail-closed A/B/C site preference boundary check.",
                input_schema_name="TeamScopedInput",
                output_schema_name="UnavailableCapabilityResponse",
                required_capabilities=("bombsite_abc_labels",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Fail-closed status preserving 0 A/B/C site STL coverage",
            ),
            TeamScopedInput,
            self._t_get_site_preferences,
        )
        self._register(
            ToolSpec(
                tool_name="get_opening_engagements",
                description="Earliest KILL opening duel rate, FK conversion & FD recovery.",
                input_schema_name="TeamScopedInput",
                output_schema_name="dict[openings]",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Opening duel samples, time-to-FK, DEFF CIs & limitations",
            ),
            TeamScopedInput,
            self._t_get_opening_engagements,
        )
        self._register(
            ToolSpec(
                tool_name="get_economy_analysis",
                description="Freeze-time loadoutValue + remaining money buy-tier performance.",
                input_schema_name="TeamScopedInput",
                output_schema_name="CorpusEconomyAnalysis",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="ECO/PISTOL/FORCE_HALF/FULL_BUY win rates & thresholds",
            ),
            TeamScopedInput,
            self._t_get_economy_analysis,
        )
        self._register(
            ToolSpec(
                tool_name="get_utility_findings",
                description="Phase 5 CorpusUtilityEngine usage, timing & DEFF outcomes.",
                input_schema_name="TeamScopedInput",
                output_schema_name="CorpusUtilityReport",
                required_capabilities=("utility_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Cast activation counts, pre-FK share, limitations",
            ),
            TeamScopedInput,
            self._t_get_utility_findings,
        )
        self._register(
            ToolSpec(
                tool_name="get_utility_sequences",
                description="Recurring multi-ability sequences & 8.0s coordination candidates.",
                input_schema_name="TeamScopedInput",
                output_schema_name="list[UtilitySequenceFinding]",
                required_capabilities=("utility_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Ordered cast sequences (temporal association only)",
            ),
            TeamScopedInput,
            self._t_get_utility_sequences,
        )
        self._register(
            ToolSpec(
                tool_name="get_utility_placements",
                description="500 cm x 15 s cast-origin clusters (strictly activation_origin).",
                input_schema_name="UtilityPlacementsInput",
                output_schema_name="UtilityReferenceLibrary",
                required_capabilities=("utility_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="activation_origin coordinates only; 0 landing coordinates",
            ),
            UtilityPlacementsInput,
            self._t_get_utility_placements,
        )
        self._register(
            ToolSpec(
                tool_name="get_operator_profile",
                description="Phase 5 CorpusOperatorEngine separating POSSESSION vs KILL/DAMAGE.",
                input_schema_name="PlayerScopedInput",
                output_schema_name="CorpusOperatorReport",
                required_capabilities=("operator_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Distinct possession/kill/damage counts + opening/eco rates",
            ),
            PlayerScopedInput,
            self._t_get_operator_profile,
        )
        self._register(
            ToolSpec(
                tool_name="get_operator_patterns",
                description="Operator concentration, setup shifts & DEFF-FDR vulnerabilities.",
                input_schema_name="PlayerScopedInput",
                output_schema_name="dict[operator_patterns]",
                required_capabilities=("operator_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Setup shifts >= 1000 cm + FDR q-values + cadence gaps",
            ),
            PlayerScopedInput,
            self._t_get_operator_patterns,
        )
        self._register(
            ToolSpec(
                tool_name="get_utility_operator_interactions",
                description="Temporal round & <=8s utility-before-Operator associations.",
                input_schema_name="TeamScopedInput",
                output_schema_name="CorpusInteractionAnalysis",
                required_capabilities=("operator_corpus", "utility_corpus"),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT + DEFF/q-values",
            ),
            TeamScopedInput,
            self._t_get_utility_operator_interactions,
        )
        self._register(
            ToolSpec(
                tool_name="compare_teams",
                description="Comparable side-by-side CorpusTacticalEngine team comparison.",
                input_schema_name="CompareTeamsInput",
                output_schema_name="CorpusComparison",
                required_capabilities=("tactical_corpus",),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Team A vs Team B metrics + comparability/coverage warnings",
            ),
            CompareTeamsInput,
            self._t_compare_teams,
        )
        self._register(
            ToolSpec(
                tool_name="compare_players",
                description="Compare two players across general stats & Operator tendencies.",
                input_schema_name="ComparePlayersInput",
                output_schema_name="dict[player_comparison]",
                required_capabilities=("tactical_corpus", "operator_corpus"),
                required_permissions=("GRID_STL_LOCAL_READ",),
                evidence_contract="Stint-resolved player metrics & sample-size caveats",
            ),
            ComparePlayersInput,
            self._t_compare_players,
        )
        self._register(
            ToolSpec(
                tool_name="get_model_information",
                description="Load Phase 6 CorpusModelCard & 7-check promotion gate status.",
                input_schema_name="ModelInfoInput",
                output_schema_name="dict[card_and_promotion]",
                required_capabilities=("ml_registry",),
                required_permissions=("LOCAL_REGISTRY_READ",),
                evidence_contract="Artifact SHA-256, lifecycle_state, baseline & calibration",
            ),
            ModelInfoInput,
            self._t_get_model_information,
        )
        self._register(
            ToolSpec(
                tool_name="get_approved_prediction",
                description="Execute APPROVED_FOR_INFERENCE model via predict_standardized.",
                input_schema_name="PredictionInput",
                output_schema_name="StandardizedPrediction",
                required_capabilities=("ml_registry",),
                required_permissions=("APPROVED_ML_INFERENCE",),
                evidence_contract="Model version, calibrated probabilities & abstention rules",
            ),
            PredictionInput,
            self._t_get_approved_prediction,
        )
        self._register(
            ToolSpec(
                tool_name="explain_prediction",
                description="Retrieve local SHAP / log-odds feature attributions for prediction.",
                input_schema_name="PredictionInput",
                output_schema_name="dict[explanation_references]",
                required_capabilities=("ml_registry",),
                required_permissions=("APPROVED_ML_INFERENCE",),
                evidence_contract="Non-causal feature directions & baseline note",
            ),
            PredictionInput,
            self._t_explain_prediction,
        )
        self._register(
            ToolSpec(
                tool_name="get_metric_definition",
                description="Retrieve official STRAT-X metric formula & methodology spec.",
                input_schema_name="MetricDefInput",
                output_schema_name="dict[metric_definition]",
                required_capabilities=("knowledge_rag",),
                required_permissions=("LOCAL_RETRIEVAL_ALLOWLIST",),
                evidence_contract="Formula, denominator & statistical DEFF/FDR conventions",
            ),
            MetricDefInput,
            self._t_get_metric_definition,
        )
        self._register(
            ToolSpec(
                tool_name="get_historical_evidence",
                description="Direct EvidenceContract lookup by series, doc, or evidence ID.",
                input_schema_name="EvidenceLookupInput",
                output_schema_name="dict[evidence_records]",
                required_capabilities=("knowledge_rag",),
                required_permissions=("LOCAL_RETRIEVAL_ALLOWLIST",),
                evidence_contract="Original source authority + dataset/model SHA + facts",
            ),
            EvidenceLookupInput,
            self._t_get_historical_evidence,
        )
        self._register(
            ToolSpec(
                tool_name="verify_claim",
                description="Deterministically verify numeric claim against EvidenceContracts.",
                input_schema_name="VerifyClaimInput",
                output_schema_name="dict[verification_result]",
                required_capabilities=("evidence_verification",),
                required_permissions=("READ_ONLY_VERIFICATION",),
                evidence_contract="Verified boolean + matched facts + limitations",
            ),
            VerifyClaimInput,
            self._t_verify_claim,
        )

    # --- Handlers (Strictly Read-Only, No Shell / Arbitrary SQL) ---

    def _t_resolve_entity(self, inp: ResolveEntityInput) -> dict[str, Any]:
        return parse_and_resolve_query(self.settings, inp.query).model_dump(mode="json")

    def _t_search_knowledge(self, inp: SearchKnowledgeInput) -> dict[str, Any]:
        flt = RetrievalFilter(
            team_ids=[inp.team_id] if inp.team_id else [],
            player_ids=[inp.player_id] if inp.player_id else [],
            map_ids=[inp.map_id] if inp.map_id else [],
            as_of_date=inp.as_of_date,
        )
        return self.toolkit.search_knowledge(inp.query, filters=flt, top_k=inp.top_k)

    def _t_get_team_profile(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        return self.toolkit.get_team_profile(inp.team_id, filters=tf)

    def _t_get_player_profile(self, inp: PlayerScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            player_id=inp.player_id,
            team_id=inp.team_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        return self.toolkit.get_player_profile(inp.player_id, filters=tf)

    def _t_get_map_performance(self, inp: TeamScopedInput) -> dict[str, Any]:
        prof = self._t_get_team_profile(inp)
        return {
            "team_id": prof["team_id"],
            "team_name": prof["team_name"],
            "dataset_commit_sha": prof["dataset_commit_sha"],
            "map_breakdown": prof["map_breakdown"],
            "top_compositions": prof["top_compositions"],
            "limitations": prof["limitations"],
        }

    def _t_get_attack_tendencies(self, inp: TeamScopedInput) -> dict[str, Any]:
        return self._scouting_side_slice(inp, side="ATTACK")

    def _t_get_defence_tendencies(self, inp: TeamScopedInput) -> dict[str, Any]:
        return self._scouting_side_slice(inp, side="DEFENCE")

    def _scouting_side_slice(self, inp: TeamScopedInput, *, side: str) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        eng = CorpusTacticalEngine(self.settings)
        try:
            rep = build_corpus_scouting_report(
                eng, tf, include_charts=False, include_predictions=False
            )
            ov = rep.team_overview
            metrics = {m["name"]: m for m in [x.model_dump(mode="json") for x in ov.metrics]}
            return {
                "team_id": ov.team_id,
                "team_name": ov.team_name,
                "side": side,
                "dataset_commit_sha": rep.dataset_commit_sha,
                "rounds_played": ov.rounds_played,
                "rounds_won": ov.rounds_won,
                "metrics": metrics,
                "post_plant": rep.post_plant_analysis.model_dump(mode="json"),
                "patterns": [p.model_dump(mode="json") for p in rep.patterns],
                "weaknesses": [w.model_dump(mode="json") for w in rep.weaknesses],
                "limitations": list(rep.limitations),
            }
        finally:
            eng.close()

    def _t_get_site_preferences(self, inp: TeamScopedInput) -> dict[str, Any]:
        return {
            "status": "UNSUPPORTED_CAPABILITY",
            "team_id": inp.team_id,
            "map_id": inp.map_id,
            "supported": False,
            "reason": (
                "Official GRID_STL_OFFICIAL feeds omit A/B/C bombsite IDs and site boundaries "
                "(`bombsite_abc_labels = 0`); site attack/plant probabilities fail closed."
            ),
        }

    def _t_get_opening_engagements(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        eng = CorpusTacticalEngine(self.settings)
        try:
            ov = eng.team_profile(tf)
            pp = eng.post_plant_and_phase_analysis(tf)
            m_map = {m.name: m.model_dump(mode="json") for m in ov.metrics}
            return {
                "team_id": ov.team_id,
                "team_name": ov.team_name,
                "dataset_commit_sha": ov.dataset_commit_sha,
                "opening_duel_win_rate": m_map.get("opening_duel_win_rate"),
                "first_kill_round_conversion": m_map.get("first_kill_round_conversion"),
                "first_death_round_recovery": m_map.get("first_death_round_recovery"),
                "mean_time_to_first_kill_seconds": pp.mean_time_to_first_kill_seconds,
                "limitations": list(ov.limitations),
            }
        finally:
            eng.close()

    def _t_get_economy_analysis(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        eng = CorpusTacticalEngine(self.settings)
        try:
            return eng.economy_analysis(tf).model_dump(mode="json")
        finally:
            eng.close()

    def _t_get_utility_findings(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        return self.toolkit.get_utility_findings(inp.team_id, filters=tf)

    def _t_get_utility_sequences(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        u_eng = CorpusUtilityEngine(self.settings)
        seqs = u_eng.sequences_and_coordination(tf, limit=15)
        return {
            "team_id": inp.team_id,
            "map_id": inp.map_id,
            "sequences": [s.model_dump(mode="json") for s in seqs],
            "limitations": [
                "Temporal ordering only; 8.0s co-occurrence does not prove intentional combo."
            ],
        }

    def _t_get_utility_placements(self, inp: UtilityPlacementsInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(team_id=inp.team_id, map_id=inp.map_id, side=inp.side)
        u_eng = CorpusUtilityEngine(self.settings)
        lib = u_eng.reference_library(tf, ability_id=inp.ability_id, limit=inp.limit)
        return lib.model_dump(mode="json")

    def _t_get_operator_profile(self, inp: PlayerScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        if inp.player_id == "__TEAM__" and inp.team_id:
            return (
                CorpusOperatorEngine(self.settings)
                .build_report(tf, generate_charts=False)
                .model_dump(mode="json")
            )
        return self.toolkit.get_operator_profile(inp.player_id, filters=tf)

    def _t_get_operator_patterns(self, inp: PlayerScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        if inp.player_id != "__TEAM__":
            tf = tf.model_copy(update={"player_id": inp.player_id})
        op_eng = CorpusOperatorEngine(self.settings)
        pats, vulns = op_eng.patterns_and_vulnerabilities(tf)
        repop = op_eng.repositioning(tf)
        return {
            "player_id": inp.player_id,
            "team_id": inp.team_id,
            "patterns": [p.model_dump(mode="json") for p in pats],
            "vulnerabilities": [v.model_dump(mode="json") for v in vulns],
            "repositioning": repop.model_dump(mode="json"),
        }

    def _t_get_utility_operator_interactions(self, inp: TeamScopedInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(
            team_id=inp.team_id,
            opponent_id=inp.opponent_id,
            map_id=inp.map_id,
            side=inp.side,
            game_patch=inp.game_patch,
            as_of_date=inp.as_of_date,
        )
        return CorpusInteractionEngine(self.settings).analyze(tf).model_dump(mode="json")

    def _t_compare_teams(self, inp: CompareTeamsInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(map_id=inp.map_id, as_of_date=inp.as_of_date)
        return self.toolkit.compare_entities(inp.team_a_id, inp.team_b_id, filters=tf)

    def _t_compare_players(self, inp: ComparePlayersInput) -> dict[str, Any]:
        self._require_stl()
        tf = _make_tactical_filters(map_id=inp.map_id, as_of_date=inp.as_of_date)
        tac = CorpusTacticalEngine(self.settings)
        try:
            pa = tac.player_profile(inp.player_a_id, filters=tf).model_dump(mode="json")
            pb = tac.player_profile(inp.player_b_id, filters=tf).model_dump(mode="json")
        finally:
            tac.close()
        op_comp = CorpusOperatorEngine(self.settings).compare_players(
            inp.player_a_id, inp.player_b_id, base_filters=tf
        )
        return {
            "player_a": pa,
            "player_b": pb,
            "operator_comparison": op_comp.model_dump(mode="json"),
            "limitations": list(op_comp.limitations),
        }

    def _t_get_model_information(self, inp: ModelInfoInput) -> dict[str, Any]:
        return self.toolkit.get_model_information(inp.model_id)

    def _t_get_approved_prediction(self, inp: PredictionInput) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if inp.target_id:
            payload["target_id"] = inp.target_id
        if inp.model_id:
            payload["model_id"] = inp.model_id
        if inp.feature_payload:
            payload["feature_payload"] = inp.feature_payload
        return self.toolkit.get_approved_prediction(inp.task, payload)

    def _t_explain_prediction(self, inp: PredictionInput) -> dict[str, Any]:
        res = self._t_get_approved_prediction(inp)
        return {
            "prediction_id": res.get("prediction_id"),
            "model_id": res.get("model_id"),
            "availability_status": res.get("availability_status"),
            "predicted_probabilities": res.get("predicted_probabilities"),
            "explanation_references": res.get("explanation_references", []),
            "known_limitations": res.get("known_limitations", []),
        }

    def _t_get_metric_definition(self, inp: MetricDefInput) -> dict[str, Any]:
        return self.toolkit.get_metric_definition(inp.metric_id)

    def _t_get_historical_evidence(self, inp: EvidenceLookupInput) -> dict[str, Any]:
        return self.toolkit.get_historical_evidence(inp.evidence_id)

    def _t_verify_claim(self, inp: VerifyClaimInput) -> dict[str, Any]:
        contracts = [EvidenceContract.model_validate(c) for c in inp.evidence_contracts]
        return self.toolkit.verify_claim(inp.claim, contracts)


class SafeToolExecutor:
    """Task 21 & 32 execution wrapper enforcing validation, timeouts, budgets & sanitization."""

    def __init__(
        self,
        registry: AgentToolRegistry,
        *,
        budget: ExecutionBudget | None = None,
    ) -> None:
        self.registry = registry
        self.budget = budget or ExecutionBudget()
        self.calls_made = 0
        self.records: list[ToolExecutionRecord] = []
        self._lock = threading.RLock()

    def execute(
        self,
        tool_name: str,
        raw_input: dict[str, Any],
        *,
        agent_id: str,
        task_id: str | None = None,
        allowed_tools: tuple[str, ...] | None = None,
        cancelled: bool = False,
    ) -> tuple[dict[str, Any], ToolExecutionRecord]:
        """Validate, authorize, time-bound, sanitize, and record a tool call."""
        call_id = f"tc_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        def _fail(status: str, msg: str) -> tuple[dict[str, Any], ToolExecutionRecord]:
            rec = ToolExecutionRecord(
                tool_call_id=call_id,
                tool_name=tool_name,
                agent_id=agent_id,
                task_id=task_id,
                status=status,  # type: ignore[arg-type]
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                input_summary={str(k): str(v)[:80] for k, v in raw_input.items()},
                error_message=redact_secrets(msg),
            )
            with self._lock:
                self.records.append(rec)
            return {"status": status, "error": redact_secrets(msg)}, rec

        if cancelled:
            return _fail("DENIED", "Workflow was cancelled prior to tool invocation.")

        denied_msg: str | None = None
        with self._lock:
            if self.calls_made >= self.budget.max_tool_calls:
                denied_msg = f"Tool budget exhausted ({self.budget.max_tool_calls} max calls)."
            elif allowed_tools is not None and tool_name not in allowed_tools:
                denied_msg = f"Agent `{agent_id}` is not authorized to invoke tool `{tool_name}`."
        if denied_msg is not None:
            return _fail("DENIED", denied_msg)

        try:
            spec = self.registry.get_spec(tool_name)
            schema = self.registry.get_schema(tool_name)
            validated = schema.model_validate(raw_input)
        except Exception as exc:
            return _fail("VALIDATION_ERROR", str(exc))

        budget_err: str | None = None
        with self._lock:
            if self.calls_made >= self.budget.max_tool_calls:
                budget_err = f"Tool budget exhausted ({self.budget.max_tool_calls} max calls)."
            else:
                self.calls_made += 1
        if budget_err is not None:
            return _fail("DENIED", budget_err)
        timeout_s = min(self.budget.tool_timeout_seconds, spec.timeout_seconds)

        try:
            if "GRID_STL_LOCAL_READ" in spec.required_permissions:
                with self.registry.stl_lock:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        fut = pool.submit(self.registry.invoke_raw, tool_name, validated)
                        raw_out = fut.result(timeout=timeout_s)
            else:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(self.registry.invoke_raw, tool_name, validated)
                    raw_out = fut.result(timeout=timeout_s)
        except FuturesTimeout:
            return _fail("TIMEOUT", f"Tool `{tool_name}` exceeded {timeout_s}s timeout.")
        except DataValidationError as exc:
            msg = str(exc)
            status = "UNAVAILABLE" if msg.startswith("UNAVAILABLE") else "FAILED"
            return _fail(status, msg)
        except StratXError as exc:
            return _fail("FAILED", str(exc))
        except Exception as exc:
            return _fail("FAILED", f"{type(exc).__name__}: {exc}")

        sanitized = _sanitize_untrusted(raw_out)
        serialized = json.dumps(sanitized, default=str)
        truncated = False
        max_chars = min(self.budget.max_tool_result_chars, spec.max_result_chars)
        if len(serialized) > max_chars:
            truncated = True
            sanitized = self._trim_payload(sanitized, max_chars)

        ev_refs = _extract_evidence_refs(sanitized)
        lims = _extract_limitations(sanitized)
        rec = ToolExecutionRecord(
            tool_call_id=call_id,
            tool_name=tool_name,
            agent_id=agent_id,
            task_id=task_id,
            status="SUCCESS",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            input_summary={str(k): str(v)[:80] for k, v in raw_input.items()},
            output_chars=len(serialized),
            truncated=truncated,
            evidence_refs=ev_refs[:20],
            limitations=lims[:10],
        )
        with self._lock:
            self.records.append(rec)
        return sanitized, rec

    def _trim_payload(self, obj: dict[str, Any], max_chars: int) -> dict[str, Any]:
        trimmed = dict(obj)
        for k, v in list(trimmed.items()):
            if isinstance(v, list) and len(v) > 12:
                trimmed[k] = v[:12]
        if len(json.dumps(trimmed, default=str)) > max_chars:
            trimmed["_truncated_note"] = f"Output compacted to <= {max_chars} chars."
        return trimmed


def _extract_evidence_refs(payload: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    sha = payload.get("dataset_commit_sha")
    if isinstance(sha, str) and sha:
        refs.append(f"dataset:{sha[:12]}")
    mid = payload.get("model_id")
    if isinstance(mid, str) and mid:
        refs.append(f"model:{mid}")
    pid = payload.get("prediction_id")
    if isinstance(pid, str) and pid:
        refs.append(f"pred:{pid}")
    for key in ("evidence_series_ids", "evidence_references", "evidence_refs"):
        val = payload.get(key)
        if isinstance(val, list):
            for x in val[:10]:
                refs.append(str(x))
    return list(dict.fromkeys(refs))


def _extract_limitations(payload: dict[str, Any]) -> list[str]:
    lims: list[str] = []
    for key in ("limitations", "statistical_limitations", "known_limitations"):
        val = payload.get(key)
        if isinstance(val, list):
            for item in val[:8]:
                lims.append(str(item))
    return list(dict.fromkeys(lims))
