"""Tasks 5 & 6: Supervisor routing, dynamic DAG task planning & budget/cycle validation."""

from __future__ import annotations

import re
import uuid
from typing import Any

from stratx.agents.config import AGENT_REGISTRY, ExecutionBudget
from stratx.agents.schemas import ExecutionPlan, PlannedTask, WorkflowRequest, WorkflowType
from stratx.agents.tools.registry import AgentToolRegistry
from stratx.core.exceptions import DataValidationError

_SUPPORTED_DIRECT_KEYWORDS = (
    "credit cost",
    "win rate",
    "how many",
    "what is the definition",
    "metric definition",
    "predict series",
    "series id",
)

_UNSUPPORTED_PURE_RE = re.compile(
    r"(bombsite|a\s+or\s+b\s+site|a\s+site\s+or\s+b\s+site|plant\s+site|"
    r"landing\s+coord|projectile\s+landing|lineup\s+pixel|live\s+in-round|current\s+round)",
    re.IGNORECASE,
)


def validate_plan_dag(
    plan: ExecutionPlan,
    *,
    budget: ExecutionBudget,
    tool_registry: AgentToolRegistry,
) -> ExecutionPlan:
    """Reject unknown agents/tools, budget overflows, and cyclic task dependencies."""
    if len(plan.tasks) > budget.max_tasks:
        raise DataValidationError(
            f"ExecutionPlan exceeds max_tasks budget ({len(plan.tasks)} > {budget.max_tasks})."
        )
    valid_agents = {a.agent_id: set(a.allowed_tools) for a in AGENT_REGISTRY}
    distinct_agents = {t.assigned_agent for t in plan.tasks}
    if len(distinct_agents) > budget.max_agents:
        raise DataValidationError(
            f"ExecutionPlan exceeds max_agents budget ({len(distinct_agents)} > "
            f"{budget.max_agents})."
        )

    task_map = {t.task_id: t for t in plan.tasks}
    if len(task_map) != len(plan.tasks):
        raise DataValidationError("ExecutionPlan contains duplicate task_id entries.")

    for t in plan.tasks:
        if t.assigned_agent not in valid_agents:
            raise DataValidationError(f"Unknown specialist agent `{t.assigned_agent}` in plan.")
        allowed = valid_agents[t.assigned_agent]
        for tool in t.required_tools:
            tool_registry.get_spec(tool)
            if tool not in allowed:
                raise DataValidationError(
                    f"Agent `{t.assigned_agent}` is not permitted to plan tool `{tool}`."
                )
        for dep in t.dependencies:
            if dep not in task_map:
                raise DataValidationError(f"Task `{t.task_id}` depends on unknown task `{dep}`.")

    # Kahn's topological cycle detection
    in_deg = {t.task_id: len(t.dependencies) for t in plan.tasks}
    children: dict[str, list[str]] = {t.task_id: [] for t in plan.tasks}
    for t in plan.tasks:
        for dep in t.dependencies:
            children[dep].append(t.task_id)
    queue = [tid for tid, deg in in_deg.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in children[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    if visited != len(plan.tasks):
        raise DataValidationError("Circular dependency detected inside ExecutionPlan DAG.")
    return plan


class SupervisorPlanner:
    """Deterministic supervisor choosing minimal sufficient workflow + bounded DAG."""

    def __init__(self, tool_registry: AgentToolRegistry) -> None:
        self.tool_registry = tool_registry

    def classify_workflow(
        self,
        req: WorkflowRequest,
        resolved: dict[str, Any],
    ) -> WorkflowType:
        if req.workflow_type is not None:
            return req.workflow_type
        q_low = req.query.lower()
        t_ids = list(resolved.get("team_ids", []))
        p_ids = list(resolved.get("player_ids", []))
        if len(t_ids) >= 2 and ("compare" in q_low or " vs " in q_low):
            return "team_comparison"
        if len(p_ids) >= 2 and ("compare" in q_low or " vs " in q_low):
            return "player_comparison"
        if any(k in q_low for k in ("full report", "coaching report", "prepare", "prep")):
            return "full_coaching_report"
        if any(k in q_low for k in ("counter", "strategy", "how should we play", "weakness")):
            return "counter_strategy"
        if "scenario" in q_low:
            return "scenario_analysis"
        if any(tok in q_low for tok in _SUPPORTED_DIRECT_KEYWORDS) and not any(
            heavy in q_low for heavy in ("report", "counter", "prepare", "prep", "profile")
        ):
            return "direct_question"
        if "operator" in q_low or "awp" in q_low:
            return "operator_analysis"
        if "utility" in q_low or "ability" in q_low or "smoke" in q_low or "flash" in q_low:
            return "utility_analysis"
        if "map" in q_low and req.map_id and not any(w in q_low for w in ("utility", "operator")):
            return "map_preparation"
        if p_ids and not t_ids:
            return "player_profiling"
        if t_ids:
            return "opponent_scouting"
        return "direct_question"

    def build_plan(
        self,
        req: WorkflowRequest,
        resolved: dict[str, Any],
        capabilities: dict[str, Any],
    ) -> ExecutionPlan:
        """Build a dependency-validated, minimal-sufficient DAG for the request."""
        plan_id = f"plan_{uuid.uuid4().hex[:10]}"
        wf_type = self.classify_workflow(req, resolved)
        q_low = req.query.lower()
        has_stl = bool(capabilities.get("duckdb_corpus_available"))
        skipped: list[str] = []

        if _UNSUPPORTED_PURE_RE.search(req.query):
            skipped.append(
                "Requested A/B/C bombsite labels, projectile landing coordinates, or live "
                "in-round telemetry which are absent from verified GRID_STL_OFFICIAL feeds."
            )

        team_ids = list(resolved.get("team_ids", []))
        player_ids = list(resolved.get("player_ids", []))
        map_ids = list(resolved.get("map_ids", []))
        primary_team = req.team_id or (team_ids[0] if team_ids else None)
        opponent_team = req.opponent_id or (team_ids[1] if len(team_ids) > 1 else None)
        primary_player = req.player_id or (player_ids[0] if player_ids else None)
        primary_map = req.map_id or (map_ids[0] if map_ids else None)

        tasks: list[PlannedTask] = []
        fast_path = False

        if wf_type == "direct_question":
            fast_path = True
            # Route minimal direct deterministic tool instead of spawning full multi-agent DAG
            if "series" in q_low and re.search(r"\b\d{6,8}\b", req.query):
                sm = re.search(r"\b(\d{6,8})\b", req.query)
                tasks.append(
                    PlannedTask(
                        task_id="direct_predict",
                        objective="Execute single approved ML prediction directly.",
                        assigned_agent="prediction_agent",
                        required_inputs={"task": "series", "target_id": sm.group(1) if sm else ""},
                        required_tools=["get_approved_prediction", "explain_prediction"],
                        parallel_group="stage_1",
                        expected_output="StandardizedPrediction + feature attributions",
                        priority=1,
                        completion_criteria="Approved model inference or explicit UNAVAILABLE.",
                    )
                )
            elif primary_team and has_stl:
                tasks.append(
                    PlannedTask(
                        task_id="direct_team_lookup",
                        objective="Retrieve deterministic team profile metrics directly.",
                        assigned_agent="scouting_agent",
                        required_inputs={"team_id": primary_team, "map_id": primary_map},
                        required_tools=["get_team_profile"],
                        parallel_group="stage_1",
                        expected_output="Exact team metrics, CIs, and evidence refs",
                        priority=1,
                        completion_criteria="CorpusTeamOverview payload returned.",
                    )
                )
            elif primary_player and has_stl:
                tasks.append(
                    PlannedTask(
                        task_id="direct_player_lookup",
                        objective="Retrieve deterministic player profile metrics directly.",
                        assigned_agent="player_agent",
                        required_inputs={"player_id": primary_player, "map_id": primary_map},
                        required_tools=["get_player_profile"],
                        parallel_group="stage_1",
                        expected_output="Exact player profile with team stint attribution",
                        priority=1,
                        completion_criteria="CorpusPlayerProfile returned.",
                    )
                )
            else:
                tasks.append(
                    PlannedTask(
                        task_id="direct_rag_lookup",
                        objective="Query verified knowledge base & domain specs directly.",
                        assigned_agent="strategy_agent",
                        required_inputs={"query": req.query},
                        required_tools=["search_knowledge"],
                        parallel_group="stage_1",
                        expected_output="GroundedContext hits & citations",
                        priority=1,
                        completion_criteria="Knowledge context returned cleanly.",
                    )
                )
            plan = ExecutionPlan(
                plan_id=plan_id,
                workflow_type=wf_type,
                fast_path_single_tool=True,
                rationale=(
                    "Supervisor routed simple factual/numerical question to a minimal "
                    "single-tool path without invoking unnecessary specialist agents."
                ),
                tasks=tasks,
                skipped_unsupported=skipped,
            )
            return validate_plan_dag(plan, budget=req.budget, tool_registry=self.tool_registry)

        # Complex multi-stage coaching workflows (parallel specialists -> synthesis -> audit)
        stage1_ids: list[str] = []

        if wf_type == "team_comparison" and len(team_ids) >= 2:
            tasks.append(
                PlannedTask(
                    task_id="task_compare_teams",
                    objective=f"Compare teams {team_ids[0]} vs {team_ids[1]} statistically.",
                    assigned_agent="scouting_agent",
                    required_inputs={
                        "team_a_id": team_ids[0],
                        "team_b_id": team_ids[1],
                        "map_id": primary_map,
                    },
                    required_tools=["compare_teams"],
                    parallel_group="stage_1",
                    expected_output="Side-by-side CorpusComparison metrics",
                    priority=1,
                    completion_criteria="Both team profiles compared cleanly.",
                )
            )
            stage1_ids.append("task_compare_teams")
        elif wf_type == "player_comparison" and (
            len(player_ids) >= 2 or (req.player_id and req.compare_player_id)
        ):
            pa = req.player_id or player_ids[0]
            pb = req.compare_player_id or player_ids[1]
            tasks.append(
                PlannedTask(
                    task_id="task_compare_players",
                    objective=f"Compare players {pa} vs {pb} cleanly.",
                    assigned_agent="player_agent",
                    required_inputs={"player_a_id": pa, "player_b_id": pb, "map_id": primary_map},
                    required_tools=["compare_players"],
                    parallel_group="stage_1",
                    expected_output="General & Operator comparison metrics",
                    priority=1,
                    completion_criteria="Player comparison completed cleanly.",
                )
            )
            stage1_ids.append("task_compare_players")

        if (
            wf_type
            in {
                "opponent_scouting",
                "map_preparation",
                "counter_strategy",
                "scenario_analysis",
                "full_coaching_report",
            }
            and primary_team
        ):
            tasks.append(
                PlannedTask(
                    task_id="task_scouting",
                    objective=(
                        f"Analyze team {primary_team} tactical, side, opening & economy play."
                    ),
                    assigned_agent="scouting_agent",
                    required_inputs={
                        "team_id": primary_team,
                        "opponent_id": opponent_team,
                        "map_id": primary_map,
                    },
                    required_tools=[
                        "get_team_profile",
                        "get_map_performance",
                        "get_attack_tendencies",
                        "get_defence_tendencies",
                        "get_opening_engagements",
                        "get_economy_analysis",
                    ],
                    parallel_group="stage_1",
                    expected_output="Tactical findings + DEFF/FDR weaknesses",
                    priority=1,
                    completion_criteria="Verified tactical metrics produced.",
                )
            )
            stage1_ids.append("task_scouting")

        if wf_type in {
            "utility_analysis",
            "map_preparation",
            "counter_strategy",
            "full_coaching_report",
            "opponent_scouting",
        } and (primary_team or primary_map):
            tasks.append(
                PlannedTask(
                    task_id="task_utility",
                    objective="Analyze ability usage, timing, sequences & activation_origin bins.",
                    assigned_agent="utility_agent",
                    required_inputs={"team_id": primary_team, "map_id": primary_map},
                    required_tools=[
                        "get_utility_findings",
                        "get_utility_sequences",
                        "get_utility_placements",
                    ],
                    parallel_group="stage_1",
                    expected_output="Utility usage findings (activation_origin only)",
                    priority=2,
                    completion_criteria="Utility report + sequence candidates built.",
                )
            )
            stage1_ids.append("task_utility")

        if wf_type in {
            "operator_analysis",
            "counter_strategy",
            "full_coaching_report",
            "opponent_scouting",
        } and (primary_team or primary_player):
            tasks.append(
                PlannedTask(
                    task_id="task_operator",
                    objective="Profile confirmed Operator POSSESSION/KILL usage & interactions.",
                    assigned_agent="operator_agent",
                    required_inputs={"team_id": primary_team, "player_id": primary_player},
                    required_tools=[
                        "get_operator_profile",
                        "get_operator_patterns",
                        "get_utility_operator_interactions",
                    ],
                    parallel_group="stage_1",
                    expected_output="Operator findings preserving observation category",
                    priority=2,
                    completion_criteria="Operator metrics & interaction caveats collected.",
                )
            )
            stage1_ids.append("task_operator")

        if wf_type in {"player_profiling", "full_coaching_report"} and primary_player:
            tasks.append(
                PlannedTask(
                    task_id="task_player",
                    objective=f"Profile player {primary_player} with historical team stint splits.",
                    assigned_agent="player_agent",
                    required_inputs={"player_id": primary_player, "map_id": primary_map},
                    required_tools=["get_player_profile"],
                    parallel_group="stage_1",
                    expected_output="Player stint & combat stats",
                    priority=2,
                    completion_criteria="Player profile computed cleanly.",
                )
            )
            stage1_ids.append("task_player")

        if req.include_predictions and wf_type in {
            "full_coaching_report",
            "counter_strategy",
            "map_preparation",
            "opponent_scouting",
        }:
            tasks.append(
                PlannedTask(
                    task_id="task_prediction",
                    objective="Evaluate approved ML model availability & baseline contrasts.",
                    assigned_agent="prediction_agent",
                    required_inputs={"query": req.query, "team_id": primary_team},
                    required_tools=["get_model_information", "get_approved_prediction"],
                    dependencies=list(stage1_ids[:1]),
                    parallel_group="stage_2",
                    conditional=True,
                    expected_output="Approved prediction or explicit abstention",
                    priority=3,
                    completion_criteria="Approved model status & prediction/abstention returned.",
                )
            )

        if wf_type in {
            "counter_strategy",
            "map_preparation",
            "full_coaching_report",
            "opponent_scouting",
            "scenario_analysis",
        }:
            strat_deps = list(stage1_ids)
            if any(t.task_id == "task_prediction" for t in tasks):
                strat_deps.append("task_prediction")
            tasks.append(
                PlannedTask(
                    task_id="task_strategy",
                    objective="Synthesize prioritized recommendations, scenarios & scrim plan.",
                    assigned_agent="strategy_agent",
                    required_inputs={
                        "user_composition": req.user_composition,
                        "map_id": primary_map,
                    },
                    required_tools=["search_knowledge"],
                    dependencies=strat_deps,
                    parallel_group="stage_3",
                    expected_output="Prioritized CounterRecommendations + PracticeObjectives",
                    priority=4,
                    completion_criteria="Grounded recommendations generated.",
                )
            )

        ver_deps = [t.task_id for t in tasks]
        tasks.append(
            PlannedTask(
                task_id="task_verify",
                objective="Verify numbers, evidence refs, conflicts & causal language.",
                assigned_agent="evidence_agent",
                required_inputs={},
                required_tools=["verify_claim"],
                dependencies=ver_deps,
                parallel_group="stage_4",
                expected_output="AgentVerificationReport + ConflictFindings",
                priority=5,
                completion_criteria="Verification & critic revision complete.",
            )
        )
        tasks.append(
            PlannedTask(
                task_id="task_report",
                objective="Assemble verified structured coaching report.",
                assigned_agent="report_agent",
                required_inputs={"short_report": req.short_report},
                required_tools=[],
                dependencies=["task_verify"],
                parallel_group="stage_5",
                expected_output="CoachingReport (JSON, Markdown, text)",
                priority=6,
                completion_criteria="Final CoachingReport produced cleanly.",
            )
        )

        plan = ExecutionPlan(
            plan_id=plan_id,
            workflow_type=wf_type,
            fast_path_single_tool=fast_path,
            rationale=(
                f"Supervisor scheduled {len(stage1_ids)} independent Stage-1 specialist task(s) "
                f"in parallel followed by conditional ML/strategy synthesis, deterministic "
                f"verification, and structured report assembly for `{wf_type}`."
            ),
            tasks=tasks[: req.budget.max_tasks],
            skipped_unsupported=skipped,
        )
        return validate_plan_dag(plan, budget=req.budget, tool_registry=self.tool_registry)
