"""Tasks 23, 26-29 & 37: High-level Agent Orchestration Service with Memory & Checkpoints."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from stratx.agents.config import ExecutionBudget
from stratx.agents.memory.repository import AgentStateRepository
from stratx.agents.orchestration.graph import CoachingLangGraph
from stratx.agents.schemas import (
    AgentFinding,
    AgentVerificationReport,
    BudgetUsage,
    CoachingReport,
    CounterRecommendation,
    ExecutionPlan,
    HumanReviewStatus,
    PracticeObjective,
    ScenarioComparisonFinding,
    TacticalWeakness,
    ToolExecutionRecord,
    WorkflowCheckpoint,
    WorkflowExecutionResult,
    WorkflowRequest,
    WorkflowTraceEvent,
    WorkflowType,
)
from stratx.agents.tools.registry import AgentToolRegistry
from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.knowledge.generation.provider import LLMProvider

_KNOWN_MAP_NAMES = (
    "ascent",
    "haven",
    "bind",
    "breeze",
    "corrode",
    "fracture",
    "icebox",
    "lotus",
    "pearl",
    "split",
    "sunset",
    "abyss",
    "summit",
)


class AgentOrchestrationService:
    """Facade coordinating LangGraph execution, session memory, checkpoints & reviews."""

    def __init__(
        self,
        settings: Settings,
        *,
        repository: AgentStateRepository | None = None,
        registry: AgentToolRegistry | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository or AgentStateRepository(settings)
        self.registry = registry or AgentToolRegistry(settings)
        self.graph = CoachingLangGraph(settings, registry=self.registry, llm_provider=llm_provider)

    def run_workflow(
        self, request: WorkflowRequest, *, llm_provider: LLMProvider | None = None
    ) -> WorkflowExecutionResult:
        """Execute a LangGraph coaching workflow, persisting session, checkpoint & traces."""
        wf_id = f"wf_{uuid.uuid4().hex[:10]}"
        session = self.repository.create_or_get_session(request.session_id)

        # Task 26 Multi-turn session context merge (never silently overriding explicit changes)
        eff_req = self._apply_session_context(request, session)

        initial_state: dict[str, Any] = {
            "workflow_id": wf_id,
            "session_id": session.session_id,
            "user_request": eff_req.query,
            "request_payload": eff_req.model_dump(mode="json"),
            "completed_tasks": [],
            "failed_tasks": [],
            "agent_findings": [],
            "tactical_weaknesses": [],
            "scenarios": [],
            "proposed_recommendations": [],
            "practice_objectives": [],
            "structured_results": [],
            "ml_predictions": [],
            "conflicts": [],
            "traces": [],
            "errors": [],
            "budget": eff_req.budget.model_dump(mode="json"),
            "budget_usage": {},
            "revision_count": 0,
            "cancelled": False,
            "started_perf": time.perf_counter(),
        }

        if llm_provider is not None:
            self.graph.set_run_provider(wf_id, llm_provider)
        try:
            final_state = self.graph.compiled.invoke(
                initial_state,
                config={"configurable": {"thread_id": wf_id}},
            )
        finally:
            self.graph.release_executor(wf_id)

        result = self._state_to_result(wf_id, session.session_id, eff_req, final_state)

        # Persist Checkpoint, Traces & Session State (Task 27, 28, 34)
        cp = WorkflowCheckpoint(
            workflow_id=wf_id,
            session_id=session.session_id,
            workflow_type=result.workflow_type,
            dataset_version=result.dataset_version,
            execution_status=result.execution_status,
            human_review_status=result.human_review_status,
            state_json={k: v for k, v in dict(final_state).items() if k != "started_perf"},
            completed_tasks=result.completed_tasks,
            failed_tasks=result.failed_tasks,
            failure_reason="; ".join(result.errors) if result.errors else None,
        )
        self.repository.save_checkpoint(cp)
        self.repository.save_traces(result.traces)
        self._update_session(session.session_id, eff_req, result)
        return result

    def _apply_session_context(self, req: WorkflowRequest, sess: Any) -> WorkflowRequest:
        upd = req.model_copy(deep=True)
        q_low = req.query.lower()

        # Inherit entities from active session if omitted in follow-up
        if not upd.team_id and sess.selected_team_ids:
            upd.team_id = sess.selected_team_ids[0]
        if not upd.player_id and sess.selected_player_ids:
            upd.player_id = sess.selected_player_ids[0]
        if not upd.user_composition and sess.user_composition:
            upd.user_composition = list(sess.user_composition)

        # Follow-up triggers ("Focus only on Ascent", "Remove unsupported predictions", etc.)
        for m in _KNOWN_MAP_NAMES:
            if re.search(rf"\bonly\s+(?:on\s+)?{m}\b|\bfocus\s+on\s+{m}\b", q_low):
                upd.map_id = m
                break
        if "remove" in q_low and "prediction" in q_low:
            upd.include_predictions = False
        if "shorter" in q_low or "short report" in q_low:
            upd.short_report = True
        if "attack" in q_low and "defence" not in q_low and "defense" not in q_low:
            upd.side = upd.side or "ATTACK"
        elif ("defence" in q_low or "defense" in q_low) and "attack" not in q_low:
            upd.side = upd.side or "DEFENCE"
        return upd

    def _update_session(
        self, session_id: str, req: WorkflowRequest, res: WorkflowExecutionResult
    ) -> None:
        sess = self.repository.create_or_get_session(session_id)
        ent = res.resolved_entities
        teams = list(dict.fromkeys(sess.selected_team_ids + list(ent.get("team_ids", []))))
        if req.team_id and req.team_id not in teams:
            teams.insert(0, req.team_id)
        players = list(dict.fromkeys(sess.selected_player_ids + list(ent.get("player_ids", []))))
        maps = list(dict.fromkeys(([req.map_id] if req.map_id else []) + sess.selected_maps))
        evs = list(
            dict.fromkeys(
                sess.evidence_refs + (res.report.evidence_references if res.report else [])
            )
        )[:40]
        updated = sess.model_copy(
            update={
                "selected_team_ids": teams[:6],
                "selected_player_ids": players[:6],
                "selected_maps": maps[:6],
                "historical_filters": {
                    "map_id": req.map_id,
                    "side": req.side,
                    "game_patch": req.game_patch,
                    "as_of_date": req.as_of_date,
                },
                "user_composition": req.user_composition or sess.user_composition,
                "previous_queries": (sess.previous_queries + [req.query])[-20:],
                "report_ids": (sess.report_ids + ([res.report.report_id] if res.report else []))[
                    -20:
                ],
                "evidence_refs": evs,
                "workflow_ids": (sess.workflow_ids + [res.workflow_id])[-20:],
            }
        )
        self.repository.save_session(updated)

    def _state_to_result(
        self,
        wf_id: str,
        session_id: str,
        req: WorkflowRequest,
        st: dict[str, Any],
    ) -> WorkflowExecutionResult:
        plan_raw = st.get("execution_plan")
        ver_raw = st.get("verification_results")
        rep_raw = st.get("final_report")
        usage_raw = st.get("budget_usage")
        wf_type: WorkflowType = st.get("workflow_type") or req.workflow_type or "direct_question"
        return WorkflowExecutionResult(
            workflow_id=wf_id,
            session_id=session_id,
            workflow_type=wf_type,
            execution_status=st.get("execution_status", "COMPLETED"),
            human_review_status=st.get("human_approval_status", "NOT_REQUIRED"),
            resolved_entities=st.get("resolved_entities", {}),
            available_capabilities=st.get("available_capabilities", {}),
            plan=ExecutionPlan.model_validate(plan_raw) if plan_raw else None,
            completed_tasks=list(st.get("completed_tasks", [])),
            failed_tasks=list(st.get("failed_tasks", [])),
            findings=[AgentFinding.model_validate(f) for f in st.get("agent_findings", [])],
            weaknesses=[
                TacticalWeakness.model_validate(w) for w in st.get("tactical_weaknesses", [])
            ],
            scenarios=[
                ScenarioComparisonFinding.model_validate(s) for s in st.get("scenarios", [])
            ],
            recommendations=[
                CounterRecommendation.model_validate(r)
                for r in st.get("proposed_recommendations", [])
            ],
            practice_objectives=[
                PracticeObjective.model_validate(p) for p in st.get("practice_objectives", [])
            ],
            verification=AgentVerificationReport.model_validate(ver_raw) if ver_raw else None,
            report=CoachingReport.model_validate(rep_raw) if rep_raw else None,
            tool_executions=[
                ToolExecutionRecord.model_validate(t) for t in st.get("tool_executions", [])
            ],
            traces=[WorkflowTraceEvent.model_validate(tr) for tr in st.get("traces", [])],
            budget_usage=BudgetUsage.model_validate(usage_raw) if usage_raw else BudgetUsage(),
            limitations=list(st.get("execution_plan", {}).get("skipped_unsupported", [])),
            errors=list(st.get("errors", [])),
            dataset_version=str(st.get("dataset_version", "unknown")),
        )

    # --- Task 28 & 29 Checkpoint Resume / Cancel / Human Review ---

    def resume_workflow(self, workflow_id: str) -> WorkflowExecutionResult:
        """Resume an interrupted or revision-requested workflow checking dataset version."""
        from stratx.storage.analytical import resolve_analytical_paths

        has_stl = resolve_analytical_paths(self.settings).duckdb_path.is_file()
        expected_ver = "af2355877299" if has_stl else "SYNTHETIC_OR_EMPTY"
        cp = self.repository.get_checkpoint(workflow_id, expected_dataset_version=expected_ver)
        if cp.execution_status == "CANCELLED":
            raise DataValidationError(f"Workflow `{workflow_id}` was cancelled and cannot resume.")
        st = dict(cp.state_json)
        req = WorkflowRequest.model_validate(st["request_payload"])
        if cp.execution_status == "COMPLETED" and st.get("final_report"):
            return self._state_to_result(workflow_id, cp.session_id, req, st)

        # Resume from persisted partial state skipping already completed tasks
        st["started_perf"] = time.perf_counter()
        try:
            resumed_state = self.graph.compiled.invoke(
                st,
                config={"configurable": {"thread_id": f"{workflow_id}_res_{uuid.uuid4().hex[:4]}"}},
            )
        finally:
            self.graph.release_executor(workflow_id)

        result = self._state_to_result(workflow_id, cp.session_id, req, resumed_state)
        self.repository.save_checkpoint(
            cp.model_copy(
                update={
                    "execution_status": result.execution_status,
                    "completed_tasks": result.completed_tasks,
                    "state_json": {
                        k: v for k, v in dict(resumed_state).items() if k != "started_perf"
                    },
                }
            )
        )
        return result

    def cancel_workflow(self, workflow_id: str) -> WorkflowCheckpoint:
        return self.repository.cancel_workflow(workflow_id)

    def submit_human_review(
        self,
        workflow_id: str,
        *,
        decision: HumanReviewStatus,
        note: str | None = None,
    ) -> WorkflowCheckpoint:
        return self.repository.update_human_review(workflow_id, decision=decision, note=note)

    # --- Task 23 Predefined Workflow Entrypoints ---

    def opponent_scouting(
        self,
        team_id: str,
        *,
        map_id: str | None = None,
        opponent_id: str | None = None,
        session_id: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> WorkflowExecutionResult:
        return self.run_workflow(
            WorkflowRequest(
                query=f"Scout team {team_id}" + (f" on {map_id}" if map_id else ""),
                workflow_type="opponent_scouting",
                team_id=team_id,
                opponent_id=opponent_id,
                map_id=map_id,
                session_id=session_id,
                budget=budget or ExecutionBudget(),
            )
        )

    def prepare_match(
        self,
        team_id: str,
        *,
        map_id: str | None = None,
        user_composition: list[str] | None = None,
        require_human_review: bool = False,
        session_id: str | None = None,
    ) -> WorkflowExecutionResult:
        return self.run_workflow(
            WorkflowRequest(
                query=f"Full coaching preparation report against team {team_id}"
                + (f" on {map_id}" if map_id else ""),
                workflow_type="full_coaching_report",
                team_id=team_id,
                map_id=map_id,
                user_composition=user_composition or [],
                require_human_review=require_human_review,
                session_id=session_id,
            )
        )
