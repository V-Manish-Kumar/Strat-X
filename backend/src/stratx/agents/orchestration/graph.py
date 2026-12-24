"""Task 22: Explicit inspectable LangGraph multi-agent orchestration workflow."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from stratx.agents.config import AGENT_REGISTRY, ExecutionBudget, assess_agent_readiness
from stratx.agents.orchestration.planner import SupervisorPlanner
from stratx.agents.recommendations.verifier import (
    build_coaching_report,
    critic_revise,
    verify_evidence_and_conflicts,
)
from stratx.agents.schemas import (
    ExecutionPlan,
    PlannedTask,
    WorkflowRequest,
    WorkflowTraceEvent,
)
from stratx.agents.specialists.runner import SpecialistOutput, execute_specialist_task
from stratx.agents.state import AgentGraphState
from stratx.agents.tools.registry import AgentToolRegistry, SafeToolExecutor
from stratx.core.config import Settings
from stratx.knowledge.generation.provider import LLMProvider

_AGENT_ALLOWED_MAP: dict[str, tuple[str, ...]] = {
    a.agent_id: a.allowed_tools for a in AGENT_REGISTRY
}


def _trace(
    state: AgentGraphState,
    *,
    step_name: str,
    agent_id: str,
    status: str,
    duration_ms: float = 0.0,
    task_id: str | None = None,
    tool_name: str | None = None,
    decision_summary: str = "",
    error_category: str | None = None,
) -> WorkflowTraceEvent:
    return WorkflowTraceEvent(
        event_id=f"tr_{uuid.uuid4().hex[:10]}",
        workflow_id=str(state.get("workflow_id", "unknown")),
        session_id=str(state.get("session_id", "unknown")),
        step_name=step_name,
        agent_id=agent_id,
        task_id=task_id,
        tool_name=tool_name,
        status=status,
        duration_ms=round(duration_ms, 3),
        error_category=error_category,
        decision_summary=decision_summary[:300],
    )


class CoachingLangGraph:
    """Stateful LangGraph supervisor-specialist orchestration graph."""

    def __init__(
        self,
        settings: Settings,
        *,
        registry: AgentToolRegistry | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry or AgentToolRegistry(settings)
        self.planner = SupervisorPlanner(self.registry)
        self.llm_provider = llm_provider
        self.checkpointer = MemorySaver()
        self._executor_holder: dict[str, SafeToolExecutor] = {}
        self._run_llm_providers: dict[str, LLMProvider] = {}
        self.compiled = self._compile_graph()

    def _get_executor(self, state: AgentGraphState) -> SafeToolExecutor:
        wid = str(state["workflow_id"])
        if wid not in self._executor_holder:
            budget = ExecutionBudget.model_validate(state.get("budget") or {})
            self._executor_holder[wid] = SafeToolExecutor(self.registry, budget=budget)
        return self._executor_holder[wid]

    def set_run_provider(self, workflow_id: str, provider: LLMProvider | None) -> None:
        if provider is not None:
            self._run_llm_providers[workflow_id] = provider

    def release_executor(self, workflow_id: str) -> None:
        self._executor_holder.pop(workflow_id, None)
        self._run_llm_providers.pop(workflow_id, None)

    def mermaid_diagram(self) -> str:
        """Export live compiled LangGraph Mermaid diagram for documentation."""
        return str(self.compiled.get_graph().draw_mermaid())

    def _compile_graph(self) -> Any:
        builder: StateGraph[AgentGraphState] = StateGraph(AgentGraphState)
        builder.add_node("validate_request", self._n_validate_request)
        builder.add_node("resolve_entities", self._n_resolve_entities)
        builder.add_node("assess_capabilities", self._n_assess_capabilities)
        builder.add_node("supervisor_plan", self._n_supervisor_plan)
        builder.add_node("finalize_blocked", self._n_finalize_blocked)
        builder.add_node("execute_direct", self._n_execute_direct)
        builder.add_node("execute_specialists", self._n_execute_specialists)
        builder.add_node("prediction_stage", self._n_prediction_stage)
        builder.add_node("strategy_stage", self._n_strategy_stage)
        builder.add_node("evidence_verify", self._n_evidence_verify)
        builder.add_node("critic_revise", self._n_critic_revise)
        builder.add_node("report_generate", self._n_report_generate)
        builder.add_node("human_review_gate", self._n_human_review_gate)

        builder.add_edge(START, "validate_request")
        builder.add_conditional_edges(
            "validate_request",
            lambda st: "blocked" if st.get("blocked_reason") else "ok",
            {"blocked": "finalize_blocked", "ok": "resolve_entities"},
        )
        builder.add_edge("resolve_entities", "assess_capabilities")
        builder.add_edge("assess_capabilities", "supervisor_plan")
        builder.add_conditional_edges(
            "supervisor_plan",
            self._route_after_plan,
            {
                "blocked": "finalize_blocked",
                "direct": "execute_direct",
                "multi": "execute_specialists",
            },
        )
        builder.add_edge("finalize_blocked", END)
        builder.add_edge("execute_direct", "evidence_verify")
        builder.add_edge("execute_specialists", "prediction_stage")
        builder.add_edge("prediction_stage", "strategy_stage")
        builder.add_edge("strategy_stage", "evidence_verify")
        builder.add_conditional_edges(
            "evidence_verify",
            self._route_after_verify,
            {"revise": "critic_revise", "report": "report_generate"},
        )
        builder.add_edge("critic_revise", "evidence_verify")
        builder.add_conditional_edges(
            "report_generate",
            lambda st: (
                "review" if st.get("request_payload", {}).get("require_human_review") else "done"
            ),
            {"review": "human_review_gate", "done": END},
        )
        builder.add_edge("human_review_gate", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _route_after_plan(self, state: AgentGraphState) -> str:
        if state.get("blocked_reason") or state.get("cancelled"):
            return "blocked"
        plan = state.get("execution_plan", {})
        if not plan.get("tasks"):
            return "blocked"
        return "direct" if plan.get("fast_path_single_tool") else "multi"

    def _route_after_verify(self, state: AgentGraphState) -> str:
        budget = ExecutionBudget.model_validate(state.get("budget") or {})
        rev_cnt = int(state.get("revision_count", 0))
        if state.get("revision_needed") and rev_cnt < budget.max_revision_cycles:
            return "revise"
        return "report"

    # --- Graph Nodes ---

    def _n_validate_request(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = WorkflowRequest.model_validate(state["request_payload"])
        traces = list(state.get("traces", []))
        if not req.query.strip():
            msg = "Query must not be blank."
            traces.append(
                _trace(
                    state,
                    step_name="validate_request",
                    agent_id="supervisor",
                    status="BLOCKED",
                    error_category="ValidationError",
                    decision_summary=msg,
                ).model_dump(mode="json")
            )
            return {"blocked_reason": msg, "execution_status": "BLOCKED", "traces": traces}
        if state.get("cancelled"):
            return {
                "blocked_reason": "Workflow cancelled.",
                "execution_status": "CANCELLED",
                "traces": traces,
            }
        traces.append(
            _trace(
                state,
                step_name="validate_request",
                agent_id="supervisor",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=f"Validated query ({len(req.query)} chars).",
            ).model_dump(mode="json")
        )
        return {"execution_status": "RUNNING", "traces": traces}

    def _n_resolve_entities(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = WorkflowRequest.model_validate(state["request_payload"])
        ex = self._get_executor(state)
        parsed, rec = ex.execute(
            "resolve_entity",
            {"query": req.query},
            agent_id="supervisor",
            allowed_tools=_AGENT_ALLOWED_MAP["supervisor"],
            cancelled=bool(state.get("cancelled")),
        )
        traces = list(state.get("traces", []))
        errors = list(state.get("errors", []))
        if parsed.get("injection_flags"):
            msg = "Blocked: query triggered prompt/SQL-injection security guard."
            traces.append(
                _trace(
                    state,
                    step_name="resolve_entities",
                    agent_id="supervisor",
                    tool_name="resolve_entity",
                    status="BLOCKED",
                    error_category="SecurityPromptInjection",
                    decision_summary=msg,
                ).model_dump(mode="json")
            )
            return {
                "blocked_reason": msg,
                "execution_status": "BLOCKED",
                "resolved_entities": parsed,
                "traces": traces,
                "errors": errors + [msg],
            }

        flt = parsed.get("filters", {})
        teams = list(flt.get("team_ids", []))
        players = list(flt.get("player_ids", []))
        maps = list(flt.get("map_ids", []))
        if req.team_id and req.team_id not in teams:
            teams.insert(0, req.team_id)
        if req.opponent_id and req.opponent_id not in teams:
            teams.append(req.opponent_id)
        if req.player_id and req.player_id not in players:
            players.insert(0, req.player_id)
        if req.map_id and req.map_id.lower() not in maps:
            maps.insert(0, req.map_id.lower())

        resolved = {
            "intent": parsed.get("intent"),
            "team_ids": teams,
            "player_ids": players,
            "map_ids": maps,
            "agent_ids": flt.get("agent_ids", []),
            "ability_ids": flt.get("ability_ids", []),
            "ambiguity_warnings": parsed.get("ambiguity_warnings", []),
            "unsupported_reason": parsed.get("unsupported_reason"),
            "raw_entities": parsed.get("resolved_entities", []),
        }
        traces.append(
            _trace(
                state,
                step_name="resolve_entities",
                agent_id="supervisor",
                tool_name="resolve_entity",
                status=rec.status,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=f"teams={teams[:3]}, players={players[:3]}, maps={maps[:3]}",
            ).model_dump(mode="json")
        )
        return {
            "resolved_entities": resolved,
            "map_filters": maps,
            "traces": traces,
            "tool_executions": [r.model_dump(mode="json") for r in ex.records],
        }

    def _n_assess_capabilities(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        caps = assess_agent_readiness(self.settings)
        traces = list(state.get("traces", []))
        traces.append(
            _trace(
                state,
                step_name="assess_capabilities",
                agent_id="supervisor",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=(
                    f"scope={caps['corpus_scope']}, approved_ml={caps['approved_ml_count']}"
                ),
            ).model_dump(mode="json")
        )
        return {
            "available_capabilities": caps,
            "dataset_version": (
                "af2355877299" if caps.get("duckdb_corpus_available") else "SYNTHETIC_OR_EMPTY"
            ),
            "traces": traces,
        }

    def _n_supervisor_plan(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = WorkflowRequest.model_validate(state["request_payload"])
        resolved = state.get("resolved_entities", {})
        caps = state.get("available_capabilities", {})
        traces = list(state.get("traces", []))

        # Fail closed when purely unsupported telemetry is asked without general/team scope
        unsup = resolved.get("unsupported_reason")
        if unsup and req.workflow_type is None and "predict" not in req.query.lower():
            if any(
                k in req.query.lower() for k in ("a site or b site", "landing coord", "in-round")
            ):
                traces.append(
                    _trace(
                        state,
                        step_name="supervisor_plan",
                        agent_id="supervisor",
                        status="BLOCKED",
                        error_category="UnsupportedTelemetry",
                        decision_summary=str(unsup),
                    ).model_dump(mode="json")
                )
                return {
                    "blocked_reason": str(unsup),
                    "execution_status": "BLOCKED",
                    "traces": traces,
                }

        plan = self.planner.build_plan(req, resolved, caps)
        traces.append(
            _trace(
                state,
                step_name="supervisor_plan",
                agent_id="supervisor",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=(
                    f"workflow={plan.workflow_type}, fast_path={plan.fast_path_single_tool}, "
                    f"tasks={len(plan.tasks)}"
                ),
            ).model_dump(mode="json")
        )
        return {
            "workflow_type": plan.workflow_type,
            "analysis_objective": plan.rationale,
            "execution_plan": plan.model_dump(mode="json"),
            "pending_tasks": [t.model_dump(mode="json") for t in plan.tasks],
            "traces": traces,
        }

    def _n_finalize_blocked(self, state: AgentGraphState) -> dict[str, Any]:
        reason = str(
            state.get("blocked_reason") or "Workflow blocked by safety or capability gate."
        )
        req = WorkflowRequest.model_validate(state["request_payload"])
        ex = self._get_executor(state)
        status = "CANCELLED" if state.get("cancelled") else "BLOCKED"
        rep = build_coaching_report(
            workflow_type=req.workflow_type or "direct_question",
            query=req.query,
            resolved_entities=state.get("resolved_entities", {}),
            findings=[],
            weaknesses=[],
            scenarios=[],
            recommendations=[],
            practice_objectives=[],
            predictions=[],
            verification=None,
            limitations=[reason],
        )
        return {
            "execution_status": status,
            "final_report": rep.model_dump(mode="json"),
            "tool_executions": [r.model_dump(mode="json") for r in ex.records],
            "errors": list(state.get("errors", [])) + [reason],
        }

    def _merge_specialist_output(
        self,
        state: AgentGraphState,
        outputs: list[SpecialistOutput],
        ex: SafeToolExecutor,
    ) -> dict[str, Any]:
        findings = list(state.get("agent_findings", []))
        weaknesses = list(state.get("tactical_weaknesses", []))
        scenarios = list(state.get("scenarios", []))
        recs = list(state.get("proposed_recommendations", []))
        scrims = list(state.get("practice_objectives", []))
        payloads = list(state.get("structured_results", []))
        preds = list(state.get("ml_predictions", []))
        completed = list(state.get("completed_tasks", []))
        failed = list(state.get("failed_tasks", []))
        errors = list(state.get("errors", []))
        traces = list(state.get("traces", []))

        for o in outputs:
            if o.succeeded:
                completed.append(o.task_id)
            else:
                failed.append(o.task_id)
                if o.error:
                    errors.append(f"{o.task_id}: {o.error}")
            findings.extend(f.model_dump(mode="json") for f in o.findings)
            weaknesses.extend(w.model_dump(mode="json") for w in o.weaknesses)
            scenarios.extend(s.model_dump(mode="json") for s in o.scenarios)
            recs.extend(r.model_dump(mode="json") for r in o.recommendations)
            scrims.extend(p.model_dump(mode="json") for p in o.practice_objectives)
            payloads.extend(o.structured_payloads)
            preds.extend(o.predictions)
            traces.append(
                _trace(
                    state,
                    step_name=f"specialist:{o.agent_id}",
                    agent_id=o.agent_id,
                    task_id=o.task_id,
                    status="SUCCESS" if o.succeeded else "FAILED",
                    decision_summary=f"findings={len(o.findings)}, recs={len(o.recommendations)}",
                    error_category=None if o.succeeded else "SpecialistTaskError",
                ).model_dump(mode="json")
            )

        return {
            "completed_tasks": completed,
            "failed_tasks": failed,
            "agent_findings": findings,
            "tactical_weaknesses": weaknesses,
            "scenarios": scenarios,
            "proposed_recommendations": recs,
            "practice_objectives": scrims,
            "structured_results": payloads,
            "ml_predictions": preds,
            "tool_executions": [r.model_dump(mode="json") for r in ex.records],
            "traces": traces,
            "errors": errors,
        }

    def _n_execute_direct(self, state: AgentGraphState) -> dict[str, Any]:
        req = WorkflowRequest.model_validate(state["request_payload"])
        plan = ExecutionPlan.model_validate(state["execution_plan"])
        ex = self._get_executor(state)
        task = plan.tasks[0]
        prov = self._run_llm_providers.get(str(state["workflow_id"])) or self.llm_provider
        usage = self._current_usage(state, ex)
        out = execute_specialist_task(
            task,
            req=req,
            executor=ex,
            allowed_tools=_AGENT_ALLOWED_MAP[task.assigned_agent],
            budget_usage=usage,
            llm_provider=prov,
            cancelled=bool(state.get("cancelled")),
        )
        merged = self._merge_specialist_output(state, [out], ex)
        merged["budget_usage"] = usage.model_dump(mode="json")
        return merged

    def _n_execute_specialists(self, state: AgentGraphState) -> dict[str, Any]:
        req = WorkflowRequest.model_validate(state["request_payload"])
        plan = ExecutionPlan.model_validate(state["execution_plan"])
        ex = self._get_executor(state)
        already = set(state.get("completed_tasks", []))
        stage1 = [
            t for t in plan.tasks if t.parallel_group == "stage_1" and t.task_id not in already
        ]
        if not stage1:
            return {}
        budget = req.budget
        started = float(state.get("started_perf") or time.perf_counter())
        if time.perf_counter() - started > budget.max_duration_seconds:
            return {"errors": list(state.get("errors", [])) + ["Time budget exhausted."]}

        def _run_one(t: PlannedTask) -> SpecialistOutput:
            return execute_specialist_task(
                t,
                req=req,
                executor=ex,
                allowed_tools=_AGENT_ALLOWED_MAP[t.assigned_agent],
                cancelled=bool(state.get("cancelled")),
            )

        workers = min(budget.max_concurrent_tasks, len(stage1))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outputs = list(pool.map(_run_one, stage1))
        else:
            outputs = [_run_one(t) for t in stage1]
        return self._merge_specialist_output(state, outputs, ex)

    def _n_prediction_stage(self, state: AgentGraphState) -> dict[str, Any]:
        req = WorkflowRequest.model_validate(state["request_payload"])
        plan = ExecutionPlan.model_validate(state["execution_plan"])
        already = set(state.get("completed_tasks", []))
        pred_tasks = [
            t
            for t in plan.tasks
            if t.assigned_agent == "prediction_agent" and t.task_id not in already
        ]
        if not pred_tasks:
            return {}
        ex = self._get_executor(state)
        outs = [
            execute_specialist_task(
                t,
                req=req,
                executor=ex,
                allowed_tools=_AGENT_ALLOWED_MAP["prediction_agent"],
                cancelled=bool(state.get("cancelled")),
            )
            for t in pred_tasks
        ]
        return self._merge_specialist_output(state, outs, ex)

    def _n_strategy_stage(self, state: AgentGraphState) -> dict[str, Any]:
        req = WorkflowRequest.model_validate(state["request_payload"])
        plan = ExecutionPlan.model_validate(state["execution_plan"])
        already = set(state.get("completed_tasks", []))
        st_tasks = [
            t
            for t in plan.tasks
            if t.assigned_agent == "strategy_agent" and t.task_id not in already
        ]
        if not st_tasks:
            return {}
        ex = self._get_executor(state)
        usage = self._current_usage(state, ex)
        prov = self._run_llm_providers.get(str(state["workflow_id"])) or self.llm_provider
        outs = [
            execute_specialist_task(
                t,
                req=req,
                executor=ex,
                allowed_tools=_AGENT_ALLOWED_MAP["strategy_agent"],
                existing_findings=state.get("agent_findings", []),
                existing_weaknesses=state.get("tactical_weaknesses", []),
                existing_predictions=state.get("ml_predictions", []),
                budget_usage=usage,
                llm_provider=prov,
                cancelled=bool(state.get("cancelled")),
            )
            for t in st_tasks
        ]
        merged = self._merge_specialist_output(state, outs, ex)
        merged["budget_usage"] = usage.model_dump(mode="json")
        return merged

    def _n_evidence_verify(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rev_cnt = int(state.get("revision_count", 0))
        rep, conflicts = verify_evidence_and_conflicts(
            findings=state.get("agent_findings", []),
            recommendations=state.get("proposed_recommendations", []),
            weaknesses=state.get("tactical_weaknesses", []),
            predictions=state.get("ml_predictions", []),
            structured_payloads=state.get("structured_results", []),
            revision_cycles_run=rev_cnt,
        )
        traces = list(state.get("traces", []))
        traces.append(
            _trace(
                state,
                step_name="evidence_verify",
                agent_id="evidence_agent",
                task_id="task_verify",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=(
                    f"overall={rep.overall_status}, verified={rep.verified_count}, "
                    f"unsupported={rep.unsupported_count}"
                ),
            ).model_dump(mode="json")
        )
        completed = list(state.get("completed_tasks", []))
        if "task_verify" not in completed:
            completed.append("task_verify")
        return {
            "verification_results": rep.model_dump(mode="json"),
            "conflicts": [c.model_dump(mode="json") for c in conflicts],
            "revision_needed": rep.unsupported_count > 0,
            "completed_tasks": completed,
            "traces": traces,
        }

    def _n_critic_revise(self, state: AgentGraphState) -> dict[str, Any]:
        from stratx.agents.schemas import AgentVerificationReport

        t0 = time.perf_counter()
        ver = AgentVerificationReport.model_validate(state["verification_results"])
        recs, fnds, notes = critic_revise(
            recommendations=state.get("proposed_recommendations", []),
            findings=state.get("agent_findings", []),
            verification=ver,
        )
        rev_cnt = int(state.get("revision_count", 0)) + 1
        traces = list(state.get("traces", []))
        traces.append(
            _trace(
                state,
                step_name="critic_revise",
                agent_id="evidence_agent",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=f"cycle={rev_cnt}, adjustments={len(notes)}",
            ).model_dump(mode="json")
        )
        return {
            "proposed_recommendations": recs,
            "agent_findings": fnds,
            "revision_count": rev_cnt,
            "revision_needed": False,
            "traces": traces,
        }

    def _n_report_generate(self, state: AgentGraphState) -> dict[str, Any]:
        from stratx.agents.schemas import AgentVerificationReport

        t0 = time.perf_counter()
        req = WorkflowRequest.model_validate(state["request_payload"])
        plan = ExecutionPlan.model_validate(state["execution_plan"])
        ver_raw = state.get("verification_results")
        ver = AgentVerificationReport.model_validate(ver_raw) if ver_raw else None
        ex = self._get_executor(state)

        lims = list(plan.skipped_unsupported)
        if state.get("errors"):
            lims.append(f"Partial failures occurred cleanly: {state['errors']}")
        report = build_coaching_report(
            workflow_type=plan.workflow_type,
            query=req.query,
            resolved_entities=state.get("resolved_entities", {}),
            findings=state.get("agent_findings", []),
            weaknesses=state.get("tactical_weaknesses", []),
            scenarios=state.get("scenarios", []),
            recommendations=state.get("proposed_recommendations", []),
            practice_objectives=state.get("practice_objectives", []),
            predictions=state.get("ml_predictions", []),
            verification=ver,
            limitations=lims,
            short_report=req.short_report,
        )
        completed = list(state.get("completed_tasks", []))
        if "task_report" not in completed:
            completed.append("task_report")
        exec_status = "COMPLETED_PARTIAL" if state.get("failed_tasks") else "COMPLETED"
        usage = self._current_usage(state, ex)
        traces = list(state.get("traces", []))
        traces.append(
            _trace(
                state,
                step_name="report_generate",
                agent_id="report_agent",
                task_id="task_report",
                status="SUCCESS",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                decision_summary=f"sections={len(report.supported_sections)}",
            ).model_dump(mode="json")
        )
        return {
            "final_report": report.model_dump(mode="json"),
            "completed_tasks": completed,
            "execution_status": exec_status,
            "human_approval_status": (
                "PENDING_REVIEW" if req.require_human_review else "NOT_REQUIRED"
            ),
            "budget_usage": usage.model_dump(mode="json"),
            "tool_executions": [r.model_dump(mode="json") for r in ex.records],
            "traces": traces,
        }

    def _n_human_review_gate(self, state: AgentGraphState) -> dict[str, Any]:
        traces = list(state.get("traces", []))
        traces.append(
            _trace(
                state,
                step_name="human_review_gate",
                agent_id="supervisor",
                status="WAITING_HUMAN_REVIEW",
                decision_summary="Paused at human review gate pending coach approval.",
            ).model_dump(mode="json")
        )
        return {
            "execution_status": "WAITING_HUMAN_REVIEW",
            "human_approval_status": "PENDING_REVIEW",
            "traces": traces,
        }

    def _current_usage(self, state: AgentGraphState, ex: SafeToolExecutor) -> Any:
        from stratx.agents.schemas import BudgetUsage

        raw = state.get("budget_usage") or {}
        usage = BudgetUsage.model_validate(raw) if raw else BudgetUsage()
        usage.tool_calls = ex.calls_made
        usage.tasks_executed = len(state.get("completed_tasks", []))
        usage.revision_cycles = int(state.get("revision_count", 0))
        started = float(state.get("started_perf") or time.perf_counter())
        usage.elapsed_seconds = round(time.perf_counter() - started, 4)
        usage.agents_invoked = len({f.get("agent_id") for f in state.get("agent_findings", [])})
        return usage
