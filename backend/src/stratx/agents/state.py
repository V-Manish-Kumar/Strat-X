"""Task 4 typed shared LangGraph workflow state (zero credentials persisted)."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentGraphState(TypedDict, total=False):
    """Inspectable, serializable LangGraph state passed across orchestration nodes."""

    workflow_id: str
    session_id: str
    workflow_type: str
    user_request: str
    request_payload: dict[str, Any]
    resolved_entities: dict[str, Any]
    analysis_objective: str
    historical_date_range: dict[str, str | None]
    map_filters: list[str]
    game_patch_filters: list[str]
    user_constraints: dict[str, Any]
    available_capabilities: dict[str, Any]
    blocked_reason: str | None
    dataset_version: str

    execution_plan: dict[str, Any]
    pending_tasks: list[dict[str, Any]]
    completed_tasks: list[str]
    failed_tasks: list[str]

    agent_findings: list[dict[str, Any]]
    retrieved_evidence: list[dict[str, Any]]
    structured_results: list[dict[str, Any]]
    ml_predictions: list[dict[str, Any]]
    tactical_weaknesses: list[dict[str, Any]]
    scenarios: list[dict[str, Any]]
    tactical_hypotheses: list[dict[str, Any]]
    proposed_recommendations: list[dict[str, Any]]
    practice_objectives: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]

    verification_results: dict[str, Any]
    revision_needed: bool
    revision_count: int
    final_report: dict[str, Any]

    execution_status: str
    human_approval_status: str
    budget: dict[str, Any]
    budget_usage: dict[str, Any]
    tool_executions: list[dict[str, Any]]
    traces: list[dict[str, Any]]
    errors: list[str]
    cancelled: bool
    started_perf: float
