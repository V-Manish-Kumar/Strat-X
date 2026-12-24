"""Typed Pydantic contracts for Phase 8 Multi-Agent Orchestration, Planning & Reports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.agents.config import ExecutionBudget

WorkflowType = Literal[
    "direct_question",
    "opponent_scouting",
    "map_preparation",
    "utility_analysis",
    "operator_analysis",
    "player_profiling",
    "player_comparison",
    "team_comparison",
    "counter_strategy",
    "scenario_analysis",
    "full_coaching_report",
]

VerificationOutcome = Literal[
    "VERIFIED",
    "PARTIALLY_SUPPORTED",
    "UNSUPPORTED",
    "CONTRADICTED",
    "REQUIRES_HUMAN_REVIEW",
]

PriorityTier = Literal[
    "High-priority preparation",
    "Worth investigating",
    "Experimental tactical hypothesis",
    "Insufficient evidence",
]

HumanReviewStatus = Literal[
    "NOT_REQUIRED",
    "PENDING_REVIEW",
    "APPROVED",
    "REJECTED",
    "REVISION_REQUESTED",
    "CONTINUED_WITH_LIMITATIONS",
]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class WorkflowRequest(BaseModel):
    """Normalized incoming user coaching or tactical scouting request."""

    model_config = ConfigDict(extra="forbid")

    query: str
    workflow_type: WorkflowType | None = None
    team_id: str | None = None
    opponent_id: str | None = None
    player_id: str | None = None
    compare_player_id: str | None = None
    map_id: str | None = None
    side: str | None = None
    game_patch: str | None = None
    as_of_date: str | None = None
    last_n_series: int | None = Field(default=None, ge=1, le=200)
    user_composition: list[str] = Field(default_factory=list)
    session_id: str | None = None
    require_human_review: bool = False
    include_predictions: bool = True
    short_report: bool = False
    budget: ExecutionBudget = Field(default_factory=ExecutionBudget)


class BudgetUsage(BaseModel):
    """Live resource consumption counters tracked across graph execution."""

    model_config = ConfigDict(extra="forbid")

    agents_invoked: int = 0
    tasks_executed: int = 0
    tool_calls: int = 0
    retrieval_steps: int = 0
    revision_cycles: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    exhausted_reasons: list[str] = Field(default_factory=list)


class PlannedTask(BaseModel):
    """Single bounded task node scheduled by the Supervisor DAG planner."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    objective: str
    assigned_agent: str
    required_inputs: dict[str, Any] = Field(default_factory=dict)
    required_tools: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    parallel_group: str = "stage_1"
    conditional: bool = False
    expected_output: str
    priority: int = Field(default=5, ge=1, le=10)
    completion_criteria: str


class ExecutionPlan(BaseModel):
    """Validated dependency-checked multi-agent execution plan."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str
    workflow_type: WorkflowType
    fast_path_single_tool: bool = False
    rationale: str
    tasks: list[PlannedTask] = Field(default_factory=list)
    skipped_unsupported: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class ToolExecutionRecord(BaseModel):
    """Structured audit log of a single typed tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_call_id: str
    tool_name: str
    agent_id: str
    task_id: str | None = None
    status: Literal["SUCCESS", "UNAVAILABLE", "DENIED", "TIMEOUT", "VALIDATION_ERROR", "FAILED"]
    duration_ms: float
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_chars: int = 0
    truncated: bool = False
    evidence_refs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    error_message: str | None = None


class AgentFinding(BaseModel):
    """Evidence-backed analytical or predictive finding emitted by a specialist."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    agent_id: str
    finding_category: str
    title: str
    team_id: str | None = None
    player_id: str | None = None
    map_id: str | None = None
    side: str | None = None
    historical_period: str | None = None
    dataset_version: str | None = None
    model_version: str | None = None
    observation_category: str = "HISTORICAL_ANALYTICAL_METRIC"
    numerical_metrics: dict[str, Any] = Field(default_factory=dict)
    sample_size: int | None = None
    evidence_references: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    interpretation: str
    is_hypothesis: bool = False
    verification_status: VerificationOutcome = "VERIFIED"


class TacticalWeakness(BaseModel):
    """Task 12 statistical weakness finding with explicit alternative explanations."""

    model_config = ConfigDict(extra="forbid")

    weakness_id: str
    observed_pattern: str
    historical_context: str
    supporting_metrics: dict[str, Any] = Field(default_factory=dict)
    comparison_baseline: dict[str, Any] = Field(default_factory=dict)
    sample_size: int
    independent_series_count: int = 0
    evidence_references: list[str] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    significance_assessment: str
    score_note: str = (
        "Heuristic salience uses FDR q-value and Cohen's h effect size; "
        "statistical association does not prove exploitable causality."
    )


class CounterRecommendation(BaseModel):
    """Tasks 13, 14, 16 structured recommendation grounded strictly in verified findings."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str
    title: str
    category: str
    tactical_objective: str
    map_id: str | None = None
    side: str | None = None
    addressed_finding_id: str
    supporting_evidence: list[str] = Field(default_factory=list)
    supporting_metrics: dict[str, Any] = Field(default_factory=dict)
    proposed_action: str
    tactical_rationale: str
    expected_qualitative_benefit: str
    required_assumptions: list[str] = Field(default_factory=list)
    potential_disadvantages: list[str] = Field(default_factory=list)
    alternative_approaches: list[str] = Field(default_factory=list)
    execution_considerations: list[str] = Field(default_factory=list)
    validation_requirements: list[str] = Field(default_factory=list)
    evidence_strength: Literal["STRONG", "MODERATE", "PRELIMINARY", "HYPOTHESIS"]
    priority_tier: PriorityTier
    priority_score: float = Field(ge=0.0, le=100.0)
    priority_reasoning: str
    composition_compatible: bool = True
    composition_notes: list[str] = Field(default_factory=list)
    is_hypothesis: bool = False
    verification_status: VerificationOutcome = "VERIFIED"


class PracticeObjective(BaseModel):
    """Task 25 actionable scrim or VOD review objective derived from verified findings."""

    model_config = ConfigDict(extra="forbid")

    objective_id: str
    objective: str
    supporting_finding_id: str
    map_id: str | None = None
    required_roles_or_agents: list[str] = Field(default_factory=list)
    suggested_activity: str
    observable_success_criteria: str
    evidence_limitations: list[str] = Field(default_factory=list)


class ScenarioComparisonFinding(BaseModel):
    """Task 15 bounded historical cohort comparison or approved ML conditional scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    scenario_kind: Literal["HISTORICAL_COHORT_COMPARISON", "APPROVED_ML_ESTIMATE", "UNSUPPORTED"]
    title: str
    supported: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    distinction_note: str = (
        "Historical cohort comparison or conditional model estimate only — "
        "NOT a causal intervention proof or complete game simulation."
    )


class ConflictFinding(BaseModel):
    """Task 19 surfaced analytical conflict preserving valid context distinctions."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    conflict_category: str
    description: str
    signal_a: str
    signal_b: str
    resolution: str
    resolved: bool = True


class EvidenceVerificationItem(BaseModel):
    """Verification status for a single claim, finding, or recommendation."""

    model_config = ConfigDict(extra="forbid")

    target_id: str
    target_type: Literal["finding", "recommendation", "weakness"]
    outcome: VerificationOutcome
    detail: str
    issues: list[str] = Field(default_factory=list)


class AgentVerificationReport(BaseModel):
    """Tasks 17 & 18 verification & bounded critic-revision audit summary."""

    model_config = ConfigDict(extra="forbid")

    overall_status: VerificationOutcome
    revision_cycles_run: int = 0
    verified_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    contradicted_count: int = 0
    items: list[EvidenceVerificationItem] = Field(default_factory=list)
    conflicts: list[ConflictFinding] = Field(default_factory=list)
    flagged_issues: list[str] = Field(default_factory=list)


class CoachingReport(BaseModel):
    """Task 24 structured coaching report omitting unsupported sections honestly."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    workflow_type: WorkflowType
    executive_summary: str
    analysis_scope: dict[str, Any] = Field(default_factory=dict)
    historical_dataset_coverage: dict[str, Any] = Field(default_factory=dict)
    supported_sections: list[str] = Field(default_factory=list)
    omitted_unsupported_sections: list[str] = Field(default_factory=list)
    sections: dict[str, Any] = Field(default_factory=dict)
    evidence_references: list[str] = Field(default_factory=list)
    statistical_limitations: list[str] = Field(default_factory=list)
    model_limitations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    markdown_text: str = ""
    plain_text: str = ""
    visualization_refs: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=_utc_now)


class WorkflowTraceEvent(BaseModel):
    """Task 34 visualization-ready structured execution trace entry (secret-free)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    workflow_id: str
    session_id: str
    step_name: str
    agent_id: str
    task_id: str | None = None
    tool_name: str | None = None
    status: str
    duration_ms: float = 0.0
    evidence_refs: list[str] = Field(default_factory=list)
    model_provider: str | None = None
    model_name: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    retry_count: int = 0
    verification_outcome: VerificationOutcome | None = None
    error_category: str | None = None
    decision_summary: str = ""
    timestamp: datetime = Field(default_factory=_utc_now)


class AgentSessionState(BaseModel):
    """Task 27 lightweight isolated session state (never stores credentials)."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    selected_team_ids: list[str] = Field(default_factory=list)
    selected_player_ids: list[str] = Field(default_factory=list)
    selected_maps: list[str] = Field(default_factory=list)
    historical_filters: dict[str, Any] = Field(default_factory=dict)
    coaching_objectives: list[str] = Field(default_factory=list)
    user_composition: list[str] = Field(default_factory=list)
    previous_queries: list[str] = Field(default_factory=list)
    report_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    workflow_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    expires_at: datetime | None = None


class WorkflowCheckpoint(BaseModel):
    """Task 28 resumable serialized checkpoint validating dataset compatibility."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str
    session_id: str
    workflow_type: WorkflowType
    dataset_version: str
    execution_status: Literal[
        "PENDING",
        "RUNNING",
        "WAITING_HUMAN_REVIEW",
        "COMPLETED",
        "COMPLETED_PARTIAL",
        "CANCELLED",
        "FAILED",
        "BLOCKED",
    ]
    human_review_status: HumanReviewStatus = "NOT_REQUIRED"
    state_json: dict[str, Any] = Field(default_factory=dict)
    completed_tasks: list[str] = Field(default_factory=list)
    failed_tasks: list[str] = Field(default_factory=list)
    failure_reason: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class WorkflowExecutionResult(BaseModel):
    """Task 30 standardized top-level output contract for CLI, Future API & UI."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str
    session_id: str
    workflow_type: WorkflowType
    execution_status: Literal[
        "COMPLETED",
        "COMPLETED_PARTIAL",
        "WAITING_HUMAN_REVIEW",
        "CANCELLED",
        "BLOCKED",
        "FAILED",
    ]
    human_review_status: HumanReviewStatus = "NOT_REQUIRED"
    resolved_entities: dict[str, Any] = Field(default_factory=dict)
    available_capabilities: dict[str, Any] = Field(default_factory=dict)
    plan: ExecutionPlan | None = None
    completed_tasks: list[str] = Field(default_factory=list)
    failed_tasks: list[str] = Field(default_factory=list)
    findings: list[AgentFinding] = Field(default_factory=list)
    weaknesses: list[TacticalWeakness] = Field(default_factory=list)
    scenarios: list[ScenarioComparisonFinding] = Field(default_factory=list)
    recommendations: list[CounterRecommendation] = Field(default_factory=list)
    practice_objectives: list[PracticeObjective] = Field(default_factory=list)
    verification: AgentVerificationReport | None = None
    report: CoachingReport | None = None
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    traces: list[WorkflowTraceEvent] = Field(default_factory=list)
    budget_usage: BudgetUsage = Field(default_factory=BudgetUsage)
    limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    dataset_version: str = "unknown"
