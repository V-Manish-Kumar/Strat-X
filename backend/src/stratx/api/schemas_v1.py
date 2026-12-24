"""Task 7 & 44: Typed Pydantic v2 request/response contracts for Phase 9 API v1."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PaginatedResponse(BaseModel):
    """Standardized pagination envelope preserving dataset version & caveats."""

    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
    dataset_version: str
    limitations: list[str] = Field(default_factory=list)


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=256)
    email: str | None = Field(default=None, max_length=160)
    display_name: str | None = Field(default=None, max_length=128)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str | None = Field(default=None, max_length=512)


class AdminUserCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=256)
    email: str | None = Field(default=None, max_length=160)
    display_name: str | None = Field(default=None, max_length=128)
    roles: list[Literal["viewer", "analyst", "coach", "admin"]] = Field(default=["analyst"])


class TacticalCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team_a_id: str = Field(min_length=1, max_length=64)
    team_b_id: str = Field(min_length=1, max_length=64)
    map_id: str | None = Field(default=None, max_length=64)
    side: Literal["ATTACK", "DEFENCE"] | None = None
    last_series: int | None = Field(default=None, ge=1, le=200)


class OperatorCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    player_a_id: str = Field(min_length=1, max_length=64)
    player_b_id: str = Field(min_length=1, max_length=64)
    map_id: str | None = Field(default=None, max_length=64)
    side: Literal["ATTACK", "DEFENCE"] | None = None


class MlPredictV1Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=2, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    target_id: str | None = Field(default=None, max_length=128)
    feature_payload: dict[str, Any] | None = None


class KnowledgeSearchV1Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=1000)
    mode: Literal["hybrid", "semantic", "keyword", "hybrid_reranked"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=25)
    team_id: str | None = Field(default=None, max_length=64)
    player_id: str | None = Field(default=None, max_length=64)
    map_id: str | None = Field(default=None, max_length=64)
    as_of_date: str | None = Field(default=None, max_length=64)


class KnowledgeAskV1Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    team_id: str | None = None
    map_id: str | None = None


class WorkflowCreateV1Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=1500)
    workflow_type: str | None = Field(default=None, max_length=64)
    team_id: str | None = Field(default=None, max_length=64)
    opponent_id: str | None = Field(default=None, max_length=64)
    player_id: str | None = Field(default=None, max_length=64)
    map_id: str | None = Field(default=None, max_length=64)
    side: Literal["ATTACK", "DEFENCE"] | None = None
    game_patch: str | None = Field(default=None, max_length=32)
    as_of_date: str | None = Field(default=None, max_length=64)
    user_composition: list[str] = Field(default_factory=list, max_length=5)
    require_human_review: bool = False
    short_report: bool = False


class WorkflowReviewV1Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVED", "REJECTED", "REVISION_REQUESTED", "ACKNOWLEDGED"]
    note: str | None = Field(default=None, max_length=1000)
    acknowledged_limitations: bool = False


class ConversationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    selected_team_id: str | None = Field(default=None, max_length=64)
    selected_player_id: str | None = Field(default=None, max_length=64)
    selected_map_id: str | None = Field(default=None, max_length=64)


class ConversationPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    selected_team_id: str | None = Field(default=None, max_length=64)
    selected_map_id: str | None = Field(default=None, max_length=64)


class ConversationMessageCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=2, max_length=1500)
    mode: Literal["auto", "direct", "workflow"] = "auto"
    team_id: str | None = None
    player_id: str | None = None
    map_id: str | None = None


class ReportCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=256)
    report_type: str = Field(default="opponent_scouting", max_length=64)
    team_id: str = Field(min_length=1, max_length=64)
    map_id: str | None = Field(default=None, max_length=64)


class ReportPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=256)


class BatchEvidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_ids: list[str] = Field(min_length=1, max_length=25)


class AiKeyConfigRequest(BaseModel):
    """Session-scoped BYOK LLM API key configuration request (never written to DB/disk)."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal[
        "openrouter",
        "gemini",
        "openai",
        "anthropic",
        "grok",
        "openai_compatible",
        "ollama",
    ] = "openrouter"
    api_key: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=160)
    endpoint: str | None = Field(default=None, max_length=256)
