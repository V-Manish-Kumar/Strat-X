"""SQLAlchemy 2.0 ORM tables for Phase 8 Sessions, Checkpoints & Execution Traces."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from stratx.database.models import Base


class AgentSessionORM(Base):
    """Isolated coaching conversation session memory without credentials."""

    __tablename__ = "agent_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    selected_teams_json: Mapped[str] = mapped_column(Text, nullable=False)
    selected_players_json: Mapped[str] = mapped_column(Text, nullable=False)
    selected_maps_json: Mapped[str] = mapped_column(Text, nullable=False)
    historical_filters_json: Mapped[str] = mapped_column(Text, nullable=False)
    state_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AgentWorkflowCheckpointORM(Base):
    """Serialized LangGraph workflow checkpoint with dataset-version compatibility lock."""

    __tablename__ = "agent_workflow_checkpoints"
    __table_args__ = (Index("ix_agent_wf_session", "session_id"),)

    workflow_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("agent_sessions.session_id"), nullable=False
    )
    workflow_type: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False)
    human_review_status: Mapped[str] = mapped_column(String(32), nullable=False)
    checkpoint_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentExecutionTraceORM(Base):
    """Structured workflow & tool execution trace without secrets or chain-of-thought."""

    __tablename__ = "agent_execution_traces"
    __table_args__ = (Index("ix_agent_trace_wf", "workflow_id"),)

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workflow_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("agent_workflow_checkpoints.workflow_id"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False)
    step_name: Mapped[str] = mapped_column(String(64), nullable=False)
    agent_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_name: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
