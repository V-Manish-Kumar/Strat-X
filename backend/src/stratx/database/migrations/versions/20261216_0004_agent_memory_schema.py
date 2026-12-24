"""Add Phase 8 agent session memory, workflow checkpoints & execution trace tables.

Revision ID: 20261216_0004
Revises: 20261216_0003
Create Date: 2026-12-16
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261216_0004"
down_revision: str | Sequence[str] | None = "20261216_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "agent_sessions",
        sa.Column("session_id", sa.String(length=64), primary_key=True),
        sa.Column("selected_teams_json", sa.Text(), nullable=False),
        sa.Column("selected_players_json", sa.Text(), nullable=False),
        sa.Column("selected_maps_json", sa.Text(), nullable=False),
        sa.Column("historical_filters_json", sa.Text(), nullable=False),
        sa.Column("state_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "agent_workflow_checkpoints",
        sa.Column("workflow_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("agent_sessions.session_id"),
            nullable=False,
        ),
        sa.Column("workflow_type", sa.String(length=64), nullable=False),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("execution_status", sa.String(length=32), nullable=False),
        sa.Column("human_review_status", sa.String(length=32), nullable=False),
        sa.Column("checkpoint_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_agent_wf_session", "agent_workflow_checkpoints", ["session_id"])

    op.create_table(
        "agent_execution_traces",
        sa.Column("event_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "workflow_id",
            sa.String(length=64),
            sa.ForeignKey("agent_workflow_checkpoints.workflow_id"),
            nullable=False,
        ),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("step_name", sa.String(length=64), nullable=False),
        sa.Column("agent_id", sa.String(length=64), nullable=False),
        sa.Column("tool_name", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_agent_trace_wf", "agent_execution_traces", ["workflow_id"])


def downgrade() -> None:
    op.drop_index("ix_agent_trace_wf", table_name="agent_execution_traces")
    op.drop_table("agent_execution_traces")
    op.drop_index("ix_agent_wf_session", table_name="agent_workflow_checkpoints")
    op.drop_table("agent_workflow_checkpoints")
    op.drop_table("agent_sessions")
