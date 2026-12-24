"""Separate parent GRID event tournament_id from nullable unambiguous tournament_stage_id FK.

Revision ID: 20261215_0002
Revises: 20261215_0001
Create Date: 2026-12-15
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261215_0002"
down_revision: str | Sequence[str] | None = "20261215_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("series_tournament_id_fkey", "series", type_="foreignkey")
    op.add_column("series", sa.Column("stage", sa.String(length=128), nullable=True))
    op.add_column(
        "series",
        sa.Column("tournament_stage_id", sa.String(length=64), nullable=True),
    )
    op.create_foreign_key(
        "series_tournament_stage_id_fkey",
        "series",
        "tournaments",
        ["tournament_stage_id"],
        ["tournament_id"],
    )
    op.create_index("ix_series_tournament_stage_id", "series", ["tournament_stage_id"])


def downgrade() -> None:
    op.drop_index("ix_series_tournament_stage_id", table_name="series")
    op.drop_constraint("series_tournament_stage_id_fkey", "series", type_="foreignkey")
    op.drop_column("series", "tournament_stage_id")
    op.drop_column("series", "stage")
    op.create_foreign_key(
        "series_tournament_id_fkey",
        "series",
        "tournaments",
        ["tournament_id"],
        ["tournament_id"],
    )
