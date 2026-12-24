"""Initial canonical STRAT-X relational schema.

Revision ID: 20261215_0001
Revises: None
Create Date: 2026-12-15
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261215_0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "dataset_snapshots",
        sa.Column("snapshot_id", sa.String(length=64), primary_key=True),
        sa.Column("dataset_commit_sha", sa.String(length=64), nullable=False),
        sa.Column("source_label", sa.String(length=32), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("processing_version", sa.String(length=32), nullable=False),
        sa.Column("series_count", sa.Integer(), nullable=False),
        sa.Column("valid_series_count", sa.Integer(), nullable=False),
        sa.Column("invalid_only_series_count", sa.Integer(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "tournaments",
        sa.Column("tournament_id", sa.String(length=64), primary_key=True),
        sa.Column("tournament_name", sa.String(length=256), nullable=False),
        sa.Column("event", sa.String(length=256), nullable=False),
        sa.Column("event_tournament_id", sa.String(length=64), nullable=False),
        sa.Column("stage", sa.String(length=128), nullable=False),
        sa.Column("series_count", sa.Integer(), nullable=False),
        sa.Column("first_scheduled", sa.String(length=64), nullable=True),
        sa.Column("last_scheduled", sa.String(length=64), nullable=True),
        sa.Column("source_label", sa.String(length=32), nullable=False),
        sa.Column("dataset_commit_sha", sa.String(length=64), nullable=False),
    )
    op.create_table(
        "teams",
        sa.Column("team_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("other_names", sa.Text(), nullable=True),
        sa.Column("series_count", sa.Integer(), nullable=False),
        sa.Column("events", sa.Text(), nullable=True),
        sa.Column("source_label", sa.String(length=32), nullable=False),
        sa.Column("dataset_commit_sha", sa.String(length=64), nullable=False),
    )
    op.create_index("ix_teams_name", "teams", ["name"])
    op.create_table(
        "players",
        sa.Column("player_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=256), nullable=True),
        sa.Column("other_names", sa.Text(), nullable=True),
        sa.Column("latest_team_id", sa.String(length=64), nullable=True),
        sa.Column("latest_team_name", sa.String(length=256), nullable=True),
        sa.Column("team_ids", sa.Text(), nullable=True),
        sa.Column("series_count", sa.Integer(), nullable=False),
        sa.Column("first_seen", sa.String(length=64), nullable=True),
        sa.Column("last_seen", sa.String(length=64), nullable=True),
        sa.Column("source_label", sa.String(length=32), nullable=False),
        sa.Column("dataset_commit_sha", sa.String(length=64), nullable=False),
    )
    op.create_index("ix_players_name", "players", ["name"])
    op.create_table(
        "agents",
        sa.Column("agent_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("source_label", sa.String(length=32), nullable=False),
    )
    op.create_table(
        "maps",
        sa.Column("map_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("source_label", sa.String(length=32), nullable=False),
    )
    op.create_table(
        "series",
        sa.Column("series_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "tournament_id",
            sa.String(length=64),
            sa.ForeignKey("tournaments.tournament_id"),
            nullable=False,
        ),
        sa.Column("team1_id", sa.String(length=64), sa.ForeignKey("teams.team_id"), nullable=False),
        sa.Column("team2_id", sa.String(length=64), sa.ForeignKey("teams.team_id"), nullable=False),
        sa.Column("best_of", sa.Integer(), nullable=False),
        sa.Column("scheduled_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed", sa.Boolean(), nullable=False),
        sa.Column(
            "winner_team_id",
            sa.String(length=64),
            sa.ForeignKey("teams.team_id"),
            nullable=True,
        ),
        sa.Column("session_valid", sa.Boolean(), nullable=False),
        sa.Column("season", sa.Integer(), nullable=False),
        sa.Column("source_label", sa.String(length=32), nullable=False),
        sa.Column("dataset_commit_sha", sa.String(length=64), nullable=False),
    )
    op.create_index("ix_series_tournament_id", "series", ["tournament_id"])
    op.create_index("ix_series_scheduled_start", "series", ["scheduled_start"])
    op.create_index("ix_series_teams", "series", ["team1_id", "team2_id"])
    op.create_index("ix_series_season", "series", ["season"])
    op.create_table(
        "games",
        sa.Column("game_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "series_id",
            sa.String(length=64),
            sa.ForeignKey("series.series_id"),
            nullable=False,
        ),
        sa.Column("map_id", sa.String(length=64), sa.ForeignKey("maps.map_id"), nullable=False),
        sa.Column("game_order", sa.Integer(), nullable=False),
        sa.Column("patch", sa.String(length=32), nullable=True),
        sa.Column("team1_id", sa.String(length=64), sa.ForeignKey("teams.team_id"), nullable=False),
        sa.Column("team2_id", sa.String(length=64), sa.ForeignKey("teams.team_id"), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed", sa.Boolean(), nullable=False),
        sa.Column(
            "winner_team_id",
            sa.String(length=64),
            sa.ForeignKey("teams.team_id"),
            nullable=True,
        ),
        sa.Column("team1_score", sa.Integer(), nullable=True),
        sa.Column("team2_score", sa.Integer(), nullable=True),
        sa.Column("session_valid", sa.Boolean(), nullable=False),
        sa.UniqueConstraint("series_id", "game_order", name="uq_game_series_order"),
    )
    op.create_index("ix_games_series_id", "games", ["series_id"])
    op.create_index("ix_games_map_id", "games", ["map_id"])
    op.create_index("ix_games_patch", "games", ["patch"])
    op.create_table(
        "feed_sessions",
        sa.Column("feed_session_id", sa.String(length=128), primary_key=True),
        sa.Column("series_id", sa.String(length=64), nullable=False),
        sa.Column("game_id", sa.String(length=64), nullable=False),
        sa.Column("session", sa.Integer(), nullable=False),
        sa.Column("session_valid", sa.Boolean(), nullable=False),
        sa.Column("finished", sa.Boolean(), nullable=False),
        sa.Column("map_name", sa.String(length=64), nullable=False),
        sa.Column("patch", sa.String(length=32), nullable=True),
    )
    op.create_index("ix_feed_sessions_series_id", "feed_sessions", ["series_id"])
    op.create_table(
        "historical_rosters",
        sa.Column("roster_row_id", sa.String(length=192), primary_key=True),
        sa.Column("series_id", sa.String(length=64), nullable=False),
        sa.Column("game_id", sa.String(length=64), nullable=False),
        sa.Column("team_id", sa.String(length=64), nullable=False),
        sa.Column("player_id", sa.String(length=64), nullable=False),
        sa.Column("character_id", sa.String(length=64), nullable=True),
        sa.Column("side", sa.String(length=32), nullable=True),
        sa.Column("participation_status", sa.String(length=32), nullable=True),
        sa.Column("session", sa.Integer(), nullable=False),
    )
    op.create_index("ix_roster_series_player", "historical_rosters", ["series_id", "player_id"])
    op.create_table(
        "rounds",
        sa.Column("round_id", sa.String(length=96), primary_key=True),
        sa.Column(
            "series_id",
            sa.String(length=64),
            sa.ForeignKey("series.series_id"),
            nullable=False,
        ),
        sa.Column("game_id", sa.String(length=64), sa.ForeignKey("games.game_id"), nullable=False),
        sa.Column("round_number", sa.Integer(), nullable=False),
        sa.Column("team1_id", sa.String(length=64), nullable=False),
        sa.Column("team1_side", sa.String(length=16), nullable=False),
        sa.Column("team2_id", sa.String(length=64), nullable=False),
        sa.Column("team2_side", sa.String(length=16), nullable=False),
        sa.Column("winner_team_id", sa.String(length=64), nullable=False),
        sa.Column("end_condition", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_pistol", sa.Boolean(), nullable=False),
        sa.UniqueConstraint("game_id", "round_number", name="uq_round_game_number"),
    )
    op.create_index("ix_rounds_series_id", "rounds", ["series_id"])
    op.create_index("ix_rounds_game_id", "rounds", ["game_id"])
    op.create_table(
        "quality_reports",
        sa.Column("series_id", sa.String(length=64), primary_key=True),
        sa.Column("overall_status", sa.String(length=32), nullable=False),
        sa.Column("eligible_for_analytics", sa.Boolean(), nullable=False),
        sa.Column("exclusion_reason", sa.String(length=128), nullable=True),
        sa.Column("supplement_accounted_match", sa.Boolean(), nullable=False),
        sa.Column("cast_invariant_match", sa.Boolean(), nullable=False),
        sa.Column("low_rate_fraction", sa.Float(), nullable=True),
        sa.Column("out_of_bounds_count", sa.Integer(), nullable=False),
        sa.Column("unknown_weapon_kills", sa.Integer(), nullable=False),
        sa.Column("total_unique_accepted_casts", sa.Integer(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_quality_reports_overall_status", "quality_reports", ["overall_status"])


def downgrade() -> None:
    op.drop_table("quality_reports")
    op.drop_table("rounds")
    op.drop_table("historical_rosters")
    op.drop_table("feed_sessions")
    op.drop_table("games")
    op.drop_table("series")
    op.drop_table("maps")
    op.drop_table("agents")
    op.drop_table("players")
    op.drop_table("teams")
    op.drop_table("tournaments")
    op.drop_table("dataset_snapshots")
