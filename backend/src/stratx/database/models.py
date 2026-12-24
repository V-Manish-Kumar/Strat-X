"""SQLAlchemy 2.0 canonical relational schema for STRAT-X metadata and match structure.

High-volume event telemetry (combat_events, weapon_observations, ability_casts) remains strictly
in partitioned Apache Parquet + DuckDB rather than being duplicated in PostgreSQL.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all canonical STRAT-X relational entities."""


class DatasetSnapshotORM(Base):
    """Dataset version and provenance snapshot."""

    __tablename__ = "dataset_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    processing_version: Mapped[str] = mapped_column(String(32), nullable=False)
    series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    valid_series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    invalid_only_series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class TournamentORM(Base):
    """Official tournament and stage metadata."""

    __tablename__ = "tournaments"

    tournament_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tournament_name: Mapped[str] = mapped_column(String(256), nullable=False)
    event: Mapped[str] = mapped_column(String(256), nullable=False)
    event_tournament_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(128), nullable=False)
    series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    first_scheduled: Mapped[str | None] = mapped_column(String(64))
    last_scheduled: Mapped[str | None] = mapped_column(String(64))
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)


class TeamORM(Base):
    """Professional VALORANT team entity indexed by stable GRID team_id."""

    __tablename__ = "teams"

    team_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    other_names: Mapped[str | None] = mapped_column(Text)
    series_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    events: Mapped[str | None] = mapped_column(Text)
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)


class PlayerORM(Base):
    """Player entity indexed by stable player_id; latest_team_id never implies history."""

    __tablename__ = "players"

    player_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(256), index=True)
    other_names: Mapped[str | None] = mapped_column(Text)
    latest_team_id: Mapped[str | None] = mapped_column(String(64))
    latest_team_name: Mapped[str | None] = mapped_column(String(256))
    team_ids: Mapped[str | None] = mapped_column(Text)
    series_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    first_seen: Mapped[str | None] = mapped_column(String(64))
    last_seen: Mapped[str | None] = mapped_column(String(64))
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)


class AgentORM(Base):
    """VALORANT playable agent entity."""

    __tablename__ = "agents"

    agent_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)


class MapORM(Base):
    """VALORANT competitive map identifier."""

    __tablename__ = "maps"

    map_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)


class SeriesORM(Base):
    """Completed or scheduled professional VALORANT series."""

    __tablename__ = "series"
    __table_args__ = (
        Index("ix_series_scheduled_start", "scheduled_start"),
        Index("ix_series_teams", "team1_id", "team2_id"),
    )

    series_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # Parent GRID event tournament ID from val/series.csv (may map to 1+ tournament stages).
    tournament_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    stage: Mapped[str | None] = mapped_column(String(128))
    # Populated only when (event_tournament_id, stage) resolves unambiguously to one stage row.
    tournament_stage_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("tournaments.tournament_id"), nullable=True, index=True
    )
    team1_id: Mapped[str] = mapped_column(String(64), ForeignKey("teams.team_id"), nullable=False)
    team2_id: Mapped[str] = mapped_column(String(64), ForeignKey("teams.team_id"), nullable=False)
    best_of: Mapped[int] = mapped_column(Integer, nullable=False)
    scheduled_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    winner_team_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("teams.team_id"))
    session_valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    season: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    source_label: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)


class GameORM(Base):
    """Individual map/game inside a series."""

    __tablename__ = "games"
    __table_args__ = (UniqueConstraint("series_id", "game_order", name="uq_game_series_order"),)

    game_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    series_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("series.series_id"), nullable=False, index=True
    )
    map_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("maps.map_id"), nullable=False, index=True
    )
    game_order: Mapped[int] = mapped_column(Integer, nullable=False)
    patch: Mapped[str | None] = mapped_column(String(32), index=True)
    team1_id: Mapped[str] = mapped_column(String(64), ForeignKey("teams.team_id"), nullable=False)
    team2_id: Mapped[str] = mapped_column(String(64), ForeignKey("teams.team_id"), nullable=False)
    starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    winner_team_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("teams.team_id"))
    team1_score: Mapped[int | None] = mapped_column(Integer)
    team2_score: Mapped[int | None] = mapped_column(Integer)
    session_valid: Mapped[bool] = mapped_column(Boolean, nullable=False)


class FeedSessionORM(Base):
    """Feed session validity index derived from meta/games.csv."""

    __tablename__ = "feed_sessions"

    feed_session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    series_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    game_id: Mapped[str] = mapped_column(String(64), nullable=False)
    session: Mapped[int] = mapped_column(Integer, nullable=False)
    session_valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    finished: Mapped[bool] = mapped_column(Boolean, nullable=False)
    map_name: Mapped[str] = mapped_column(String(64), nullable=False)
    patch: Mapped[str | None] = mapped_column(String(32))


class HistoricalRosterORM(Base):
    """Per-game historical team, player, and agent assignment."""

    __tablename__ = "historical_rosters"
    __table_args__ = (Index("ix_roster_series_player", "series_id", "player_id"),)

    roster_row_id: Mapped[str] = mapped_column(String(192), primary_key=True)
    series_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    game_id: Mapped[str] = mapped_column(String(64), nullable=False)
    team_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    player_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    character_id: Mapped[str | None] = mapped_column(String(64))
    side: Mapped[str | None] = mapped_column(String(32))
    participation_status: Mapped[str | None] = mapped_column(String(32))
    session: Mapped[int] = mapped_column(Integer, nullable=False)


class RoundORM(Base):
    """Reconstructed round outcome and side assignment."""

    __tablename__ = "rounds"
    __table_args__ = (UniqueConstraint("game_id", "round_number", name="uq_round_game_number"),)

    round_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    series_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("series.series_id"), nullable=False, index=True
    )
    game_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("games.game_id"), nullable=False, index=True
    )
    round_number: Mapped[int] = mapped_column(Integer, nullable=False)
    team1_id: Mapped[str] = mapped_column(String(64), nullable=False)
    team1_side: Mapped[str] = mapped_column(String(16), nullable=False)
    team2_id: Mapped[str] = mapped_column(String(64), nullable=False)
    team2_side: Mapped[str] = mapped_column(String(16), nullable=False)
    winner_team_id: Mapped[str] = mapped_column(String(64), nullable=False)
    end_condition: Mapped[str] = mapped_column(String(32), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_pistol: Mapped[bool] = mapped_column(Boolean, nullable=False)


class QualityReportORM(Base):
    """Per-series quality status and cast-accounting summary."""

    __tablename__ = "quality_reports"

    series_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    overall_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    eligible_for_analytics: Mapped[bool] = mapped_column(Boolean, nullable=False)
    exclusion_reason: Mapped[str | None] = mapped_column(String(128))
    supplement_accounted_match: Mapped[bool] = mapped_column(Boolean, nullable=False)
    cast_invariant_match: Mapped[bool] = mapped_column(Boolean, nullable=False)
    low_rate_fraction: Mapped[float | None] = mapped_column(Float)
    out_of_bounds_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unknown_weapon_kills: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_unique_accepted_casts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
