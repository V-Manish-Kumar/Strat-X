"""Relational repository helpers for synchronizing Parquet snapshots into PostgreSQL."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from stratx.core.config import Settings
from stratx.core.exceptions import StorageError
from stratx.database.models import (
    AgentORM,
    Base,
    DatasetSnapshotORM,
    FeedSessionORM,
    GameORM,
    HistoricalRosterORM,
    MapORM,
    PlayerORM,
    QualityReportORM,
    RoundORM,
    SeriesORM,
    TeamORM,
    TournamentORM,
)
from stratx.database.session import create_session_factory
from stratx.storage.analytical import resolve_analytical_paths

_MAX_BIND_PARAMS = 30_000

_SYNC_MODEL_COLUMNS: dict[type[Base], tuple[str, ...]] = {
    DatasetSnapshotORM: (
        "snapshot_id",
        "dataset_commit_sha",
        "source_label",
        "schema_version",
        "processing_version",
        "series_count",
        "valid_series_count",
        "invalid_only_series_count",
        "recorded_at",
    ),
    TournamentORM: (
        "tournament_id",
        "tournament_name",
        "event",
        "event_tournament_id",
        "stage",
        "series_count",
        "first_scheduled",
        "last_scheduled",
        "source_label",
        "dataset_commit_sha",
    ),
    TeamORM: (
        "team_id",
        "name",
        "other_names",
        "series_count",
        "events",
        "source_label",
        "dataset_commit_sha",
    ),
    PlayerORM: (
        "player_id",
        "name",
        "other_names",
        "latest_team_id",
        "latest_team_name",
        "team_ids",
        "series_count",
        "first_seen",
        "last_seen",
        "source_label",
        "dataset_commit_sha",
    ),
    AgentORM: ("agent_id", "name", "source_label"),
    MapORM: ("map_id", "name", "source_label"),
    SeriesORM: (
        "series_id",
        "tournament_id",
        "stage",
        "tournament_stage_id",
        "team1_id",
        "team2_id",
        "best_of",
        "scheduled_start",
        "starts_at",
        "ends_at",
        "completed",
        "winner_team_id",
        "session_valid",
        "season",
        "source_label",
        "dataset_commit_sha",
    ),
    GameORM: (
        "game_id",
        "series_id",
        "map_id",
        "game_order",
        "patch",
        "team1_id",
        "team2_id",
        "starts_at",
        "ends_at",
        "completed",
        "winner_team_id",
        "team1_score",
        "team2_score",
        "session_valid",
    ),
    FeedSessionORM: (
        "feed_session_id",
        "series_id",
        "game_id",
        "session",
        "session_valid",
        "finished",
        "map_name",
        "patch",
    ),
    HistoricalRosterORM: (
        "roster_row_id",
        "series_id",
        "game_id",
        "team_id",
        "player_id",
        "character_id",
        "side",
        "participation_status",
        "session",
    ),
    RoundORM: (
        "round_id",
        "series_id",
        "game_id",
        "round_number",
        "team1_id",
        "team1_side",
        "team2_id",
        "team2_side",
        "winner_team_id",
        "end_condition",
        "started_at",
        "ended_at",
        "is_pistol",
    ),
    QualityReportORM: (
        "series_id",
        "overall_status",
        "eligible_for_analytics",
        "exclusion_reason",
        "supplement_accounted_match",
        "cast_invariant_match",
        "low_rate_fraction",
        "out_of_bounds_count",
        "unknown_weapon_kills",
        "total_unique_accepted_casts",
        "evaluated_at",
    ),
}


def _read_parquet_rows(parquet_dir: Path, table_name: str) -> list[dict[str, Any]]:
    table_dir = parquet_dir / table_name
    if not table_dir.is_dir():
        return []
    files = sorted(table_dir.rglob("*.parquet"))
    if not files:
        return []
    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(pq.ParquetFile(str(path)).read().to_pylist())
    return rows


def _deduplicate_by_pk(rows: list[dict[str, Any]], pk_cols: list[str]) -> list[dict[str, Any]]:
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(col) for col in pk_cols)
        deduped[key] = row
    return list(deduped.values())


def _build_unambiguous_stage_lookup(
    tournament_rows: list[dict[str, Any]],
) -> dict[tuple[str, str], str]:
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in tournament_rows:
        event_id = str(row.get("event_tournament_id") or "")
        stage = str(row.get("stage") or "")
        stage_id = str(row.get("tournament_id") or "")
        if event_id and stage and stage_id:
            by_key[(event_id, stage)].append(stage_id)
    return {key: vals[0] for key, vals in by_key.items() if len(vals) == 1}


def _upsert_rows(
    session: Session,
    model: type[Base],
    rows: list[dict[str, Any]],
) -> int:
    if not rows:
        return 0
    allowed = _SYNC_MODEL_COLUMNS[model]
    pk_cols = [col.name for col in inspect(model).primary_key]
    unique_rows = _deduplicate_by_pk(rows, pk_cols)
    filtered = [{col: row.get(col) for col in allowed} for row in unique_rows]
    batch_size = max(1, min(2000, _MAX_BIND_PARAMS // max(1, len(allowed))))
    for start in range(0, len(filtered), batch_size):
        chunk = filtered[start : start + batch_size]
        stmt = pg_insert(model.__table__).values(chunk)  # type: ignore[arg-type]
        update_cols = {col: stmt.excluded[col] for col in allowed if col not in pk_cols}
        session.execute(stmt.on_conflict_do_update(index_elements=pk_cols, set_=update_cols))
    return len(filtered)


def sync_snapshot_metadata_to_db(settings: Settings) -> dict[str, int]:
    """Idempotently load all 12 canonical Parquet metadata/match tables into PostgreSQL."""
    paths = resolve_analytical_paths(settings)
    factory = create_session_factory(settings)
    tournament_rows = _read_parquet_rows(paths.parquet_dir, "tournament_stages")
    stage_lookup = _build_unambiguous_stage_lookup(tournament_rows)
    series_rows = _read_parquet_rows(paths.parquet_dir, "series")
    for row in series_rows:
        if "tournament_stage_id" not in row:
            key = (str(row.get("tournament_id") or ""), str(row.get("stage") or ""))
            row["tournament_stage_id"] = stage_lookup.get(key)

    table_order: list[tuple[str, type[Base], list[dict[str, Any]] | None]] = [
        ("dataset_snapshots", DatasetSnapshotORM, None),
        ("tournament_stages", TournamentORM, tournament_rows),
        ("teams", TeamORM, None),
        ("players", PlayerORM, None),
        ("agents", AgentORM, None),
        ("maps", MapORM, None),
        ("series", SeriesORM, series_rows),
        ("games", GameORM, None),
        ("feed_sessions", FeedSessionORM, None),
        ("historical_rosters", HistoricalRosterORM, None),
        ("rounds", RoundORM, None),
        ("quality_reports", QualityReportORM, None),
    ]
    loaded: dict[str, int] = {}
    with factory() as session:
        try:
            for parquet_name, model, preloaded in table_order:
                rows = (
                    preloaded
                    if preloaded is not None
                    else _read_parquet_rows(paths.parquet_dir, parquet_name)
                )
                loaded[parquet_name] = _upsert_rows(session, model, rows)
            session.commit()
        except Exception as exc:
            session.rollback()
            raise StorageError(f"PostgreSQL synchronization rolled back: {exc}") from exc
    return loaded
