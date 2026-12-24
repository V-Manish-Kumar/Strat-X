"""Normalized PyArrow schemas, DuckDB analytical views, and record row builders."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from stratx.domain.models import CombatEventType, SourceLabel
from stratx.ingestion.stl_dataset.ability_supplement import StlSupplementResult
from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlSeriesIndexEntry
from stratx.ingestion.stl_dataset.event_parser import ReconstructedSeries

if TYPE_CHECKING:
    from stratx.processing.quality import SeriesQualityReport

SCHEMA_VERSION = "2.2.0"

_TS_TYPE = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True)
class TableSpec:
    """Definition for one Parquet-backed analytical table."""

    name: str
    schema: pa.Schema
    primary_keys: tuple[str, ...]
    partition_by_season: bool


TABLE_DEFINITIONS: dict[str, TableSpec] = {
    "dataset_snapshots": TableSpec(
        name="dataset_snapshots",
        schema=pa.schema(
            [
                ("snapshot_id", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("source_label", pa.string()),
                ("schema_version", pa.string()),
                ("processing_version", pa.string()),
                ("series_count", pa.int64()),
                ("valid_series_count", pa.int64()),
                ("invalid_only_series_count", pa.int64()),
                ("supplement_count", pa.int64()),
                ("tournament_count", pa.int64()),
                ("team_count", pa.int64()),
                ("player_count", pa.int64()),
                ("character_count", pa.int64()),
                ("game_row_count", pa.int64()),
                ("roster_row_count", pa.int64()),
                ("recorded_at", _TS_TYPE),
            ]
        ),
        primary_keys=("snapshot_id",),
        partition_by_season=False,
    ),
    "tournament_stages": TableSpec(
        name="tournament_stages",
        schema=pa.schema(
            [
                ("tournament_id", pa.string()),
                ("tournament_name", pa.string()),
                ("event", pa.string()),
                ("event_tournament_id", pa.string()),
                ("stage", pa.string()),
                ("series_count", pa.int64()),
                ("first_scheduled", pa.string()),
                ("last_scheduled", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("tournament_id",),
        partition_by_season=False,
    ),
    "teams": TableSpec(
        name="teams",
        schema=pa.schema(
            [
                ("team_id", pa.string()),
                ("name", pa.string()),
                ("other_names", pa.string()),
                ("series_count", pa.int64()),
                ("events", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("team_id",),
        partition_by_season=False,
    ),
    "players": TableSpec(
        name="players",
        schema=pa.schema(
            [
                ("player_id", pa.string()),
                ("name", pa.string()),
                ("other_names", pa.string()),
                ("latest_team_id", pa.string()),
                ("latest_team_name", pa.string()),
                ("team_ids", pa.string()),
                ("series_count", pa.int64()),
                ("first_seen", pa.string()),
                ("last_seen", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("player_id",),
        partition_by_season=False,
    ),
    "agents": TableSpec(
        name="agents",
        schema=pa.schema(
            [
                ("agent_id", pa.string()),
                ("name", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("agent_id",),
        partition_by_season=False,
    ),
    "maps": TableSpec(
        name="maps",
        schema=pa.schema(
            [
                ("map_id", pa.string()),
                ("name", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("map_id",),
        partition_by_season=False,
    ),
    "historical_rosters": TableSpec(
        name="historical_rosters",
        schema=pa.schema(
            [
                ("roster_row_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("game_number", pa.int64()),
                ("team_id", pa.string()),
                ("team_name", pa.string()),
                ("side", pa.string()),
                ("player_id", pa.string()),
                ("player_name", pa.string()),
                ("character_id", pa.string()),
                ("character_name", pa.string()),
                ("participation_status", pa.string()),
                ("session", pa.int64()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("roster_row_id",),
        partition_by_season=False,
    ),
    "feed_sessions": TableSpec(
        name="feed_sessions",
        schema=pa.schema(
            [
                ("feed_session_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("game_number", pa.int64()),
                ("map_name", pa.string()),
                ("patch", pa.string()),
                ("started_at", pa.string()),
                ("finished", pa.bool_()),
                ("winner_team_id", pa.string()),
                ("team1_id", pa.string()),
                ("team1_name", pa.string()),
                ("team1_side", pa.string()),
                ("team1_score", pa.int64()),
                ("team2_id", pa.string()),
                ("team2_name", pa.string()),
                ("team2_side", pa.string()),
                ("team2_score", pa.int64()),
                ("session", pa.int64()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
            ]
        ),
        primary_keys=("feed_session_id",),
        partition_by_season=False,
    ),
    "series": TableSpec(
        name="series",
        schema=pa.schema(
            [
                ("series_id", pa.string()),
                ("tournament_id", pa.string()),
                ("tournament_name", pa.string()),
                ("event", pa.string()),
                ("stage", pa.string()),
                ("team1_id", pa.string()),
                ("team2_id", pa.string()),
                ("best_of", pa.int64()),
                ("scheduled_start", _TS_TYPE),
                ("starts_at", _TS_TYPE),
                ("ends_at", _TS_TYPE),
                ("completed", pa.bool_()),
                ("winner_team_id", pa.string()),
                ("valid_sessions", pa.int64()),
                ("invalid_sessions", pa.int64()),
                ("session_valid", pa.bool_()),
                ("envelopes_processed", pa.int64()),
                ("events_processed", pa.int64()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("series_id",),
        partition_by_season=True,
    ),
    "games": TableSpec(
        name="games",
        schema=pa.schema(
            [
                ("game_id", pa.string()),
                ("series_id", pa.string()),
                ("tournament_id", pa.string()),
                ("map_id", pa.string()),
                ("game_order", pa.int64()),
                ("patch", pa.string()),
                ("team1_id", pa.string()),
                ("team2_id", pa.string()),
                ("starts_at", _TS_TYPE),
                ("ends_at", _TS_TYPE),
                ("completed", pa.bool_()),
                ("winner_team_id", pa.string()),
                ("team1_score", pa.int64()),
                ("team2_score", pa.int64()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("game_id",),
        partition_by_season=True,
    ),
    "rounds": TableSpec(
        name="rounds",
        schema=pa.schema(
            [
                ("round_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_number", pa.int64()),
                ("team1_id", pa.string()),
                ("team1_side", pa.string()),
                ("team2_id", pa.string()),
                ("team2_side", pa.string()),
                ("winner_team_id", pa.string()),
                ("end_condition", pa.string()),
                ("started_at", _TS_TYPE),
                ("ended_at", _TS_TYPE),
                ("is_pistol", pa.bool_()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("round_id",),
        partition_by_season=True,
    ),
    "team_round_performance": TableSpec(
        name="team_round_performance",
        schema=pa.schema(
            [
                ("team_round_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_id", pa.string()),
                ("round_number", pa.int64()),
                ("team_id", pa.string()),
                ("opponent_team_id", pa.string()),
                ("side", pa.string()),
                ("won", pa.bool_()),
                ("end_condition", pa.string()),
                ("is_pistol", pa.bool_()),
                ("started_at", _TS_TYPE),
                ("ended_at", _TS_TYPE),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("team_round_id",),
        partition_by_season=True,
    ),
    "player_performances": TableSpec(
        name="player_performances",
        schema=pa.schema(
            [
                ("performance_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("player_id", pa.string()),
                ("team_id", pa.string()),
                ("agent_id", pa.string()),
                ("rounds_played", pa.int64()),
                ("kills", pa.int64()),
                ("deaths", pa.int64()),
                ("assists", pa.int64()),
                ("damage", pa.float64()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("performance_id",),
        partition_by_season=True,
    ),
    "combat_events": TableSpec(
        name="combat_events",
        schema=pa.schema(
            [
                ("combat_event_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_id", pa.string()),
                ("sequence", pa.int64()),
                ("event_type", pa.string()),
                ("occurred_at", _TS_TYPE),
                ("actor_player_id", pa.string()),
                ("target_player_id", pa.string()),
                ("assisting_player_ids", pa.string()),
                ("damage", pa.float64()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("combat_event_id",),
        partition_by_season=True,
    ),
    "economy_events": TableSpec(
        name="economy_events",
        schema=pa.schema(
            [
                ("economy_event_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_id", pa.string()),
                ("team_id", pa.string()),
                ("credits_before", pa.int64()),
                ("credits_spent", pa.int64()),
                ("credits_awarded", pa.int64()),
                ("credits_after", pa.int64()),
                ("equipment_ids", pa.string()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("economy_event_id",),
        partition_by_season=True,
    ),
    "weapon_observations": TableSpec(
        name="weapon_observations",
        schema=pa.schema(
            [
                ("observation_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_id", pa.string()),
                ("occurred_at", _TS_TYPE),
                ("player_id", pa.string()),
                ("team_id", pa.string()),
                ("weapon_id", pa.string()),
                ("kind", pa.string()),
                ("target_player_id", pa.string()),
                ("combat_event_id", pa.string()),
                ("damage_amount", pa.float64()),
                ("pos_x", pa.float64()),
                ("pos_y", pa.float64()),
                ("pos_z", pa.float64()),
                ("coordinate_system_id", pa.string()),
                ("game_patch", pa.string()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("observation_id",),
        partition_by_season=True,
    ),
    "ability_casts": TableSpec(
        name="ability_casts",
        schema=pa.schema(
            [
                ("observation_id", pa.string()),
                ("series_id", pa.string()),
                ("game_id", pa.string()),
                ("round_id", pa.string()),
                ("grid_event_id", pa.string()),
                ("in_grid", pa.bool_()),
                ("cast_origin_source", pa.string()),
                ("occurred_at", _TS_TYPE),
                ("player_id", pa.string()),
                ("team_id", pa.string()),
                ("agent_id", pa.string()),
                ("ability_id", pa.string()),
                ("slot", pa.string()),
                ("charges_consumed", pa.int64()),
                ("quality", pa.string()),
                ("precision", pa.string()),
                ("low_rate_1hz", pa.bool_()),
                ("within_map_bounds", pa.bool_()),
                ("pos_x", pa.float64()),
                ("pos_y", pa.float64()),
                ("pos_z", pa.float64()),
                ("view_x", pa.float64()),
                ("view_y", pa.float64()),
                ("view_z", pa.float64()),
                ("vel_x", pa.float64()),
                ("vel_y", pa.float64()),
                ("vel_z", pa.float64()),
                ("interpolation_weight", pa.float64()),
                ("session_valid", pa.bool_()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("observation_id",),
        partition_by_season=True,
    ),
    "quality_reports": TableSpec(
        name="quality_reports",
        schema=pa.schema(
            [
                ("series_id", pa.string()),
                ("overall_status", pa.string()),
                ("eligible_for_analytics", pa.bool_()),
                ("exclusion_reason", pa.string()),
                ("supplement_accounted_match", pa.bool_()),
                ("cast_invariant_match", pa.bool_()),
                ("low_rate_fraction", pa.float64()),
                ("out_of_bounds_count", pa.int64()),
                ("unknown_weapon_kills", pa.int64()),
                ("joined_grid_events", pa.int64()),
                ("grid_only_casts", pa.int64()),
                ("supplement_only_casts", pa.int64()),
                ("total_unique_accepted_casts", pa.int64()),
                ("excluded_rolled_back_casts", pa.int64()),
                ("excluded_invalid_session_casts", pa.int64()),
                ("excluded_unmatched_map_casts", pa.int64()),
                ("unmatched_in_grid", pa.int64()),
                ("mismatched_in_grid", pa.int64()),
                ("duplicate_grid_links", pa.int64()),
                ("evaluated_at", _TS_TYPE),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("series_id",),
        partition_by_season=True,
    ),
    "quality_checks": TableSpec(
        name="quality_checks",
        schema=pa.schema(
            [
                ("check_id", pa.string()),
                ("series_id", pa.string()),
                ("check_name", pa.string()),
                ("status", pa.string()),
                ("detail", pa.string()),
                ("source_label", pa.string()),
                ("dataset_commit_sha", pa.string()),
                ("schema_version", pa.string()),
                ("season", pa.int32()),
            ]
        ),
        primary_keys=("check_id",),
        partition_by_season=True,
    ),
}


ANALYTICAL_VIEW_DEFINITIONS: dict[str, str] = {
    "v_kill_events": f"""
        SELECT *
        FROM combat_events
        WHERE event_type = '{CombatEventType.KILL.value}'
    """,
    "v_damage_events": f"""
        SELECT *
        FROM combat_events
        WHERE event_type = '{CombatEventType.DAMAGE.value}'
    """,
    "v_spike_events": f"""
        SELECT *
        FROM combat_events
        WHERE event_type IN (
            '{CombatEventType.SPIKE_PLANT.value}',
            '{CombatEventType.SPIKE_DEFUSE.value}',
            '{CombatEventType.SPIKE_DETONATE.value}'
        )
    """,
    "v_confirmed_weapon_usage": """
        SELECT *
        FROM weapon_observations
        WHERE kind IN ('KILL', 'DAMAGE') AND weapon_id <> 'unknown'
    """,
    "v_team_historical_performance": """
        SELECT
            tr.team_id,
            COALESCE(t.name, tr.team_id) AS team_name,
            COUNT(DISTINCT tr.series_id) AS series_played,
            COUNT(DISTINCT tr.game_id) AS games_played,
            COUNT(*) AS rounds_played,
            SUM(CASE WHEN tr.won THEN 1 ELSE 0 END) AS rounds_won,
            AVG(CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) AS round_win_rate,
            AVG(CASE WHEN tr.side = 'ATTACK' THEN (CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) END)
                AS attack_round_win_rate,
            AVG(CASE WHEN tr.side = 'DEFENCE' THEN (CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) END)
                AS defense_round_win_rate
        FROM team_round_performance tr
        LEFT JOIN teams t ON t.team_id = tr.team_id
        WHERE tr.session_valid = TRUE
        GROUP BY tr.team_id, t.name
    """,
    "v_player_historical_performance": """
        SELECT
            pp.player_id,
            COALESCE(p.name, pp.player_id) AS player_name,
            COUNT(DISTINCT pp.series_id) AS series_played,
            COUNT(DISTINCT pp.game_id) AS games_played,
            SUM(pp.rounds_played) AS rounds_played,
            SUM(COALESCE(pp.kills, 0)) AS total_kills,
            SUM(COALESCE(pp.deaths, 0)) AS total_deaths,
            SUM(COALESCE(pp.assists, 0)) AS total_assists,
            SUM(COALESCE(pp.damage, 0.0)) AS total_damage,
            CASE
                WHEN SUM(COALESCE(pp.deaths, 0)) > 0
                THEN CAST(SUM(COALESCE(pp.kills, 0)) AS DOUBLE) / SUM(COALESCE(pp.deaths, 0))
                ELSE NULL
            END AS kd_ratio
        FROM player_performances pp
        LEFT JOIN players p ON p.player_id = pp.player_id
        WHERE pp.session_valid = TRUE
        GROUP BY pp.player_id, p.name
    """,
    "v_map_tendencies": """
        SELECT
            g.map_id,
            COUNT(DISTINCT g.series_id) AS series_count,
            COUNT(DISTINCT g.game_id) AS games_count,
            COUNT(r.round_id) AS rounds_count,
            AVG(CASE WHEN tr.side = 'ATTACK' AND tr.won THEN 1.0
                     WHEN tr.side = 'ATTACK' THEN 0.0 END) AS attack_win_rate,
            AVG(CASE WHEN tr.side = 'DEFENCE' AND tr.won THEN 1.0
                     WHEN tr.side = 'DEFENCE' THEN 0.0 END) AS defense_win_rate,
            AVG(CASE WHEN r.end_condition = 'SPIKE_DETONATION' THEN 1.0 ELSE 0.0 END)
                AS spike_detonation_rate,
            AVG(CASE WHEN r.end_condition = 'SPIKE_DEFUSE' THEN 1.0 ELSE 0.0 END)
                AS spike_defuse_rate
        FROM games g
        LEFT JOIN rounds r ON r.game_id = g.game_id
        LEFT JOIN team_round_performance tr ON tr.round_id = r.round_id
        WHERE g.session_valid = TRUE
        GROUP BY g.map_id
    """,
    "v_agent_tendencies": """
        SELECT
            pp.agent_id,
            COALESCE(a.name, pp.agent_id) AS agent_name,
            COUNT(*) AS game_appearances,
            COUNT(DISTINCT pp.player_id) AS unique_players,
            SUM(COALESCE(pp.kills, 0)) AS total_kills,
            SUM(COALESCE(pp.deaths, 0)) AS total_deaths,
            SUM(COALESCE(pp.assists, 0)) AS total_assists
        FROM player_performances pp
        LEFT JOIN agents a ON a.agent_id = pp.agent_id
        WHERE pp.session_valid = TRUE
        GROUP BY pp.agent_id, a.name
    """,
    "v_utility_cast_summary": """
        SELECT
            ac.team_id,
            ac.agent_id,
            ac.ability_id,
            ac.cast_origin_source,
            ac.quality,
            ac.precision,
            COUNT(*) AS cast_count,
            SUM(CASE WHEN ac.low_rate_1hz THEN 1 ELSE 0 END) AS low_rate_casts,
            SUM(CASE WHEN ac.within_map_bounds = FALSE THEN 1 ELSE 0 END) AS out_of_bounds_casts
        FROM ability_casts ac
        WHERE ac.session_valid = TRUE
        GROUP BY
            ac.team_id,
            ac.agent_id,
            ac.ability_id,
            ac.cast_origin_source,
            ac.quality,
            ac.precision
    """,
    "v_operator_summary": """
        SELECT
            wo.team_id,
            wo.player_id,
            wo.kind,
            COUNT(*) AS observation_count,
            COUNT(DISTINCT wo.game_id) AS games_observed,
            COUNT(DISTINCT wo.round_id) AS rounds_observed
        FROM weapon_observations wo
        WHERE wo.session_valid = TRUE AND LOWER(wo.weapon_id) = 'operator'
        GROUP BY wo.team_id, wo.player_id, wo.kind
    """,
    "v_data_quality_summary": """
        SELECT
            overall_status,
            eligible_for_analytics,
            COALESCE(exclusion_reason, 'NONE') AS exclusion_reason,
            COUNT(*) AS series_count,
            SUM(total_unique_accepted_casts) AS total_unique_accepted_casts,
            SUM(joined_grid_events) AS joined_grid_events,
            SUM(grid_only_casts) AS grid_only_casts,
            SUM(supplement_only_casts) AS supplement_only_casts,
            SUM(excluded_rolled_back_casts) AS excluded_rolled_back_casts,
            SUM(unknown_weapon_kills) AS unknown_weapon_kills
        FROM quality_reports
        GROUP BY overall_status, eligible_for_analytics, COALESCE(exclusion_reason, 'NONE')
    """,
    "v_feature_availability_summary": """
        SELECT
            COUNT(DISTINCT s.series_id) AS total_series,
            COUNT(DISTINCT g.game_id) AS total_games,
            COUNT(DISTINCT r.round_id) AS total_rounds,
            COUNT(DISTINCT ce.combat_event_id) AS total_combat_events,
            COUNT(DISTINCT ac.observation_id) AS total_ability_casts,
            COUNT(DISTINCT wo.observation_id) AS total_weapon_observations
        FROM series s
        LEFT JOIN games g ON g.series_id = s.series_id
        LEFT JOIN rounds r ON r.series_id = s.series_id
        LEFT JOIN combat_events ce ON ce.series_id = s.series_id
        LEFT JOIN ability_casts ac ON ac.series_id = s.series_id
        LEFT JOIN weapon_observations wo ON wo.series_id = s.series_id
    """,
}


def rows_to_arrow_table(table_name: str, rows: list[dict[str, Any]]) -> pa.Table:
    """Convert row dictionaries into a schema-validated PyArrow Table."""
    spec = TABLE_DEFINITIONS[table_name]
    if not rows:
        return spec.schema.empty_table()
    columns: dict[str, list[Any]] = {field.name: [] for field in spec.schema}
    for row in rows:
        for field in spec.schema:
            columns[field.name].append(row.get(field.name))
    arrays = [pa.array(columns[field.name], type=field.type) for field in spec.schema]
    return pa.Table.from_arrays(arrays, schema=spec.schema)


def _read_players_csv(root: Path) -> list[dict[str, str]]:
    players_path = root / "meta" / "players.csv"
    if not players_path.is_file():
        return []
    with players_path.open("r", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("title") == "val"]


def build_catalog_snapshot_tables(
    catalog: StlCatalog,
    *,
    processing_version: str,
    source_label: str = SourceLabel.GRID_STL_OFFICIAL.value,
) -> dict[str, list[dict[str, Any]]]:
    """Convert catalog metadata CSVs into snapshot rows for Parquet export."""
    commit_sha = catalog.commit_sha or "unknown"
    status = catalog.status(include_compressed_size=False)
    now = datetime.now(UTC)

    snapshots = [
        {
            "snapshot_id": f"stl:{commit_sha[:12]}",
            "dataset_commit_sha": commit_sha,
            "source_label": source_label,
            "schema_version": SCHEMA_VERSION,
            "processing_version": processing_version,
            "series_count": status.series_count,
            "valid_series_count": status.valid_series_count,
            "invalid_only_series_count": status.invalid_only_series_count,
            "supplement_count": status.supplement_count,
            "tournament_count": status.tournament_count,
            "team_count": status.team_count,
            "player_count": status.player_count,
            "character_count": status.character_count,
            "game_row_count": status.game_row_count,
            "roster_row_count": status.roster_row_count,
            "recorded_at": now,
        }
    ]
    tournaments = [
        {
            "tournament_id": item.tournament_id,
            "tournament_name": item.tournament_name,
            "event": item.event,
            "event_tournament_id": item.event_tournament_id,
            "stage": item.stage,
            "series_count": item.series_count,
            "first_scheduled": item.first_scheduled,
            "last_scheduled": item.last_scheduled,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for item in catalog.tournaments
    ]
    teams = [
        {
            "team_id": item.team_id,
            "name": item.name,
            "other_names": ";".join(item.other_names) if item.other_names else None,
            "series_count": item.series_count,
            "events": ";".join(item.events) if item.events else None,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for item in catalog.teams
    ]
    players = [
        {
            "player_id": row["player_id"].strip(),
            "name": row.get("name", "").strip() or None,
            "other_names": row.get("other_names", "").strip() or None,
            "latest_team_id": row.get("latest_team_id", "").strip() or None,
            "latest_team_name": row.get("latest_team_name", "").strip() or None,
            "team_ids": row.get("team_ids", "").strip() or None,
            "series_count": int(row["series_count"]) if row.get("series_count") else 0,
            "first_seen": row.get("first_seen", "").strip() or None,
            "last_seen": row.get("last_seen", "").strip() or None,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for row in _read_players_csv(catalog.root)
    ]
    agents = [
        {
            "agent_id": agent_id,
            "name": name,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for agent_id, name in sorted(catalog.characters.items())
    ]
    seen_maps: dict[str, str] = {}
    feed_sessions: list[dict[str, Any]] = []
    for game in catalog.games:
        if game.map_name:
            seen_maps[game.map_name] = game.map_name
        feed_sessions.append(
            {
                "feed_session_id": f"{game.series_id}:{game.game_id}:{game.session}",
                "series_id": game.series_id,
                "game_id": game.game_id,
                "game_number": game.game_number,
                "map_name": game.map_name,
                "patch": game.patch or None,
                "started_at": game.started_at or None,
                "finished": game.finished,
                "winner_team_id": game.winner_team_id or None,
                "team1_id": game.team1_id or None,
                "team1_name": game.team1_name or None,
                "team1_side": game.team1_side or None,
                "team1_score": game.team1_score,
                "team2_id": game.team2_id or None,
                "team2_name": game.team2_name or None,
                "team2_side": game.team2_side or None,
                "team2_score": game.team2_score,
                "session": game.session,
                "session_valid": game.session_valid,
                "source_label": source_label,
                "dataset_commit_sha": commit_sha,
                "schema_version": SCHEMA_VERSION,
            }
        )
    maps = [
        {
            "map_id": map_id,
            "name": map_name,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for map_id, map_name in sorted(seen_maps.items())
    ]
    rosters = [
        {
            "roster_row_id": (f"{r.series_id}:{r.game_id}:{r.session}:{r.team_id}:{r.player_id}"),
            "series_id": r.series_id,
            "game_id": r.game_id,
            "game_number": r.game_number,
            "team_id": r.team_id,
            "team_name": r.team_name,
            "side": r.side or None,
            "player_id": r.player_id,
            "player_name": r.player_name,
            "character_id": r.character_id or None,
            "character_name": r.character_name or None,
            "participation_status": r.participation_status or None,
            "session": r.session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
        }
        for r in catalog.rosters
    ]
    return {
        "dataset_snapshots": snapshots,
        "tournament_stages": tournaments,
        "teams": teams,
        "players": players,
        "agents": agents,
        "maps": maps,
        "historical_rosters": rosters,
        "feed_sessions": feed_sessions,
    }


def build_series_table_rows(
    entry: StlSeriesIndexEntry,
    rec: ReconstructedSeries,
    supp: StlSupplementResult,
    quality: SeriesQualityReport,
    *,
    dataset_commit_sha: str | None,
    catalog: StlCatalog | None = None,
    source_label: str = SourceLabel.GRID_STL_OFFICIAL.value,
) -> dict[str, list[dict[str, Any]]]:
    """Build normalized analytical row dictionaries for one processed series."""
    commit_sha = dataset_commit_sha or "unknown"
    season = entry.scheduled_start.year
    has_valid_session = rec.valid_sessions > 0
    evaluated_at = datetime.now(UTC)

    games_meta_by_id = (
        {g.game_id: g for g in catalog.games_for_series(entry.series_id) if g.session_valid}
        if catalog is not None
        else {}
    )
    outcomes_by_match = {outcome.match_id: outcome for outcome in rec.match_outcomes}

    series_rows: list[dict[str, Any]] = []
    if rec.series is not None:
        series_rows.append(
            {
                "series_id": rec.series.id,
                "tournament_id": rec.series.tournament_id,
                "tournament_name": rec.tournament_name,
                "event": entry.event,
                "stage": entry.stage,
                "team1_id": rec.series.team_ids[0],
                "team2_id": rec.series.team_ids[1],
                "best_of": rec.series.best_of,
                "scheduled_start": entry.scheduled_start,
                "starts_at": rec.series.starts_at,
                "ends_at": rec.series.ends_at,
                "completed": rec.series.completed,
                "winner_team_id": rec.series.winner_team_id,
                "valid_sessions": rec.valid_sessions,
                "invalid_sessions": rec.invalid_sessions,
                "session_valid": has_valid_session,
                "envelopes_processed": rec.envelopes_processed,
                "events_processed": rec.events_processed,
                "source_label": source_label,
                "dataset_commit_sha": commit_sha,
                "schema_version": SCHEMA_VERSION,
                "season": season,
            }
        )

    game_rows: list[dict[str, Any]] = []
    for match in rec.matches:
        outcome = outcomes_by_match.get(match.id)
        game_meta = games_meta_by_id.get(match.id)
        t1, t2 = match.team_ids
        t1_score = outcome.team_round_scores.get(t1) if outcome is not None else None
        t2_score = outcome.team_round_scores.get(t2) if outcome is not None else None
        game_rows.append(
            {
                "game_id": match.id,
                "series_id": match.series_id,
                "tournament_id": rec.tournament_id,
                "map_id": match.map_id,
                "game_order": match.order,
                "patch": game_meta.patch if game_meta is not None and game_meta.patch else None,
                "team1_id": t1,
                "team2_id": t2,
                "starts_at": match.starts_at,
                "ends_at": match.ends_at,
                "completed": match.completed,
                "winner_team_id": match.winner_team_id,
                "team1_score": t1_score,
                "team2_score": t2_score,
                "session_valid": has_valid_session,
                "source_label": source_label,
                "dataset_commit_sha": commit_sha,
                "schema_version": SCHEMA_VERSION,
                "season": season,
            }
        )

    round_rows: list[dict[str, Any]] = []
    team_round_rows: list[dict[str, Any]] = []
    game_id_by_round: dict[str, str] = {}
    for rnd in rec.rounds:
        game_id_by_round[rnd.id] = rnd.match_id
        team_items = list(rnd.team_sides.items())
        team1_id, team1_side = team_items[0]
        team2_id, team2_side = team_items[1]
        round_rows.append(
            {
                "round_id": rnd.id,
                "series_id": rec.series_id,
                "game_id": rnd.match_id,
                "round_number": rnd.number,
                "team1_id": team1_id,
                "team1_side": team1_side.value,
                "team2_id": team2_id,
                "team2_side": team2_side.value,
                "winner_team_id": rnd.winner_team_id,
                "end_condition": rnd.end_condition.value,
                "started_at": rnd.started_at,
                "ended_at": rnd.ended_at,
                "is_pistol": rnd.is_pistol,
                "session_valid": has_valid_session,
                "source_label": source_label,
                "dataset_commit_sha": commit_sha,
                "schema_version": SCHEMA_VERSION,
                "season": season,
            }
        )
        for team_id, side in team_items:
            opponent_id = team2_id if team_id == team1_id else team1_id
            team_round_rows.append(
                {
                    "team_round_id": f"{rnd.id}:{team_id}",
                    "series_id": rec.series_id,
                    "game_id": rnd.match_id,
                    "round_id": rnd.id,
                    "round_number": rnd.number,
                    "team_id": team_id,
                    "opponent_team_id": opponent_id,
                    "side": side.value,
                    "won": team_id == rnd.winner_team_id,
                    "end_condition": rnd.end_condition.value,
                    "is_pistol": rnd.is_pistol,
                    "started_at": rnd.started_at,
                    "ended_at": rnd.ended_at,
                    "session_valid": has_valid_session,
                    "source_label": source_label,
                    "dataset_commit_sha": commit_sha,
                    "schema_version": SCHEMA_VERSION,
                    "season": season,
                }
            )

    perf_rows = [
        {
            "performance_id": perf.id,
            "series_id": rec.series_id,
            "game_id": perf.match_id,
            "player_id": perf.player_id,
            "team_id": perf.team_id,
            "agent_id": perf.agent_id,
            "rounds_played": perf.rounds_played,
            "kills": perf.kills,
            "deaths": perf.deaths,
            "assists": perf.assists,
            "damage": perf.damage,
            "session_valid": has_valid_session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for perf in rec.performances
    ]

    combat_rows = [
        {
            "combat_event_id": evt.id,
            "series_id": rec.series_id,
            "game_id": evt.match_id,
            "round_id": evt.round_id,
            "sequence": evt.sequence,
            "event_type": evt.event_type.value,
            "occurred_at": evt.timestamp,
            "actor_player_id": evt.actor_player_id,
            "target_player_id": evt.target_player_id,
            "assisting_player_ids": (
                ";".join(evt.assisting_player_ids) if evt.assisting_player_ids else None
            ),
            "damage": evt.damage,
            "session_valid": has_valid_session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for evt in rec.combat_events
    ]

    econ_rows = [
        {
            "economy_event_id": econ.id,
            "series_id": rec.series_id,
            "game_id": game_id_by_round.get(econ.round_id),
            "round_id": econ.round_id,
            "team_id": econ.team_id,
            "credits_before": econ.credits_before,
            "credits_spent": econ.credits_spent,
            "credits_awarded": econ.credits_awarded,
            "credits_after": econ.credits_after,
            "equipment_ids": ";".join(econ.equipment_ids) if econ.equipment_ids else None,
            "session_valid": has_valid_session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for econ in rec.economy_events
    ]

    weapon_rows = [
        {
            "observation_id": obs.id,
            "series_id": obs.series_id,
            "game_id": obs.match_id,
            "round_id": obs.round_id,
            "occurred_at": obs.timestamp,
            "player_id": obs.player_id,
            "team_id": obs.team_id,
            "weapon_id": obs.weapon_id,
            "kind": obs.kind.value,
            "target_player_id": obs.target_player_id,
            "combat_event_id": obs.combat_event_id,
            "damage_amount": obs.damage_amount,
            "pos_x": obs.position.x if obs.position is not None else None,
            "pos_y": obs.position.y if obs.position is not None else None,
            "pos_z": obs.position.z if obs.position is not None else None,
            "coordinate_system_id": (
                obs.position.coordinate_system_id if obs.position is not None else None
            ),
            "game_patch": obs.game_patch,
            "session_valid": has_valid_session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for obs in rec.weapon_observations
    ]

    cast_rows = [
        {
            "observation_id": cast.observation_id,
            "series_id": cast.series_id,
            "game_id": cast.game_id,
            "round_id": cast.round_id,
            "grid_event_id": cast.grid_event_id,
            "in_grid": cast.in_grid,
            "cast_origin_source": cast.cast_origin_source,
            "occurred_at": cast.occurred_at,
            "player_id": cast.player_id,
            "team_id": cast.team_id,
            "agent_id": cast.agent_id,
            "ability_id": cast.ability_id,
            "slot": cast.slot,
            "charges_consumed": cast.charges_consumed,
            "quality": cast.quality,
            "precision": cast.precision,
            "low_rate_1hz": cast.low_rate_1hz,
            "within_map_bounds": cast.within_map_bounds,
            "pos_x": cast.position[0] if cast.position is not None else None,
            "pos_y": cast.position[1] if cast.position is not None else None,
            "pos_z": cast.position[2] if cast.position is not None else None,
            "view_x": cast.view_direction[0] if cast.view_direction is not None else None,
            "view_y": cast.view_direction[1] if cast.view_direction is not None else None,
            "view_z": cast.view_direction[2] if cast.view_direction is not None else None,
            "vel_x": cast.velocity[0] if cast.velocity is not None else None,
            "vel_y": cast.velocity[1] if cast.velocity is not None else None,
            "vel_z": cast.velocity[2] if cast.velocity is not None else None,
            "interpolation_weight": cast.interpolation_weight,
            "session_valid": has_valid_session,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for cast in supp.cast_telemetry
    ]

    quality_report_rows = [
        {
            "series_id": quality.series_id,
            "overall_status": quality.overall_status.value,
            "eligible_for_analytics": quality.eligible_for_analytics,
            "exclusion_reason": quality.exclusion_reason,
            "supplement_accounted_match": quality.supplement_accounted_match,
            "cast_invariant_match": quality.cast_invariant_match,
            "low_rate_fraction": quality.low_rate_fraction,
            "out_of_bounds_count": quality.out_of_bounds_count,
            "unknown_weapon_kills": quality.unknown_weapon_kills,
            "joined_grid_events": supp.joined_grid_events,
            "grid_only_casts": supp.grid_only_casts,
            "supplement_only_casts": supp.supplement_only_casts,
            "total_unique_accepted_casts": supp.total_unique_accepted_casts,
            "excluded_rolled_back_casts": supp.excluded_rolled_back_casts,
            "excluded_invalid_session_casts": supp.excluded_invalid_session_casts,
            "excluded_unmatched_map_casts": supp.excluded_unmatched_map_casts,
            "unmatched_in_grid": supp.unmatched_in_grid,
            "mismatched_in_grid": supp.mismatched_in_grid,
            "duplicate_grid_links": supp.duplicate_grid_links,
            "evaluated_at": evaluated_at,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
    ]

    quality_check_rows = [
        {
            "check_id": f"{quality.series_id}:{check.check_name}",
            "series_id": quality.series_id,
            "check_name": check.check_name,
            "status": check.status.value,
            "detail": check.detail,
            "source_label": source_label,
            "dataset_commit_sha": commit_sha,
            "schema_version": SCHEMA_VERSION,
            "season": season,
        }
        for check in quality.checks
    ]

    return {
        "series": series_rows,
        "games": game_rows,
        "rounds": round_rows,
        "team_round_performance": team_round_rows,
        "player_performances": perf_rows,
        "combat_events": combat_rows,
        "economy_events": econ_rows,
        "weapon_observations": weapon_rows,
        "ability_casts": cast_rows,
        "quality_reports": quality_report_rows,
        "quality_checks": quality_check_rows,
    }
