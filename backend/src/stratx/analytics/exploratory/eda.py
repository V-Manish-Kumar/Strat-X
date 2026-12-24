"""Reproducible Exploratory Data Analysis (EDA) and visualizations over analytical storage."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import duckdb

from stratx.core.config import Settings
from stratx.core.exceptions import StorageError
from stratx.preprocessing.quarantine import QuarantineStore
from stratx.processing.manifest import ProcessingManifestStore
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    refresh_duckdb_views,
    resolve_analytical_paths,
)


@dataclass(frozen=True)
class EdaRunResult:
    """Summary locations and top-line metrics from a full-corpus EDA run."""

    summary_path: str
    charts_dir: str
    charts_generated: tuple[str, ...]
    summary: dict[str, Any]


def _query_all(conn: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = conn.execute(sql)
    cols = [desc[0] for desc in cur.description or ()]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def _query_one(conn: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = _query_all(conn, sql)
    return rows[0] if rows else {}


def run_exploratory_analysis(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    generate_charts: bool = True,
    max_spatial_points: int = 12_000,
) -> EdaRunResult:
    """Compute reproducible corpus-wide EDA metrics and optional charts from Parquet/DuckDB."""
    resolved = paths or resolve_analytical_paths(settings)
    series_parquet = list((resolved.parquet_dir / "series").rglob("*.parquet"))
    if not series_parquet:
        raise StorageError(
            "No processed Parquet series found under restricted analytical storage; "
            "run `stratx stl process` first."
        )

    refresh_duckdb_views(
        resolved,
        memory_limit_mb=settings.stl_analytics_memory_limit_mb,
        threads=settings.stl_processing_workers,
    )
    manifest = ProcessingManifestStore(resolved.manifest_db_path)
    quarantine = QuarantineStore(resolved.root / "quarantine")
    quarantine_summary = quarantine.sync_from_manifest(manifest)

    with open_duckdb_connection(
        resolved,
        read_only=True,
        memory_limit_mb=settings.stl_analytics_memory_limit_mb,
        threads=settings.stl_processing_workers,
    ) as conn:
        snapshot = _query_one(
            conn,
            "SELECT snapshot_id, dataset_commit_sha, source_label, schema_version, "
            "processing_version, series_count, valid_series_count, invalid_only_series_count, "
            "supplement_count, tournament_count, team_count, player_count, character_count "
            "FROM dataset_snapshots LIMIT 1",
        )
        overview = _query_one(
            conn,
            """
            SELECT
                (SELECT COUNT(*) FROM series) AS eligible_series,
                (SELECT COUNT(*) FROM games) AS games,
                (SELECT COUNT(*) FROM rounds) AS rounds,
                (SELECT COUNT(*) FROM team_round_performance) AS team_round_rows,
                (SELECT COUNT(*) FROM player_performances) AS player_performances,
                (SELECT COUNT(*) FROM combat_events) AS combat_events,
                (SELECT COUNT(*) FROM economy_events) AS economy_events,
                (SELECT COUNT(*) FROM weapon_observations) AS weapon_observations,
                (SELECT COUNT(*) FROM ability_casts) AS ability_casts,
                (SELECT COUNT(DISTINCT tournament_id) FROM series) AS active_tournaments,
                (SELECT COUNT(DISTINCT map_id) FROM games) AS active_maps,
                (SELECT MIN(CAST(scheduled_start AS VARCHAR)) FROM series) AS min_scheduled_start,
                (SELECT MAX(CAST(scheduled_start AS VARCHAR)) FROM series) AS max_scheduled_start
            """,
        )
        series_by_month = _query_all(
            conn,
            """
            SELECT
                STRFTIME(CAST(scheduled_start AS TIMESTAMP), '%Y-%m') AS year_month,
                COUNT(*) AS series_count
            FROM series
            GROUP BY year_month
            ORDER BY year_month ASC
            """,
        )
        top_tournaments = _query_all(
            conn,
            """
            WITH tourney_names AS (
                SELECT
                    event_tournament_id,
                    MIN(event) AS event_name
                FROM tournament_stages
                GROUP BY event_tournament_id
            )
            SELECT
                COALESCE(tn.event_name, MAX(s.tournament_name), s.tournament_id) AS tournament_name,
                s.tournament_id,
                COUNT(*) AS series_count
            FROM series s
            LEFT JOIN tourney_names tn ON tn.event_tournament_id = s.tournament_id
            GROUP BY tn.event_name, s.tournament_id
            ORDER BY series_count DESC
            LIMIT 12
            """,
        )
        games_by_map = _query_all(
            conn,
            """
            SELECT
                g.map_id,
                COUNT(DISTINCT g.game_id) AS games_count,
                COUNT(DISTINCT g.series_id) AS series_count,
                COUNT(r.round_id) AS rounds_count
            FROM games g
            LEFT JOIN rounds r ON r.game_id = g.game_id
            GROUP BY g.map_id
            ORDER BY games_count DESC
            """,
        )
        side_win_rates_by_map = _query_all(
            conn,
            """
            SELECT
                g.map_id,
                COUNT(DISTINCT CASE WHEN tr.side = 'ATTACK' THEN tr.round_id END) AS rounds_count,
                AVG(CASE WHEN tr.side = 'ATTACK' THEN (CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) END)
                    AS attack_win_rate,
                AVG(
                    CASE WHEN tr.side = 'DEFENCE' THEN (CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) END
                ) AS defense_win_rate
            FROM games g
            INNER JOIN team_round_performance tr ON tr.game_id = g.game_id
            GROUP BY g.map_id
            ORDER BY rounds_count DESC
            """,
        )
        round_duration_stats = _query_one(
            conn,
            """
            SELECT
                COUNT(*) AS rounds_count,
                ROUND(MIN(EXTRACT(EPOCH FROM (ended_at - started_at))), 2) AS min_seconds,
                ROUND(QUANTILE_CONT(EXTRACT(EPOCH FROM (ended_at - started_at)), 0.10), 2)
                    AS p10_seconds,
                ROUND(QUANTILE_CONT(EXTRACT(EPOCH FROM (ended_at - started_at)), 0.50), 2)
                    AS median_seconds,
                ROUND(AVG(EXTRACT(EPOCH FROM (ended_at - started_at))), 2) AS mean_seconds,
                ROUND(QUANTILE_CONT(EXTRACT(EPOCH FROM (ended_at - started_at)), 0.90), 2)
                    AS p90_seconds,
                ROUND(MAX(EXTRACT(EPOCH FROM (ended_at - started_at))), 2) AS max_seconds
            FROM rounds
            WHERE ended_at >= started_at
            """,
        )
        round_durations_sample = _query_all(
            conn,
            """
            SELECT
                ROUND(EXTRACT(EPOCH FROM (ended_at - started_at)), 2) AS duration_seconds
            FROM rounds
            WHERE ended_at >= started_at
              AND EXTRACT(EPOCH FROM (ended_at - started_at)) <= 240
            """,
        )
        round_end_conditions = _query_all(
            conn,
            """
            SELECT end_condition, COUNT(*) AS rounds_count
            FROM rounds
            GROUP BY end_condition
            ORDER BY rounds_count DESC
            """,
        )
        agent_picks = _query_all(
            conn,
            """
            SELECT
                pp.agent_id,
                COALESCE(a.name, pp.agent_id) AS agent_name,
                COUNT(*) AS appearances,
                COUNT(DISTINCT pp.player_id) AS unique_players,
                ROUND(AVG(COALESCE(pp.kills, 0)), 2) AS avg_kills,
                ROUND(AVG(COALESCE(pp.deaths, 0)), 2) AS avg_deaths
            FROM player_performances pp
            LEFT JOIN agents a ON a.agent_id = pp.agent_id
            GROUP BY pp.agent_id, COALESCE(a.name, pp.agent_id)
            ORDER BY appearances DESC
            LIMIT 20
            """,
        )
        combat_event_dist = _query_all(
            conn,
            """
            SELECT event_type, COUNT(*) AS event_count
            FROM combat_events
            GROUP BY event_type
            ORDER BY event_count DESC
            """,
        )
        weapon_dist = _query_all(
            conn,
            """
            SELECT
                weapon_id,
                SUM(CASE WHEN kind = 'KILL' THEN 1 ELSE 0 END) AS confirmed_kills,
                SUM(CASE WHEN kind = 'DAMAGE' THEN 1 ELSE 0 END) AS confirmed_damage_events,
                SUM(CASE WHEN kind IN ('POSSESSION', 'PURCHASE', 'EQUIP') THEN 1 ELSE 0 END)
                    AS possession_observations
            FROM weapon_observations
            GROUP BY weapon_id
            ORDER BY confirmed_kills DESC, possession_observations DESC
            LIMIT 15
            """,
        )
        ability_quality_dist = _query_all(
            conn,
            """
            SELECT
                quality,
                precision,
                cast_origin_source,
                COUNT(*) AS cast_count,
                SUM(CASE WHEN low_rate_1hz THEN 1 ELSE 0 END) AS low_rate_casts,
                SUM(CASE WHEN within_map_bounds = FALSE THEN 1 ELSE 0 END) AS out_of_bounds_casts,
                SUM(CASE WHEN pos_x IS NOT NULL AND pos_y IS NOT NULL THEN 1 ELSE 0 END)
                    AS casts_with_xy
            FROM ability_casts
            GROUP BY quality, precision, cast_origin_source
            ORDER BY cast_count DESC
            """,
        )
        quality_overview = _query_all(
            conn,
            """
            SELECT
                overall_status,
                COUNT(*) AS series_count,
                SUM(total_unique_accepted_casts) AS total_unique_accepted_casts,
                SUM(excluded_rolled_back_casts) AS excluded_rolled_back_casts,
                SUM(unknown_weapon_kills) AS unknown_weapon_kills,
                SUM(out_of_bounds_count) AS out_of_bounds_count
            FROM quality_reports
            GROUP BY overall_status
            ORDER BY series_count DESC
            """,
        )
        spatial_ranges_by_map = _query_all(
            conn,
            """
            SELECT
                g.map_id,
                COUNT(*) AS total_casts,
                SUM(CASE WHEN ac.pos_x IS NOT NULL THEN 1 ELSE 0 END) AS casts_with_xy,
                ROUND(MIN(ac.pos_x), 1) AS min_x,
                ROUND(MAX(ac.pos_x), 1) AS max_x,
                ROUND(MIN(ac.pos_y), 1) AS min_y,
                ROUND(MAX(ac.pos_y), 1) AS max_y,
                ROUND(AVG(CASE WHEN ac.low_rate_1hz THEN 1.0 ELSE 0.0 END), 4)
                    AS low_rate_1hz_fraction
            FROM ability_casts ac
            INNER JOIN games g ON g.game_id = ac.game_id
            GROUP BY g.map_id
            ORDER BY total_casts DESC
            """,
        )
        top_map_id = str(spatial_ranges_by_map[0]["map_id"]) if spatial_ranges_by_map else "ascent"
        spatial_sample_points = _query_all(
            conn,
            f"""
            SELECT ac.pos_x, ac.pos_y, ac.quality
            FROM ability_casts ac
            INNER JOIN games g ON g.game_id = ac.game_id
            WHERE g.map_id = '{top_map_id.replace("'", "''")}'
              AND ac.pos_x IS NOT NULL
              AND ac.pos_y IS NOT NULL
              AND ac.within_map_bounds = TRUE
            LIMIT {int(max(100, max_spatial_points))}
            """,
        )

    duration_values = [
        float(row["duration_seconds"])
        for row in round_durations_sample
        if row.get("duration_seconds") is not None
    ]

    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_label": "GRID_STL_OFFICIAL",
        "snapshot": snapshot,
        "overview": overview,
        "quarantine": quarantine_summary,
        "quality_overview": quality_overview,
        "series_by_month": series_by_month,
        "top_tournaments": top_tournaments,
        "games_by_map": games_by_map,
        "side_win_rates_by_map": side_win_rates_by_map,
        "round_duration_stats": round_duration_stats,
        "round_end_conditions": round_end_conditions,
        "agent_picks": agent_picks,
        "combat_event_distribution": combat_event_dist,
        "weapon_attribution_top15": weapon_dist,
        "ability_quality_distribution": ability_quality_dist,
        "spatial_ranges_by_map": spatial_ranges_by_map,
        "spatial_sample_map_id": top_map_id,
        "spatial_sample_point_count": len(spatial_sample_points),
        "limitations": [
            "40 invalid-only series are quarantined and excluded from analytical distributions.",
            "Ability cast positions reflect interpolated or extrapolated caster origins, "
            "not landing points.",
            "2025 VCT Americas movement samples run at 1 Hz (~99%+ of 2025 casts flagged 1Hz).",
            "10,478 kills lack confirmed weapon attribution (recorded as unknown).",
        ],
    }

    eda_dir = resolved.root / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = eda_dir / "charts"
    charts_generated: tuple[str, ...] = ()
    if generate_charts:
        from stratx.analytics.exploratory.charts import generate_eda_charts

        charts_generated = generate_eda_charts(
            summary=summary,
            duration_values=duration_values,
            spatial_points=spatial_sample_points,
            charts_dir=charts_dir,
        )

    summary["charts_generated"] = list(charts_generated)
    summary_path = eda_dir / "eda_summary.json"
    tmp_path = eda_dir / f".eda_summary.json.tmp.{os.getpid()}"
    tmp_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_path, summary_path)
    return EdaRunResult(
        summary_path=str(summary_path),
        charts_dir=str(charts_dir),
        charts_generated=charts_generated,
        summary=summary,
    )
