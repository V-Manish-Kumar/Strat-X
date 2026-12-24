"""Tasks 11-15, 20, 33 & 34: Read-only discovery, match/round replay, dashboard & search queries."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from typing import Any, Literal

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.domain.models import Side
from stratx.intelligence.operator.weapon_registry import list_canonical_weapons
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.ability_registry import list_registered_abilities
from stratx.preprocessing.normalization import COORDINATE_SYSTEM_SPEC, MapCoordinateBounds
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    resolve_analytical_paths,
)

_SERIES_SORT_COLS = {
    "scheduled_start": "CAST(s.scheduled_start AS VARCHAR)",
    "series_id": "s.series_id",
    "tournament_name": "s.tournament_name",
    "best_of": "s.best_of",
}
_TOURNAMENT_SORT_COLS = {
    "series_count": "series_count",
    "first_scheduled": "first_scheduled",
    "tournament_name": "tournament_name",
}
_TEAM_SORT_COLS = {"series_count": "series_count", "name": "name", "team_id": "team_id"}
_PLAYER_SORT_COLS = {"series_count": "series_count", "name": "name", "player_id": "player_id"}


def _sort_clause(sort_by: str, sort_order: str, allowlist: dict[str, str], default_col: str) -> str:
    col = allowlist.get(sort_by)
    if col is None:
        raise DataValidationError(f"Unsupported sort_by `{sort_by}`. Allowed: {sorted(allowlist)}.")
    direction = "DESC" if sort_order.lower() == "desc" else "ASC"
    return f"{col} {direction}, {default_col} ASC"


class DiscoveryRepository:
    """Parameterized read-only repository for discovery, metadata, replay & dashboard."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._duckdb_lock = threading.RLock()

    def _paths(self) -> AnalyticalStorePaths:
        return resolve_analytical_paths(self.settings)

    def has_corpus(self) -> bool:
        return self._paths().duckdb_path.is_file()

    def _require_corpus(self) -> AnalyticalStorePaths:
        paths = self._paths()
        if not paths.duckdb_path.is_file():
            raise StorageError(
                "UNAVAILABLE: Historical GRID_STL_OFFICIAL analytical store is absent locally."
            )
        return paths

    def _query(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        paths = self._require_corpus()
        with self._duckdb_lock:
            with open_duckdb_connection(
                paths,
                read_only=True,
                memory_limit_mb=self.settings.stl_analytics_memory_limit_mb,
                threads=2,
            ) as conn:
                cur = conn.execute(sql, list(params))
                cols = [d[0] for d in cur.description or ()]
                rows = cur.fetchall()
        return [dict(zip(cols, row, strict=True)) for row in rows]

    def dataset_version(self) -> str:
        if not self.has_corpus():
            return "SYNTHETIC_OR_UNAVAILABLE"
        rows = self._query("SELECT dataset_commit_sha FROM dataset_snapshots LIMIT 1")
        return str(rows[0]["dataset_commit_sha"]) if rows else "unknown"

    # --- Task 11: Tournaments & Series ---

    def list_tournaments(
        self,
        *,
        q: str | None = None,
        limit: int = 25,
        offset: int = 0,
        sort_by: str = "series_count",
        sort_order: str = "desc",
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if q and q.strip():
            where.append("(LOWER(tournament_name) LIKE ? OR LOWER(event) LIKE ?)")
            pat = f"%{q.strip().lower()}%"
            params.extend([pat, pat])
        w_sql = ("WHERE " + " AND ".join(where)) if where else ""
        total_rows = self._query(f"SELECT COUNT(*) AS c FROM tournament_stages {w_sql}", params)
        total = int(total_rows[0]["c"]) if total_rows else 0
        order_sql = _sort_clause(sort_by, sort_order, _TOURNAMENT_SORT_COLS, "tournament_id")
        rows = self._query(
            f"""
            SELECT tournament_id, tournament_name, event, event_tournament_id, stage,
                   series_count, first_scheduled, last_scheduled, source_label, dataset_commit_sha
            FROM tournament_stages
            {w_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        return rows, total

    def get_tournament(self, tournament_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT tournament_id, tournament_name, event, event_tournament_id, stage,
                   series_count, first_scheduled, last_scheduled, source_label, dataset_commit_sha
            FROM tournament_stages
            WHERE tournament_id = ?
            """,
            [tournament_id],
        )
        if not rows:
            raise StorageError(f"Tournament `{tournament_id}` not found.")
        return rows[0]

    def list_series(
        self,
        *,
        tournament_id: str | None = None,
        team_id: str | None = None,
        completed: bool | None = None,
        starts_after: datetime | None = None,
        starts_before: datetime | None = None,
        limit: int = 25,
        offset: int = 0,
        sort_by: str = "scheduled_start",
        sort_order: str = "desc",
    ) -> tuple[list[dict[str, Any]], int]:
        where = ["s.session_valid = TRUE"]
        params: list[Any] = []
        if tournament_id:
            where.append("s.tournament_id = ?")
            params.append(tournament_id)
        if team_id:
            where.append("(s.team1_id = ? OR s.team2_id = ?)")
            params.extend([team_id, team_id])
        if completed is not None:
            where.append("s.completed = ?")
            params.append(completed)
        if starts_after is not None:
            where.append("s.scheduled_start >= ?")
            params.append(starts_after.isoformat())
        if starts_before is not None:
            where.append("s.scheduled_start <= ?")
            params.append(starts_before.isoformat())
        w_sql = "WHERE " + " AND ".join(where)
        total = int(self._query(f"SELECT COUNT(*) AS c FROM series s {w_sql}", params)[0]["c"])
        order_sql = _sort_clause(sort_by, sort_order, _SERIES_SORT_COLS, "s.series_id")
        rows = self._query(
            f"""
            SELECT s.series_id, s.tournament_id, s.tournament_name, s.event, s.stage,
                   s.team1_id, t1.name AS team1_name, s.team2_id, t2.name AS team2_name,
                   s.best_of, CAST(s.scheduled_start AS VARCHAR) AS scheduled_start,
                   CAST(s.starts_at AS VARCHAR) AS starts_at, CAST(s.ends_at AS VARCHAR) AS ends_at,
                   s.completed, s.winner_team_id, s.season, s.source_label, s.dataset_commit_sha
            FROM series s
            LEFT JOIN teams t1 ON t1.team_id = s.team1_id
            LEFT JOIN teams t2 ON t2.team_id = s.team2_id
            {w_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        return rows, total

    def get_series(self, series_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT s.series_id, s.tournament_id, s.tournament_name, s.event, s.stage,
                   s.team1_id, t1.name AS team1_name, s.team2_id, t2.name AS team2_name,
                   s.best_of, CAST(s.scheduled_start AS VARCHAR) AS scheduled_start,
                   CAST(s.starts_at AS VARCHAR) AS starts_at, CAST(s.ends_at AS VARCHAR) AS ends_at,
                   s.completed, s.winner_team_id, s.season, s.source_label, s.dataset_commit_sha
            FROM series s
            LEFT JOIN teams t1 ON t1.team_id = s.team1_id
            LEFT JOIN teams t2 ON t2.team_id = s.team2_id
            WHERE s.series_id = ? AND s.session_valid = TRUE
            """,
            [series_id],
        )
        if not rows:
            raise StorageError(f"Series `{series_id}` not found.")
        return rows[0]

    # --- Task 12: Teams ---

    def list_teams(
        self,
        *,
        q: str | None = None,
        limit: int = 25,
        offset: int = 0,
        sort_by: str = "series_count",
        sort_order: str = "desc",
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if q and q.strip():
            pat = f"%{q.strip().lower()}%"
            where.append(
                "(LOWER(name) LIKE ? OR LOWER(COALESCE(other_names, '')) LIKE ? OR team_id = ?)"
            )
            params.extend([pat, pat, q.strip()])
        w_sql = ("WHERE " + " AND ".join(where)) if where else ""
        total = int(self._query(f"SELECT COUNT(*) AS c FROM teams {w_sql}", params)[0]["c"])
        order_sql = _sort_clause(sort_by, sort_order, _TEAM_SORT_COLS, "team_id")
        rows = self._query(
            f"""
            SELECT team_id, name, other_names, series_count, events,
                   source_label, dataset_commit_sha
            FROM teams
            {w_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        return rows, total

    def get_team(self, team_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT team_id, name, other_names, series_count, events,
                   source_label, dataset_commit_sha
            FROM teams
            WHERE team_id = ?
            """,
            [team_id],
        )
        if not rows:
            raise StorageError(f"Team `{team_id}` not found.")
        return rows[0]

    def get_team_roster(self, team_id: str) -> list[dict[str, Any]]:
        self.get_team(team_id)
        return self._query(
            """
            SELECT pp.player_id, COALESCE(p.name, pp.player_id) AS player_name,
                   COUNT(DISTINCT pp.game_id) AS games_played,
                   COUNT(DISTINCT pp.series_id) AS series_played,
                   STRING_AGG(DISTINCT pp.agent_id, ', ') AS agents_played
            FROM player_performances pp
            LEFT JOIN players p ON p.player_id = pp.player_id
            WHERE pp.team_id = ? AND pp.session_valid = TRUE
            GROUP BY pp.player_id, p.name
            ORDER BY games_played DESC, pp.player_id ASC
            """,
            [team_id],
        )

    # --- Task 13: Players ---

    def list_players(
        self,
        *,
        q: str | None = None,
        team_id: str | None = None,
        limit: int = 25,
        offset: int = 0,
        sort_by: str = "series_count",
        sort_order: str = "desc",
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if q and q.strip():
            pat = f"%{q.strip().lower()}%"
            where.append(
                "(LOWER(COALESCE(name, '')) LIKE ? "
                "OR LOWER(COALESCE(other_names, '')) LIKE ? OR player_id = ?)"
            )
            params.extend([pat, pat, q.strip()])
        if team_id:
            where.append("(latest_team_id = ? OR COALESCE(team_ids, '') LIKE ?)")
            params.extend([team_id, f"%{team_id}%"])
        w_sql = ("WHERE " + " AND ".join(where)) if where else ""
        total = int(self._query(f"SELECT COUNT(*) AS c FROM players {w_sql}", params)[0]["c"])
        order_sql = _sort_clause(sort_by, sort_order, _PLAYER_SORT_COLS, "player_id")
        rows = self._query(
            f"""
            SELECT player_id, name, other_names, latest_team_id, latest_team_name, team_ids,
                   series_count, first_seen, last_seen, source_label, dataset_commit_sha
            FROM players
            {w_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        return rows, total

    def get_player(self, player_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT player_id, name, other_names, latest_team_id, latest_team_name, team_ids,
                   series_count, first_seen, last_seen, source_label, dataset_commit_sha
            FROM players
            WHERE player_id = ?
            """,
            [player_id],
        )
        if not rows:
            raise StorageError(f"Player `{player_id}` not found.")
        return rows[0]

    def list_player_matches(
        self, player_id: str, *, limit: int = 25, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        self.get_player(player_id)
        total = int(
            self._query(
                """
                SELECT COUNT(DISTINCT pp.game_id) AS c
                FROM player_performances pp
                WHERE pp.player_id = ? AND pp.session_valid = TRUE
                """,
                [player_id],
            )[0]["c"]
        )
        rows = self._query(
            """
            SELECT pp.series_id, pp.game_id, g.map_id, g.patch,
                   pp.team_id, t.name AS team_name, pp.agent_id,
                   pp.rounds_played, pp.kills, pp.deaths, pp.assists, pp.damage,
                   CAST(s.scheduled_start AS VARCHAR) AS scheduled_start
            FROM player_performances pp
            JOIN games g ON g.game_id = pp.game_id
            JOIN series s ON s.series_id = pp.series_id
            LEFT JOIN teams t ON t.team_id = pp.team_id
            WHERE pp.player_id = ? AND pp.session_valid = TRUE
            ORDER BY s.scheduled_start DESC, g.game_order ASC
            LIMIT ? OFFSET ?
            """,
            [player_id, limit, offset],
        )
        return rows, total

    # --- Task 14 & 20: Games, Rounds, Timelines & Historical Replay ---

    def list_match_games(self, series_id: str) -> list[dict[str, Any]]:
        self.get_series(series_id)
        return self._query(
            """
            SELECT g.game_id, g.series_id, g.tournament_id, g.map_id, g.game_order,
                   g.patch, g.team1_id, g.team2_id, g.team1_score, g.team2_score,
                   g.winner_team_id, g.completed,
                   CAST(g.starts_at AS VARCHAR) AS starts_at,
                   CAST(g.ends_at AS VARCHAR) AS ends_at
            FROM games g
            WHERE g.series_id = ? AND g.session_valid = TRUE
            ORDER BY g.game_order ASC
            """,
            [series_id],
        )

    def get_game(self, game_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT g.game_id, g.series_id, g.tournament_id, g.map_id, g.game_order,
                   g.patch, g.team1_id, g.team2_id, g.team1_score, g.team2_score,
                   g.winner_team_id, g.completed,
                   CAST(g.starts_at AS VARCHAR) AS starts_at,
                   CAST(g.ends_at AS VARCHAR) AS ends_at
            FROM games g
            WHERE g.game_id = ? AND g.session_valid = TRUE
            """,
            [game_id],
        )
        if not rows:
            raise StorageError(f"Game `{game_id}` not found.")
        return rows[0]

    def list_game_rounds(self, game_id: str) -> list[dict[str, Any]]:
        self.get_game(game_id)
        return self._query(
            """
            SELECT round_id, series_id, game_id, round_number,
                   team1_id, team1_side, team2_id, team2_side,
                   winner_team_id, end_condition, is_pistol,
                   CAST(started_at AS VARCHAR) AS started_at,
                   CAST(ended_at AS VARCHAR) AS ended_at
            FROM rounds
            WHERE game_id = ? AND session_valid = TRUE
            ORDER BY round_number ASC
            """,
            [game_id],
        )

    def get_round(self, round_id: str) -> dict[str, Any]:
        rows = self._query(
            """
            SELECT r.round_id, r.series_id, r.game_id, r.round_number,
                   g.map_id, g.patch,
                   r.team1_id, r.team1_side, r.team2_id, r.team2_side,
                   r.winner_team_id, r.end_condition, r.is_pistol,
                   CAST(r.started_at AS VARCHAR) AS started_at,
                   CAST(r.ended_at AS VARCHAR) AS ended_at
            FROM rounds r
            JOIN games g ON g.game_id = r.game_id
            WHERE r.round_id = ? AND r.session_valid = TRUE
            """,
            [round_id],
        )
        if not rows:
            raise StorageError(f"Round `{round_id}` not found.")
        return rows[0]

    def get_round_timeline(
        self, round_id: str, *, limit: int = 200, offset: int = 0
    ) -> dict[str, Any]:
        rd = self.get_round(round_id)
        combat = self._query(
            """
            SELECT combat_event_id AS event_id, 'combat' AS stream, event_type,
                   sequence, CAST(occurred_at AS VARCHAR) AS occurred_at,
                   actor_player_id AS player_id, target_player_id, damage,
                   NULL::VARCHAR AS weapon_id, NULL::VARCHAR AS ability_id,
                   NULL::DOUBLE AS pos_x, NULL::DOUBLE AS pos_y
            FROM combat_events
            WHERE round_id = ? AND session_valid = TRUE
            ORDER BY occurred_at ASC, sequence ASC
            """,
            [round_id],
        )
        ability = self._query(
            """
            SELECT observation_id AS event_id, 'ability_cast' AS stream,
                   'ABILITY_CAST' AS event_type,
                   0 AS sequence, CAST(occurred_at AS VARCHAR) AS occurred_at,
                   player_id, NULL::VARCHAR AS target_player_id, NULL::DOUBLE AS damage,
                   NULL::VARCHAR AS weapon_id, ability_id, pos_x, pos_y
            FROM ability_casts
            WHERE round_id = ? AND session_valid = TRUE
            ORDER BY occurred_at ASC
            """,
            [round_id],
        )
        weapon = self._query(
            """
            SELECT observation_id AS event_id, 'weapon_obs' AS stream, kind AS event_type,
                   0 AS sequence, CAST(occurred_at AS VARCHAR) AS occurred_at,
                   player_id, target_player_id, damage_amount AS damage,
                   weapon_id, NULL::VARCHAR AS ability_id, pos_x, pos_y
            FROM weapon_observations
            WHERE round_id = ? AND session_valid = TRUE
            ORDER BY occurred_at ASC
            """,
            [round_id],
        )
        merged = sorted(
            [*combat, *ability, *weapon],
            key=lambda e: (str(e.get("occurred_at") or ""), int(e.get("sequence") or 0)),
        )
        total = len(merged)
        sliced = merged[offset : offset + limit]
        return {
            "round": rd,
            "telemetry_mode": "EVENT_BASED_TIMELINE_WITH_SPARSE_OBSERVATIONS",
            "continuous_movement_available": False,
            "total_events": total,
            "events": sliced,
            "limitations": [
                (
                    "Events are sorted by verified discrete timestamps "
                    "(`combat_events`, `ability_casts`, freeze-time `POSSESSION` / `KILL`)."
                ),
                (
                    "Intermediate player trajectories between discrete events "
                    "are never interpolated or fabricated."
                ),
            ],
        }

    # --- Task 15: Map & Game Metadata ---

    def list_maps(self) -> list[dict[str, Any]]:
        if not self.has_corpus():
            return []
        return self._query(
            """
            SELECT m.map_id, m.name, m.source_label, m.dataset_commit_sha,
                   COUNT(DISTINCT g.game_id) AS games_played
            FROM maps m
            LEFT JOIN games g ON g.map_id = m.map_id AND g.session_valid = TRUE
            GROUP BY m.map_id, m.name, m.source_label, m.dataset_commit_sha
            ORDER BY games_played DESC, m.map_id ASC
            """
        )

    def get_map_metadata(self, map_id: str) -> dict[str, Any]:
        if self.has_corpus():
            rows = self._query(
                """
                SELECT map_id, name, source_label, dataset_commit_sha
                FROM maps WHERE LOWER(map_id) = LOWER(?)
                """,
                [map_id],
            )
            if not rows:
                raise StorageError(f"Map `{map_id}` not found.")
            info = rows[0]
            bounds = self._map_bounds(map_id)
        else:
            info = {"map_id": map_id, "name": map_id.title(), "source_label": "DOMAIN_METADATA"}
            bounds = None
        return {
            **info,
            "coordinate_system": COORDINATE_SYSTEM_SPEC,
            "bounds": (
                {
                    "min_x": bounds.min_x,
                    "max_x": bounds.max_x,
                    "min_y": bounds.min_y,
                    "max_y": bounds.max_y,
                }
                if bounds
                else None
            ),
            "site_boundaries_available": False,
            "regions_note": (
                "Official GRID_STL_OFFICIAL feeds omit verified A/B/C site boundaries and map "
                "callout polygons; only observed game bounds and discrete event bins are returned."
            ),
        }

    def _map_bounds(self, map_id: str) -> MapCoordinateBounds | None:
        rows = self._query(
            """
            SELECT MIN(pos_x) AS min_x, MAX(pos_x) AS max_x,
                   MIN(pos_y) AS min_y, MAX(pos_y) AS max_y
            FROM ability_casts ac
            JOIN games g ON g.game_id = ac.game_id
            WHERE LOWER(g.map_id) = LOWER(?) AND ac.within_map_bounds = TRUE
            """,
            [map_id],
        )
        if not rows or rows[0]["min_x"] is None:
            return None
        r = rows[0]
        return MapCoordinateBounds(
            map_id=map_id.lower(),
            min_x=float(r["min_x"]),
            max_x=float(r["max_x"]),
            min_y=float(r["min_y"]),
            max_y=float(r["max_y"]),
        )

    def list_game_agents(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for ab in list_registered_abilities():
            seen.setdefault(
                ab.agent_id,
                {"agent_id": ab.agent_id, "name": ab.agent_id.title(), "role": ab.agent_role},
            )
        return sorted(seen.values(), key=lambda x: x["agent_id"])

    def list_game_abilities(self) -> list[dict[str, Any]]:
        return [
            {
                "agent_id": a.agent_id,
                "ability_id": a.ability_id,
                "display_name": a.ability_name,
                "slots": list(a.observed_slots),
                "categories": [c.value for c in a.categories],
                "slot_notes": a.slot_notes,
            }
            for a in list_registered_abilities()
        ]

    def list_game_weapons(self) -> list[dict[str, Any]]:
        return [
            {
                "weapon_id": w.weapon_id,
                "display_name": w.weapon_name,
                "category": w.category.value,
                "credit_cost": w.equipment_cost_credits,
            }
            for w in list_canonical_weapons()
        ]

    # --- Task 33 & 34: Dashboard Overview & Unified Search ---

    def dashboard_overview_counts(self) -> dict[str, Any]:
        if not self.has_corpus():
            return {
                "corpus_available": False,
                "dataset_version": "SYNTHETIC_OR_UNAVAILABLE",
                "series_count": 0,
                "games_count": 0,
                "rounds_count": 0,
                "teams_count": 0,
                "players_count": 0,
                "tournaments_count": 0,
                "maps_count": 0,
            }
        snap = self._query(
            """
            SELECT snapshot_id, dataset_commit_sha, source_label,
                   valid_series_count, invalid_only_series_count,
                   team_count, player_count, tournament_count
            FROM dataset_snapshots
            LIMIT 1
            """
        )[0]
        counts = self._query(
            """
            SELECT (SELECT COUNT(*) FROM games WHERE session_valid = TRUE) AS g_cnt,
                   (SELECT COUNT(*) FROM rounds WHERE session_valid = TRUE) AS r_cnt,
                   (SELECT COUNT(*) FROM maps) AS m_cnt
            """
        )[0]
        return {
            "corpus_available": True,
            "dataset_version": snap["dataset_commit_sha"],
            "source_label": snap["source_label"],
            "series_count": int(snap["valid_series_count"]),
            "invalid_quarantined_series_count": int(snap["invalid_only_series_count"]),
            "games_count": int(counts["g_cnt"]),
            "rounds_count": int(counts["r_cnt"]),
            "teams_count": int(snap["team_count"]),
            "players_count": int(snap["player_count"]),
            "tournaments_count": int(snap["tournament_count"]),
            "maps_count": int(counts["m_cnt"]),
        }

    def dashboard_map_summary(self, map_id: str) -> dict[str, Any]:
        meta = self.get_map_metadata(map_id)
        if not self.has_corpus():
            return {"map": meta, "summary": {}}
        rows = self._query(
            """
            SELECT COUNT(DISTINCT g.game_id) AS games_played,
                   COUNT(DISTINCT r.round_id) AS rounds_played,
                   AVG(
                       CASE WHEN trp.side = 'ATTACK'
                            THEN CASE WHEN trp.won THEN 1.0 ELSE 0.0 END END
                   ) AS attack_round_win_rate,
                   AVG(
                       CASE WHEN trp.side = 'DEFENCE'
                            THEN CASE WHEN trp.won THEN 1.0 ELSE 0.0 END END
                   ) AS defence_round_win_rate
            FROM games g
            JOIN rounds r ON r.game_id = g.game_id AND r.session_valid = TRUE
            JOIN team_round_performance trp
              ON trp.round_id = r.round_id AND trp.session_valid = TRUE
            WHERE LOWER(g.map_id) = LOWER(?) AND g.session_valid = TRUE
            """,
            [map_id],
        )
        return {"map": meta, "summary": rows[0] if rows else {}}

    def unified_search(
        self,
        *,
        query: str,
        limit: int = 20,
        accessible_reports: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        q = query.strip().lower()
        results: list[dict[str, Any]] = []
        if not q:
            return results

        if self.has_corpus():
            teams, _ = self.list_teams(q=query, limit=min(10, limit))
            for t in teams:
                results.append(
                    {
                        "resource_type": "team",
                        "id": t["team_id"],
                        "name": t["name"],
                        "metadata": {"series_count": t["series_count"]},
                        "available": True,
                    }
                )
            players, _ = self.list_players(q=query, limit=min(10, limit))
            for p in players:
                results.append(
                    {
                        "resource_type": "player",
                        "id": p["player_id"],
                        "name": p["name"] or p["player_id"],
                        "metadata": {"latest_team_name": p["latest_team_name"]},
                        "available": True,
                    }
                )
            tournaments, _ = self.list_tournaments(q=query, limit=min(6, limit))
            for tour in tournaments:
                results.append(
                    {
                        "resource_type": "tournament",
                        "id": tour["tournament_id"],
                        "name": tour["tournament_name"],
                        "metadata": {"event": tour["event"], "series_count": tour["series_count"]},
                        "available": True,
                    }
                )
            for m in self.list_maps():
                if q in str(m["map_id"]).lower() or q in str(m["name"]).lower():
                    results.append(
                        {
                            "resource_type": "map",
                            "id": m["map_id"],
                            "name": m["name"],
                            "metadata": {"games_played": m["games_played"]},
                            "available": True,
                        }
                    )

        for ag in self.list_game_agents():
            if q in ag["agent_id"].lower():
                results.append(
                    {
                        "resource_type": "agent",
                        "id": ag["agent_id"],
                        "name": ag["name"],
                        "metadata": {"role": ag["role"]},
                        "available": True,
                    }
                )
        for ab in self.list_game_abilities():
            if q in ab["ability_id"].lower() or q in ab["display_name"].lower():
                results.append(
                    {
                        "resource_type": "ability",
                        "id": ab["ability_id"],
                        "name": ab["display_name"],
                        "metadata": {"agent_id": ab["agent_id"]},
                        "available": True,
                    }
                )
        for w in self.list_game_weapons():
            if q in w["weapon_id"].lower() or q in w["display_name"].lower():
                results.append(
                    {
                        "resource_type": "weapon",
                        "id": w["weapon_id"],
                        "name": w["display_name"],
                        "metadata": {"category": w["category"], "credit_cost": w["credit_cost"]},
                        "available": True,
                    }
                )
        for rep in accessible_reports or []:
            if q in str(rep.get("title", "")).lower():
                results.append(
                    {
                        "resource_type": "report",
                        "id": rep["report_id"],
                        "name": rep["title"],
                        "metadata": {"report_type": rep["report_type"]},
                        "available": True,
                    }
                )
        return results[:limit]


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def parse_filter_context(
    *,
    team_id: str | None = None,
    opponent_id: str | None = None,
    player_id: str | None = None,
    map_id: str | None = None,
    side: str | None = None,
    patch: str | None = None,
    starts_after: datetime | None = None,
    ends_before: datetime | None = None,
    last_series: int | None = None,
    quality_mode: str = "ELIGIBLE",
) -> TacticalFilters:
    clean_side: Side | None = None
    if side is not None:
        up = side.strip().upper()
        if up == "ATTACK":
            clean_side = Side.ATTACK
        elif up in {"DEFENCE", "DEFENSE"}:
            clean_side = Side.DEFENCE
    return TacticalFilters(
        team_id=team_id,
        opponent_id=opponent_id,
        player_id=player_id,
        map_id=map_id,
        side=clean_side,
        patch=patch,
        starts_after=starts_after,
        ends_before=ends_before,
        last_series=last_series,
        quality_mode=quality_mode,  # type: ignore[arg-type]
    )


def ensure_spatial_grid_contract(
    settings: Settings,
    *,
    map_id: str,
    team_id: str | None = None,
    layer: Literal["cast_origin", "weapon_possession"] = "cast_origin",
    cell_size_cm: float = 500.0,
) -> dict[str, Any]:
    """Task 19 spatial contract preserving units, bounds, observation category & STL gaps."""
    grid_size = max(8, min(32, round(10_000.0 / max(100.0, cell_size_cm))))
    eng = CorpusTacticalEngine(settings)
    try:
        dens = eng.spatial_density(
            TacticalFilters(team_id=team_id, map_id=map_id),
            layer=layer,
            grid_size=grid_size,
        ).model_dump(mode="json")
    finally:
        eng.close()
    return {
        "map_id": map_id,
        "coordinate_system": COORDINATE_SYSTEM_SPEC,
        "observation_category": "ACTIVATION_ORIGIN"
        if layer == "cast_origin"
        else "FREEZE_TIME_POSSESSION",
        "density_methodology": f"Deterministic {cell_size_cm} cm grid cell count aggregation",
        "grid_response": dens,
        "limitations": [
            (
                "Cast origins denote ability caster location at trigger time, "
                "never projectile landing spots."
            ),
            (
                "Freeze-time weapon possession snapshots never represent "
                "continuous sniper movement paths."
            ),
        ],
    }


def json_dumps_safe(data: Any) -> str:
    return json.dumps(data, default=str)
