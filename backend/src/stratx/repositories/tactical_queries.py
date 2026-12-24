"""Parameterized DuckDB/Parquet + optional PostgreSQL query layer with versioned caching."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, text

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.database.session import check_database_status, create_db_engine
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    ensure_duckdb_views_ready,
    open_duckdb_connection,
    resolve_analytical_paths,
)
from stratx.storage.analytical.queries import _validate_identifier


@dataclass(frozen=True)
class QueryTelemetry:
    """Measured query execution telemetry without fabricated targets."""

    query_name: str
    backend: str
    cache_hit: bool
    duration_ms: float
    rows_returned: int
    dataset_commit_sha: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TacticalQuerySpec:
    """Normalized filter predicate contract for analytical scouting queries."""

    team_id: str | None = None
    opponent_id: str | None = None
    player_id: str | None = None
    tournament_id: str | None = None
    series_id: str | None = None
    map_id: str | None = None
    season: int | None = None
    patch: str | None = None
    starts_after: datetime | None = None
    starts_before: datetime | None = None
    ends_before: datetime | None = None
    last_series: int | None = None
    side: str | None = None
    round_winner_team_id: str | None = None
    round_type: str = "ALL"
    economy_spend_min: int | None = None
    economy_spend_max: int | None = None
    economy_category: str | None = None
    agent_ids: tuple[str, ...] = ()
    quality_mode: str = "ELIGIBLE"

    def validated(self) -> TacticalQuerySpec:
        """Validate identifiers cleanly against SQL injection patterns."""
        return TacticalQuerySpec(
            team_id=_validate_identifier(self.team_id, field_name="team_id")
            if self.team_id is not None
            else None,
            opponent_id=_validate_identifier(self.opponent_id, field_name="opponent_id")
            if self.opponent_id is not None
            else None,
            player_id=_validate_identifier(self.player_id, field_name="player_id")
            if self.player_id is not None
            else None,
            tournament_id=_validate_identifier(self.tournament_id, field_name="tournament_id")
            if self.tournament_id is not None
            else None,
            series_id=_validate_identifier(self.series_id, field_name="series_id")
            if self.series_id is not None
            else None,
            map_id=_validate_identifier(self.map_id, field_name="map_id")
            if self.map_id is not None
            else None,
            season=self.season,
            patch=_validate_identifier(self.patch, field_name="patch")
            if self.patch is not None
            else None,
            starts_after=self.starts_after,
            starts_before=self.starts_before,
            ends_before=self.ends_before,
            last_series=self.last_series,
            side=self.side.upper() if self.side is not None else None,
            round_winner_team_id=_validate_identifier(
                self.round_winner_team_id, field_name="round_winner_team_id"
            )
            if self.round_winner_team_id is not None
            else None,
            round_type=self.round_type.upper(),
            economy_spend_min=self.economy_spend_min,
            economy_spend_max=self.economy_spend_max,
            economy_category=self.economy_category.upper()
            if self.economy_category is not None
            else None,
            agent_ids=tuple(
                _validate_identifier(aid, field_name="agent_id") for aid in self.agent_ids
            ),
            quality_mode=self.quality_mode.upper(),
        )

    def canonical_hash(self) -> str:
        payload = {
            "team_id": self.team_id,
            "opponent_id": self.opponent_id,
            "player_id": self.player_id,
            "tournament_id": self.tournament_id,
            "series_id": self.series_id,
            "map_id": self.map_id,
            "season": self.season,
            "patch": self.patch,
            "starts_after": self.starts_after.isoformat() if self.starts_after else None,
            "starts_before": self.starts_before.isoformat() if self.starts_before else None,
            "ends_before": self.ends_before.isoformat() if self.ends_before else None,
            "last_series": self.last_series,
            "side": self.side,
            "round_winner_team_id": self.round_winner_team_id,
            "round_type": self.round_type,
            "economy_spend_min": self.economy_spend_min,
            "economy_spend_max": self.economy_spend_max,
            "economy_category": self.economy_category,
            "agent_ids": list(self.agent_ids),
            "quality_mode": self.quality_mode,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class TacticalQueryRepository:
    """Parameterized query engine over DuckDB/Parquet with optional PostgreSQL metadata."""

    QUERY_ENGINE_VERSION = "4.1.0"

    def __init__(
        self,
        settings: Settings,
        *,
        paths: AnalyticalStorePaths | None = None,
        enable_postgres: bool = True,
        cache_maxsize: int = 128,
    ) -> None:
        self._settings = settings
        self._paths = paths or resolve_analytical_paths(settings)
        self._enable_postgres = enable_postgres
        self._cache_maxsize = max(8, cache_maxsize)
        self._cache: OrderedDict[str, tuple[Any, QueryTelemetry]] = OrderedDict()
        self._telemetry: list[QueryTelemetry] = []
        self._cached_commit_sha: str | None = None
        self._pg_engine: Engine | None = None
        self._pg_checked: bool = False
        self._views_ensured: bool = False

    @property
    def paths(self) -> AnalyticalStorePaths:
        return self._paths

    @property
    def telemetry_history(self) -> tuple[QueryTelemetry, ...]:
        return tuple(self._telemetry)

    def invalidate_cache(self) -> None:
        """Clear cached analytical query results explicitly."""
        self._cache.clear()

    def ensure_ready(self) -> None:
        """Verify Parquet corpus presence and ensure DuckDB views are current."""
        series_dir = self._paths.parquet_dir / "series"
        if not series_dir.is_dir() or not any(series_dir.rglob("*.parquet")):
            raise StorageError(
                "No processed Parquet series found under restricted analytical storage; "
                "run `stratx stl process` first."
            )
        if not self._views_ensured:
            ensure_duckdb_views_ready(
                self._paths,
                memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
                threads=self._settings.stl_processing_workers,
            )
            self._views_ensured = True

    def _postgres_engine(self) -> Engine | None:
        if not self._enable_postgres or self._settings.database_url is None:
            return None
        if self._pg_checked:
            return self._pg_engine
        self._pg_checked = True
        status = check_database_status(self._settings)
        if status.configured and status.connected:
            self._pg_engine = create_db_engine(self._settings)
        return self._pg_engine

    def snapshot_info(self) -> dict[str, Any]:
        """Return dataset_snapshots metadata and invalidate stale cache if commit changed."""
        self.ensure_ready()
        with open_duckdb_connection(
            self._paths,
            read_only=True,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        ) as conn:
            cur = conn.execute(
                "SELECT snapshot_id, dataset_commit_sha, source_label, schema_version, "
                "processing_version, series_count, valid_series_count, invalid_only_series_count, "
                "tournament_count, team_count, player_count, character_count, "
                "CAST(recorded_at AS VARCHAR) AS recorded_at "
                "FROM dataset_snapshots LIMIT 1"
            )
            cols = [desc[0] for desc in cur.description or ()]
            row = cur.fetchone()
        info = dict(zip(cols, row, strict=True)) if row is not None else {}
        commit_sha = str(info.get("dataset_commit_sha") or "unknown")
        if self._cached_commit_sha is not None and self._cached_commit_sha != commit_sha:
            self._cache.clear()
        self._cached_commit_sha = commit_sha
        return info

    def cached_query(
        self,
        query_name: str,
        spec: TacticalQuerySpec,
        builder: Callable[[], Any],
        *,
        extra_key: str = "",
        backend_label: str = "duckdb+parquet",
    ) -> tuple[Any, QueryTelemetry]:
        """Execute `builder()` with dataset-versioned caching and latency instrumentation."""
        snap = self.snapshot_info()
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        schema_ver = str(snap.get("schema_version") or "unknown")
        cache_key = (
            f"{self.QUERY_ENGINE_VERSION}:{commit_sha}:{schema_ver}:"
            f"{query_name}:{spec.canonical_hash()}:{extra_key}"
        )
        t0 = time.perf_counter()
        if cache_key in self._cache:
            value, orig_tel = self._cache[cache_key]
            self._cache.move_to_end(cache_key)
            hit_tel = QueryTelemetry(
                query_name=query_name,
                backend=orig_tel.backend,
                cache_hit=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rows_returned=orig_tel.rows_returned,
                dataset_commit_sha=commit_sha,
            )
            self._telemetry.append(hit_tel)
            return value, hit_tel

        value = builder()
        rows_count = len(value) if isinstance(value, (list, tuple)) else 1
        tel = QueryTelemetry(
            query_name=query_name,
            backend=backend_label,
            cache_hit=False,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rows_returned=rows_count,
            dataset_commit_sha=commit_sha,
        )
        self._cache[cache_key] = (value, tel)
        if len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        self._telemetry.append(tel)
        return value, tel

    def fetch_duckdb(
        self,
        sql: str,
        params: Sequence[Any] = (),
    ) -> list[dict[str, Any]]:
        """Execute a parameterized read-only SQL query against DuckDB views."""
        self.ensure_ready()
        with open_duckdb_connection(
            self._paths,
            read_only=True,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        ) as conn:
            cur = conn.execute(sql, list(params))
            cols = [desc[0] for desc in cur.description or ()]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def fetch_relational_metadata(
        self,
        pg_sql: str,
        duck_sql: str,
        params: dict[str, Any] | None = None,
        duck_params: Sequence[Any] = (),
    ) -> tuple[list[dict[str, Any]], str]:
        """Prefer live PostgreSQL for relational metadata, falling back cleanly to DuckDB."""
        engine = self._postgres_engine()
        if engine is not None:
            try:
                with engine.connect() as conn:
                    res = conn.execute(text(pg_sql), params or {})
                    cols = list(res.keys())
                    rows = [dict(zip(cols, row, strict=True)) for row in res.fetchall()]
                return rows, "postgresql+sqlalchemy"
            except Exception:
                # Fall back deterministically if PostgreSQL connection drops mid-session.
                pass
        return self.fetch_duckdb(duck_sql, duck_params), "duckdb+parquet"

    @staticmethod
    def build_scope_ctes(
        spec: TacticalQuerySpec,
        *,
        econ_eco_max: int = 7_500,
        econ_full_min: int = 20_000,
    ) -> tuple[str, list[Any]]:
        """Build parameterized CTEs (`scoped_series`, `scoped_games`, `scoped_rounds`)."""
        clean = spec.validated()
        s_conds = ["s.completed = TRUE", "s.session_valid = TRUE"]
        params: list[Any] = []

        if clean.quality_mode == "PASS_ONLY":
            s_conds.append("qr.overall_status = 'PASS'")
        if clean.series_id is not None:
            s_conds.append("s.series_id = ?")
            params.append(clean.series_id)
        if clean.tournament_id is not None:
            s_conds.append("s.tournament_id = ?")
            params.append(clean.tournament_id)
        if clean.season is not None:
            s_conds.append("s.season = ?")
            params.append(int(clean.season))
        if clean.team_id is not None:
            s_conds.append("(s.team1_id = ? OR s.team2_id = ?)")
            params.extend((clean.team_id, clean.team_id))
        if clean.opponent_id is not None:
            s_conds.append("(s.team1_id = ? OR s.team2_id = ?)")
            params.extend((clean.opponent_id, clean.opponent_id))
        if clean.player_id is not None:
            s_conds.append(
                "EXISTS (SELECT 1 FROM player_performances pp_s "
                "WHERE pp_s.series_id = s.series_id AND pp_s.player_id = ?)"
            )
            params.append(clean.player_id)
        if clean.starts_after is not None:
            s_conds.append("COALESCE(s.starts_at, s.scheduled_start) >= CAST(? AS TIMESTAMPTZ)")
            params.append(clean.starts_after.astimezone(UTC).isoformat())
        if clean.starts_before is not None:
            s_conds.append("COALESCE(s.starts_at, s.scheduled_start) <= CAST(? AS TIMESTAMPTZ)")
            params.append(clean.starts_before.astimezone(UTC).isoformat())
        if clean.ends_before is not None:
            s_conds.append(
                "COALESCE(s.ends_at, s.starts_at, s.scheduled_start) < CAST(? AS TIMESTAMPTZ)"
            )
            params.append(clean.ends_before.astimezone(UTC).isoformat())

        series_base = (
            "SELECT s.*, qr.overall_status AS quality_status "
            "FROM series s "
            "INNER JOIN quality_reports qr ON qr.series_id = s.series_id "
            f"WHERE {' AND '.join(s_conds)}"
        )
        if clean.last_series is not None:
            series_cte = (
                f"scoped_series AS ("
                f"SELECT * FROM ({series_base} "
                f"ORDER BY COALESCE(s.starts_at, s.scheduled_start) DESC, s.series_id DESC "
                f"LIMIT ?) sub ORDER BY COALESCE(starts_at, scheduled_start) ASC, series_id ASC)"
            )
            params.append(int(clean.last_series))
        else:
            series_cte = f"scoped_series AS ({series_base})"

        g_conds = ["g.completed = TRUE", "g.session_valid = TRUE"]
        if clean.map_id is not None:
            g_conds.append("g.map_id = ?")
            params.append(clean.map_id)
        if clean.patch is not None:
            g_conds.append("g.patch = ?")
            params.append(clean.patch)
        if clean.player_id is not None:
            g_conds.append(
                "EXISTS (SELECT 1 FROM player_performances pp_g "
                "WHERE pp_g.game_id = g.game_id AND pp_g.player_id = ?)"
            )
            params.append(clean.player_id)
        for agent_id in clean.agent_ids:
            if clean.team_id is not None:
                g_conds.append(
                    "EXISTS (SELECT 1 FROM player_performances pp_a "
                    "WHERE pp_a.game_id = g.game_id AND pp_a.team_id = ? AND pp_a.agent_id = ?)"
                )
                params.extend((clean.team_id, agent_id))
            else:
                g_conds.append(
                    "EXISTS (SELECT 1 FROM player_performances pp_a "
                    "WHERE pp_a.game_id = g.game_id AND pp_a.agent_id = ?)"
                )
                params.append(agent_id)

        games_cte = (
            "scoped_games AS ("
            "SELECT g.* FROM games g "
            "INNER JOIN scoped_series ss ON ss.series_id = g.series_id "
            f"WHERE {' AND '.join(g_conds)})"
        )

        r_conds = ["r.session_valid = TRUE"]
        if clean.round_winner_team_id is not None:
            r_conds.append("r.winner_team_id = ?")
            params.append(clean.round_winner_team_id)
        if clean.round_type == "PISTOL":
            r_conds.append("r.is_pistol = TRUE")
        elif clean.round_type == "REGULATION":
            r_conds.append("r.round_number <= 24")
        elif clean.round_type == "OVERTIME":
            r_conds.append("r.round_number > 24")
        if clean.side is not None and clean.team_id is not None:
            r_conds.append(
                "((r.team1_id = ? AND UPPER(r.team1_side) = ?) OR "
                "(r.team2_id = ? AND UPPER(r.team2_side) = ?))"
            )
            params.extend((clean.team_id, clean.side, clean.team_id, clean.side))
        if (
            clean.economy_spend_min is not None
            or clean.economy_spend_max is not None
            or clean.economy_category is not None
        ):
            econ_sub = ["e.round_id = r.round_id"]
            if clean.team_id is not None:
                econ_sub.append("e.team_id = ?")
                params.append(clean.team_id)
            if clean.economy_spend_min is not None:
                econ_sub.append("e.credits_spent >= ?")
                params.append(int(clean.economy_spend_min))
            if clean.economy_spend_max is not None:
                econ_sub.append("e.credits_spent <= ?")
                params.append(int(clean.economy_spend_max))
            if clean.economy_category == "PISTOL":
                r_conds.append("r.is_pistol = TRUE")
            elif clean.economy_category == "ECO":
                r_conds.append("r.is_pistol = FALSE")
                econ_sub.append("e.credits_spent < ?")
                params.append(econ_eco_max)
            elif clean.economy_category in {"FORCE_HALF", "FORCE", "HALF_BUY"}:
                r_conds.append("r.is_pistol = FALSE")
                econ_sub.append("e.credits_spent >= ? AND e.credits_spent < ?")
                params.extend((econ_eco_max, econ_full_min))
            elif clean.economy_category == "FULL_BUY":
                r_conds.append("r.is_pistol = FALSE")
                econ_sub.append("e.credits_spent >= ?")
                params.append(econ_full_min)
            r_conds.append(
                f"EXISTS (SELECT 1 FROM economy_events e WHERE {' AND '.join(econ_sub)})"
            )

        rounds_cte = (
            "scoped_rounds AS ("
            "SELECT r.* FROM rounds r "
            "INNER JOIN scoped_games sg ON sg.game_id = r.game_id "
            f"WHERE {' AND '.join(r_conds)})"
        )
        return f"WITH {series_cte}, {games_cte}, {rounds_cte}", params

    def lookup_team(self, team_id: str) -> dict[str, Any] | None:
        cleaned = _validate_identifier(team_id, field_name="team_id")
        rows, _ = self.fetch_relational_metadata(
            "SELECT team_id, name, series_count FROM teams WHERE team_id = :tid LIMIT 1",
            "SELECT team_id, name, series_count FROM teams WHERE team_id = ? LIMIT 1",
            params={"tid": cleaned},
            duck_params=(cleaned,),
        )
        return rows[0] if rows else None

    def lookup_player(self, player_id: str) -> dict[str, Any] | None:
        cleaned = _validate_identifier(player_id, field_name="player_id")
        rows, _ = self.fetch_relational_metadata(
            "SELECT player_id, name, latest_team_id, latest_team_name, series_count "
            "FROM players WHERE player_id = :pid LIMIT 1",
            "SELECT player_id, name, latest_team_id, latest_team_name, series_count "
            "FROM players WHERE player_id = ? LIMIT 1",
            params={"pid": cleaned},
            duck_params=(cleaned,),
        )
        return rows[0] if rows else None

    def validate_filter_entities(self, spec: TacticalQuerySpec) -> None:
        """Fail cleanly on unknown team, opponent, player, map, or agent identifiers."""
        clean = spec.validated()
        if clean.team_id is not None and self.lookup_team(clean.team_id) is None:
            raise DataValidationError(f"Unknown team_id: {clean.team_id}")
        if clean.opponent_id is not None:
            if clean.opponent_id == clean.team_id:
                raise DataValidationError("opponent_id must differ from team_id")
            if self.lookup_team(clean.opponent_id) is None:
                raise DataValidationError(f"Unknown opponent_id: {clean.opponent_id}")
        if clean.player_id is not None and self.lookup_player(clean.player_id) is None:
            raise DataValidationError(f"Unknown player_id: {clean.player_id}")
        if clean.map_id is not None:
            rows = self.fetch_duckdb(
                "SELECT map_id FROM maps WHERE map_id = ? LIMIT 1", (clean.map_id,)
            )
            if not rows:
                raise DataValidationError(f"Unknown map_id: {clean.map_id}")
        for agent_id in clean.agent_ids:
            rows = self.fetch_duckdb(
                "SELECT agent_id FROM agents WHERE agent_id = ? LIMIT 1", (agent_id,)
            )
            if not rows:
                raise DataValidationError(f"Unknown agent_id: {agent_id}")

    def close(self) -> None:
        if self._pg_engine is not None:
            self._pg_engine.dispose()
            self._pg_engine = None
