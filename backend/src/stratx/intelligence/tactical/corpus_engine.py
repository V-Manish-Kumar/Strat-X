"""Full-corpus tactical analytics engine backed by DuckDB/Parquet and optional PostgreSQL."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Literal

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.intelligence.tactical.confidence import (
    clustered_series_bootstrap_ci,
    cohens_h,
    wilson_interval,
)
from stratx.intelligence.tactical.models import (
    CorpusCompositionSummary,
    CorpusEconomyAnalysis,
    CorpusMapBreakdown,
    CorpusMetric,
    CorpusOpponentSummary,
    CorpusPlayerProfile,
    CorpusPostPlantAndPhaseAnalysis,
    CorpusSpatialDensity,
    CorpusTeamComparison,
    CorpusTeamOverview,
    EconomyThresholdConfig,
    EconomyTierSummary,
    PhaseThresholdConfig,
    PlayerHistoricalStint,
    RoundTimeline,
    SpatialGridCell,
    TacticalEvidence,
    TacticalFilters,
    TimelineEvent,
)
from stratx.preprocessing.normalization import MapCoordinateBounds
from stratx.repositories.tactical_queries import (
    TacticalQueryRepository,
    TacticalQuerySpec,
)
from stratx.storage.analytical.queries import _validate_identifier


def _spec_from_filters(
    filters: TacticalFilters,
    *,
    quality_override: str | None = None,
) -> TacticalQuerySpec:
    return TacticalQuerySpec(
        team_id=filters.team_id,
        opponent_id=filters.opponent_id,
        player_id=filters.player_id,
        tournament_id=filters.tournament_id,
        series_id=filters.series_id,
        map_id=filters.map_id,
        season=filters.season,
        patch=filters.patch,
        starts_after=filters.starts_after,
        starts_before=filters.starts_before,
        ends_before=filters.ends_before,
        last_series=filters.last_series,
        side=filters.side.value if filters.side is not None else None,
        round_winner_team_id=filters.round_winner_team_id,
        round_type=filters.round_type,
        economy_spend_min=filters.economy_spend_min,
        economy_spend_max=filters.economy_spend_max,
        economy_category=filters.economy_category,
        agent_ids=filters.agent_ids,
        quality_mode=quality_override or filters.quality_mode,
    )


def _safe_rate(num: int | float, den: int | float) -> float | None:
    if den <= 0:
        return None
    return round(float(num) / float(den), 6)


def _reliability(
    sample_size: int, series_count: int, *, min_samples: int = 10
) -> Literal[
    "INSUFFICIENT_EVIDENCE",
    "DESCRIPTIVE_ONLY",
    "SUPPORTED",
]:
    if sample_size < min_samples or series_count < 2:
        return "INSUFFICIENT_EVIDENCE"
    if series_count < 5:
        return "DESCRIPTIVE_ONLY"
    return "SUPPORTED"


def _source_label_from_snap(snap: dict[str, Any]) -> SourceLabel:
    raw = str(snap.get("source_label") or SourceLabel.GRID_STL_OFFICIAL.value)
    try:
        return SourceLabel(raw)
    except ValueError:
        return SourceLabel.GRID_STL_OFFICIAL


class CorpusTacticalEngine:
    """Deterministic full-corpus scouting engine over `GRID_STL_OFFICIAL` storage."""

    def __init__(
        self,
        settings: Settings,
        *,
        repository: TacticalQueryRepository | None = None,
        economy_cfg: EconomyThresholdConfig | None = None,
        phase_cfg: PhaseThresholdConfig | None = None,
        owns_repository: bool = True,
    ) -> None:
        self._settings = settings
        self._repo = repository or TacticalQueryRepository(settings)
        self._owns_repository = owns_repository and repository is None
        self.economy_cfg = economy_cfg or EconomyThresholdConfig()
        self.phase_cfg = phase_cfg or PhaseThresholdConfig()

    @property
    def repository(self) -> TacticalQueryRepository:
        return self._repo

    def close(self) -> None:
        if self._owns_repository:
            self._repo.close()

    def _build_proportion_metric(
        self,
        name: str,
        wins: int,
        total: int,
        *,
        series_clusters: list[tuple[int, int]],
        formula: str,
        evidence_series_ids: tuple[str, ...],
        baseline_value: float | None = None,
        limitations: tuple[str, ...] = (),
        min_samples: int = 10,
    ) -> CorpusMetric:
        rate = _safe_rate(wins, total)
        eff_h = (
            cohens_h(rate, baseline_value)
            if rate is not None and baseline_value is not None
            else None
        )
        return CorpusMetric(
            name=name,
            value=rate,
            numerator=float(wins),
            denominator=float(total),
            formula=formula,
            sample_size=total,
            independent_series_count=len({sid for sid in evidence_series_ids}),
            wilson_95_interval=wilson_interval(wins, total),
            clustered_bootstrap_95_interval=clustered_series_bootstrap_ci(series_clusters),
            baseline_value=baseline_value,
            effect_size_h=eff_h,
            reliability=_reliability(total, len(evidence_series_ids), min_samples=min_samples),
            evidence_series_ids=evidence_series_ids[:50],
            limitations=limitations,
        )

    def team_profile(self, filters: TacticalFilters) -> CorpusTeamOverview:
        """Build comprehensive opponent tactical profile over scoped DuckDB/PG corpus."""
        if not filters.team_id:
            raise DataValidationError("team_id is required for team tactical profiling")
        spec = _spec_from_filters(filters)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        team_meta = self._repo.lookup_team(filters.team_id) or {}
        team_name = str(team_meta.get("name") or filters.team_id)

        def _compute() -> CorpusTeamOverview:
            ctes, params = self._repo.build_scope_ctes(
                spec,
                econ_eco_max=self.economy_cfg.eco_max_loadout,
                econ_full_min=self.economy_cfg.full_buy_min_loadout,
            )
            tid = filters.team_id or ""
            # 1. Series rows & tournament/quality breakdown
            series_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    ss.series_id,
                    ss.tournament_id,
                    COALESCE(ss.tournament_name, ss.event, ss.tournament_id) AS tournament_label,
                    ss.team1_id,
                    ss.team2_id,
                    ss.winner_team_id,
                    CAST(COALESCE(ss.starts_at, ss.scheduled_start) AS VARCHAR) AS effective_start,
                    ss.quality_status,
                    ss.stage
                FROM scoped_series ss
                ORDER BY COALESCE(ss.starts_at, ss.scheduled_start) ASC, ss.series_id ASC
                """,
                params,
            )
            # 2. Per-game & per-map aggregations
            game_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    sg.game_id,
                    sg.series_id,
                    sg.map_id,
                    sg.patch,
                    sg.team1_id,
                    sg.team2_id,
                    sg.winner_team_id
                FROM scoped_games sg
                ORDER BY sg.series_id, sg.game_order
                """,
                params,
            )
            # 3. Scoped rounds aggregated per series, map, and regulation/pistol/overtime
            round_agg = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    sr.series_id,
                    sg.map_id,
                    sr.is_pistol,
                    (sr.round_number > 24) AS is_overtime,
                    CASE WHEN sr.team1_id = ? THEN sr.team1_side ELSE sr.team2_side END AS side,
                    COUNT(*) AS n_rounds,
                    SUM(CASE WHEN sr.winner_team_id = ? THEN 1 ELSE 0 END) AS n_wins
                FROM scoped_rounds sr
                INNER JOIN scoped_games sg ON sg.game_id = sr.game_id
                GROUP BY 1, 2, 3, 4, 5
                """,
                [*params, tid, tid],
            )
            # 4. Opening duels & configurable trade-window kill accounting (per-match team-resolved)
            trade_win = float(self.phase_cfg.trade_window_seconds)
            duel_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                round_kills AS (
                    SELECT
                        ce.combat_event_id,
                        ce.series_id,
                        ce.game_id,
                        ce.round_id,
                        ce.occurred_at,
                        ce.sequence,
                        ce.actor_player_id,
                        ce.target_player_id,
                        pp_a.team_id AS actor_team_id,
                        pp_t.team_id AS target_team_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY ce.round_id
                            ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                        ) AS kill_rn
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    LEFT JOIN player_performances pp_a
                        ON pp_a.game_id = ce.game_id AND pp_a.player_id = ce.actor_player_id
                    LEFT JOIN player_performances pp_t
                        ON pp_t.game_id = ce.game_id AND pp_t.player_id = ce.target_player_id
                    WHERE ce.event_type = 'KILL'
                ),
                first_kills AS (
                    SELECT
                        rk.series_id,
                        rk.round_id,
                        rk.actor_team_id,
                        (sr.winner_team_id = ?) AS team_won
                    FROM round_kills rk
                    INNER JOIN scoped_rounds sr ON sr.round_id = rk.round_id
                    WHERE rk.kill_rn = 1 AND rk.actor_team_id IS NOT NULL
                ),
                trades AS (
                    SELECT DISTINCT
                        k1.combat_event_id AS death_event_id,
                        k1.series_id,
                        k1.target_team_id AS traded_team_id
                    FROM round_kills k1
                    INNER JOIN round_kills k2
                        ON k2.round_id = k1.round_id
                        AND k2.occurred_at > k1.occurred_at
                        AND EXTRACT(EPOCH FROM (k2.occurred_at - k1.occurred_at)) <= ?
                        AND k2.actor_team_id = k1.target_team_id
                        AND k2.target_player_id = k1.actor_player_id
                    WHERE k1.target_team_id IS NOT NULL
                )
                SELECT
                    (SELECT COUNT(*) FROM first_kills WHERE actor_team_id = ?) AS fk_attempts,
                    (SELECT SUM(CASE WHEN team_won THEN 1 ELSE 0 END)
                     FROM first_kills WHERE actor_team_id = ?) AS fk_wins,
                    (SELECT COUNT(*) FROM first_kills WHERE actor_team_id != ?) AS fd_events,
                    (SELECT SUM(CASE WHEN team_won THEN 1 ELSE 0 END)
                     FROM first_kills WHERE actor_team_id != ?) AS fd_wins,
                    (SELECT COUNT(*) FROM round_kills WHERE target_team_id = ?) AS team_deaths,
                    (SELECT COUNT(*) FROM trades WHERE traded_team_id = ?) AS team_traded_deaths,
                    (SELECT COUNT(*) FROM round_kills WHERE actor_team_id = ?) AS team_kills
                """,
                [*params, tid, trade_win, tid, tid, tid, tid, tid, tid, tid],
            )
            duel_series_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                round_kills AS (
                    SELECT
                        ce.combat_event_id,
                        ce.series_id,
                        ce.round_id,
                        ce.occurred_at,
                        ce.sequence,
                        ce.actor_player_id,
                        ce.target_player_id,
                        pp_a.team_id AS actor_team_id,
                        pp_t.team_id AS target_team_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY ce.round_id
                            ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                        ) AS kill_rn
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    LEFT JOIN player_performances pp_a
                        ON pp_a.game_id = ce.game_id AND pp_a.player_id = ce.actor_player_id
                    LEFT JOIN player_performances pp_t
                        ON pp_t.game_id = ce.game_id AND pp_t.player_id = ce.target_player_id
                    WHERE ce.event_type = 'KILL'
                ),
                first_kills AS (
                    SELECT
                        rk.series_id,
                        rk.actor_team_id,
                        (sr.winner_team_id = ?) AS team_won
                    FROM round_kills rk
                    INNER JOIN scoped_rounds sr ON sr.round_id = rk.round_id
                    WHERE rk.kill_rn = 1 AND rk.actor_team_id IS NOT NULL
                ),
                trades AS (
                    SELECT DISTINCT
                        k1.combat_event_id AS death_event_id,
                        k1.series_id
                    FROM round_kills k1
                    INNER JOIN round_kills k2
                        ON k2.round_id = k1.round_id
                        AND k2.occurred_at > k1.occurred_at
                        AND EXTRACT(EPOCH FROM (k2.occurred_at - k1.occurred_at)) <= ?
                        AND k2.actor_team_id = k1.target_team_id
                        AND k2.target_player_id = k1.actor_player_id
                    WHERE k1.target_team_id = ?
                ),
                fk_by_s AS (
                    SELECT
                        series_id,
                        SUM(CASE WHEN actor_team_id = ? THEN 1 ELSE 0 END) AS fk_att,
                        SUM(CASE WHEN actor_team_id = ? AND team_won THEN 1 ELSE 0 END) AS fk_win,
                        SUM(CASE WHEN actor_team_id != ? THEN 1 ELSE 0 END) AS fd_ev,
                        SUM(CASE WHEN actor_team_id != ? AND team_won THEN 1 ELSE 0 END) AS fd_win
                    FROM first_kills
                    GROUP BY series_id
                ),
                deaths_by_s AS (
                    SELECT series_id, COUNT(*) AS deaths
                    FROM round_kills
                    WHERE target_team_id = ?
                    GROUP BY series_id
                ),
                trades_by_s AS (
                    SELECT series_id, COUNT(*) AS traded
                    FROM trades
                    GROUP BY series_id
                )
                SELECT
                    ss.series_id,
                    COALESCE(fk.fk_att, 0) AS fk_att,
                    COALESCE(fk.fk_win, 0) AS fk_win,
                    COALESCE(fk.fd_ev, 0) AS fd_ev,
                    COALESCE(fk.fd_win, 0) AS fd_win,
                    COALESCE(db.deaths, 0) AS deaths,
                    COALESCE(tb.traded, 0) AS traded
                FROM scoped_series ss
                LEFT JOIN fk_by_s fk ON fk.series_id = ss.series_id
                LEFT JOIN deaths_by_s db ON db.series_id = ss.series_id
                LEFT JOIN trades_by_s tb ON tb.series_id = ss.series_id
                ORDER BY ss.series_id
                """,
                [*params, tid, trade_win, tid, tid, tid, tid, tid, tid],
            )
            # 5. Agent compositions per scoped game
            comp_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                team_comps AS (
                    SELECT
                        pp.game_id,
                        STRING_AGG(pp.agent_id, '+' ORDER BY pp.agent_id ASC) AS comp_key,
                        COUNT(DISTINCT pp.player_id) AS n_players,
                        COUNT(DISTINCT pp.agent_id) AS n_agents
                    FROM player_performances pp
                    INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                    WHERE pp.team_id = ?
                    GROUP BY pp.game_id
                )
                SELECT
                    tc.comp_key,
                    COUNT(*) AS games_played,
                    SUM(CASE WHEN sg.winner_team_id = ? THEN 1 ELSE 0 END) AS games_won,
                    STRING_AGG(DISTINCT COALESCE(sg.patch, ''), ',') AS patches_raw
                FROM team_comps tc
                INNER JOIN scoped_games sg ON sg.game_id = tc.game_id
                WHERE tc.n_players = 5 AND tc.n_agents = 5
                GROUP BY tc.comp_key
                ORDER BY games_played DESC, games_won DESC, tc.comp_key ASC
                LIMIT 15
                """,
                [*params, tid, tid],
            )
            # 6. Quality coverage breakdown across scoped series
            qual_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                checks_pivot AS (
                    SELECT
                        qc.series_id,
                        MAX(CASE WHEN qc.check_name = 'combat_weapons' AND qc.status = 'WARNING'
                            THEN 1 ELSE 0 END) AS combat_warn,
                        MAX(CASE WHEN qc.check_name = 'spatial_supplement' AND qc.status = 'WARNING'
                            THEN 1 ELSE 0 END) AS spatial_warn
                    FROM quality_checks qc
                    INNER JOIN scoped_series ss ON ss.series_id = qc.series_id
                    GROUP BY qc.series_id
                )
                SELECT
                    COUNT(*) AS total_series,
                    SUM(CASE WHEN qr.overall_status = 'PASS' THEN 1 ELSE 0 END) AS pass_series,
                    SUM(CASE WHEN qr.overall_status = 'WARNING' THEN 1 ELSE 0 END)
                        AS warning_series,
                    SUM(CASE WHEN cp.combat_warn = 1 AND cp.spatial_warn = 0 THEN 1 ELSE 0 END)
                        AS combat_only_warning_series,
                    SUM(CASE WHEN cp.combat_warn = 0 AND cp.spatial_warn = 1 THEN 1 ELSE 0 END)
                        AS spatial_only_warning_series,
                    SUM(CASE WHEN cp.combat_warn = 1 AND cp.spatial_warn = 1 THEN 1 ELSE 0 END)
                        AS both_warning_series,
                    SUM(qr.unknown_weapon_kills) AS unknown_weapon_kills,
                    SUM(qr.out_of_bounds_count) AS out_of_bounds_casts,
                    SUM(CASE WHEN qr.low_rate_fraction > 0.5 THEN 1 ELSE 0 END)
                        AS high_1hz_series
                FROM scoped_series ss
                INNER JOIN quality_reports qr ON qr.series_id = ss.series_id
                LEFT JOIN checks_pivot cp ON cp.series_id = ss.series_id
                """,
                params,
            )

            # Assemble deterministic aggregates
            s_total = len(series_rows)
            s_wins = sum(1 for r in series_rows if str(r.get("winner_team_id") or "") == tid)
            s_ids = tuple(str(r["series_id"]) for r in series_rows)
            s_clusters = [
                (1 if str(r.get("winner_team_id") or "") == tid else 0, 1) for r in series_rows
            ]

            g_total = len(game_rows)
            g_wins = sum(1 for r in game_rows if str(r.get("winner_team_id") or "") == tid)
            g_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for g in game_rows:
                sid = str(g["series_id"])
                g_by_s[sid][1] += 1
                if str(g.get("winner_team_id") or "") == tid:
                    g_by_s[sid][0] += 1
            g_clusters = [(v[0], v[1]) for v in g_by_s.values()]

            r_total = 0
            r_wins = 0
            atk_total = 0
            atk_wins = 0
            def_total = 0
            def_wins = 0
            pistol_total = 0
            pistol_wins = 0
            ot_total = 0
            ot_wins = 0
            reg_total = 0
            reg_wins = 0
            r_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            atk_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            def_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            pistol_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            reg_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            ot_by_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            map_stats: dict[str, dict[str, int]] = defaultdict(
                lambda: {
                    "r": 0,
                    "rw": 0,
                    "atk": 0,
                    "atkw": 0,
                    "def": 0,
                    "defw": 0,
                }
            )
            for rr in round_agg:
                sid = str(rr["series_id"])
                mid = str(rr["map_id"])
                n_r = int(rr["n_rounds"])
                n_w = int(rr["n_wins"])
                r_total += n_r
                r_wins += n_w
                r_by_s[sid][0] += n_w
                r_by_s[sid][1] += n_r
                map_stats[mid]["r"] += n_r
                map_stats[mid]["rw"] += n_w
                side_str = str(rr.get("side") or "").upper()
                if side_str == "ATTACK":
                    atk_total += n_r
                    atk_wins += n_w
                    atk_by_s[sid][0] += n_w
                    atk_by_s[sid][1] += n_r
                    map_stats[mid]["atk"] += n_r
                    map_stats[mid]["atkw"] += n_w
                elif side_str == "DEFENCE":
                    def_total += n_r
                    def_wins += n_w
                    def_by_s[sid][0] += n_w
                    def_by_s[sid][1] += n_r
                    map_stats[mid]["def"] += n_r
                    map_stats[mid]["defw"] += n_w
                if bool(rr["is_pistol"]):
                    pistol_total += n_r
                    pistol_wins += n_w
                    pistol_by_s[sid][0] += n_w
                    pistol_by_s[sid][1] += n_r
                if bool(rr["is_overtime"]):
                    ot_total += n_r
                    ot_wins += n_w
                    ot_by_s[sid][0] += n_w
                    ot_by_s[sid][1] += n_r
                else:
                    reg_total += n_r
                    reg_wins += n_w
                    reg_by_s[sid][0] += n_w
                    reg_by_s[sid][1] += n_r

            # PASS-only sensitivity check
            pass_r_total = 0
            pass_r_wins = 0
            pass_sids = {
                str(r["series_id"])
                for r in series_rows
                if str(r.get("quality_status") or "") == "PASS"
            }
            for sid, (w, n) in r_by_s.items():
                if sid in pass_sids:
                    pass_r_wins += w
                    pass_r_total += n
            pass_only_rate = _safe_rate(pass_r_wins, pass_r_total)

            # Opponent breakdown
            opp_map: dict[str, dict[str, int]] = defaultdict(
                lambda: {"sp": 0, "sw": 0, "gp": 0, "gw": 0}
            )
            for s in series_rows:
                opp_id = str(s["team2_id"] if str(s["team1_id"]) == tid else s["team1_id"])
                opp_map[opp_id]["sp"] += 1
                if str(s.get("winner_team_id") or "") == tid:
                    opp_map[opp_id]["sw"] += 1
            for g in game_rows:
                opp_id = str(g["team2_id"] if str(g["team1_id"]) == tid else g["team1_id"])
                opp_map[opp_id]["gp"] += 1
                if str(g.get("winner_team_id") or "") == tid:
                    opp_map[opp_id]["gw"] += 1

            opp_names: dict[str, str] = {}
            if opp_map:
                name_rows = self._repo.fetch_duckdb("SELECT team_id, name FROM teams")
                opp_names = {str(r["team_id"]): str(r["name"]) for r in name_rows}
            opponent_breakdown = tuple(
                CorpusOpponentSummary(
                    opponent_team_id=oid,
                    opponent_name=opp_names.get(oid, oid),
                    series_played=st["sp"],
                    series_won=st["sw"],
                    series_win_rate=_safe_rate(st["sw"], st["sp"]),
                    games_played=st["gp"],
                    games_won=st["gw"],
                )
                for oid, st in sorted(opp_map.items(), key=lambda kv: (-kv[1]["sp"], kv[0]))[:20]
            )

            # Map breakdown
            map_game_stats: dict[str, dict[str, Any]] = defaultdict(
                lambda: {"gp": 0, "gw": 0, "patches": set()}
            )
            for g in game_rows:
                mid = str(g["map_id"])
                map_game_stats[mid]["gp"] += 1
                if str(g.get("winner_team_id") or "") == tid:
                    map_game_stats[mid]["gw"] += 1
                if g.get("patch"):
                    map_game_stats[mid]["patches"].add(str(g["patch"]))

            map_breakdown = tuple(
                CorpusMapBreakdown(
                    map_id=mid,
                    games_played=mg["gp"],
                    games_won=mg["gw"],
                    game_win_rate=_safe_rate(mg["gw"], mg["gp"]),
                    rounds_played=map_stats[mid]["r"],
                    rounds_won=map_stats[mid]["rw"],
                    attack_rounds=map_stats[mid]["atk"],
                    attack_wins=map_stats[mid]["atkw"],
                    attack_win_rate=_safe_rate(map_stats[mid]["atkw"], map_stats[mid]["atk"]),
                    defence_rounds=map_stats[mid]["def"],
                    defence_wins=map_stats[mid]["defw"],
                    defence_win_rate=_safe_rate(map_stats[mid]["defw"], map_stats[mid]["def"]),
                    patches=tuple(sorted(mg["patches"])),
                )
                for mid, mg in sorted(map_game_stats.items(), key=lambda kv: (-kv[1]["gp"], kv[0]))
            )

            duel = duel_rows[0] if duel_rows else {}
            fk_att = int(duel.get("fk_attempts") or 0)
            fk_win = int(duel.get("fk_wins") or 0)
            fd_ev = int(duel.get("fd_events") or 0)
            fd_win = int(duel.get("fd_wins") or 0)
            t_deaths = int(duel.get("team_deaths") or 0)
            t_traded = int(duel.get("team_traded_deaths") or 0)
            open_duel_clusters = [
                (int(dr["fk_att"]), int(dr["fk_att"]) + int(dr["fd_ev"]))
                for dr in duel_series_rows
                if int(dr["fk_att"]) + int(dr["fd_ev"]) > 0
            ]
            fk_conv_clusters = [
                (int(dr["fk_win"]), int(dr["fk_att"]))
                for dr in duel_series_rows
                if int(dr["fk_att"]) > 0
            ]
            fd_rec_clusters = [
                (int(dr["fd_win"]), int(dr["fd_ev"]))
                for dr in duel_series_rows
                if int(dr["fd_ev"]) > 0
            ]
            trade_clusters = [
                (int(dr["traded"]), int(dr["deaths"]))
                for dr in duel_series_rows
                if int(dr["deaths"]) > 0
            ]
            last5 = series_rows[-5:]
            last10 = series_rows[-10:]
            last5_wins = sum(1 for r in last5 if str(r.get("winner_team_id") or "") == tid)
            last10_wins = sum(1 for r in last10 if str(r.get("winner_team_id") or "") == tid)

            metrics = (
                self._build_proportion_metric(
                    "series_win_rate",
                    s_wins,
                    s_total,
                    series_clusters=s_clusters,
                    formula="completed series won / completed series played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                    min_samples=3,
                ),
                self._build_proportion_metric(
                    "recent_5_series_win_rate",
                    last5_wins,
                    len(last5),
                    series_clusters=[
                        (1 if str(r.get("winner_team_id") or "") == tid else 0, 1) for r in last5
                    ],
                    formula="series won in last <=5 scoped series / last <=5 scoped series",
                    evidence_series_ids=tuple(str(r["series_id"]) for r in last5),
                    baseline_value=0.5,
                    min_samples=3,
                ),
                self._build_proportion_metric(
                    "recent_10_series_win_rate",
                    last10_wins,
                    len(last10),
                    series_clusters=[
                        (1 if str(r.get("winner_team_id") or "") == tid else 0, 1) for r in last10
                    ],
                    formula="series won in last <=10 scoped series / last <=10 scoped series",
                    evidence_series_ids=tuple(str(r["series_id"]) for r in last10),
                    baseline_value=0.5,
                    min_samples=3,
                ),
                self._build_proportion_metric(
                    "game_win_rate",
                    g_wins,
                    g_total,
                    series_clusters=g_clusters,
                    formula="completed games won / completed games played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                    min_samples=5,
                ),
                self._build_proportion_metric(
                    "round_win_rate",
                    r_wins,
                    r_total,
                    series_clusters=[(w, n) for w, n in r_by_s.values()],
                    formula="rounds won / scoped valid rounds played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                ),
                self._build_proportion_metric(
                    "attack_round_win_rate",
                    atk_wins,
                    atk_total,
                    series_clusters=[(w, n) for w, n in atk_by_s.values()],
                    formula="attack rounds won / attack rounds played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                ),
                self._build_proportion_metric(
                    "defence_round_win_rate",
                    def_wins,
                    def_total,
                    series_clusters=[(w, n) for w, n in def_by_s.values()],
                    formula="defence rounds won / defence rounds played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                ),
                self._build_proportion_metric(
                    "pistol_round_win_rate",
                    pistol_wins,
                    pistol_total,
                    series_clusters=[(w, n) for w, n in pistol_by_s.values()],
                    formula="pistol rounds won / scoped pistol rounds",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                ),
                self._build_proportion_metric(
                    "regulation_round_win_rate",
                    reg_wins,
                    reg_total,
                    series_clusters=[(w, n) for w, n in reg_by_s.values()],
                    formula="rounds won (round_number <= 24) / regulation rounds played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                ),
                self._build_proportion_metric(
                    "overtime_round_win_rate",
                    ot_wins,
                    ot_total,
                    series_clusters=[(w, n) for w, n in ot_by_s.values()],
                    formula="rounds won (round_number > 24) / overtime rounds played",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                    min_samples=4,
                ),
                self._build_proportion_metric(
                    "opening_duel_win_rate",
                    fk_att,
                    fk_att + fd_ev,
                    series_clusters=open_duel_clusters,
                    formula="team first kills / (team first kills + team first deaths)",
                    evidence_series_ids=s_ids,
                    baseline_value=0.5,
                    limitations=("Uses match-specific player_performances team attribution.",),
                ),
                self._build_proportion_metric(
                    "first_kill_round_conversion",
                    fk_win,
                    fk_att,
                    series_clusters=fk_conv_clusters,
                    formula="rounds won after team first kill / rounds with team first kill",
                    evidence_series_ids=s_ids,
                ),
                self._build_proportion_metric(
                    "round_recovery_after_first_death",
                    fd_win,
                    fd_ev,
                    series_clusters=fd_rec_clusters,
                    formula="rounds won after conceding first kill / rounds with first death",
                    evidence_series_ids=s_ids,
                ),
                self._build_proportion_metric(
                    "traded_death_rate",
                    t_traded,
                    t_deaths,
                    series_clusters=trade_clusters,
                    formula=(
                        f"team deaths followed within <= {trade_win}s by teammate killing "
                        "the opponent killer / total team deaths"
                    ),
                    evidence_series_ids=s_ids,
                    limitations=(
                        f"Analytical trade-window convention ({trade_win}s); "
                        "does not infer tactical intent.",
                    ),
                ),
            )

            top_compositions = tuple(
                CorpusCompositionSummary(
                    composition_key=str(row["comp_key"]),
                    games_played=int(row["games_played"]),
                    games_won=int(row["games_won"]),
                    game_win_rate=_safe_rate(int(row["games_won"]), int(row["games_played"])),
                    patches=tuple(
                        sorted({p for p in str(row.get("patches_raw") or "").split(",") if p})
                    ),
                )
                for row in comp_rows
            )

            tournaments = tuple(sorted({str(r["tournament_label"]) for r in series_rows}))
            patches = tuple(sorted({str(g["patch"]) for g in game_rows if g.get("patch")}))
            recent_series = tuple(
                {
                    "series_id": str(r["series_id"]),
                    "scheduled_start": str(r["effective_start"]),
                    "tournament": str(r["tournament_label"]),
                    "opponent_team_id": str(
                        r["team2_id"] if str(r["team1_id"]) == tid else r["team1_id"]
                    ),
                    "won": str(r.get("winner_team_id") or "") == tid,
                    "quality_status": str(r.get("quality_status") or "UNKNOWN"),
                }
                for r in series_rows[-10:]
            )

            qrow = qual_rows[0] if qual_rows else {}
            quality_coverage: dict[str, object] = {
                "quality_mode": spec.quality_mode,
                "total_series": int(qrow.get("total_series") or 0),
                "pass_series": int(qrow.get("pass_series") or 0),
                "warning_series": int(qrow.get("warning_series") or 0),
                "combat_only_warning_series": int(qrow.get("combat_only_warning_series") or 0),
                "spatial_only_warning_series": int(qrow.get("spatial_only_warning_series") or 0),
                "both_warning_series": int(qrow.get("both_warning_series") or 0),
                "unknown_weapon_kills": int(qrow.get("unknown_weapon_kills") or 0),
                "out_of_bounds_casts": int(qrow.get("out_of_bounds_casts") or 0),
                "high_1hz_series": int(qrow.get("high_1hz_series") or 0),
                "pass_only_round_win_rate": pass_only_rate,
            }

            return CorpusTeamOverview(
                source_label=source_label,
                dataset_commit_sha=commit_sha,
                team_id=tid,
                team_name=team_name,
                effective_filters=filters,
                series_played=s_total,
                series_won=s_wins,
                games_played=g_total,
                games_won=g_wins,
                rounds_played=r_total,
                rounds_won=r_wins,
                tournaments=tournaments,
                patches=patches,
                metrics=metrics,
                map_breakdown=map_breakdown,
                top_compositions=top_compositions,
                opponent_breakdown=opponent_breakdown,
                recent_series=recent_series,
                quality_coverage=quality_coverage,
                pass_only_round_win_rate=pass_only_rate,
                query_telemetry=(),
                limitations=(
                    f"Backed by verified {source_label.value} Parquet + DuckDB corpus "
                    f"(commit {commit_sha[:8]}).",
                    "Map frequencies reflect participation, not confirmed pick/ban vetoes.",
                    f"Trade detection uses a configurable <= {trade_win}s window convention "
                    "without claiming tactical intent.",
                    "40 catalog invalid-only series are quarantined cleanly and excluded.",
                ),
            )

        overview, tel = self._repo.cached_query("team_profile", spec, _compute)
        assert isinstance(overview, CorpusTeamOverview)
        return overview.model_copy(update={"query_telemetry": (tel.as_dict(),)})

    def player_profile(
        self,
        player_id: str,
        *,
        filters: TacticalFilters | None = None,
    ) -> CorpusPlayerProfile:
        """Compute historical per-match team-attributed player tactical profile."""
        clean_pid = _validate_identifier(player_id, field_name="player_id")
        base_filters = (filters or TacticalFilters()).model_copy(update={"player_id": clean_pid})
        spec = _spec_from_filters(base_filters)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        meta = self._repo.lookup_player(clean_pid) or {}
        player_name = str(meta.get("name") or clean_pid)

        def _compute() -> CorpusPlayerProfile:
            ctes, params = self._repo.build_scope_ctes(
                spec,
                econ_eco_max=self.economy_cfg.eco_max_loadout,
                econ_full_min=self.economy_cfg.full_buy_min_loadout,
            )
            trade_win = float(self.phase_cfg.trade_window_seconds)
            stint_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    pp.team_id,
                    COALESCE(MAX(t.name), pp.team_id) AS team_name,
                    COUNT(DISTINCT pp.series_id) AS series_count,
                    COUNT(DISTINCT pp.game_id) AS games_count,
                    MIN(CAST(COALESCE(ss.starts_at, ss.scheduled_start) AS VARCHAR)) AS first_seen,
                    MAX(CAST(COALESCE(ss.starts_at, ss.scheduled_start) AS VARCHAR)) AS last_seen
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                INNER JOIN scoped_series ss ON ss.series_id = pp.series_id
                LEFT JOIN teams t ON t.team_id = pp.team_id
                WHERE pp.player_id = ?
                GROUP BY pp.team_id
                ORDER BY first_seen ASC, pp.team_id ASC
                """,
                [*params, clean_pid],
            )
            perf_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    COUNT(DISTINCT pp.series_id) AS series_played,
                    COUNT(DISTINCT pp.game_id) AS games_played,
                    SUM(pp.rounds_played) AS rounds_played,
                    SUM(pp.kills) AS kills,
                    SUM(pp.deaths) AS deaths,
                    SUM(pp.assists) AS assists,
                    SUM(pp.damage) AS damage
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                WHERE pp.player_id = ?
                """,
                [*params, clean_pid],
            )
            side_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    CASE WHEN sr.team1_id = pp.team_id THEN sr.team1_side ELSE sr.team2_side END
                        AS side,
                    sr.is_pistol,
                    COUNT(*) AS n_rounds,
                    SUM(CASE WHEN sr.winner_team_id = pp.team_id THEN 1 ELSE 0 END) AS n_wins
                FROM player_performances pp
                INNER JOIN scoped_rounds sr ON sr.game_id = pp.game_id
                WHERE pp.player_id = ?
                GROUP BY 1, 2
                """,
                [*params, clean_pid],
            )
            duel_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                round_kills AS (
                    SELECT
                        ce.combat_event_id,
                        ce.round_id,
                        ce.occurred_at,
                        ce.sequence,
                        ce.actor_player_id,
                        ce.target_player_id,
                        pp_a.team_id AS actor_team_id,
                        pp_t.team_id AS target_team_id,
                        sr.is_pistol,
                        ROW_NUMBER() OVER (
                            PARTITION BY ce.round_id
                            ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                        ) AS kill_rn
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    LEFT JOIN player_performances pp_a
                        ON pp_a.game_id = ce.game_id AND pp_a.player_id = ce.actor_player_id
                    LEFT JOIN player_performances pp_t
                        ON pp_t.game_id = ce.game_id AND pp_t.player_id = ce.target_player_id
                    WHERE ce.event_type = 'KILL'
                )
                SELECT
                    (SELECT COUNT(*) FROM round_kills
                     WHERE kill_rn = 1 AND actor_player_id = ?) AS opening_kills,
                    (SELECT COUNT(*) FROM round_kills
                     WHERE kill_rn = 1 AND target_player_id = ?) AS opening_deaths,
                    (SELECT COUNT(*) FROM round_kills
                     WHERE is_pistol = TRUE AND actor_player_id = ?) AS pistol_kills,
                    (SELECT COUNT(*) FROM round_kills
                     WHERE is_pistol = TRUE AND target_player_id = ?) AS pistol_deaths,
                    (SELECT COUNT(DISTINCT k2.combat_event_id)
                     FROM round_kills k1
                     INNER JOIN round_kills k2
                         ON k2.round_id = k1.round_id
                         AND k2.occurred_at > k1.occurred_at
                         AND EXTRACT(EPOCH FROM (k2.occurred_at - k1.occurred_at)) <= ?
                         AND k2.actor_player_id = ?
                         AND k2.actor_team_id = k1.target_team_id
                         AND k2.target_player_id = k1.actor_player_id) AS trade_kills,
                    (SELECT COUNT(DISTINCT k1.combat_event_id)
                     FROM round_kills k1
                     INNER JOIN round_kills k2
                         ON k2.round_id = k1.round_id
                         AND k2.occurred_at > k1.occurred_at
                         AND EXTRACT(EPOCH FROM (k2.occurred_at - k1.occurred_at)) <= ?
                         AND k1.target_player_id = ?
                         AND k2.actor_team_id = k1.target_team_id
                         AND k2.target_player_id = k1.actor_player_id) AS trade_deaths
                """,
                [
                    *params,
                    clean_pid,
                    clean_pid,
                    clean_pid,
                    clean_pid,
                    trade_win,
                    clean_pid,
                    trade_win,
                    clean_pid,
                ],
            )
            weapon_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    wo.weapon_id,
                    SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS kills,
                    SUM(
                        CASE
                            WHEN wo.kind = 'DAMAGE' THEN COALESCE(wo.damage_amount, 0.0)
                            ELSE 0.0
                        END
                    ) AS damage,
                    SUM(CASE WHEN wo.kind = 'POSSESSION' THEN 1 ELSE 0 END) AS possessions
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                WHERE wo.player_id = ?
                GROUP BY wo.weapon_id
                ORDER BY kills DESC, damage DESC, possessions DESC, wo.weapon_id ASC
                LIMIT 10
                """,
                [*params, clean_pid],
            )
            cast_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT COUNT(*) AS total_casts
                FROM ability_casts ac
                INNER JOIN scoped_games sg ON sg.game_id = ac.game_id
                WHERE ac.player_id = ?
                """,
                [*params, clean_pid],
            )
            agent_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    pp.agent_id,
                    COUNT(*) AS games_played,
                    SUM(pp.kills) AS kills,
                    SUM(pp.deaths) AS deaths,
                    SUM(pp.rounds_played) AS rounds_played
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                WHERE pp.player_id = ?
                GROUP BY pp.agent_id
                ORDER BY games_played DESC, pp.agent_id ASC
                LIMIT 10
                """,
                [*params, clean_pid],
            )
            map_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    sg.map_id,
                    COUNT(*) AS games_played,
                    SUM(CASE WHEN sg.winner_team_id = pp.team_id THEN 1 ELSE 0 END) AS wins,
                    SUM(pp.kills) AS kills,
                    SUM(pp.deaths) AS deaths
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                WHERE pp.player_id = ?
                GROUP BY sg.map_id
                ORDER BY games_played DESC, sg.map_id ASC
                """,
                [*params, clean_pid],
            )
            recent_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    pp.series_id,
                    pp.game_id,
                    pp.team_id,
                    sg.map_id,
                    pp.agent_id,
                    pp.kills,
                    pp.deaths,
                    pp.assists,
                    ROUND(pp.damage / NULLIF(pp.rounds_played, 0), 2) AS dpr
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                INNER JOIN scoped_series ss ON ss.series_id = pp.series_id
                WHERE pp.player_id = ?
                ORDER BY COALESCE(ss.starts_at, ss.scheduled_start) DESC, sg.game_order DESC
                LIMIT 10
                """,
                [*params, clean_pid],
            )

            perf = perf_rows[0] if perf_rows else {}
            kills = int(perf.get("kills") or 0)
            deaths = int(perf.get("deaths") or 0)
            assists = int(perf.get("assists") or 0)
            rounds_played = int(perf.get("rounds_played") or 0)
            damage = round(float(perf.get("damage") or 0.0), 2)
            atk_w, atk_n, def_w, def_n, pis_n = 0, 0, 0, 0, 0
            for sr in side_rows:
                nr = int(sr["n_rounds"])
                nw = int(sr["n_wins"])
                if str(sr.get("side") or "").upper() == "ATTACK":
                    atk_n += nr
                    atk_w += nw
                elif str(sr.get("side") or "").upper() == "DEFENCE":
                    def_n += nr
                    def_w += nw
                if bool(sr["is_pistol"]):
                    pis_n += nr

            duel = duel_rows[0] if duel_rows else {}
            ok = int(duel.get("opening_kills") or 0)
            od = int(duel.get("opening_deaths") or 0)
            pk = int(duel.get("pistol_kills") or 0)
            pd = int(duel.get("pistol_deaths") or 0)
            op_kills = 0
            op_dmg = 0.0
            op_poss = 0
            for wrow in weapon_rows:
                if str(wrow["weapon_id"]) == "operator":
                    op_kills = int(wrow["kills"] or 0)
                    op_dmg = round(float(wrow["damage"] or 0.0), 2)
                    op_poss = int(wrow["possessions"] or 0)
            total_casts = int((cast_rows[0] if cast_rows else {}).get("total_casts") or 0)

            return CorpusPlayerProfile(
                source_label=source_label,
                dataset_commit_sha=commit_sha,
                player_id=clean_pid,
                player_name=player_name,
                effective_filters=base_filters,
                historical_stints=tuple(
                    PlayerHistoricalStint(
                        team_id=str(s["team_id"]),
                        team_name=str(s["team_name"]),
                        series_count=int(s["series_count"]),
                        games_count=int(s["games_count"]),
                        first_seen=s.get("first_seen"),
                        last_seen=s.get("last_seen"),
                    )
                    for s in stint_rows
                ),
                series_played=int(perf.get("series_played") or 0),
                games_played=int(perf.get("games_played") or 0),
                rounds_played=rounds_played,
                kills=kills,
                deaths=deaths,
                assists=assists,
                kd_ratio=_safe_rate(kills, deaths),
                damage=damage,
                damage_per_round=_safe_rate(damage, rounds_played),
                opening_kills=ok,
                opening_deaths=od,
                opening_duel_win_rate=_safe_rate(ok, ok + od),
                trade_kills=int(duel.get("trade_kills") or 0),
                trade_deaths=int(duel.get("trade_deaths") or 0),
                trade_window_seconds=trade_win,
                attack_round_win_rate=_safe_rate(atk_w, atk_n),
                defence_round_win_rate=_safe_rate(def_w, def_n),
                pistol_rounds=pis_n,
                pistol_kills=pk,
                pistol_deaths=pd,
                pistol_kd=_safe_rate(pk, pd),
                operator_kills=op_kills,
                operator_damage=op_dmg,
                operator_possessions=op_poss,
                total_ability_casts=total_casts,
                casts_per_round=_safe_rate(total_casts, rounds_played),
                top_agents=tuple(agent_rows),
                top_maps=tuple(map_rows),
                top_confirmed_weapons=tuple(weapon_rows),
                recent_games=tuple(recent_rows),
                limitations=(
                    "Historical team attribution uses per-game player_performances (0 mismatches "
                    "with meta/rosters.csv), not latest_team_id.",
                    "Confirmed Operator kills/damage are separated from freeze-time possessions.",
                    f"Trade counts use <= {trade_win}s analytical window convention.",
                ),
            )

        profile, _ = self._repo.cached_query("player_profile", spec, _compute)
        assert isinstance(profile, CorpusPlayerProfile)
        return profile

    def economy_analysis(self, filters: TacticalFilters) -> CorpusEconomyAnalysis:
        """Analyze freeze-time loadoutValue, remaining money, and derived buy-tier outcomes."""
        if not filters.team_id:
            raise DataValidationError("team_id is required for economy analysis")
        spec = _spec_from_filters(filters)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        tid = filters.team_id
        eco_max = self.economy_cfg.eco_max_loadout
        full_min = self.economy_cfg.full_buy_min_loadout
        adv_delta = self.economy_cfg.advantage_delta

        def _compute() -> CorpusEconomyAnalysis:
            ctes, params = self._repo.build_scope_ctes(
                spec, econ_eco_max=eco_max, econ_full_min=full_min
            )
            counts_row = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    COUNT(DISTINCT sr.round_id) AS total_rounds,
                    COUNT(DISTINCT CASE WHEN ee.team_id = ? THEN sr.round_id END) AS econ_rounds
                FROM scoped_rounds sr
                LEFT JOIN economy_events ee ON ee.round_id = sr.round_id AND ee.team_id = ?
                """,
                [*params, tid, tid],
            )
            tier_rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                round_pairs AS (
                    SELECT
                        sr.round_id,
                        sr.is_pistol,
                        (sr.winner_team_id = ?) AS team_won,
                        et.credits_spent AS team_loadout,
                        et.credits_after AS team_money,
                        et.credits_before AS team_avail,
                        eo.credits_spent AS opp_loadout
                    FROM scoped_rounds sr
                    INNER JOIN economy_events et
                        ON et.round_id = sr.round_id AND et.team_id = ?
                    LEFT JOIN economy_events eo
                        ON eo.round_id = sr.round_id AND eo.team_id != ?
                ),
                classified AS (
                    SELECT
                        *,
                        CASE
                            WHEN is_pistol THEN 'PISTOL'
                            WHEN team_loadout < ? THEN 'ECO'
                            WHEN team_loadout < ? THEN 'FORCE_HALF'
                            ELSE 'FULL_BUY'
                        END AS tier,
                        CASE
                            WHEN is_pistol THEN 'PISTOL'
                            WHEN opp_loadout IS NULL THEN 'OPPONENT_ECON_MISSING'
                            WHEN team_loadout >= ? AND opp_loadout < ? THEN 'ANTI_ECO'
                            WHEN team_loadout < ? AND opp_loadout >= ? THEN 'ECO_VS_FULL'
                            WHEN (team_loadout - opp_loadout) >= ? THEN 'LOADOUT_ADVANTAGE'
                            WHEN (opp_loadout - team_loadout) >= ? THEN 'LOADOUT_DISADVANTAGE'
                            ELSE 'LOADOUT_EVEN'
                        END AS matchup_ctx
                    FROM round_pairs
                )
                SELECT
                    'TIER' AS grp,
                    tier AS label,
                    COUNT(*) AS n,
                    SUM(CASE WHEN team_won THEN 1 ELSE 0 END) AS wins,
                    ROUND(AVG(team_loadout), 2) AS avg_loadout,
                    ROUND(AVG(team_money), 2) AS avg_money,
                    ROUND(AVG(team_avail), 2) AS avg_avail
                FROM classified
                GROUP BY tier
                UNION ALL
                SELECT
                    'CTX' AS grp,
                    matchup_ctx AS label,
                    COUNT(*) AS n,
                    SUM(CASE WHEN team_won THEN 1 ELSE 0 END) AS wins,
                    ROUND(AVG(team_loadout), 2) AS avg_loadout,
                    ROUND(AVG(team_money), 2) AS avg_money,
                    ROUND(AVG(team_avail), 2) AS avg_avail
                FROM classified
                GROUP BY matchup_ctx
                ORDER BY grp DESC, n DESC, label ASC
                """,
                [
                    *params,
                    tid,
                    tid,
                    tid,
                    eco_max,
                    full_min,
                    full_min,
                    eco_max,
                    eco_max,
                    full_min,
                    adv_delta,
                    adv_delta,
                ],
            )
            tot_r = int((counts_row[0] if counts_row else {}).get("total_rounds") or 0)
            obs_r = int((counts_row[0] if counts_row else {}).get("econ_rounds") or 0)
            tiers: list[EconomyTierSummary] = []
            ctxs: list[EconomyTierSummary] = []
            for r in tier_rows:
                n_r = int(r["n"])
                w_r = int(r["wins"])
                item = EconomyTierSummary(
                    category=str(r["label"]),
                    rounds_count=n_r,
                    wins=w_r,
                    win_rate=_safe_rate(w_r, n_r),
                    wilson_95_interval=wilson_interval(w_r, n_r),
                    mean_loadout_value=float(r["avg_loadout"])
                    if r["avg_loadout"] is not None
                    else None,
                    mean_remaining_money=float(r["avg_money"])
                    if r["avg_money"] is not None
                    else None,
                    mean_available_before=float(r["avg_avail"])
                    if r["avg_avail"] is not None
                    else None,
                )
                if r["grp"] == "TIER":
                    tiers.append(item)
                else:
                    ctxs.append(item)

            return CorpusEconomyAnalysis(
                source_label=source_label,
                dataset_commit_sha=commit_sha,
                effective_filters=filters,
                thresholds=self.economy_cfg,
                total_scoped_rounds=tot_r,
                observed_economy_rounds=obs_r,
                missing_economy_rounds=max(0, tot_r - obs_r),
                economy_coverage_fraction=_safe_rate(obs_r, tot_r),
                tiers=tuple(tiers),
                matchup_contexts=tuple(ctxs),
                limitations=(
                    "Observed `loadoutValue` (`credits_spent` col) and remaining `money` "
                    "(`credits_after` col) come from end-of-freezetime snapshots, not buy logs.",
                    f"Buy tiers are configurable derived conventions (ECO < {eco_max}, "
                    f"FULL_BUY >= {full_min}, advantage delta >= {adv_delta}).",
                ),
            )

        res, _ = self._repo.cached_query(
            "economy_analysis",
            spec,
            _compute,
            extra_key=f"{eco_max}:{full_min}:{adv_delta}",
        )
        assert isinstance(res, CorpusEconomyAnalysis)
        return res

    def post_plant_and_phase_analysis(
        self, filters: TacticalFilters
    ) -> CorpusPostPlantAndPhaseAnalysis:
        """Compute verified plant conversions, post-plant defence outcomes, and phase timing."""
        if not filters.team_id:
            raise DataValidationError("team_id is required for post-plant and phase analysis")
        spec = _spec_from_filters(filters)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        tid = filters.team_id
        early_s = float(self.phase_cfg.early_max_seconds)
        mid_s = float(self.phase_cfg.mid_max_seconds)

        def _compute() -> CorpusPostPlantAndPhaseAnalysis:
            ctes, params = self._repo.build_scope_ctes(
                spec,
                econ_eco_max=self.economy_cfg.eco_max_loadout,
                econ_full_min=self.economy_cfg.full_buy_min_loadout,
            )
            rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                plants_per_round AS (
                    SELECT
                        ce.round_id,
                        MIN(ce.occurred_at) AS first_plant_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.event_type = 'SPIKE_PLANT'
                    GROUP BY ce.round_id
                ),
                first_kills_t AS (
                    SELECT
                        ce.round_id,
                        MIN(ce.occurred_at) AS fk_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.event_type = 'KILL'
                    GROUP BY ce.round_id
                ),
                round_side AS (
                    SELECT
                        sr.round_id,
                        sr.started_at,
                        sr.ended_at,
                        sr.end_condition,
                        (sr.winner_team_id = ?) AS team_won,
                        UPPER(CASE WHEN sr.team1_id = ? THEN sr.team1_side ELSE sr.team2_side END)
                            AS team_side,
                        pr.first_plant_at,
                        fk.fk_at
                    FROM scoped_rounds sr
                    LEFT JOIN plants_per_round pr ON pr.round_id = sr.round_id
                    LEFT JOIN first_kills_t fk ON fk.round_id = sr.round_id
                )
                SELECT
                    COUNT(CASE WHEN team_side = 'ATTACK' THEN 1 END) AS atk_rounds,
                    COUNT(CASE WHEN team_side = 'ATTACK' AND first_plant_at IS NOT NULL THEN 1 END)
                        AS atk_planted,
                    COUNT(CASE WHEN team_side = 'ATTACK' AND first_plant_at IS NOT NULL
                        AND team_won THEN 1 END) AS atk_pp_wins,
                    COUNT(CASE WHEN team_side = 'DEFENCE' THEN 1 END) AS def_rounds,
                    COUNT(CASE WHEN team_side = 'DEFENCE' AND first_plant_at IS NOT NULL THEN 1 END)
                        AS def_opp_planted,
                    COUNT(CASE WHEN team_side = 'DEFENCE' AND first_plant_at IS NOT NULL
                        AND team_won THEN 1 END) AS def_pp_wins,
                    COUNT(CASE WHEN team_side = 'DEFENCE' AND first_plant_at IS NOT NULL
                        AND team_won AND end_condition = 'SPIKE_DEFUSE' THEN 1 END)
                        AS def_pp_defuses,
                    COUNT(CASE WHEN team_side = 'DEFENCE' AND first_plant_at IS NOT NULL
                        AND team_won AND end_condition != 'SPIKE_DEFUSE' THEN 1 END)
                        AS def_pp_elims,
                    ROUND(AVG(CASE WHEN first_plant_at IS NOT NULL
                        AND EXTRACT(EPOCH FROM (first_plant_at - started_at)) BETWEEN 0 AND 240
                        THEN EXTRACT(EPOCH FROM (first_plant_at - started_at)) END), 2)
                        AS mean_time_to_plant,
                    ROUND(AVG(CASE WHEN first_plant_at IS NOT NULL
                        AND EXTRACT(EPOCH FROM (ended_at - first_plant_at)) BETWEEN 0 AND 240
                        THEN EXTRACT(EPOCH FROM (ended_at - first_plant_at)) END), 2)
                        AS mean_pp_duration,
                    ROUND(AVG(CASE WHEN fk_at IS NOT NULL
                        AND EXTRACT(EPOCH FROM (fk_at - started_at)) BETWEEN 0 AND 240
                        THEN EXTRACT(EPOCH FROM (fk_at - started_at)) END), 2)
                        AS mean_ttfk
                FROM round_side
                """,
                [*params, tid, tid],
            )
            phase_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    CASE
                        WHEN EXTRACT(EPOCH FROM (ce.occurred_at - sr.started_at)) <= ? THEN 'EARLY'
                        WHEN EXTRACT(EPOCH FROM (ce.occurred_at - sr.started_at)) <= ? THEN 'MID'
                        ELSE 'LATE'
                    END AS phase_bucket,
                    COUNT(*) AS kills
                FROM combat_events ce
                INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                WHERE ce.event_type = 'KILL'
                  AND EXTRACT(EPOCH FROM (ce.occurred_at - sr.started_at)) >= 0
                GROUP BY 1
                ORDER BY 1
                """,
                [*params, early_s, mid_s],
            )
            r = rows[0] if rows else {}
            atk_r = int(r.get("atk_rounds") or 0)
            atk_p = int(r.get("atk_planted") or 0)
            atk_ppw = int(r.get("atk_pp_wins") or 0)
            def_r = int(r.get("def_rounds") or 0)
            def_op = int(r.get("def_opp_planted") or 0)
            def_ppw = int(r.get("def_pp_wins") or 0)
            kills_by_phase = {str(item["phase_bucket"]): int(item["kills"]) for item in phase_rows}

            return CorpusPostPlantAndPhaseAnalysis(
                source_label=source_label,
                dataset_commit_sha=commit_sha,
                effective_filters=filters,
                thresholds=self.phase_cfg,
                attack_rounds=atk_r,
                attack_planted_rounds=atk_p,
                attack_plant_rate=_safe_rate(atk_p, atk_r),
                attack_post_plant_wins=atk_ppw,
                attack_post_plant_win_rate=_safe_rate(atk_ppw, atk_p),
                defence_rounds=def_r,
                defence_opponent_planted_rounds=def_op,
                defence_post_plant_wins=def_ppw,
                defence_post_plant_defuses=int(r.get("def_pp_defuses") or 0),
                defence_post_plant_eliminations=int(r.get("def_pp_elims") or 0),
                defence_post_plant_win_rate=_safe_rate(def_ppw, def_op),
                mean_time_to_plant_seconds=(
                    float(r["mean_time_to_plant"])
                    if r.get("mean_time_to_plant") is not None
                    else None
                ),
                mean_post_plant_duration_seconds=(
                    float(r["mean_pp_duration"]) if r.get("mean_pp_duration") is not None else None
                ),
                mean_time_to_first_kill_seconds=(
                    float(r["mean_ttfk"]) if r.get("mean_ttfk") is not None else None
                ),
                combat_kills_by_phase=kills_by_phase,
                limitations=(
                    "Post-plant defence wins are broken into `SPIKE_DEFUSE` and post-plant "
                    "eliminations without claiming unverified retake attempt semantics.",
                    f"Round phases EARLY (<= {early_s}s), MID ({early_s}..{mid_s}s), "
                    f"LATE (> {mid_s}s) are analytical timing conventions relative to started_at.",
                    "A/B/C bombsite preference remains unavailable without verified site labels.",
                ),
            )

        res, _ = self._repo.cached_query(
            "post_plant_and_phases",
            spec,
            _compute,
            extra_key=f"{early_s}:{mid_s}",
        )
        assert isinstance(res, CorpusPostPlantAndPhaseAnalysis)
        return res

    def spatial_density(
        self,
        filters: TacticalFilters,
        *,
        layer: Literal["cast_origin", "weapon_possession"] = "cast_origin",
        grid_size: int = 16,
        ability_id: str | None = None,
        weapon_id: str | None = None,
        exclude_1hz: bool = False,
    ) -> CorpusSpatialDensity:
        """Compute coordinate-space density grid on a single verified map without landing claims."""
        if not filters.map_id:
            raise DataValidationError(
                "map_id is required for spatial density so incompatible map coordinate systems "
                "are never mixed"
            )
        if not 4 <= grid_size <= 64:
            raise DataValidationError("grid_size must be between 4 and 64")
        spec = _spec_from_filters(filters)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")
        clean_ab = _validate_identifier(ability_id, field_name="ability_id") if ability_id else None
        clean_wp = _validate_identifier(weapon_id, field_name="weapon_id") if weapon_id else None

        def _compute() -> CorpusSpatialDensity:
            ctes, params = self._repo.build_scope_ctes(
                spec,
                econ_eco_max=self.economy_cfg.eco_max_loadout,
                econ_full_min=self.economy_cfg.full_buy_min_loadout,
            )
            bounds_rows = self._repo.fetch_duckdb(
                """
                SELECT
                    MIN(ac.pos_x) AS min_x,
                    MAX(ac.pos_x) AS max_x,
                    MIN(ac.pos_y) AS min_y,
                    MAX(ac.pos_y) AS max_y
                FROM ability_casts ac
                INNER JOIN games g ON g.game_id = ac.game_id
                WHERE g.map_id = ?
                  AND ac.within_map_bounds = TRUE
                  AND ac.pos_x IS NOT NULL
                  AND ac.pos_y IS NOT NULL
                """,
                (filters.map_id,),
            )
            b_row = bounds_rows[0] if bounds_rows else {}
            if b_row.get("min_x") is None or b_row.get("max_x") is None:
                raise DataValidationError(
                    f"No verified in-bounds map coordinates available for map_id={filters.map_id}"
                )
            bounds = MapCoordinateBounds(
                map_id=filters.map_id or "",
                min_x=float(b_row["min_x"]),
                max_x=float(b_row["max_x"]),
                min_y=float(b_row["min_y"]),
                max_y=float(b_row["max_y"]),
            )
            if layer == "cast_origin":
                extra_conds = ["1 = 1"]
                extra_params: list[Any] = []
                if filters.team_id is not None:
                    extra_conds.append("ac.team_id = ?")
                    extra_params.append(filters.team_id)
                if filters.player_id is not None:
                    extra_conds.append("ac.player_id = ?")
                    extra_params.append(filters.player_id)
                if filters.agent_ids:
                    placeholders = ",".join("?" for _ in filters.agent_ids)
                    extra_conds.append(f"ac.agent_id IN ({placeholders})")
                    extra_params.extend(filters.agent_ids)
                if clean_ab is not None:
                    extra_conds.append("ac.ability_id = ?")
                    extra_params.append(clean_ab)
                if exclude_1hz:
                    extra_conds.append("ac.low_rate_1hz = FALSE")
                pts = self._repo.fetch_duckdb(
                    f"""
                    {ctes}
                    SELECT
                        ac.pos_x,
                        ac.pos_y,
                        ac.within_map_bounds,
                        ac.low_rate_1hz,
                        ac.in_grid
                    FROM ability_casts ac
                    INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                    WHERE {" AND ".join(extra_conds)}
                    """,
                    [*params, *extra_params],
                )
            else:
                extra_conds = ["wo.kind = 'POSSESSION'"]
                extra_params = []
                if filters.team_id is not None:
                    extra_conds.append("wo.team_id = ?")
                    extra_params.append(filters.team_id)
                if filters.player_id is not None:
                    extra_conds.append("wo.player_id = ?")
                    extra_params.append(filters.player_id)
                if clean_wp is not None:
                    extra_conds.append("wo.weapon_id = ?")
                    extra_params.append(clean_wp)
                pts = self._repo.fetch_duckdb(
                    f"""
                    {ctes}
                    SELECT
                        wo.pos_x,
                        wo.pos_y,
                        TRUE AS within_map_bounds,
                        FALSE AS low_rate_1hz,
                        TRUE AS in_grid
                    FROM weapon_observations wo
                    INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                    WHERE {" AND ".join(extra_conds)}
                    """,
                    [*params, *extra_params],
                )

            total_obs = len(pts)
            in_bounds = 0
            oob_excluded = 0
            low_rate_cnt = 0
            supp_only_cnt = 0
            bin_counts: dict[tuple[int, int], int] = defaultdict(int)
            span_x = max(1.0, bounds.max_x - bounds.min_x)
            span_y = max(1.0, bounds.max_y - bounds.min_y)

            for p in pts:
                if bool(p.get("low_rate_1hz")):
                    low_rate_cnt += 1
                if not bool(p.get("in_grid", True)):
                    supp_only_cnt += 1
                px = p.get("pos_x")
                py = p.get("pos_y")
                if px is None or py is None or not bool(p.get("within_map_bounds", True)):
                    oob_excluded += 1
                    continue
                fx, fy = float(px), float(py)
                if not bounds.contains_2d(fx, fy):
                    oob_excluded += 1
                    continue
                in_bounds += 1
                bx = min(
                    grid_size - 1,
                    max(0, int(math.floor(((fx - bounds.min_x) / span_x) * grid_size))),
                )
                by = min(
                    grid_size - 1,
                    max(0, int(math.floor(((fy - bounds.min_y) / span_y) * grid_size))),
                )
                bin_counts[(bx, by)] += 1

            max_c = max(bin_counts.values(), default=1)
            step_x = span_x / grid_size
            step_y = span_y / grid_size
            cells = tuple(
                SpatialGridCell(
                    bin_x=bx,
                    bin_y=by,
                    x_min_cm=round(bounds.min_x + bx * step_x, 1),
                    x_max_cm=round(bounds.min_x + (bx + 1) * step_x, 1),
                    y_min_cm=round(bounds.min_y + by * step_y, 1),
                    y_max_cm=round(bounds.min_y + (by + 1) * step_y, 1),
                    count=cnt,
                    normalized_density=round(cnt / max_c, 6),
                )
                for (bx, by), cnt in sorted(
                    bin_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
                )
            )
            return CorpusSpatialDensity(
                source_label=source_label,
                dataset_commit_sha=commit_sha,
                layer=layer,
                map_id=filters.map_id or "",
                grid_size=grid_size,
                total_observations=total_obs,
                in_bounds_observations=in_bounds,
                out_of_bounds_excluded=oob_excluded,
                low_rate_1hz_count=low_rate_cnt,
                supplement_only_count=supp_only_cnt,
                bounds_cm={
                    "min_x": bounds.min_x,
                    "max_x": bounds.max_x,
                    "min_y": bounds.min_y,
                    "max_y": bounds.max_y,
                },
                cells=cells,
                unavailable_layers={
                    "combat_kill_positions": (
                        "0 kill-coordinate rows populated in analytical Parquet projection."
                    ),
                    "utility_landing_positions": (
                        "Confirmed projectile landing locations do not exist in STL supplement."
                    ),
                    "continuous_player_trajectories": (
                        "Continuous full-round movement paths do not exist in STL dataset."
                    ),
                },
                limitations=(
                    "Utility `cast_origin` reflects caster position at activation, NOT confirmed "
                    "ability landing positions.",
                    "`weapon_possession` positions reflect freeze-time-end snapshots, not "
                    "continuous combat.",
                    "Coordinate-space grids use GRID cm coordinates without map image assets.",
                ),
            )

        res, _ = self._repo.cached_query(
            "spatial_density",
            spec,
            _compute,
            extra_key=f"{layer}:{grid_size}:{clean_ab}:{clean_wp}:{exclude_1hz}",
        )
        assert isinstance(res, CorpusSpatialDensity)
        return res

    def compare_teams(
        self,
        team_a_id: str,
        team_b_id: str,
        *,
        filters: TacticalFilters | None = None,
    ) -> CorpusTeamComparison:
        """Compare two teams using matched base filters with explicit coverage warnings."""
        if team_a_id == team_b_id:
            raise DataValidationError("team comparison requires two distinct team identifiers")
        base = filters or TacticalFilters()
        prof_a = self.team_profile(base.model_copy(update={"team_id": team_a_id}))
        prof_b = self.team_profile(base.model_copy(update={"team_id": team_b_id}))
        warnings: list[str] = []
        if abs(prof_a.series_played - prof_b.series_played) >= 5:
            warnings.append(
                f"Sample size mismatch: {prof_a.team_name}={prof_a.series_played} series vs "
                f"{prof_b.team_name}={prof_b.series_played} series."
            )
        if set(prof_a.patches) != set(prof_b.patches):
            warnings.append(
                "Teams span different VALORANT patch sets; verify meta differences before acting."
            )
        if set(prof_a.tournaments) != set(prof_b.tournaments):
            warnings.append("Teams competed across partially different tournament stages.")

        return CorpusTeamComparison(
            source_label=prof_a.source_label,
            dataset_commit_sha=prof_a.dataset_commit_sha,
            effective_filters=base,
            team_a=prof_a,
            team_b=prof_b,
            comparable=prof_a.games_played > 0 and prof_b.games_played > 0,
            coverage_warnings=tuple(warnings),
            limitations=(
                "Descriptive comparison under identical filters; does not adjust for opponent "
                "strength unless opponent filters match.",
            ),
        )

    def round_timeline(
        self,
        *,
        series_id: str,
        game_id: str,
        round_id: str,
    ) -> RoundTimeline:
        """Reconstruct deterministic chronological timeline for one STL round."""
        sid = _validate_identifier(series_id, field_name="series_id")
        gid = _validate_identifier(game_id, field_name="game_id")
        rid = _validate_identifier(round_id, field_name="round_id")
        snap = self._repo.snapshot_info()
        source_label = _source_label_from_snap(snap)
        commit_sha = str(snap.get("dataset_commit_sha") or "unknown")

        round_rows = self._repo.fetch_duckdb(
            """
            SELECT round_id, series_id, game_id, round_number, winner_team_id,
                   CAST(started_at AS VARCHAR) AS started_at,
                   CAST(ended_at AS VARCHAR) AS ended_at
            FROM rounds
            WHERE round_id = ? AND series_id = ? AND game_id = ?
            LIMIT 1
            """,
            (rid, sid, gid),
        )
        if not round_rows:
            raise DataValidationError(
                f"Unknown or mismatched round relationship: {sid} / {gid} / {rid}"
            )
        rrow = round_rows[0]
        events = self._repo.fetch_duckdb(
            """
            SELECT combat_event_id, sequence, event_type,
                   CAST(occurred_at AS VARCHAR) AS occurred_at,
                   actor_player_id, target_player_id
            FROM combat_events
            WHERE round_id = ?
            ORDER BY occurred_at ASC, sequence ASC, combat_event_id ASC
            """,
            (rid,),
        )
        started_at = datetime.fromisoformat(str(rrow["started_at"]).replace("Z", "+00:00"))
        ended_at = datetime.fromisoformat(str(rrow["ended_at"]).replace("Z", "+00:00"))
        if started_at.tzinfo is None:
            started_at = started_at.replace(tzinfo=UTC)
        if ended_at.tzinfo is None:
            ended_at = ended_at.replace(tzinfo=UTC)

        timeline: list[TimelineEvent] = [
            TimelineEvent(
                kind="ROUND_START",
                occurred_at=started_at,
                relative_seconds=0.0,
                sequence=0,
            )
        ]
        ev_ids: list[str] = []
        for ev in events:
            occ = datetime.fromisoformat(str(ev["occurred_at"]).replace("Z", "+00:00"))
            if occ.tzinfo is None:
                occ = occ.replace(tzinfo=UTC)
            ev_ids.append(str(ev["combat_event_id"]))
            timeline.append(
                TimelineEvent(
                    event_id=str(ev["combat_event_id"]),
                    kind="COMBAT_EVENT",
                    occurred_at=occ,
                    relative_seconds=round((occ - started_at).total_seconds(), 3),
                    sequence=int(ev["sequence"]),
                    actor_player_id=ev.get("actor_player_id"),
                    target_player_id=ev.get("target_player_id"),
                    event_type=str(ev["event_type"]),
                )
            )
        timeline.append(
            TimelineEvent(
                kind="ROUND_END",
                occurred_at=ended_at,
                relative_seconds=round((ended_at - started_at).total_seconds(), 3),
                sequence=max((int(ev["sequence"]) for ev in events), default=0) + 1,
            )
        )
        return RoundTimeline(
            source_label=source_label,
            dataset_id=commit_sha,
            series_id=sid,
            match_id=gid,
            round_id=rid,
            round_number=int(rrow["round_number"]),
            winner_team_id=str(rrow["winner_team_id"]),
            events=tuple(timeline),
            evidence=TacticalEvidence(
                source_label=source_label,
                dataset_id=commit_sha,
                series_ids=(sid,),
                match_ids=(gid,),
                round_ids=(rid,),
                event_ids=tuple(ev_ids[:200]),
                truncated=len(ev_ids) > 200,
            ),
            limitations=(
                "Discrete recorded combat events and round boundaries only; not continuous replay.",
            ),
        )
