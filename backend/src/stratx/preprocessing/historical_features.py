"""Point-in-time historical feature engineering strictly guarded against temporal leakage."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import duckdb

from stratx.storage.analytical.connection import AnalyticalStorePaths, open_duckdb_connection

FEATURE_SCHEMA_VERSION = "4.2.0"
ATTRIBUTION_VERSION = "4.1.0"

_INITIAL_ELO = 1500.0
_ELO_K = 32.0
_ECO_MAX_LOADOUT = 7_500
_FULL_BUY_MIN_LOADOUT = 20_000
_ADVANTAGE_DELTA = 6_000
_TRADE_WINDOW_SECONDS = 5.0


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _ts_epoch(dt: datetime | None) -> float | None:
    if dt is None:
        return None
    return float(_ensure_utc(dt).timestamp())


def _safe_rate(num: float, den: float) -> float | None:
    return round(num / den, 6) if den > 0 else None


def _classify_buy_tier(loadout_value: int | None, *, is_pistol: bool) -> str | None:
    if loadout_value is None:
        return None
    if is_pistol:
        return "PISTOL"
    if loadout_value < _ECO_MAX_LOADOUT:
        return "ECO"
    if loadout_value < _FULL_BUY_MIN_LOADOUT:
        return "FORCE_HALF"
    return "FULL_BUY"


def _classify_economy_matchup(
    t1_tier: str | None,
    t2_tier: str | None,
    t1_loadout: int | None,
    t2_loadout: int | None,
    *,
    is_pistol: bool,
) -> tuple[str | None, bool, bool]:
    if t1_tier is None or t2_tier is None or t1_loadout is None or t2_loadout is None:
        return (None, False, False)
    if is_pistol:
        return ("PISTOL", False, False)
    if t1_tier == "FULL_BUY" and t2_tier == "ECO":
        return ("ANTI_ECO_T1", True, False)
    if t2_tier == "FULL_BUY" and t1_tier == "ECO":
        return ("ANTI_ECO_T2", False, True)
    delta = t1_loadout - t2_loadout
    if delta >= _ADVANTAGE_DELTA:
        return ("LOADOUT_ADVANTAGE_T1", False, False)
    if delta <= -_ADVANTAGE_DELTA:
        return ("LOADOUT_ADVANTAGE_T2", False, False)
    return ("LOADOUT_EVEN", False, False)


@dataclass
class _TeamHistoryState:
    completed_series: list[dict[str, Any]] = field(default_factory=list)
    completed_end_epochs: list[float] = field(default_factory=list)
    last_series_end_epoch: float | None = None
    last_roster: set[str] | None = None
    prev_roster: set[str] | None = None
    elo: float = _INITIAL_ELO
    map_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    map_atk_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    map_def_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    h2h_map_stats: dict[tuple[str, str], list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    tournament_stats: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    patch_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    comp_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    h2h_stats: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    econ_tier_stats: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    utility_games: int = 0
    utility_casts_total: int = 0
    utility_rounds_total: int = 0
    utility_low_rate_total: int = 0
    operator_games: int = 0
    operator_rounds_total: int = 0
    operator_confirmed_kills: int = 0
    operator_confirmed_damage: float = 0.0
    operator_possessions: int = 0
    pistol_played: int = 0
    pistol_won: int = 0
    overtime_played: int = 0
    overtime_won: int = 0
    fk_rounds: int = 0
    fk_won: int = 0
    fd_rounds: int = 0
    fd_won: int = 0
    post_plant_rounds: int = 0
    post_plant_won: int = 0
    deaths_total: int = 0
    traded_deaths: int = 0
    econ_rounds: int = 0
    econ_loadout_sum: int = 0
    full_buy_rounds: int = 0
    full_buy_won: int = 0
    warning_series_count: int = 0
    unknown_weapon_kills: int = 0
    confirmed_weapon_kills: int = 0


@dataclass
class _PlayerHistoryState:
    games: list[dict[str, Any]] = field(default_factory=list)
    last_known_team_id: str | None = None


def _rolling_win_rate(records: list[dict[str, Any]], window: int | None = None) -> float | None:
    subset = records[-window:] if window is not None else records
    if not subset:
        return None
    wins = sum(1 for item in subset if item["won"])
    return round(wins / len(subset), 6)


def _jaccard(a: set[str] | None, b: set[str] | None) -> float | None:
    if not a or not b:
        return None
    union = a | b
    return round(len(a & b) / len(union), 6) if union else None


def _compute_team_snapshot(
    state: _TeamHistoryState,
    *,
    opponent_id: str,
    tournament_id: str,
    target_start_epoch: float,
) -> dict[str, Any]:
    prior_count = len(state.completed_series)
    has_history = prior_count > 0
    rounds_played = sum(item["rounds_played"] for item in state.completed_series)
    rounds_won = sum(item["rounds_won"] for item in state.completed_series)
    atk_played = sum(item["atk_played"] for item in state.completed_series)
    atk_won = sum(item["atk_won"] for item in state.completed_series)
    def_played = sum(item["def_played"] for item in state.completed_series)
    def_won = sum(item["def_won"] for item in state.completed_series)
    games_played = sum(item["games_played"] for item in state.completed_series)
    games_won = sum(item["games_won"] for item in state.completed_series)
    round_diff_sum = sum(item["round_diff"] for item in state.completed_series)
    map_diff_sum = sum(item["map_diff"] for item in state.completed_series)
    opp_elos = [item["opponent_elo_before"] for item in state.completed_series]
    h2h_w, h2h_n = state.h2h_stats[opponent_id]
    tourn_w, tourn_n = state.tournament_stats[tournament_id]

    rest_hours: float | None = None
    if state.last_series_end_epoch is not None:
        rest_hours = round(max(0.0, (target_start_epoch - state.last_series_end_epoch) / 3600.0), 3)

    cutoff_30d = target_start_epoch - 30.0 * 86400.0
    series_last30d = sum(1 for e in state.completed_end_epochs if e >= cutoff_30d)
    total_wep_kills = state.confirmed_weapon_kills + state.unknown_weapon_kills

    return {
        "prior_series_count": prior_count,
        "has_history": has_history,
        "elo_before": round(state.elo, 3),
        "hist_series_win_rate": _rolling_win_rate(state.completed_series),
        "last5_series_win_rate": _rolling_win_rate(state.completed_series, 5),
        "last10_series_win_rate": _rolling_win_rate(state.completed_series, 10),
        "last20_series_win_rate": _rolling_win_rate(state.completed_series, 20),
        "hist_map_win_rate": _safe_rate(games_won, games_played),
        "hist_round_win_rate": _safe_rate(rounds_won, rounds_played),
        "hist_attack_round_win_rate": _safe_rate(atk_won, atk_played),
        "hist_defense_round_win_rate": _safe_rate(def_won, def_played),
        "hist_round_diff_per_game": _safe_rate(round_diff_sum, games_played),
        "hist_map_diff_per_series": _safe_rate(map_diff_sum, prior_count),
        "opponent_strength_avg_elo": (
            round(sum(opp_elos) / len(opp_elos), 3) if opp_elos else None
        ),
        "h2h_prior_series": h2h_n,
        "h2h_win_rate": _safe_rate(h2h_w, h2h_n),
        "tournament_prior_series": tourn_n,
        "tournament_win_rate": _safe_rate(tourn_w, tourn_n),
        "rest_hours": rest_hours,
        "series_last30d_count": series_last30d,
        "hist_roster_stability": _jaccard(state.last_roster, state.prev_roster),
        "hist_pistol_win_rate": _safe_rate(state.pistol_won, state.pistol_played),
        "hist_overtime_win_rate": _safe_rate(state.overtime_won, state.overtime_played),
        "hist_fk_conversion_rate": _safe_rate(state.fk_won, state.fk_rounds),
        "hist_fd_recovery_rate": _safe_rate(state.fd_won, state.fd_rounds),
        "hist_post_plant_win_rate": _safe_rate(state.post_plant_won, state.post_plant_rounds),
        "hist_traded_death_rate": _safe_rate(state.traded_deaths, state.deaths_total),
        "hist_avg_loadout": _safe_rate(state.econ_loadout_sum, state.econ_rounds),
        "hist_full_buy_win_rate": _safe_rate(state.full_buy_won, state.full_buy_rounds),
        "hist_casts_per_round": _safe_rate(state.utility_casts_total, state.utility_rounds_total),
        "hist_low_rate_1hz_frac": _safe_rate(
            state.utility_low_rate_total, state.utility_casts_total
        ),
        "hist_op_kills_per_round": _safe_rate(
            state.operator_confirmed_kills, state.operator_rounds_total
        ),
        "hist_op_poss_per_game": _safe_rate(state.operator_possessions, state.operator_games),
        "hist_warning_frac": _safe_rate(state.warning_series_count, prior_count),
        "hist_unknown_weapon_frac": _safe_rate(state.unknown_weapon_kills, total_wep_kills),
    }


def _compute_player_agg_for_team(
    player_ids: list[str],
    player_states: dict[str, _PlayerHistoryState],
    *,
    current_team_id: str,
) -> dict[str, Any]:
    if not player_ids:
        return {
            "roster_size": 0,
            "players_with_history_fraction": 0.0,
            "player_hist_games_avg": None,
            "player_hist_kd_avg": None,
            "player_recent5_kd_avg": None,
            "player_hist_dpr_avg": None,
            "player_hist_opening_kill_rate_avg": None,
            "player_hist_casts_per_round_avg": None,
            "player_hist_op_kills_per_round_avg": None,
            "roster_changed_players": 0,
        }

    with_history = 0
    games_counts: list[float] = []
    kd_vals: list[float] = []
    recent5_kd_vals: list[float] = []
    dpr_vals: list[float] = []
    opening_vals: list[float] = []
    cast_vals: list[float] = []
    op_vals: list[float] = []
    changed_players = 0

    for pid in player_ids:
        pstate = player_states[pid]
        if pstate.last_known_team_id is not None and pstate.last_known_team_id != current_team_id:
            changed_players += 1
        if not pstate.games:
            continue
        with_history += 1
        games_counts.append(float(len(pstate.games)))
        tot_k = sum(g["kills"] for g in pstate.games)
        tot_d = sum(g["deaths"] for g in pstate.games)
        tot_dmg = sum(g["damage"] for g in pstate.games)
        tot_rnd = sum(g["rounds"] for g in pstate.games)
        tot_open = sum(g["opening_kills"] for g in pstate.games)
        tot_casts = sum(g["casts"] for g in pstate.games)
        tot_op_kills = sum(g["op_kills"] for g in pstate.games)
        if tot_d > 0:
            kd_vals.append(tot_k / tot_d)
        r5 = pstate.games[-5:]
        r5_d = sum(g["deaths"] for g in r5)
        if r5_d > 0:
            recent5_kd_vals.append(sum(g["kills"] for g in r5) / r5_d)
        if tot_rnd > 0:
            dpr_vals.append(tot_dmg / tot_rnd)
            opening_vals.append(tot_open / tot_rnd)
            cast_vals.append(tot_casts / tot_rnd)
            op_vals.append(tot_op_kills / tot_rnd)

    def _mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 6) if values else None

    return {
        "roster_size": len(player_ids),
        "players_with_history_fraction": round(with_history / len(player_ids), 4),
        "player_hist_games_avg": _mean(games_counts),
        "player_hist_kd_avg": _mean(kd_vals),
        "player_recent5_kd_avg": _mean(recent5_kd_vals),
        "player_hist_dpr_avg": _mean(dpr_vals),
        "player_hist_opening_kill_rate_avg": _mean(opening_vals),
        "player_hist_casts_per_round_avg": _mean(cast_vals),
        "player_hist_op_kills_per_round_avg": _mean(op_vals),
        "roster_changed_players": changed_players,
    }


def _expected_score(elo_a: float, elo_b: float) -> float:
    return float(1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0)))


def _fetch_dicts(conn: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = conn.execute(sql)
    cols = [desc[0] for desc in cur.description or ()]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def build_point_in_time_feature_tables(
    paths: AnalyticalStorePaths,
    *,
    dataset_commit_sha: str,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Build leakage-guarded feature contexts chronologically from eligible Parquet views."""
    with open_duckdb_connection(
        paths,
        read_only=True,
        memory_limit_mb=memory_limit_mb,
        threads=threads,
    ) as conn:
        series_rows = _fetch_dicts(
            conn,
            """
            SELECT
                s.series_id,
                s.tournament_id,
                s.team1_id,
                s.team2_id,
                s.best_of,
                CAST(s.scheduled_start AS TIMESTAMP) AS scheduled_start,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS TIMESTAMP) AS effective_start,
                CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS TIMESTAMP)
                    AS effective_end,
                s.completed,
                s.winner_team_id,
                s.source_label,
                s.season,
                q.overall_status AS quality_status,
                COALESCE(q.unknown_weapon_kills, 0) AS unknown_weapon_kills
            FROM series s
            INNER JOIN quality_reports q ON q.series_id = s.series_id
            WHERE s.session_valid = TRUE
              AND q.eligible_for_analytics = TRUE
              AND s.completed = TRUE
              AND s.winner_team_id IS NOT NULL
            ORDER BY COALESCE(s.starts_at, s.scheduled_start) ASC, s.series_id ASC
            """,
        )
        games_rows = _fetch_dicts(
            conn,
            """
            SELECT
                g.game_id,
                g.series_id,
                g.tournament_id,
                g.map_id,
                g.game_order,
                g.patch,
                g.team1_id,
                g.team2_id,
                CAST(g.starts_at AS TIMESTAMP) AS starts_at,
                CAST(g.ends_at AS TIMESTAMP) AS ends_at,
                g.completed,
                g.winner_team_id,
                COALESCE(g.team1_score, 0) AS team1_score,
                COALESCE(g.team2_score, 0) AS team2_score,
                g.season
            FROM games g
            WHERE g.session_valid = TRUE
            ORDER BY g.series_id ASC, g.game_order ASC, g.game_id ASC
            """,
        )
        team_round_rows = _fetch_dicts(
            conn,
            """
            SELECT
                series_id,
                game_id,
                round_id,
                round_number,
                team_id,
                opponent_team_id,
                side,
                won,
                end_condition,
                is_pistol,
                CAST(started_at AS TIMESTAMP) AS started_at,
                CAST(ended_at AS TIMESTAMP) AS ended_at,
                season
            FROM team_round_performance
            WHERE session_valid = TRUE
            ORDER BY series_id ASC, game_id ASC, round_number ASC, team_id ASC
            """,
        )
        perf_rows = _fetch_dicts(
            conn,
            """
            SELECT
                series_id,
                game_id,
                player_id,
                team_id,
                agent_id,
                rounds_played,
                COALESCE(kills, 0) AS kills,
                COALESCE(deaths, 0) AS deaths,
                COALESCE(assists, 0) AS assists,
                COALESCE(damage, 0.0) AS damage
            FROM player_performances
            WHERE session_valid = TRUE
            """,
        )
        econ_rows = _fetch_dicts(
            conn,
            """
            SELECT
                round_id,
                team_id,
                credits_spent,
                credits_after
            FROM economy_events
            WHERE session_valid = TRUE
            """,
        )
        combat_kill_rows = _fetch_dicts(
            conn,
            """
            SELECT
                ce.series_id,
                ce.game_id,
                ce.round_id,
                ce.sequence,
                CAST(ce.occurred_at AS TIMESTAMP) AS occurred_at,
                ce.actor_player_id,
                ce.target_player_id,
                pa.team_id AS actor_team_id,
                pt.team_id AS target_team_id
            FROM combat_events ce
            LEFT JOIN player_performances pa
              ON pa.game_id = ce.game_id AND pa.player_id = ce.actor_player_id
            LEFT JOIN player_performances pt
              ON pt.game_id = ce.game_id AND pt.player_id = ce.target_player_id
            WHERE ce.session_valid = TRUE
              AND ce.event_type = 'KILL'
            ORDER BY ce.round_id ASC, ce.sequence ASC, ce.occurred_at ASC
            """,
        )
        plant_round_rows = _fetch_dicts(
            conn,
            """
            SELECT DISTINCT
                ce.round_id,
                pp.team_id AS planter_team_id
            FROM combat_events ce
            INNER JOIN player_performances pp
              ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
            WHERE ce.session_valid = TRUE
              AND ce.event_type = 'SPIKE_PLANT'
              AND pp.team_id IS NOT NULL
            """,
        )
        casts_per_game_player_rows = _fetch_dicts(
            conn,
            """
            SELECT
                series_id,
                game_id,
                player_id,
                team_id,
                COUNT(*) AS cast_count,
                SUM(CASE WHEN low_rate_1hz THEN 1 ELSE 0 END) AS low_rate_count
            FROM ability_casts
            WHERE session_valid = TRUE
            GROUP BY series_id, game_id, player_id, team_id
            """,
        )
        op_per_game_player_rows = _fetch_dicts(
            conn,
            """
            SELECT
                series_id,
                game_id,
                player_id,
                team_id,
                SUM(CASE WHEN kind = 'KILL' THEN 1 ELSE 0 END) AS op_kills,
                SUM(CASE WHEN kind = 'DAMAGE' THEN COALESCE(damage_amount, 0.0) ELSE 0.0 END)
                    AS op_damage,
                SUM(CASE WHEN kind IN ('POSSESSION', 'PURCHASE', 'EQUIP') THEN 1 ELSE 0 END)
                    AS op_possessions
            FROM weapon_observations
            WHERE session_valid = TRUE AND LOWER(weapon_id) = 'operator'
            GROUP BY series_id, game_id, player_id, team_id
            """,
        )
        confirmed_kill_series_rows = _fetch_dicts(
            conn,
            """
            SELECT
                series_id,
                team_id,
                COUNT(*) AS confirmed_kills
            FROM weapon_observations
            WHERE session_valid = TRUE
              AND kind = 'KILL'
              AND LOWER(COALESCE(weapon_id, 'unknown')) <> 'unknown'
            GROUP BY series_id, team_id
            """,
        )

    games_by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for game in games_rows:
        games_by_series[str(game["series_id"])].append(game)

    team_rounds_by_game_team: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for tr in team_round_rows:
        team_rounds_by_game_team[(str(tr["game_id"]), str(tr["team_id"]))].append(tr)

    perfs_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    perfs_by_series_team: dict[tuple[str, str], set[str]] = defaultdict(set)
    for perf in perf_rows:
        perfs_by_game[str(perf["game_id"])].append(perf)
        if perf["team_id"]:
            perfs_by_series_team[(str(perf["series_id"]), str(perf["team_id"]))].add(
                str(perf["player_id"])
            )

    econ_by_round_team: dict[tuple[str, str], tuple[int | None, int | None]] = {}
    for row in econ_rows:
        rid = str(row["round_id"])
        tid = str(row["team_id"])
        loadout = int(row["credits_spent"]) if row["credits_spent"] is not None else None
        rem_money = int(row["credits_after"]) if row["credits_after"] is not None else None
        econ_by_round_team[(rid, tid)] = (loadout, rem_money)

    kills_by_round: dict[str, list[dict[str, Any]]] = defaultdict(list)
    opening_by_game_player: dict[tuple[str, str], int] = defaultdict(int)
    for k in combat_kill_rows:
        kills_by_round[str(k["round_id"])].append(k)
    for _rid, rk_list in kills_by_round.items():
        first_k = rk_list[0]
        if first_k.get("actor_player_id"):
            opening_by_game_player[(str(first_k["game_id"]), str(first_k["actor_player_id"]))] += 1

    planted_team_by_round: dict[str, str] = {
        str(r["round_id"]): str(r["planter_team_id"]) for r in plant_round_rows
    }

    casts_by_game_player: dict[tuple[str, str], tuple[int, int]] = {
        (str(r["game_id"]), str(r["player_id"])): (int(r["cast_count"]), int(r["low_rate_count"]))
        for r in casts_per_game_player_rows
    }
    op_by_game_player: dict[tuple[str, str], tuple[int, float, int]] = {
        (str(r["game_id"]), str(r["player_id"])): (
            int(r["op_kills"]),
            float(r["op_damage"]),
            int(r["op_possessions"]),
        )
        for r in op_per_game_player_rows
    }
    confirmed_kills_by_series_team: dict[tuple[str, str], int] = {
        (str(r["series_id"]), str(r["team_id"])): int(r["confirmed_kills"])
        for r in confirmed_kill_series_rows
    }

    team_states: dict[str, _TeamHistoryState] = defaultdict(_TeamHistoryState)
    player_states: dict[str, _PlayerHistoryState] = defaultdict(_PlayerHistoryState)
    pending_updates: deque[tuple[float, dict[str, Any]]] = deque()

    series_feature_rows: list[dict[str, Any]] = []
    map_feature_rows: list[dict[str, Any]] = []
    round_feature_rows: list[dict[str, Any]] = []
    freeze_end_feature_rows: list[dict[str, Any]] = []
    utility_feature_rows: list[dict[str, Any]] = []
    operator_feature_rows: list[dict[str, Any]] = []

    def _apply_series_outcome_update(bundle: dict[str, Any]) -> None:
        s_row = bundle["series"]
        sid = str(s_row["series_id"])
        t1 = str(s_row["team1_id"])
        t2 = str(s_row["team2_id"])
        winner = str(s_row["winner_team_id"])
        tourn_id = str(s_row["tournament_id"])
        end_epoch = float(bundle["end_epoch"])
        is_warn = str(s_row.get("quality_status") or "PASS") == "WARNING"
        series_unknown_wep = int(s_row.get("unknown_weapon_kills") or 0)

        st1 = team_states[t1]
        st2 = team_states[t2]
        elo1_before = st1.elo
        elo2_before = st2.elo

        for team_id, opp_id, opp_elo_before in (
            (t1, t2, elo2_before),
            (t2, t1, elo1_before),
        ):
            st = team_states[team_id]
            team_won = winner == team_id
            s_games = bundle["games"]
            games_played = len(s_games)
            games_won = sum(1 for g in s_games if g["winner_team_id"] == team_id)
            rounds_played = 0
            rounds_won = 0
            atk_played = 0
            atk_won = 0
            def_played = 0
            def_won = 0
            round_diff = 0
            if is_warn:
                st.warning_series_count += 1
            st.unknown_weapon_kills += series_unknown_wep // 2
            st.confirmed_weapon_kills += confirmed_kills_by_series_team.get((sid, team_id), 0)

            for g in s_games:
                gid = str(g["game_id"])
                map_name = str(g["map_id"])
                tr_list = team_rounds_by_game_team.get((gid, team_id), [])
                for tr in tr_list:
                    rid = str(tr["round_id"])
                    rounds_played += 1
                    won_r = bool(tr["won"])
                    is_pis = bool(tr["is_pistol"])
                    r_num = int(tr["round_number"])
                    if won_r:
                        rounds_won += 1
                        round_diff += 1
                    else:
                        round_diff -= 1
                    if tr["side"] == "ATTACK":
                        atk_played += 1
                        st.map_atk_stats[map_name][1] += 1
                        if won_r:
                            atk_won += 1
                            st.map_atk_stats[map_name][0] += 1
                    elif tr["side"] == "DEFENCE":
                        def_played += 1
                        st.map_def_stats[map_name][1] += 1
                        if won_r:
                            def_won += 1
                            st.map_def_stats[map_name][0] += 1
                    if is_pis:
                        st.pistol_played += 1
                        if won_r:
                            st.pistol_won += 1
                    if r_num > 24:
                        st.overtime_played += 1
                        if won_r:
                            st.overtime_won += 1
                    if planted_team_by_round.get(rid) == team_id:
                        st.post_plant_rounds += 1
                        if won_r:
                            st.post_plant_won += 1
                    loadout_v, _ = econ_by_round_team.get((rid, team_id), (None, None))
                    if loadout_v is not None:
                        st.econ_rounds += 1
                        st.econ_loadout_sum += loadout_v
                        tier = _classify_buy_tier(loadout_v, is_pistol=is_pis)
                        if tier is not None:
                            st.econ_tier_stats[tier][1] += 1
                            if won_r:
                                st.econ_tier_stats[tier][0] += 1
                        if not is_pis and loadout_v >= _FULL_BUY_MIN_LOADOUT:
                            st.full_buy_rounds += 1
                            if won_r:
                                st.full_buy_won += 1

                    rk_list = kills_by_round.get(rid, [])
                    if rk_list:
                        first_team = rk_list[0].get("actor_team_id")
                        if first_team == team_id:
                            st.fk_rounds += 1
                            if won_r:
                                st.fk_won += 1
                        elif first_team == opp_id:
                            st.fd_rounds += 1
                            if won_r:
                                st.fd_won += 1
                        for k_idx, death_ev in enumerate(rk_list):
                            if death_ev.get("target_team_id") != team_id:
                                continue
                            st.deaths_total += 1
                            killer_id = death_ev.get("actor_player_id")
                            d_ts = death_ev.get("occurred_at")
                            if killer_id and d_ts is not None:
                                for nxt in rk_list[k_idx + 1 :]:
                                    n_ts = nxt.get("occurred_at")
                                    if n_ts is None:
                                        continue
                                    dt_s = (n_ts - d_ts).total_seconds()
                                    if dt_s > _TRADE_WINDOW_SECONDS:
                                        break
                                    if (
                                        nxt.get("actor_team_id") == team_id
                                        and nxt.get("target_player_id") == killer_id
                                        and dt_s >= 0.0
                                    ):
                                        st.traded_deaths += 1
                                        break

                st.map_stats[map_name][1] += 1
                st.h2h_map_stats[(opp_id, map_name)][1] += 1
                if g["winner_team_id"] == team_id:
                    st.map_stats[map_name][0] += 1
                    st.h2h_map_stats[(opp_id, map_name)][0] += 1
                patch = str(g["patch"] or "")
                if patch:
                    st.patch_stats[patch][1] += 1
                    if g["winner_team_id"] == team_id:
                        st.patch_stats[patch][0] += 1

                g_perfs = [p for p in perfs_by_game.get(gid, []) if p["team_id"] == team_id]
                comp_agents = sorted(str(p["agent_id"]) for p in g_perfs if p.get("agent_id"))
                if comp_agents:
                    comp_key = "|".join(comp_agents)
                    st.comp_stats[comp_key][1] += 1
                    if g["winner_team_id"] == team_id:
                        st.comp_stats[comp_key][0] += 1

                game_casts = 0
                game_low_rate = 0
                game_op_kills = 0
                game_op_damage = 0.0
                game_op_poss = 0
                for p in g_perfs:
                    pid = str(p["player_id"])
                    c_tot, c_low = casts_by_game_player.get((gid, pid), (0, 0))
                    op_k, op_d, op_p = op_by_game_player.get((gid, pid), (0, 0.0, 0))
                    game_casts += c_tot
                    game_low_rate += c_low
                    game_op_kills += op_k
                    game_op_damage += op_d
                    game_op_poss += op_p
                    player_states[pid].last_known_team_id = team_id
                    player_states[pid].games.append(
                        {
                            "series_id": sid,
                            "game_id": gid,
                            "kills": int(p["kills"]),
                            "deaths": int(p["deaths"]),
                            "damage": float(p["damage"]),
                            "rounds": int(p["rounds_played"]),
                            "opening_kills": opening_by_game_player.get((gid, pid), 0),
                            "casts": c_tot,
                            "op_kills": op_k,
                        }
                    )
                st.utility_games += 1
                st.utility_casts_total += game_casts
                st.utility_rounds_total += len(tr_list)
                st.utility_low_rate_total += game_low_rate
                st.operator_games += 1
                st.operator_rounds_total += len(tr_list)
                st.operator_confirmed_kills += game_op_kills
                st.operator_confirmed_damage += game_op_damage
                st.operator_possessions += game_op_poss

            map_diff = games_won - (games_played - games_won)
            st.completed_series.append(
                {
                    "series_id": sid,
                    "won": team_won,
                    "rounds_played": rounds_played,
                    "rounds_won": rounds_won,
                    "atk_played": atk_played,
                    "atk_won": atk_won,
                    "def_played": def_played,
                    "def_won": def_won,
                    "games_played": games_played,
                    "games_won": games_won,
                    "round_diff": round_diff,
                    "map_diff": map_diff,
                    "opponent_elo_before": opp_elo_before,
                }
            )
            st.completed_end_epochs.append(end_epoch)
            st.last_series_end_epoch = end_epoch
            st.h2h_stats[opp_id][1] += 1
            if team_won:
                st.h2h_stats[opp_id][0] += 1
            st.tournament_stats[tourn_id][1] += 1
            if team_won:
                st.tournament_stats[tourn_id][0] += 1
            roster = perfs_by_series_team.get((sid, team_id), set())
            if roster:
                st.prev_roster = st.last_roster
                st.last_roster = set(roster)

        exp1 = _expected_score(elo1_before, elo2_before)
        s1_score = 1.0 if winner == t1 else 0.0
        st1.elo = elo1_before + _ELO_K * (s1_score - exp1)
        st2.elo = elo2_before + _ELO_K * ((1.0 - s1_score) - (1.0 - exp1))

    for s_row in series_rows:
        sid = str(s_row["series_id"])
        start_dt = _ensure_utc(s_row["effective_start"])
        end_dt = _ensure_utc(s_row["effective_end"])
        start_epoch = _ts_epoch(start_dt) or 0.0
        end_epoch = _ts_epoch(end_dt) or start_epoch

        # Flush strictly completed prior series whose end timestamp is strictly before target start.
        while pending_updates and pending_updates[0][0] < start_epoch:
            _, bundle = pending_updates.popleft()
            _apply_series_outcome_update(bundle)

        t1 = str(s_row["team1_id"])
        t2 = str(s_row["team2_id"])
        tourn_id = str(s_row["tournament_id"])
        source_label = str(s_row["source_label"])
        season = int(s_row["season"])
        winner = str(s_row["winner_team_id"])

        snap1 = _compute_team_snapshot(
            team_states[t1],
            opponent_id=t2,
            tournament_id=tourn_id,
            target_start_epoch=start_epoch,
        )
        snap2 = _compute_team_snapshot(
            team_states[t2],
            opponent_id=t1,
            tournament_id=tourn_id,
            target_start_epoch=start_epoch,
        )

        # Prior roster strictly from last completed series, NOT target.
        t1_prior_roster = sorted(team_states[t1].last_roster or ())
        t2_prior_roster = sorted(team_states[t2].last_roster or ())
        pagg1 = _compute_player_agg_for_team(t1_prior_roster, player_states, current_team_id=t1)
        pagg2 = _compute_player_agg_for_team(t2_prior_roster, player_states, current_team_id=t2)

        s_games = [
            g for g in games_by_series.get(sid, []) if g["completed"] and g["winner_team_id"]
        ]

        def _diff(k: str, s1: dict[str, Any], s2: dict[str, Any]) -> float | None:
            v1, v2 = s1.get(k), s2.get(k)
            if v1 is None or v2 is None:
                return None
            return round(float(v1) - float(v2), 6)

        series_feature_rows.append(
            {
                "series_id": sid,
                "tournament_id": tourn_id,
                "team1_id": t1,
                "team2_id": t2,
                "best_of": int(s_row["best_of"]),
                "target_starts_at": start_dt,
                "target_ends_at": end_dt,
                "season": season,
                "target_team1_win": 1 if winner == t1 else 0,
                "team1_prior_series": snap1["prior_series_count"],
                "team2_prior_series": snap2["prior_series_count"],
                "team1_has_history": snap1["has_history"],
                "team2_has_history": snap2["has_history"],
                "team1_elo_before": snap1["elo_before"],
                "team2_elo_before": snap2["elo_before"],
                "diff_elo_before": round(
                    float(snap1["elo_before"]) - float(snap2["elo_before"]), 3
                ),
                "elo_expected_team1_win": round(
                    _expected_score(float(snap1["elo_before"]), float(snap2["elo_before"])),
                    6,
                ),
                "team1_hist_series_win_rate": snap1["hist_series_win_rate"],
                "team2_hist_series_win_rate": snap2["hist_series_win_rate"],
                "diff_hist_series_win_rate": _diff("hist_series_win_rate", snap1, snap2),
                "team1_last5_win_rate": snap1["last5_series_win_rate"],
                "team2_last5_win_rate": snap2["last5_series_win_rate"],
                "team1_last10_win_rate": snap1["last10_series_win_rate"],
                "team2_last10_win_rate": snap2["last10_series_win_rate"],
                "team1_last20_win_rate": snap1["last20_series_win_rate"],
                "team2_last20_win_rate": snap2["last20_series_win_rate"],
                "team1_hist_map_win_rate": snap1["hist_map_win_rate"],
                "team2_hist_map_win_rate": snap2["hist_map_win_rate"],
                "team1_hist_round_win_rate": snap1["hist_round_win_rate"],
                "team2_hist_round_win_rate": snap2["hist_round_win_rate"],
                "diff_hist_round_win_rate": _diff("hist_round_win_rate", snap1, snap2),
                "team1_hist_atk_win_rate": snap1["hist_attack_round_win_rate"],
                "team2_hist_atk_win_rate": snap2["hist_attack_round_win_rate"],
                "team1_hist_def_win_rate": snap1["hist_defense_round_win_rate"],
                "team2_hist_def_win_rate": snap2["hist_defense_round_win_rate"],
                "team1_hist_round_diff_per_game": snap1["hist_round_diff_per_game"],
                "team2_hist_round_diff_per_game": snap2["hist_round_diff_per_game"],
                "team1_hist_map_diff_per_series": snap1["hist_map_diff_per_series"],
                "team2_hist_map_diff_per_series": snap2["hist_map_diff_per_series"],
                "team1_opp_strength_elo": snap1["opponent_strength_avg_elo"],
                "team2_opp_strength_elo": snap2["opponent_strength_avg_elo"],
                "h2h_prior_series": snap1["h2h_prior_series"],
                "team1_h2h_win_rate": snap1["h2h_win_rate"],
                "team1_tourn_win_rate": snap1["tournament_win_rate"],
                "team2_tourn_win_rate": snap2["tournament_win_rate"],
                "team1_rest_hours": snap1["rest_hours"],
                "team2_rest_hours": snap2["rest_hours"],
                "team1_series_last30d": snap1["series_last30d_count"],
                "team2_series_last30d": snap2["series_last30d_count"],
                "team1_hist_roster_stability": snap1["hist_roster_stability"],
                "team2_hist_roster_stability": snap2["hist_roster_stability"],
                "team1_player_kd_avg": pagg1["player_hist_kd_avg"],
                "team2_player_kd_avg": pagg2["player_hist_kd_avg"],
                "team1_player_dpr_avg": pagg1["player_hist_dpr_avg"],
                "team2_player_dpr_avg": pagg2["player_hist_dpr_avg"],
                "team1_players_with_history_frac": pagg1["players_with_history_fraction"],
                "team2_players_with_history_frac": pagg2["players_with_history_fraction"],
                "team1_has_player_history": pagg1["players_with_history_fraction"] > 0.0,
                "team2_has_player_history": pagg2["players_with_history_fraction"] > 0.0,
                "team1_hist_pistol_win_rate": snap1["hist_pistol_win_rate"],
                "team2_hist_pistol_win_rate": snap2["hist_pistol_win_rate"],
                "team1_hist_overtime_win_rate": snap1["hist_overtime_win_rate"],
                "team2_hist_overtime_win_rate": snap2["hist_overtime_win_rate"],
                "team1_hist_fk_conversion_rate": snap1["hist_fk_conversion_rate"],
                "team2_hist_fk_conversion_rate": snap2["hist_fk_conversion_rate"],
                "team1_hist_fd_recovery_rate": snap1["hist_fd_recovery_rate"],
                "team2_hist_fd_recovery_rate": snap2["hist_fd_recovery_rate"],
                "team1_hist_post_plant_win_rate": snap1["hist_post_plant_win_rate"],
                "team2_hist_post_plant_win_rate": snap2["hist_post_plant_win_rate"],
                "team1_hist_traded_death_rate": snap1["hist_traded_death_rate"],
                "team2_hist_traded_death_rate": snap2["hist_traded_death_rate"],
                "team1_hist_avg_loadout": snap1["hist_avg_loadout"],
                "team2_hist_avg_loadout": snap2["hist_avg_loadout"],
                "team1_hist_full_buy_win_rate": snap1["hist_full_buy_win_rate"],
                "team2_hist_full_buy_win_rate": snap2["hist_full_buy_win_rate"],
                "team1_hist_casts_per_round": snap1["hist_casts_per_round"],
                "team2_hist_casts_per_round": snap2["hist_casts_per_round"],
                "team1_hist_op_kills_per_round": snap1["hist_op_kills_per_round"],
                "team2_hist_op_kills_per_round": snap2["hist_op_kills_per_round"],
                "team1_hist_op_poss_per_game": snap1["hist_op_poss_per_game"],
                "team2_hist_op_poss_per_game": snap2["hist_op_poss_per_game"],
                "team1_hist_warning_frac": snap1["hist_warning_frac"],
                "team2_hist_warning_frac": snap2["hist_warning_frac"],
                "team1_hist_low_rate_1hz_frac": snap1["hist_low_rate_1hz_frac"],
                "team2_hist_low_rate_1hz_frac": snap2["hist_low_rate_1hz_frac"],
                "team1_hist_unknown_weapon_frac": snap1["hist_unknown_weapon_frac"],
                "team2_hist_unknown_weapon_frac": snap2["hist_unknown_weapon_frac"],
                "attribution_version": ATTRIBUTION_VERSION,
                "feature_context": "PRE_SERIES",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "dataset_commit_sha": dataset_commit_sha,
                "source_label": source_label,
            }
        )

        # Build map, round, freeze-end, utility, and operator contexts sequentially within series.
        st1 = team_states[t1]
        st2 = team_states[t2]
        prev_maps_t1_wins = 0
        prev_maps_t2_wins = 0
        for game in sorted(
            s_games, key=lambda g_item: (int(g_item["game_order"]), str(g_item["game_id"]))
        ):
            gid = str(game["game_id"])
            map_id = str(game["map_id"])
            patch = str(game["patch"] or "")
            g_perfs = perfs_by_game.get(gid, [])
            t1_agents = sorted(
                str(p["agent_id"]) for p in g_perfs if p["team_id"] == t1 and p.get("agent_id")
            )
            t2_agents = sorted(
                str(p["agent_id"]) for p in g_perfs if p["team_id"] == t2 and p.get("agent_id")
            )
            t1_comp = "|".join(t1_agents) if t1_agents else None
            t2_comp = "|".join(t2_agents) if t2_agents else None
            t1_m_w, t1_m_n = st1.map_stats[map_id]
            t2_m_w, t2_m_n = st2.map_stats[map_id]
            t1_ma_w, t1_ma_n = st1.map_atk_stats[map_id]
            t1_md_w, t1_md_n = st1.map_def_stats[map_id]
            t2_ma_w, t2_ma_n = st2.map_atk_stats[map_id]
            t2_md_w, t2_md_n = st2.map_def_stats[map_id]
            t1_hm_w, t1_hm_n = st1.h2h_map_stats[(t2, map_id)]
            t1_p_w, t1_p_n = st1.patch_stats[patch] if patch else (0, 0)
            t2_p_w, t2_p_n = st2.patch_stats[patch] if patch else (0, 0)
            t1_c_w, t1_c_n = st1.comp_stats[t1_comp] if t1_comp else (0, 0)
            t2_c_w, t2_c_n = st2.comp_stats[t2_comp] if t2_comp else (0, 0)

            map_feature_rows.append(
                {
                    "game_id": gid,
                    "series_id": sid,
                    "tournament_id": tourn_id,
                    "map_id": map_id,
                    "game_order": int(game["game_order"]),
                    "patch": patch or None,
                    "team1_id": t1,
                    "team2_id": t2,
                    "target_starts_at": start_dt,
                    "season": season,
                    "target_team1_win": 1 if game["winner_team_id"] == t1 else 0,
                    "prev_maps_in_series_t1_wins": prev_maps_t1_wins,
                    "prev_maps_in_series_t2_wins": prev_maps_t2_wins,
                    "team1_elo_before": snap1["elo_before"],
                    "team2_elo_before": snap2["elo_before"],
                    "diff_elo_before": round(
                        float(snap1["elo_before"]) - float(snap2["elo_before"]), 3
                    ),
                    "team1_last5_win_rate": snap1["last5_series_win_rate"],
                    "team2_last5_win_rate": snap2["last5_series_win_rate"],
                    "team1_hist_round_win_rate": snap1["hist_round_win_rate"],
                    "team2_hist_round_win_rate": snap2["hist_round_win_rate"],
                    "team1_player_kd_avg": pagg1["player_hist_kd_avg"],
                    "team2_player_kd_avg": pagg2["player_hist_kd_avg"],
                    "team1_map_prior_games": t1_m_n,
                    "team1_map_win_rate": _safe_rate(t1_m_w, t1_m_n),
                    "team2_map_prior_games": t2_m_n,
                    "team2_map_win_rate": _safe_rate(t2_m_w, t2_m_n),
                    "team1_map_atk_win_rate": _safe_rate(t1_ma_w, t1_ma_n),
                    "team1_map_def_win_rate": _safe_rate(t1_md_w, t1_md_n),
                    "team2_map_atk_win_rate": _safe_rate(t2_ma_w, t2_ma_n),
                    "team2_map_def_win_rate": _safe_rate(t2_md_w, t2_md_n),
                    "h2h_map_prior_games": t1_hm_n,
                    "team1_h2h_map_win_rate": _safe_rate(t1_hm_w, t1_hm_n),
                    "team1_patch_prior_games": t1_p_n,
                    "team1_patch_win_rate": _safe_rate(t1_p_w, t1_p_n),
                    "team2_patch_prior_games": t2_p_n,
                    "team2_patch_win_rate": _safe_rate(t2_p_w, t2_p_n),
                    "team1_comp_key": t1_comp,
                    "team2_comp_key": t2_comp,
                    "team1_comp_prior_games": t1_c_n,
                    "team1_comp_win_rate": _safe_rate(t1_c_w, t1_c_n),
                    "team2_comp_prior_games": t2_c_n,
                    "team2_comp_win_rate": _safe_rate(t2_c_w, t2_c_n),
                    "attribution_version": ATTRIBUTION_VERSION,
                    "feature_context": "PRE_MAP",
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "dataset_commit_sha": dataset_commit_sha,
                    "source_label": source_label,
                }
            )
            if game["winner_team_id"] == t1:
                prev_maps_t1_wins += 1
            else:
                prev_maps_t2_wins += 1

            for team_id, st_team in ((t1, st1), (t2, st2)):
                utility_feature_rows.append(
                    {
                        "feature_row_id": f"{gid}:{team_id}",
                        "series_id": sid,
                        "game_id": gid,
                        "team_id": team_id,
                        "map_id": map_id,
                        "target_starts_at": start_dt,
                        "season": season,
                        "hist_utility_games": st_team.utility_games,
                        "hist_casts_per_round": _safe_rate(
                            st_team.utility_casts_total, st_team.utility_rounds_total
                        ),
                        "hist_low_rate_cast_fraction": _safe_rate(
                            st_team.utility_low_rate_total, st_team.utility_casts_total
                        ),
                        "cast_origin_only": True,
                        "feature_context": "PRE_MAP_UTILITY",
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "dataset_commit_sha": dataset_commit_sha,
                        "source_label": source_label,
                    }
                )
                operator_feature_rows.append(
                    {
                        "feature_row_id": f"{gid}:{team_id}",
                        "series_id": sid,
                        "game_id": gid,
                        "team_id": team_id,
                        "map_id": map_id,
                        "target_starts_at": start_dt,
                        "season": season,
                        "hist_operator_games": st_team.operator_games,
                        "hist_confirmed_op_kills_per_round": _safe_rate(
                            st_team.operator_confirmed_kills, st_team.operator_rounds_total
                        ),
                        "hist_confirmed_op_damage_per_round": _safe_rate(
                            st_team.operator_confirmed_damage, st_team.operator_rounds_total
                        ),
                        "hist_op_possessions_per_game": _safe_rate(
                            st_team.operator_possessions, st_team.operator_games
                        ),
                        "feature_context": "PRE_MAP_OPERATOR",
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "dataset_commit_sha": dataset_commit_sha,
                        "source_label": source_label,
                    }
                )

            # Separate PRE_ROUND vs FREEZE_END strictly (never leak freeze-time economy).
            game_team_rounds = team_rounds_by_game_team.get((gid, t1), [])
            t1_score_before = 0
            t2_score_before = 0
            prev_round_t1_won: int | None = None
            t1_win_streak = 0
            prev_round_loadout_diff: int | None = None
            t1_map_wr = _safe_rate(t1_m_w, t1_m_n)
            t2_map_wr = _safe_rate(t2_m_w, t2_m_n)

            for tr in sorted(game_team_rounds, key=lambda item: int(item["round_number"])):
                rid = str(tr["round_id"])
                round_num = int(tr["round_number"])
                t1_side = str(tr["side"])
                is_pis = bool(tr["is_pistol"])
                is_ot = round_num > 24
                t1_won_round = bool(tr["won"])

                t1_hist_side_wr = (
                    snap1["hist_attack_round_win_rate"]
                    if t1_side == "ATTACK"
                    else snap1["hist_defense_round_win_rate"]
                )
                t2_hist_side_wr = (
                    snap2["hist_defense_round_win_rate"]
                    if t1_side == "ATTACK"
                    else snap2["hist_attack_round_win_rate"]
                )

                round_feature_rows.append(
                    {
                        "round_id": rid,
                        "series_id": sid,
                        "game_id": gid,
                        "map_id": map_id,
                        "round_number": round_num,
                        "team1_id": t1,
                        "team2_id": t2,
                        "team1_side": t1_side,
                        "is_pistol": is_pis,
                        "is_overtime": is_ot,
                        "team1_score_before": t1_score_before,
                        "team2_score_before": t2_score_before,
                        "score_diff_before": t1_score_before - t2_score_before,
                        "prev_round_t1_won": prev_round_t1_won,
                        "t1_win_streak": t1_win_streak,
                        "prev_round_loadout_diff": prev_round_loadout_diff,
                        "team1_elo_before": snap1["elo_before"],
                        "team2_elo_before": snap2["elo_before"],
                        "team1_hist_map_win_rate": t1_map_wr,
                        "team2_hist_map_win_rate": t2_map_wr,
                        "team1_hist_side_win_rate": t1_hist_side_wr,
                        "team2_hist_side_win_rate": t2_hist_side_wr,
                        "target_starts_at": start_dt,
                        "season": season,
                        "target_team1_round_win": 1 if t1_won_round else 0,
                        "attribution_version": ATTRIBUTION_VERSION,
                        "feature_context": "PRE_ROUND",
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "dataset_commit_sha": dataset_commit_sha,
                        "source_label": source_label,
                    }
                )

                t1_load, t1_rem = econ_by_round_team.get((rid, t1), (None, None))
                t2_load, t2_rem = econ_by_round_team.get((rid, t2), (None, None))
                econ_missing = t1_load is None or t2_load is None
                t1_tier = _classify_buy_tier(t1_load, is_pistol=is_pis)
                t2_tier = _classify_buy_tier(t2_load, is_pistol=is_pis)
                matchup_cat, is_anti_t1, is_anti_t2 = _classify_economy_matchup(
                    t1_tier,
                    t2_tier,
                    t1_load,
                    t2_load,
                    is_pistol=is_pis,
                )
                t1_tw, t1_tn = st1.econ_tier_stats[t1_tier] if t1_tier else (0, 0)
                t2_tw, t2_tn = st2.econ_tier_stats[t2_tier] if t2_tier else (0, 0)

                freeze_end_feature_rows.append(
                    {
                        "round_id": rid,
                        "series_id": sid,
                        "game_id": gid,
                        "map_id": map_id,
                        "round_number": round_num,
                        "team1_id": t1,
                        "team2_id": t2,
                        "team1_side": t1_side,
                        "is_pistol": is_pis,
                        "is_overtime": is_ot,
                        "team1_score_before": t1_score_before,
                        "team2_score_before": t2_score_before,
                        "score_diff_before": t1_score_before - t2_score_before,
                        "prev_round_t1_won": prev_round_t1_won,
                        "t1_win_streak": t1_win_streak,
                        "team1_elo_before": snap1["elo_before"],
                        "team2_elo_before": snap2["elo_before"],
                        "team1_hist_map_win_rate": t1_map_wr,
                        "team2_hist_map_win_rate": t2_map_wr,
                        "team1_hist_side_win_rate": t1_hist_side_wr,
                        "team2_hist_side_win_rate": t2_hist_side_wr,
                        "team1_loadout_value": t1_load,
                        "team2_loadout_value": t2_load,
                        "loadout_diff": (
                            t1_load - t2_load
                            if t1_load is not None and t2_load is not None
                            else None
                        ),
                        "team1_remaining_money": t1_rem,
                        "team2_remaining_money": t2_rem,
                        "money_diff": (
                            t1_rem - t2_rem if t1_rem is not None and t2_rem is not None else None
                        ),
                        "team1_buy_category": t1_tier,
                        "team2_buy_category": t2_tier,
                        "economy_matchup_category": matchup_cat,
                        "is_anti_eco_t1": is_anti_t1,
                        "is_anti_eco_t2": is_anti_t2,
                        "economy_missing_flag": econ_missing,
                        "team1_hist_econ_tier_win_rate": _safe_rate(t1_tw, t1_tn),
                        "team2_hist_econ_tier_win_rate": _safe_rate(t2_tw, t2_tn),
                        "target_starts_at": start_dt,
                        "season": season,
                        "target_team1_round_win": 1 if t1_won_round else 0,
                        "attribution_version": ATTRIBUTION_VERSION,
                        "feature_context": "FREEZE_END",
                        "feature_schema_version": FEATURE_SCHEMA_VERSION,
                        "dataset_commit_sha": dataset_commit_sha,
                        "source_label": source_label,
                    }
                )

                if t1_won_round:
                    t1_score_before += 1
                    t1_win_streak = t1_win_streak + 1 if t1_win_streak >= 0 else 1
                else:
                    t2_score_before += 1
                    t1_win_streak = t1_win_streak - 1 if t1_win_streak <= 0 else -1
                prev_round_t1_won = 1 if t1_won_round else 0
                prev_round_loadout_diff = (
                    t1_load - t2_load if t1_load is not None and t2_load is not None else None
                )

        pending_updates.append(
            (
                end_epoch,
                {
                    "series": s_row,
                    "games": s_games,
                    "end_epoch": end_epoch,
                },
            )
        )

    return {
        "series_features": series_feature_rows,
        "map_features": map_feature_rows,
        "round_features": round_feature_rows,
        "freeze_end_features": freeze_end_feature_rows,
        "utility_features": utility_feature_rows,
        "operator_features": operator_feature_rows,
    }
