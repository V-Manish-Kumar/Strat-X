"""As-of historical cutoff enforcement, feature adaptation, and safe ML model resolution."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.domain.models import Dataset, SourceLabel
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.unified.contracts import (
    IntelligenceRequestContext,
    PredictionDriver,
    PredictiveOutlook,
)
from stratx.ml.corpus_contexts import PredictionTask
from stratx.ml.corpus_explain import explain_single_prediction
from stratx.ml.corpus_models import CalibratedBundle, predict_calibrated_bundle
from stratx.ml.corpus_registry import CorpusModelCard
from stratx.ml.corpus_service import CorpusMLService
from stratx.preprocessing.historical_features import (
    ATTRIBUTION_VERSION,
    FEATURE_SCHEMA_VERSION,
)
from stratx.storage.analytical.connection import AnalyticalStorePaths, open_duckdb_connection

_INITIAL_ELO = 1500.0
_ELO_K = 32.0


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_ts(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return _ensure_utc(val)
    txt = str(val).strip()
    if not txt:
        return None
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        return _ensure_utc(datetime.fromisoformat(txt))
    except ValueError:
        return None


def _expected_score(elo_a: float, elo_b: float) -> float:
    return float(1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0)))


def _safe_rate(num: float, den: float) -> float | None:
    return round(float(num) / float(den), 6) if den > 0 else None


def filters_from_context(
    ctx: IntelligenceRequestContext,
    *,
    team_id: str | None = None,
    opponent_id: str | None = None,
    map_id: str | None = None,
    player_id: str | None = None,
) -> TacticalFilters:
    """Translate `IntelligenceRequestContext` to strict cutoff-enforced `TacticalFilters`."""
    return TacticalFilters(
        team_id=team_id,
        opponent_id=opponent_id,
        player_id=player_id,
        tournament_id=ctx.tournament_id,
        map_id=map_id,
        season=ctx.season,
        starts_after=ctx.starts_after,
        starts_before=ctx.starts_before,
        ends_before=ctx.effective_cutoff,
        last_series=ctx.last_series,
        side=ctx.side,
        quality_mode=ctx.quality_mode,
    )


def filter_json_dataset_as_of(dataset: Dataset, cutoff: datetime | None) -> Dataset:
    """Restrict in-memory JSON Dataset strictly to series completed before `cutoff`."""
    if cutoff is None:
        return dataset
    utc_cut = _ensure_utc(cutoff)
    kept_series = tuple(
        s
        for s in dataset.series
        if s.completed and s.ends_at is not None and _ensure_utc(s.ends_at) < utc_cut
    )
    kept_sids = {s.id for s in kept_series}
    kept_matches = tuple(m for m in dataset.matches if m.series_id in kept_sids)
    kept_mids = {m.id for m in kept_matches}
    kept_rounds = tuple(r for r in dataset.rounds if r.match_id in kept_mids)
    kept_rids = {r.id for r in kept_rounds}
    return dataset.model_copy(
        update={
            "series": kept_series,
            "matches": kept_matches,
            "rounds": kept_rounds,
            "player_performances": tuple(
                p for p in dataset.player_performances if p.match_id in kept_mids
            ),
            "combat_events": tuple(c for c in dataset.combat_events if c.round_id in kept_rids),
            "economy_events": tuple(e for e in dataset.economy_events if e.round_id in kept_rids),
            "match_outcomes": tuple(o for o in dataset.match_outcomes if o.match_id in kept_mids),
        }
    )


def resolve_stl_model_bundle(
    ml_service: CorpusMLService,
    *,
    task: PredictionTask,
    model_selection: str = "auto",
) -> tuple[CorpusModelCard | None, CalibratedBundle | None, str | None]:
    """Load compatible SHA-256-verified Phase 4.2 model or degrade cleanly with reason."""
    try:
        cards = [c for c in ml_service.registry.list_cards() if c.prediction_task == task]
    except Exception as exc:
        return (None, None, f"Model registry unavailable: {exc}")

    if not cards:
        return (None, None, f"No trained Phase 4.2 `{task}` model found in local registry.")

    target_id: str | None = None
    if model_selection != "auto":
        # Allow explicit model_id or family name when compatible.
        explicit = [c for c in cards if c.model_id == model_selection]
        if explicit:
            target_id = explicit[0].model_id
        else:
            by_fam = [c for c in cards if c.model_family == model_selection]
            if by_fam:
                target_id = sorted(by_fam, key=lambda c: c.trained_at, reverse=True)[0].model_id
            else:
                return (
                    None,
                    None,
                    f"Requested model `{model_selection}` is missing or incompatible "
                    f"with `{task}`.",
                )
    else:
        approved = [c for c in cards if c.lifecycle_state == "APPROVED_FOR_INFERENCE"]
        selected = [c for c in cards if c.lifecycle_state == "SELECTED"]
        validated = [c for c in cards if c.lifecycle_state == "VALIDATED"]
        pool = approved or selected or validated or cards
        pool.sort(
            key=lambda c: (
                float((c.validation_metrics or {}).get("log_loss", 99.0)),
                c.model_id,
            )
        )
        target_id = pool[0].model_id

    try:
        card, bundle = ml_service.registry.load_bundle(target_id)
    except (DataValidationError, StorageError, OSError) as exc:
        return (None, None, f"Model `{target_id}` failed integrity/compatibility check: {exc}")

    if (
        card.feature_schema_version != FEATURE_SCHEMA_VERSION
        or card.attribution_version != ATTRIBUTION_VERSION
    ):
        return (
            None,
            None,
            f"Model `{card.model_id}` schema ({card.feature_schema_version}/"
            f"{card.attribution_version}) != active ({FEATURE_SCHEMA_VERSION}/"
            f"{ATTRIBUTION_VERSION}).",
        )
    return (card, bundle, None)


def _fetch_dicts(
    conn: Any, sql: str, params: list[Any] | tuple[Any, ...] = ()
) -> list[dict[str, Any]]:
    cur = conn.execute(sql, list(params))
    cols = [desc[0] for desc in cur.description or ()]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def _compute_as_of_team_histories(
    paths: AnalyticalStorePaths,
    settings: Settings,
    *,
    team1_id: str,
    team2_id: str,
    cutoff_at: datetime | None,
    tournament_id: str | None = None,
    quality_mode: str = "ELIGIBLE",
) -> dict[str, Any]:
    """Compute strictly prior causal Elo and team/map snapshots before `cutoff_at`."""
    cut_iso = _ensure_utc(cutoff_at).isoformat() if cutoff_at is not None else None

    with open_duckdb_connection(
        paths,
        read_only=True,
        memory_limit_mb=settings.stl_analytics_memory_limit_mb,
        threads=settings.stl_processing_workers,
    ) as conn:
        s_conds = [
            "s.session_valid = TRUE",
            "q.eligible_for_analytics = TRUE",
            "s.completed = TRUE",
            "s.winner_team_id IS NOT NULL",
        ]
        s_params: list[Any] = []
        if quality_mode == "PASS_ONLY":
            s_conds.append("q.overall_status = 'PASS'")
        if cut_iso is not None:
            s_conds.append(
                "CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS TIMESTAMPTZ) "
                "< CAST(? AS TIMESTAMPTZ)"
            )
            s_params.append(cut_iso)

        series_rows = _fetch_dicts(
            conn,
            f"""
            SELECT
                s.series_id,
                s.tournament_id,
                s.team1_id,
                s.team2_id,
                s.winner_team_id,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS VARCHAR) AS eff_start,
                CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS VARCHAR) AS eff_end,
                q.overall_status AS quality_status,
                COALESCE(q.unknown_weapon_kills, 0) AS unknown_weapon_kills
            FROM series s
            INNER JOIN quality_reports q ON q.series_id = s.series_id
            WHERE {" AND ".join(s_conds)}
            ORDER BY COALESCE(s.ends_at, s.starts_at, s.scheduled_start) ASC, s.series_id ASC
            """,
            s_params,
        )

        # Replay lightweight causal Elo across all completed prior series, and collect detailed
        # statistics only for target teams to keep latency bounded.
        elos: dict[str, float] = defaultdict(lambda: _INITIAL_ELO)
        target_set = {team1_id, team2_id}
        target_series_meta: dict[str, list[dict[str, Any]]] = defaultdict(list)
        h2h_wins = 0
        h2h_total = 0
        max_eff_dt: datetime | None = None

        for s in series_rows:
            t1 = str(s["team1_id"])
            t2 = str(s["team2_id"])
            win = str(s["winner_team_id"])
            eff_dt = _parse_ts(s["eff_end"])
            if eff_dt is not None and (max_eff_dt is None or eff_dt > max_eff_dt):
                max_eff_dt = eff_dt
            e1 = elos[t1]
            e2 = elos[t2]
            exp1 = _expected_score(e1, e2)
            s1_val = 1.0 if win == t1 else 0.0
            elos[t1] = e1 + _ELO_K * (s1_val - exp1)
            elos[t2] = e2 + _ELO_K * ((1.0 - s1_val) - (1.0 - exp1))

            if t1 in target_set or t2 in target_set:
                for tid, opp, opp_elo in ((t1, t2, e2), (t2, t1, e1)):
                    if tid in target_set:
                        target_series_meta[tid].append(
                            {
                                "series_id": str(s["series_id"]),
                                "tournament_id": str(s.get("tournament_id") or ""),
                                "won": win == tid,
                                "opp_id": opp,
                                "opp_elo": opp_elo,
                                "end": str(s["eff_end"]),
                                "end_dt": eff_dt,
                                "quality_status": str(s.get("quality_status") or "PASS"),
                                "unknown_weapon_kills": int(s.get("unknown_weapon_kills") or 0),
                            }
                        )
            if {t1, t2} == target_set:
                h2h_total += 1
                if win == team1_id:
                    h2h_wins += 1

        # Aggregate stats strictly for target teams prior to cutoff.
        t_cond = [
            "s.session_valid = TRUE",
            "q.eligible_for_analytics = TRUE",
            "s.completed = TRUE",
        ]
        t_params: list[Any] = []
        if quality_mode == "PASS_ONLY":
            t_cond.append("q.overall_status = 'PASS'")
        if cut_iso is not None:
            t_cond.append(
                "CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS TIMESTAMPTZ) "
                "< CAST(? AS TIMESTAMPTZ)"
            )
            t_params.append(cut_iso)

        team_stats: dict[str, dict[str, Any]] = {}
        for tid in (team1_id, team2_id):
            g_rows = _fetch_dicts(
                conn,
                f"""
                SELECT
                    g.game_id,
                    g.map_id,
                    g.patch,
                    (g.winner_team_id = ?) AS won
                FROM games g
                INNER JOIN series s ON s.series_id = g.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND g.completed = TRUE
                  AND (g.team1_id = ? OR g.team2_id = ?)
                """,
                [tid, *t_params, tid, tid],
            )
            r_rows = _fetch_dicts(
                conn,
                f"""
                SELECT
                    g.map_id,
                    UPPER(tr.side) AS side,
                    tr.is_pistol,
                    (tr.round_number > 24) AS is_ot,
                    COUNT(*) AS n_r,
                    SUM(CASE WHEN tr.won THEN 1 ELSE 0 END) AS w_r
                FROM team_round_performance tr
                INNER JOIN games g ON g.game_id = tr.game_id
                INNER JOIN series s ON s.series_id = tr.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND tr.team_id = ?
                GROUP BY 1, 2, 3, 4
                """,
                [*t_params, tid],
            )
            econ_row = _fetch_dicts(
                conn,
                f"""
                SELECT
                    AVG(ee.credits_spent) AS avg_loadout,
                    SUM(CASE WHEN NOT r.is_pistol AND ee.credits_spent >= 20000 THEN 1 ELSE 0 END)
                        AS fb_n,
                    SUM(CASE WHEN NOT r.is_pistol AND ee.credits_spent >= 20000
                        AND r.winner_team_id = ee.team_id THEN 1 ELSE 0 END) AS fb_w
                FROM economy_events ee
                INNER JOIN rounds r ON r.round_id = ee.round_id
                INNER JOIN series s ON s.series_id = r.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND ee.team_id = ?
                """,
                [*t_params, tid],
            )[0]
            perf_row = _fetch_dicts(
                conn,
                f"""
                SELECT
                    SUM(pp.kills) AS k,
                    SUM(pp.deaths) AS d,
                    SUM(pp.damage) AS dmg,
                    SUM(pp.rounds_played) AS r
                FROM player_performances pp
                INNER JOIN series s ON s.series_id = pp.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND pp.team_id = ?
                """,
                [*t_params, tid],
            )[0]
            op_row = _fetch_dicts(
                conn,
                f"""
                SELECT
                    SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS op_k,
                    SUM(CASE WHEN wo.kind IN ('POSSESSION', 'PURCHASE', 'EQUIP') THEN 1 ELSE 0 END)
                        AS op_p
                FROM weapon_observations wo
                INNER JOIN series s ON s.series_id = wo.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND wo.team_id = ? AND LOWER(wo.weapon_id) = 'operator'
                """,
                [*t_params, tid],
            )[0]
            cast_row = _fetch_dicts(
                conn,
                f"""
                SELECT
                    COUNT(*) AS casts,
                    SUM(CASE WHEN ac.low_rate_1hz THEN 1 ELSE 0 END) AS low_1hz
                FROM ability_casts ac
                INNER JOIN series s ON s.series_id = ac.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND ac.team_id = ?
                """,
                [*t_params, tid],
            )[0]
            h2h_map_rows = _fetch_dicts(
                conn,
                f"""
                SELECT
                    g.map_id,
                    COUNT(*) AS n_g,
                    SUM(CASE WHEN g.winner_team_id = ? THEN 1 ELSE 0 END) AS w_g
                FROM games g
                INNER JOIN series s ON s.series_id = g.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND g.completed = TRUE
                  AND ((g.team1_id = ? AND g.team2_id = ?) OR (g.team1_id = ? AND g.team2_id = ?))
                GROUP BY g.map_id
                """,
                [tid, *t_params, team1_id, team2_id, team2_id, team1_id],
            )
            duel_row = _fetch_dicts(
                conn,
                f"""
                WITH ranked_kills AS (
                    SELECT
                        ce.round_id,
                        pp.team_id AS actor_team_id,
                        tr.won,
                        ROW_NUMBER() OVER (
                            PARTITION BY ce.round_id
                            ORDER BY
                                ce.occurred_at ASC NULLS LAST,
                                ce.sequence ASC,
                                ce.combat_event_id ASC
                        ) AS rn
                    FROM combat_events ce
                    INNER JOIN team_round_performance tr
                        ON tr.round_id = ce.round_id AND tr.team_id = ?
                    INNER JOIN player_performances pp
                        ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                    INNER JOIN series s ON s.series_id = ce.series_id
                    INNER JOIN quality_reports q ON q.series_id = s.series_id
                    WHERE {" AND ".join(t_cond)}
                      AND ce.event_type = 'KILL'
                      AND pp.team_id IS NOT NULL
                      AND ce.round_id IS NOT NULL
                )
                SELECT
                    SUM(CASE WHEN actor_team_id = ? THEN 1 ELSE 0 END) AS fk_n,
                    SUM(CASE WHEN actor_team_id = ? AND won THEN 1 ELSE 0 END) AS fk_w,
                    SUM(CASE WHEN actor_team_id <> ? THEN 1 ELSE 0 END) AS fd_n,
                    SUM(CASE WHEN actor_team_id <> ? AND won THEN 1 ELSE 0 END) AS fd_w
                FROM ranked_kills
                WHERE rn = 1
                """,
                [tid, *t_params, tid, tid, tid, tid],
            )[0]
            plant_row = _fetch_dicts(
                conn,
                f"""
                WITH planted_rounds AS (
                    SELECT DISTINCT ce.round_id, tr.won
                    FROM combat_events ce
                    INNER JOIN team_round_performance tr
                        ON tr.round_id = ce.round_id AND tr.team_id = ?
                    INNER JOIN player_performances pp
                        ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                    INNER JOIN series s ON s.series_id = ce.series_id
                    INNER JOIN quality_reports q ON q.series_id = s.series_id
                    WHERE {" AND ".join(t_cond)}
                      AND ce.event_type = 'SPIKE_PLANT'
                      AND pp.team_id = ?
                      AND ce.round_id IS NOT NULL
                )
                SELECT
                    COUNT(*) AS pp_n,
                    SUM(CASE WHEN won THEN 1 ELSE 0 END) AS pp_w
                FROM planted_rounds
                """,
                [tid, *t_params, tid],
            )[0]
            trade_row = _fetch_dicts(
                conn,
                f"""
                WITH round_kills AS (
                    SELECT
                        ce.round_id,
                        ce.occurred_at,
                        ce.actor_player_id,
                        ce.target_player_id,
                        pp_a.team_id AS actor_team_id,
                        pp_t.team_id AS target_team_id
                    FROM combat_events ce
                    INNER JOIN team_round_performance tr
                        ON tr.round_id = ce.round_id AND tr.team_id = ?
                    INNER JOIN series s ON s.series_id = ce.series_id
                    INNER JOIN quality_reports q ON q.series_id = s.series_id
                    LEFT JOIN player_performances pp_a
                        ON pp_a.game_id = ce.game_id AND pp_a.player_id = ce.actor_player_id
                    LEFT JOIN player_performances pp_t
                        ON pp_t.game_id = ce.game_id AND pp_t.player_id = ce.target_player_id
                    WHERE {" AND ".join(t_cond)}
                      AND ce.event_type = 'KILL'
                )
                SELECT
                    COUNT(*) AS deaths_n,
                    SUM(
                        CASE WHEN EXISTS (
                            SELECT 1
                            FROM round_kills rk2
                            WHERE rk2.round_id = rk.round_id
                              AND rk2.actor_team_id = ?
                              AND rk2.target_player_id = rk.actor_player_id
                              AND rk2.occurred_at IS NOT NULL
                              AND rk.occurred_at IS NOT NULL
                              AND rk2.occurred_at >= rk.occurred_at
                              AND DATEDIFF('millisecond', rk.occurred_at, rk2.occurred_at) <= 5000
                        ) THEN 1 ELSE 0 END
                    ) AS traded_n
                FROM round_kills rk
                WHERE rk.target_team_id = ?
                """,
                [tid, *t_params, tid, tid],
            )[0]
            roster_rows = _fetch_dicts(
                conn,
                f"""
                SELECT DISTINCT pp.series_id, pp.player_id
                FROM player_performances pp
                INNER JOIN series s ON s.series_id = pp.series_id
                INNER JOIN quality_reports q ON q.series_id = s.series_id
                WHERE {" AND ".join(t_cond)}
                  AND pp.team_id = ?
                """,
                [*t_params, tid],
            )

            s_hist = target_series_meta[tid]
            prior_s = len(s_hist)
            g_n = len(g_rows)
            g_w = sum(1 for g in g_rows if bool(g["won"]))

            map_g: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for g in g_rows:
                mid = str(g["map_id"])
                map_g[mid][1] += 1
                if bool(g["won"]):
                    map_g[mid][0] += 1

            r_tot = r_win = atk_n = atk_w = def_n = def_w = pis_n = pis_w = ot_n = ot_w = 0
            map_atk: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            map_def: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for rr in r_rows:
                nr = int(rr["n_r"] or 0)
                nw = int(rr["w_r"] or 0)
                mid = str(rr["map_id"])
                r_tot += nr
                r_win += nw
                if rr["side"] == "ATTACK":
                    atk_n += nr
                    atk_w += nw
                    map_atk[mid][0] += nw
                    map_atk[mid][1] += nr
                elif rr["side"] == "DEFENCE":
                    def_n += nr
                    def_w += nw
                    map_def[mid][0] += nw
                    map_def[mid][1] += nr
                if bool(rr["is_pistol"]):
                    pis_n += nr
                    pis_w += nw
                if bool(rr["is_ot"]):
                    ot_n += nr
                    ot_w += nw

            def _last_k(k: int, records: list[dict[str, Any]] = s_hist) -> float | None:
                sub = records[-k:]
                if not sub:
                    return None
                return round(sum(1 for x in sub if x["won"]) / len(sub), 6)

            tot_d = float(perf_row.get("d") or 0)
            tot_k = float(perf_row.get("k") or 0)
            tot_dmg = float(perf_row.get("dmg") or 0)
            tot_r = float(perf_row.get("r") or 0)
            casts_n = float(cast_row.get("casts") or 0)
            low_1hz = float(cast_row.get("low_1hz") or 0)
            warn_cnt = sum(1 for x in s_hist if x["quality_status"] == "WARNING")
            opp_elos = [float(x["opp_elo"]) for x in s_hist]
            h2h_by_map = {str(r["map_id"]): (int(r["w_g"]), int(r["n_g"])) for r in h2h_map_rows}
            ref_dt = _ensure_utc(cutoff_at) if cutoff_at is not None else max_eff_dt
            rest_hours: float | None = None
            series_last30d = 0
            if ref_dt is not None and s_hist:
                last_end_dt = s_hist[-1].get("end_dt")
                if isinstance(last_end_dt, datetime):
                    rest_hours = round(max(0.0, (ref_dt - last_end_dt).total_seconds() / 3600.0), 3)
                cut_30d_epoch = ref_dt.timestamp() - 30.0 * 86400.0
                series_last30d = sum(
                    1
                    for x in s_hist
                    if isinstance(x.get("end_dt"), datetime)
                    and x["end_dt"].timestamp() >= cut_30d_epoch
                )
            tourn_w = tourn_n = 0
            if tournament_id:
                t_items = [x for x in s_hist if x.get("tournament_id") == tournament_id]
                tourn_n = len(t_items)
                tourn_w = sum(1 for x in t_items if x["won"])

            roster_by_series: dict[str, set[str]] = defaultdict(set)
            for rr in roster_rows:
                roster_by_series[str(rr["series_id"])].add(str(rr["player_id"]))
            roster_stability: float | None = None
            if len(s_hist) >= 2:
                last_r = roster_by_series.get(s_hist[-1]["series_id"], set())
                prev_r = roster_by_series.get(s_hist[-2]["series_id"], set())
                if last_r and prev_r:
                    roster_stability = round(len(last_r & prev_r) / len(last_r | prev_r), 6)

            unk_wep = sum(int(x.get("unknown_weapon_kills") or 0) for x in s_hist)
            wep_den = max(tot_k, float(unk_wep))

            team_stats[tid] = {
                "prior_series": prior_s,
                "has_history": prior_s > 0,
                "elo": round(elos[tid], 3),
                "hist_series_win_rate": _last_k(prior_s),
                "last5_win_rate": _last_k(5),
                "last10_win_rate": _last_k(10),
                "last20_win_rate": _last_k(20),
                "hist_map_win_rate": _safe_rate(g_w, g_n),
                "hist_round_win_rate": _safe_rate(r_win, r_tot),
                "hist_atk_win_rate": _safe_rate(atk_w, atk_n),
                "hist_def_win_rate": _safe_rate(def_w, def_n),
                "hist_round_diff_per_game": _safe_rate(r_win - (r_tot - r_win), g_n),
                "hist_map_diff_per_series": _safe_rate(g_w - (g_n - g_w), prior_s),
                "opp_strength_elo": round(sum(opp_elos) / len(opp_elos), 3) if opp_elos else None,
                "tourn_win_rate": _safe_rate(tourn_w, tourn_n),
                "rest_hours": rest_hours,
                "series_last30d": series_last30d,
                "hist_roster_stability": roster_stability,
                "player_kd_avg": _safe_rate(tot_k, tot_d),
                "player_dpr_avg": _safe_rate(tot_dmg, tot_r),
                "has_player_history": tot_r > 0,
                "players_with_history_frac": 1.0 if tot_r > 0 else 0.0,
                "hist_pistol_win_rate": _safe_rate(pis_w, pis_n),
                "hist_overtime_win_rate": _safe_rate(ot_w, ot_n),
                "hist_fk_conversion_rate": _safe_rate(
                    float(duel_row.get("fk_w") or 0), float(duel_row.get("fk_n") or 0)
                ),
                "hist_fd_recovery_rate": _safe_rate(
                    float(duel_row.get("fd_w") or 0), float(duel_row.get("fd_n") or 0)
                ),
                "hist_post_plant_win_rate": _safe_rate(
                    float(plant_row.get("pp_w") or 0), float(plant_row.get("pp_n") or 0)
                ),
                "hist_traded_death_rate": _safe_rate(
                    float(trade_row.get("traded_n") or 0), float(trade_row.get("deaths_n") or 0)
                ),
                "hist_avg_loadout": round(float(econ_row["avg_loadout"]), 2)
                if econ_row.get("avg_loadout") is not None
                else None,
                "hist_full_buy_win_rate": _safe_rate(
                    float(econ_row.get("fb_w") or 0), float(econ_row.get("fb_n") or 0)
                ),
                "hist_casts_per_round": _safe_rate(casts_n, float(r_tot)),
                "hist_op_kills_per_round": _safe_rate(float(op_row.get("op_k") or 0), float(r_tot)),
                "hist_op_poss_per_game": _safe_rate(float(op_row.get("op_p") or 0), float(g_n)),
                "hist_warning_frac": _safe_rate(warn_cnt, prior_s),
                "hist_low_rate_1hz_frac": _safe_rate(low_1hz, casts_n),
                "hist_unknown_weapon_frac": _safe_rate(float(unk_wep), wep_den),
                "map_g": dict(map_g),
                "map_atk": dict(map_atk),
                "map_def": dict(map_def),
                "h2h_by_map": h2h_by_map,
            }

        return {
            "h2h_prior_series": h2h_total,
            "team1_h2h_win_rate": _safe_rate(h2h_wins, h2h_total),
            "t1": team_stats[team1_id],
            "t2": team_stats[team2_id],
        }


def build_as_of_series_row(
    paths: AnalyticalStorePaths,
    settings: Settings,
    *,
    team1_id: str,
    team2_id: str,
    cutoff_at: datetime | None,
    tournament_id: str | None = None,
    best_of: int = 3,
    quality_mode: str = "ELIGIBLE",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct causal PRE_SERIES feature row + raw history summary strictly before `cutoff_at`."""
    hist = _compute_as_of_team_histories(
        paths,
        settings,
        team1_id=team1_id,
        team2_id=team2_id,
        cutoff_at=cutoff_at,
        tournament_id=tournament_id,
        quality_mode=quality_mode,
    )
    s1 = hist["t1"]
    s2 = hist["t2"]

    def _diff(key: str) -> float | None:
        v1, v2 = s1.get(key), s2.get(key)
        if v1 is None or v2 is None:
            return None
        return round(float(v1) - float(v2), 6)

    row: dict[str, Any] = {
        "team1_id": team1_id,
        "team2_id": team2_id,
        "best_of": best_of,
        "team1_prior_series": s1["prior_series"],
        "team2_prior_series": s2["prior_series"],
        "team1_has_history": s1["has_history"],
        "team2_has_history": s2["has_history"],
        "team1_elo_before": s1["elo"],
        "team2_elo_before": s2["elo"],
        "diff_elo_before": round(float(s1["elo"]) - float(s2["elo"]), 3),
        "elo_expected_team1_win": round(_expected_score(float(s1["elo"]), float(s2["elo"])), 6),
        "team1_hist_series_win_rate": s1["hist_series_win_rate"],
        "team2_hist_series_win_rate": s2["hist_series_win_rate"],
        "diff_hist_series_win_rate": _diff("hist_series_win_rate"),
        "team1_last5_win_rate": s1["last5_win_rate"],
        "team2_last5_win_rate": s2["last5_win_rate"],
        "team1_last10_win_rate": s1["last10_win_rate"],
        "team2_last10_win_rate": s2["last10_win_rate"],
        "team1_last20_win_rate": s1["last20_win_rate"],
        "team2_last20_win_rate": s2["last20_win_rate"],
        "team1_hist_map_win_rate": s1["hist_map_win_rate"],
        "team2_hist_map_win_rate": s2["hist_map_win_rate"],
        "team1_hist_round_win_rate": s1["hist_round_win_rate"],
        "team2_hist_round_win_rate": s2["hist_round_win_rate"],
        "diff_hist_round_win_rate": _diff("hist_round_win_rate"),
        "team1_hist_atk_win_rate": s1["hist_atk_win_rate"],
        "team2_hist_atk_win_rate": s2["hist_atk_win_rate"],
        "team1_hist_def_win_rate": s1["hist_def_win_rate"],
        "team2_hist_def_win_rate": s2["hist_def_win_rate"],
        "team1_hist_round_diff_per_game": s1["hist_round_diff_per_game"],
        "team2_hist_round_diff_per_game": s2["hist_round_diff_per_game"],
        "team1_hist_map_diff_per_series": s1["hist_map_diff_per_series"],
        "team2_hist_map_diff_per_series": s2["hist_map_diff_per_series"],
        "team1_opp_strength_elo": s1["opp_strength_elo"],
        "team2_opp_strength_elo": s2["opp_strength_elo"],
        "h2h_prior_series": hist["h2h_prior_series"],
        "team1_h2h_win_rate": hist["team1_h2h_win_rate"],
        "team1_tourn_win_rate": s1["tourn_win_rate"],
        "team2_tourn_win_rate": s2["tourn_win_rate"],
        "team1_rest_hours": s1["rest_hours"],
        "team2_rest_hours": s2["rest_hours"],
        "team1_series_last30d": s1["series_last30d"],
        "team2_series_last30d": s2["series_last30d"],
        "team1_hist_roster_stability": s1["hist_roster_stability"],
        "team2_hist_roster_stability": s2["hist_roster_stability"],
        "team1_player_kd_avg": s1["player_kd_avg"],
        "team2_player_kd_avg": s2["player_kd_avg"],
        "team1_player_dpr_avg": s1["player_dpr_avg"],
        "team2_player_dpr_avg": s2["player_dpr_avg"],
        "team1_players_with_history_frac": s1["players_with_history_frac"],
        "team2_players_with_history_frac": s2["players_with_history_frac"],
        "team1_has_player_history": s1["has_player_history"],
        "team2_has_player_history": s2["has_player_history"],
        "team1_hist_pistol_win_rate": s1["hist_pistol_win_rate"],
        "team2_hist_pistol_win_rate": s2["hist_pistol_win_rate"],
        "team1_hist_overtime_win_rate": s1["hist_overtime_win_rate"],
        "team2_hist_overtime_win_rate": s2["hist_overtime_win_rate"],
        "team1_hist_fk_conversion_rate": s1["hist_fk_conversion_rate"],
        "team2_hist_fk_conversion_rate": s2["hist_fk_conversion_rate"],
        "team1_hist_fd_recovery_rate": s1["hist_fd_recovery_rate"],
        "team2_hist_fd_recovery_rate": s2["hist_fd_recovery_rate"],
        "team1_hist_post_plant_win_rate": s1["hist_post_plant_win_rate"],
        "team2_hist_post_plant_win_rate": s2["hist_post_plant_win_rate"],
        "team1_hist_traded_death_rate": s1["hist_traded_death_rate"],
        "team2_hist_traded_death_rate": s2["hist_traded_death_rate"],
        "team1_hist_avg_loadout": s1["hist_avg_loadout"],
        "team2_hist_avg_loadout": s2["hist_avg_loadout"],
        "team1_hist_full_buy_win_rate": s1["hist_full_buy_win_rate"],
        "team2_hist_full_buy_win_rate": s2["hist_full_buy_win_rate"],
        "team1_hist_casts_per_round": s1["hist_casts_per_round"],
        "team2_hist_casts_per_round": s2["hist_casts_per_round"],
        "team1_hist_op_kills_per_round": s1["hist_op_kills_per_round"],
        "team2_hist_op_kills_per_round": s2["hist_op_kills_per_round"],
        "team1_hist_op_poss_per_game": s1["hist_op_poss_per_game"],
        "team2_hist_op_poss_per_game": s2["hist_op_poss_per_game"],
        "team1_hist_warning_frac": s1["hist_warning_frac"],
        "team2_hist_warning_frac": s2["hist_warning_frac"],
        "team1_hist_low_rate_1hz_frac": s1["hist_low_rate_1hz_frac"],
        "team2_hist_low_rate_1hz_frac": s2["hist_low_rate_1hz_frac"],
        "team1_hist_unknown_weapon_frac": s1["hist_unknown_weapon_frac"],
        "team2_hist_unknown_weapon_frac": s2["hist_unknown_weapon_frac"],
    }
    return (row, hist)


def build_as_of_map_row(
    hist: dict[str, Any],
    *,
    team1_id: str,
    team2_id: str,
    map_id: str,
    game_order: int = 1,
) -> dict[str, Any]:
    """Construct causal PRE_MAP feature row for `map_id` strictly from pre-cutoff history."""
    s1 = hist["t1"]
    s2 = hist["t2"]
    t1_mg = s1["map_g"].get(map_id, [0, 0])
    t2_mg = s2["map_g"].get(map_id, [0, 0])
    t1_ma = s1["map_atk"].get(map_id, [0, 0])
    t1_md = s1["map_def"].get(map_id, [0, 0])
    t2_ma = s2["map_atk"].get(map_id, [0, 0])
    t2_md = s2["map_def"].get(map_id, [0, 0])
    hm = s1["h2h_by_map"].get(map_id, (0, 0))
    return {
        "team1_id": team1_id,
        "team2_id": team2_id,
        "map_id": map_id,
        "game_order": game_order,
        "prev_maps_in_series_t1_wins": 0,
        "prev_maps_in_series_t2_wins": 0,
        "team1_elo_before": s1["elo"],
        "team2_elo_before": s2["elo"],
        "diff_elo_before": round(float(s1["elo"]) - float(s2["elo"]), 3),
        "team1_last5_win_rate": s1["last5_win_rate"],
        "team2_last5_win_rate": s2["last5_win_rate"],
        "team1_hist_round_win_rate": s1["hist_round_win_rate"],
        "team2_hist_round_win_rate": s2["hist_round_win_rate"],
        "team1_player_kd_avg": s1["player_kd_avg"],
        "team2_player_kd_avg": s2["player_kd_avg"],
        "team1_map_prior_games": t1_mg[1],
        "team1_map_win_rate": _safe_rate(t1_mg[0], t1_mg[1]),
        "team2_map_prior_games": t2_mg[1],
        "team2_map_win_rate": _safe_rate(t2_mg[0], t2_mg[1]),
        "team1_map_atk_win_rate": _safe_rate(t1_ma[0], t1_ma[1]),
        "team1_map_def_win_rate": _safe_rate(t1_md[0], t1_md[1]),
        "team2_map_atk_win_rate": _safe_rate(t2_ma[0], t2_ma[1]),
        "team2_map_def_win_rate": _safe_rate(t2_md[0], t2_md[1]),
        "h2h_map_prior_games": hm[1],
        "team1_h2h_map_win_rate": _safe_rate(hm[0], hm[1]),
    }


def predict_from_bundle_row(
    card: CorpusModelCard,
    bundle: CalibratedBundle,
    row: dict[str, Any],
    *,
    team1_id: str,
    team2_id: str,
    team1_label: str,
    team2_label: str,
    cutoff_iso: str | None,
) -> PredictiveOutlook:
    """Run calibrated prediction + local explanation over a single causal feature dictionary."""
    prob = float(predict_calibrated_bundle(bundle, [row])[0])
    non_null = sum(1 for col in bundle.numeric_features if row.get(col) is not None)
    coverage = round(non_null / max(1, len(bundle.numeric_features)), 4)

    abstain = False
    abstain_reason: str | None = None
    if (
        card.prediction_task == "series"
        and not row.get("team1_has_history")
        and not row.get("team2_has_history")
    ):
        abstain = True
        abstain_reason = (
            "Both teams lack completed prior history before the requested cutoff; "
            "output reflects prior baseline with high uncertainty."
        )
    elif card.prediction_task == "map" and (
        (row.get("team1_map_prior_games") or 0) == 0 or (row.get("team2_map_prior_games") or 0) == 0
    ):
        abstain_reason = (
            "At least one team has zero prior completed games on this map before cutoff; "
            "map probability relies on overall strength features and imputed map rates."
        )

    exp = explain_single_prediction(
        bundle,
        row,
        probability=prob,
        team1_label=team1_label,
        team2_label=team2_label,
    )
    supp = tuple(
        PredictionDriver(
            feature=str(it["feature"]),
            label=str(it["label"]),
            value=it.get("value"),
            contribution=float(it["contribution"]),
            direction=str(it["direction"]),
        )
        for it in exp.get("supporting_team1_factors", [])
    )
    opp = tuple(
        PredictionDriver(
            feature=str(it["feature"]),
            label=str(it["label"]),
            value=it.get("value"),
            contribution=float(it["contribution"]),
            direction=str(it["direction"]),
        )
        for it in exp.get("supporting_team2_factors", [])
    )
    val_m = card.validation_metrics or {}
    return PredictiveOutlook(
        available=True,
        context_name=card.prediction_context,
        model_id=card.model_id,
        model_family=card.model_family,
        model_version=card.model_version,
        source_label=SourceLabel(card.source_label),
        team1_id=team1_id,
        team2_id=team2_id,
        team1_win_probability=round(prob, 4),
        team2_win_probability=round(1.0 - prob, 4),
        predicted_winner_team_id=team1_id if prob >= 0.5 else team2_id,
        abstain_recommended=abstain,
        abstain_reason=abstain_reason,
        feature_coverage=coverage,
        historical_cutoff=cutoff_iso,
        attribution_method=str(exp.get("attribution_method")),
        supporting_factors=supp,
        opposing_factors=opp,
        missing_features=tuple(str(f) for f in exp.get("missing_features", ())),
        calibration_summary={
            "method": card.calibration_configuration.get("method"),
            "validation_ece_10bin": val_m.get("ece_10bin"),
            "validation_brier": val_m.get("brier_score"),
            "validation_log_loss": val_m.get("log_loss"),
            "validation_roc_auc": val_m.get("roc_auc"),
        },
        limitations=tuple(card.limitations)
        + ("Feature attributions represent model associations, not causal tactical effects.",),
    )


def unavailable_outlook(
    *,
    context_name: str,
    source_label: SourceLabel,
    team1_id: str,
    team2_id: str,
    reason: str,
    cutoff_iso: str | None = None,
) -> PredictiveOutlook:
    """Return explicit degraded outlook when model artifact is missing or incompatible."""
    return PredictiveOutlook(
        available=False,
        context_name=context_name,
        source_label=source_label,
        team1_id=team1_id,
        team2_id=team2_id,
        historical_cutoff=cutoff_iso,
        unavailable_reason=reason,
        limitations=(reason, "Descriptive scouting intelligence remains available."),
    )
