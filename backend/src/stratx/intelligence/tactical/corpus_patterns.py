"""Baseline-anchored tactical pattern discovery, FDR weakness screening, and scouting reports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from stratx.intelligence.tactical.confidence import (
    benjamini_hochberg_fdr,
    clustered_proportion_pvalue,
    clustered_series_bootstrap_ci,
    cohens_h,
    two_proportion_pvalue,
    wilson_interval,
)
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.models import (
    CorpusMetric,
    CorpusPatternFinding,
    CorpusPlayerProfile,
    CorpusScoutingReport,
    CorpusSpatialDensity,
    CorpusTeamOverview,
    CorpusWeaknessFinding,
    TacticalFilters,
)
from stratx.repositories.tactical_queries import TacticalQuerySpec

_MIN_PATTERN_SAMPLES = 10
_MIN_PATTERN_SERIES = 2
_MIN_WEAKNESS_SAMPLES = 15
_MIN_WEAKNESS_SERIES = 3

_UNAVAILABLE_CAPABILITIES: tuple[dict[str, str], ...] = (
    {
        "capability": "bombsite_preference_analysis",
        "status": "NOT_SUPPORTED",
        "reason": "Official STL feeds omit A/B/C site identifiers and site polygon boundaries.",
    },
    {
        "capability": "continuous_rotation_detection",
        "status": "NOT_SUPPORTED",
        "reason": "Continuous full-round trajectory telemetry is absent from official STL data.",
    },
    {
        "capability": "tactical_map_control_scoring",
        "status": "NOT_SUPPORTED",
        "reason": "Presence at discrete event/cast timestamps does not establish area control.",
    },
    {
        "capability": "confirmed_utility_landing_locations",
        "status": "NOT_SUPPORTED",
        "reason": "Ability spatial supplement records caster origin and aim only, not landings.",
    },
)


def _fetch_corpus_baselines(engine: CorpusTacticalEngine) -> dict[str, tuple[int, int]]:
    """Compute global corpus proportion baselines `(successes, trials)` once per snapshot."""
    eco_max = engine.economy_cfg.eco_max_loadout
    full_min = engine.economy_cfg.full_buy_min_loadout

    def _compute() -> dict[str, tuple[int, int]]:
        repo = engine.repository
        r_row = repo.fetch_duckdb(
            """
            SELECT
                SUM(CASE WHEN tr.side = 'ATTACK' THEN 1 ELSE 0 END) AS atk_n,
                SUM(CASE WHEN tr.side = 'ATTACK' AND tr.won THEN 1 ELSE 0 END) AS atk_w,
                SUM(CASE WHEN tr.side = 'DEFENCE' THEN 1 ELSE 0 END) AS def_n,
                SUM(CASE WHEN tr.side = 'DEFENCE' AND tr.won THEN 1 ELSE 0 END) AS def_w,
                SUM(CASE WHEN tr.is_pistol THEN 1 ELSE 0 END) AS pis_n,
                SUM(CASE WHEN tr.is_pistol AND tr.won THEN 1 ELSE 0 END) AS pis_w
            FROM team_round_performance tr
            """
        )[0]
        duel_row = repo.fetch_duckdb(
            """
            WITH rk AS (
                SELECT
                    ce.round_id,
                    pp.team_id AS actor_team,
                    ROW_NUMBER() OVER (
                        PARTITION BY ce.round_id
                        ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                    ) AS rn
                FROM combat_events ce
                LEFT JOIN player_performances pp
                    ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                WHERE ce.event_type = 'KILL'
            )
            SELECT
                COUNT(*) AS fk_n,
                SUM(CASE WHEN r.winner_team_id = rk.actor_team THEN 1 ELSE 0 END) AS fk_conv
            FROM rk
            INNER JOIN rounds r ON r.round_id = rk.round_id
            WHERE rk.rn = 1 AND rk.actor_team IS NOT NULL
            """
        )[0]
        pp_row = repo.fetch_duckdb(
            """
            WITH pr AS (
                SELECT DISTINCT round_id FROM combat_events WHERE event_type = 'SPIKE_PLANT'
            )
            SELECT
                COUNT(*) AS pp_n,
                SUM(CASE WHEN tr.side = 'ATTACK' AND tr.won THEN 1 ELSE 0 END) AS atk_pp_w,
                SUM(CASE WHEN tr.side = 'DEFENCE' AND tr.won THEN 1 ELSE 0 END) AS def_pp_w
            FROM pr
            INNER JOIN team_round_performance tr ON tr.round_id = pr.round_id
            WHERE tr.side IN ('ATTACK', 'DEFENCE')
            """
        )[0]
        econ_row = repo.fetch_duckdb(
            """
            SELECT
                SUM(CASE WHEN NOT r.is_pistol AND e.credits_spent >= ? THEN 1 ELSE 0 END)
                    AS full_n,
                SUM(CASE WHEN NOT r.is_pistol AND e.credits_spent >= ?
                    AND r.winner_team_id = e.team_id THEN 1 ELSE 0 END) AS full_w,
                SUM(CASE WHEN NOT r.is_pistol AND e.credits_spent < ? THEN 1 ELSE 0 END)
                    AS eco_n,
                SUM(CASE WHEN NOT r.is_pistol AND e.credits_spent < ?
                    AND r.winner_team_id = e.team_id THEN 1 ELSE 0 END) AS eco_w
            FROM economy_events e
            INNER JOIN rounds r ON r.round_id = e.round_id
            """,
            (full_min, full_min, eco_max, eco_max),
        )[0]
        pp_pairs = int(pp_row.get("pp_n") or 0) // 2
        return {
            "attack_round_win_rate": (int(r_row.get("atk_w") or 0), int(r_row.get("atk_n") or 0)),
            "defence_round_win_rate": (int(r_row.get("def_w") or 0), int(r_row.get("def_n") or 0)),
            "pistol_round_win_rate": (int(r_row.get("pis_w") or 0), int(r_row.get("pis_n") or 0)),
            "first_kill_round_conversion": (
                int(duel_row.get("fk_conv") or 0),
                int(duel_row.get("fk_n") or 0),
            ),
            "round_recovery_after_first_death": (
                int(duel_row.get("fk_n") or 0) - int(duel_row.get("fk_conv") or 0),
                int(duel_row.get("fk_n") or 0),
            ),
            "attack_post_plant_win_rate": (int(pp_row.get("atk_pp_w") or 0), pp_pairs),
            "defence_post_plant_win_rate": (int(pp_row.get("def_pp_w") or 0), pp_pairs),
            "full_buy_win_rate": (
                int(econ_row.get("full_w") or 0),
                int(econ_row.get("full_n") or 0),
            ),
            "eco_win_rate": (int(econ_row.get("eco_w") or 0), int(econ_row.get("eco_n") or 0)),
            "default_even": (1, 2),
        }

    res, _ = engine.repository.cached_query(
        "corpus_baselines",
        TacticalQuerySpec(),
        _compute,
        extra_key=f"{eco_max}:{full_min}",
    )
    assert isinstance(res, dict)
    return res


def _fetch_series_clusters_for_team(
    engine: CorpusTacticalEngine,
    filters: TacticalFilters,
) -> dict[str, list[tuple[int, int]]]:
    """Compute per-series `(wins, trials)` clusters across round, duel, post-plant, eco & maps."""
    tid = filters.team_id or ""
    eco_max = engine.economy_cfg.eco_max_loadout
    full_min = engine.economy_cfg.full_buy_min_loadout
    trade_win = float(engine.phase_cfg.trade_window_seconds)
    spec = TacticalQuerySpec(
        team_id=filters.team_id,
        opponent_id=filters.opponent_id,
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
        quality_mode=filters.quality_mode,
    )

    def _compute() -> dict[str, list[tuple[int, int]]]:
        repo = engine.repository
        ctes, params = repo.build_scope_ctes(
            spec,
            econ_eco_max=eco_max,
            econ_full_min=full_min,
        )
        clusters: dict[str, list[tuple[int, int]]] = {}

        side_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                sr.series_id,
                UPPER(CASE WHEN sr.team1_id = ? THEN sr.team1_side ELSE sr.team2_side END) AS side,
                sr.is_pistol,
                COUNT(*) AS n_rounds,
                SUM(CASE WHEN sr.winner_team_id = ? THEN 1 ELSE 0 END) AS n_wins
            FROM scoped_rounds sr
            GROUP BY 1, 2, 3
            """,
            [*params, tid, tid],
        )
        atk_s: dict[str, list[int]] = {}
        def_s: dict[str, list[int]] = {}
        pis_s: dict[str, list[int]] = {}
        for r in side_rows:
            sid = str(r["series_id"])
            nw, nr = int(r["n_wins"]), int(r["n_rounds"])
            side_val = str(r.get("side") or "")
            if side_val == "ATTACK":
                cur = atk_s.setdefault(sid, [0, 0])
                cur[0] += nw
                cur[1] += nr
            elif side_val == "DEFENCE":
                cur = def_s.setdefault(sid, [0, 0])
                cur[0] += nw
                cur[1] += nr
            if bool(r["is_pistol"]):
                cur = pis_s.setdefault(sid, [0, 0])
                cur[0] += nw
                cur[1] += nr
        clusters["attack_round_win_rate"] = [(v[0], v[1]) for v in atk_s.values() if v[1] > 0]
        clusters["defence_round_win_rate"] = [(v[0], v[1]) for v in def_s.values() if v[1] > 0]
        clusters["pistol_round_win_rate"] = [(v[0], v[1]) for v in pis_s.values() if v[1] > 0]

        duel_rows = repo.fetch_duckdb(
            f"""
            {ctes},
            rk AS (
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
            fk AS (
                SELECT rk.series_id, rk.actor_team_id, (sr.winner_team_id = ?) AS team_won
                FROM rk
                INNER JOIN scoped_rounds sr ON sr.round_id = rk.round_id
                WHERE rk.kill_rn = 1 AND rk.actor_team_id IS NOT NULL
            ),
            trades AS (
                SELECT DISTINCT k1.combat_event_id, k1.series_id
                FROM rk k1
                INNER JOIN rk k2
                    ON k2.round_id = k1.round_id
                    AND k2.occurred_at > k1.occurred_at
                    AND EXTRACT(EPOCH FROM (k2.occurred_at - k1.occurred_at)) <= ?
                    AND k2.actor_team_id = k1.target_team_id
                    AND k2.target_player_id = k1.actor_player_id
                WHERE k1.target_team_id = ?
            )
            SELECT
                ss.series_id,
                COALESCE((SELECT COUNT(*) FROM fk WHERE fk.series_id = ss.series_id
                    AND fk.actor_team_id = ?), 0) AS fk_att,
                COALESCE((SELECT SUM(CASE WHEN fk.team_won THEN 1 ELSE 0 END)
                    FROM fk WHERE fk.series_id = ss.series_id AND fk.actor_team_id = ?), 0)
                    AS fk_win,
                COALESCE((SELECT COUNT(*) FROM fk WHERE fk.series_id = ss.series_id
                    AND fk.actor_team_id != ?), 0) AS fd_ev,
                COALESCE((SELECT SUM(CASE WHEN fk.team_won THEN 1 ELSE 0 END)
                    FROM fk WHERE fk.series_id = ss.series_id AND fk.actor_team_id != ?), 0)
                    AS fd_win,
                COALESCE((SELECT COUNT(*) FROM rk WHERE rk.series_id = ss.series_id
                    AND rk.target_team_id = ?), 0) AS deaths,
                COALESCE((SELECT COUNT(*) FROM trades WHERE trades.series_id = ss.series_id), 0)
                    AS traded
            FROM scoped_series ss
            ORDER BY ss.series_id
            """,
            [*params, tid, trade_win, tid, tid, tid, tid, tid, tid],
        )
        clusters["opening_duel_win_rate"] = [
            (int(r["fk_att"]), int(r["fk_att"]) + int(r["fd_ev"]))
            for r in duel_rows
            if int(r["fk_att"]) + int(r["fd_ev"]) > 0
        ]
        clusters["first_kill_round_conversion"] = [
            (int(r["fk_win"]), int(r["fk_att"])) for r in duel_rows if int(r["fk_att"]) > 0
        ]
        clusters["round_recovery_after_first_death"] = [
            (int(r["fd_win"]), int(r["fd_ev"])) for r in duel_rows if int(r["fd_ev"]) > 0
        ]
        clusters["traded_death_rate"] = [
            (int(r["traded"]), int(r["deaths"])) for r in duel_rows if int(r["deaths"]) > 0
        ]

        pp_rows = repo.fetch_duckdb(
            f"""
            {ctes},
            planted AS (
                SELECT DISTINCT round_id FROM combat_events WHERE event_type = 'SPIKE_PLANT'
            )
            SELECT
                sr.series_id,
                UPPER(CASE WHEN sr.team1_id = ? THEN sr.team1_side ELSE sr.team2_side END) AS side,
                COUNT(*) AS n_pp,
                SUM(CASE WHEN sr.winner_team_id = ? THEN 1 ELSE 0 END) AS w_pp
            FROM scoped_rounds sr
            INNER JOIN planted p ON p.round_id = sr.round_id
            GROUP BY 1, 2
            """,
            [*params, tid, tid],
        )
        clusters["attack_post_plant_win_rate"] = [
            (int(r["w_pp"]), int(r["n_pp"]))
            for r in pp_rows
            if str(r.get("side") or "") == "ATTACK" and int(r["n_pp"]) > 0
        ]
        clusters["defence_post_plant_win_rate"] = [
            (int(r["w_pp"]), int(r["n_pp"]))
            for r in pp_rows
            if str(r.get("side") or "") == "DEFENCE" and int(r["n_pp"]) > 0
        ]

        econ_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                sr.series_id,
                CASE
                    WHEN NOT sr.is_pistol AND ee.credits_spent >= ? THEN 'FULL_BUY'
                    WHEN NOT sr.is_pistol AND ee.credits_spent < ? THEN 'ECO'
                    ELSE 'OTHER'
                END AS tier,
                COUNT(*) AS n_r,
                SUM(CASE WHEN sr.winner_team_id = ? THEN 1 ELSE 0 END) AS w_r
            FROM scoped_rounds sr
            INNER JOIN economy_events ee ON ee.round_id = sr.round_id AND ee.team_id = ?
            GROUP BY 1, 2
            """,
            [*params, full_min, eco_max, tid, tid],
        )
        clusters["economy_full_buy_win_rate"] = [
            (int(r["w_r"]), int(r["n_r"]))
            for r in econ_rows
            if str(r["tier"]) == "FULL_BUY" and int(r["n_r"]) > 0
        ]
        clusters["economy_eco_win_rate"] = [
            (int(r["w_r"]), int(r["n_r"]))
            for r in econ_rows
            if str(r["tier"]) == "ECO" and int(r["n_r"]) > 0
        ]

        map_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                sg.map_id,
                sg.series_id,
                COUNT(*) AS n_g,
                SUM(CASE WHEN sg.winner_team_id = ? THEN 1 ELSE 0 END) AS w_g
            FROM scoped_games sg
            GROUP BY 1, 2
            """,
            [*params, tid],
        )
        by_map: dict[str, list[tuple[int, int]]] = {}
        for r in map_rows:
            mid = str(r["map_id"])
            by_map.setdefault(mid, []).append((int(r["w_g"]), int(r["n_g"])))
        for mid, cl in by_map.items():
            clusters[f"map_win_rate_{mid}"] = cl

        return clusters

    res, _ = engine.repository.cached_query(
        "metric_series_clusters",
        spec,
        _compute,
        extra_key=f"{eco_max}:{full_min}:{trade_win}",
    )
    assert isinstance(res, dict)
    return res


def _collect_candidates(
    overview: CorpusTeamOverview,
    economy_tiers: dict[str, tuple[int, int]],
    post_plant: tuple[int, int, int, int],
    baselines: dict[str, tuple[int, int]],
    series_clusters: dict[str, list[tuple[int, int]]],
) -> list[dict[str, Any]]:
    by_name: dict[str, CorpusMetric] = {m.name: m for m in overview.metrics}
    candidates: list[dict[str, Any]] = []

    checks = (
        ("attack_round_win_rate", "Attack round win rate vs corpus attack baseline", "Corpus ATK"),
        (
            "defence_round_win_rate",
            "Defence round win rate vs corpus defence baseline",
            "Corpus DEF",
        ),
        (
            "pistol_round_win_rate",
            "Pistol round win rate vs corpus pistol baseline",
            "Corpus Pistol",
        ),
        (
            "first_kill_round_conversion",
            "First-kill conversion vs corpus FK conversion baseline",
            "Corpus FK Conv",
        ),
        (
            "round_recovery_after_first_death",
            "First-death recovery vs corpus recovery baseline",
            "Corpus FD Rec",
        ),
        ("opening_duel_win_rate", "Opening duel win rate vs 50% expectation", "50% Even Duel"),
        ("traded_death_rate", "Traded death rate (<=5s convention) vs 20% screen", "20% Trade Ref"),
    )
    for metric_name, title, b_label in checks:
        metric = by_name.get(metric_name)
        if metric is None:
            continue
        k1 = int(metric.numerator or 0)
        n1 = int(metric.denominator or 0)
        if metric_name == "traded_death_rate":
            k2, n2 = 200, 1000
        else:
            k2, n2 = baselines.get(metric_name, (1, 2))
        cl = series_clusters.get(metric_name, [])
        candidates.append(
            {
                "id": metric_name,
                "title": title,
                "metric_name": metric_name,
                "k1": k1,
                "n1": n1,
                "series_n": len(cl) if cl else metric.independent_series_count,
                "k2": k2,
                "n2": n2,
                "b_label": b_label,
                "wilson": metric.wilson_95_interval,
                "clustered_ci": metric.clustered_bootstrap_95_interval
                or clustered_series_bootstrap_ci(cl),
                "series_clusters": cl,
                "evidence_ids": metric.evidence_series_ids,
            }
        )

    atk_pp_w, atk_pp_n, def_pp_w, def_pp_n = post_plant
    for m_name, k1, n1, b_key, title, b_label in (
        (
            "attack_post_plant_win_rate",
            atk_pp_w,
            atk_pp_n,
            "attack_post_plant_win_rate",
            "Attack post-plant win rate vs corpus post-plant baseline",
            "Corpus ATK Post-Plant",
        ),
        (
            "defence_post_plant_win_rate",
            def_pp_w,
            def_pp_n,
            "defence_post_plant_win_rate",
            "Defence post-plant win rate vs corpus post-plant baseline",
            "Corpus DEF Post-Plant",
        ),
    ):
        k2, n2 = baselines[b_key]
        cl = series_clusters.get(m_name, [])
        candidates.append(
            {
                "id": m_name,
                "title": title,
                "metric_name": m_name,
                "k1": k1,
                "n1": n1,
                "series_n": len(cl) if cl else overview.series_played,
                "k2": k2,
                "n2": n2,
                "b_label": b_label,
                "wilson": wilson_interval(k1, n1),
                "clustered_ci": clustered_series_bootstrap_ci(cl),
                "series_clusters": cl,
                "evidence_ids": tuple(str(r["series_id"]) for r in overview.recent_series),
            }
        )

    for tier_name, b_key, label in (
        ("FULL_BUY", "full_buy_win_rate", "Corpus Full-Buy"),
        ("ECO", "eco_win_rate", "Corpus Eco"),
    ):
        k1, n1 = economy_tiers.get(tier_name, (0, 0))
        k2, n2 = baselines[b_key]
        cid = f"economy_{tier_name.lower()}_win_rate"
        cl = series_clusters.get(cid, [])
        candidates.append(
            {
                "id": cid,
                "title": f"{tier_name} win rate vs {label.lower()} baseline",
                "metric_name": cid,
                "k1": k1,
                "n1": n1,
                "series_n": len(cl) if cl else overview.series_played,
                "k2": k2,
                "n2": n2,
                "b_label": label,
                "wilson": wilson_interval(k1, n1),
                "clustered_ci": clustered_series_bootstrap_ci(cl),
                "series_clusters": cl,
                "evidence_ids": tuple(str(r["series_id"]) for r in overview.recent_series),
            }
        )
    return candidates


def _candidate_pvalue(cand: dict[str, Any]) -> tuple[float | None, float | None]:
    """Use series-clustered Taylor-linearized test whenever >=2 series clusters exist."""
    cl = cand.get("series_clusters") or []
    if len(cl) >= 2:
        return clustered_proportion_pvalue(cl, int(cand["k2"]), int(cand["n2"]))
    return (
        two_proportion_pvalue(int(cand["k1"]), int(cand["n1"]), int(cand["k2"]), int(cand["n2"])),
        None,
    )


def detect_corpus_patterns(
    engine: CorpusTacticalEngine,
    filters: TacticalFilters,
) -> tuple[CorpusPatternFinding, ...]:
    """Identify statistically measurable tactical tendencies vs verified STL baselines."""
    overview = engine.team_profile(filters)
    econ = engine.economy_analysis(filters)
    pp = engine.post_plant_and_phase_analysis(filters)
    baselines = _fetch_corpus_baselines(engine)
    series_clusters = _fetch_series_clusters_for_team(engine, filters)

    econ_tiers = {t.category: (t.wins, t.rounds_count) for t in econ.tiers}
    candidates = _collect_candidates(
        overview,
        econ_tiers,
        (
            pp.attack_post_plant_wins,
            pp.attack_planted_rounds,
            pp.defence_post_plant_wins,
            pp.defence_opponent_planted_rounds,
        ),
        baselines,
        series_clusters,
    )
    p_deff = [_candidate_pvalue(c) for c in candidates]
    p_vals = [pd[0] for pd in p_deff]
    adj_p = benjamini_hochberg_fdr(p_vals)

    findings: list[CorpusPatternFinding] = []
    for cand, p_val, q_val in zip(candidates, p_vals, adj_p, strict=True):
        n1, k1 = int(cand["n1"]), int(cand["k1"])
        n2, k2 = int(cand["n2"]), int(cand["k2"])
        if n1 < _MIN_PATTERN_SAMPLES or int(cand["series_n"]) < _MIN_PATTERN_SERIES or n2 <= 0:
            continue
        obs = round(k1 / n1, 6)
        base = round(k2 / n2, 6)
        eff = cohens_h(obs, base)
        if abs(eff) < 0.12:
            continue
        findings.append(
            CorpusPatternFinding(
                pattern_id=str(cand["id"]),
                title=str(cand["title"]),
                metric_name=str(cand["metric_name"]),
                observed_value=obs,
                baseline_value=base,
                effect_size_h=eff,
                sample_size=n1,
                independent_series_count=int(cand["series_n"]),
                wilson_95_interval=cand["wilson"],
                clustered_bootstrap_95_interval=cand["clustered_ci"],
                p_value=p_val,
                adjusted_p_value=q_val,
                effective_filters=filters,
                evidence_series_ids=cand["evidence_ids"][:25],
                quality_summary=overview.quality_coverage,
                limitations=(
                    "Statistical deviation from baseline does not prove tactical intent.",
                ),
            )
        )
    findings.sort(key=lambda item: (-abs(item.effect_size_h), item.pattern_id))
    return tuple(findings)


def detect_corpus_weaknesses(
    engine: CorpusTacticalEngine,
    filters: TacticalFilters,
) -> tuple[CorpusWeaknessFinding, ...]:
    """Run FDR-controlled vulnerability screening with explicit evidence classifications."""
    overview = engine.team_profile(filters)
    econ = engine.economy_analysis(filters)
    pp = engine.post_plant_and_phase_analysis(filters)
    baselines = _fetch_corpus_baselines(engine)
    series_clusters = _fetch_series_clusters_for_team(engine, filters)

    econ_tiers = {t.category: (t.wins, t.rounds_count) for t in econ.tiers}
    candidates = _collect_candidates(
        overview,
        econ_tiers,
        (
            pp.attack_post_plant_wins,
            pp.attack_planted_rounds,
            pp.defence_post_plant_wins,
            pp.defence_opponent_planted_rounds,
        ),
        baselines,
        series_clusters,
    )
    # Include map-specific win-rate vulnerability screen against 50% baseline.
    for m_row in overview.map_breakdown:
        cl_id = f"map_win_rate_{m_row.map_id}"
        cl = series_clusters.get(cl_id, [])
        candidates.append(
            {
                "id": cl_id,
                "title": f"Map performance on {m_row.map_id}",
                "metric_name": f"map_win_rate:{m_row.map_id}",
                "k1": m_row.games_won,
                "n1": m_row.games_played,
                "series_n": len(cl) if cl else m_row.games_played,
                "k2": 1,
                "n2": 2,
                "b_label": "50% Map Parity",
                "wilson": wilson_interval(m_row.games_won, m_row.games_played),
                "clustered_ci": clustered_series_bootstrap_ci(cl),
                "series_clusters": cl,
                "evidence_ids": tuple(str(r["series_id"]) for r in overview.recent_series),
                "min_n": 4,
                "min_s": 2,
            }
        )

    p_deff = [_candidate_pvalue(c) for c in candidates]
    p_vals = [pd[0] for pd in p_deff]
    deffs = [pd[1] for pd in p_deff]
    adj_p = benjamini_hochberg_fdr(p_vals)

    results: list[CorpusWeaknessFinding] = []
    for cand, p_val, deff_val, q_val in zip(candidates, p_vals, deffs, adj_p, strict=True):
        n1, k1 = int(cand["n1"]), int(cand["k1"])
        n2, k2 = int(cand["n2"]), int(cand["k2"])
        s_cnt = int(cand["series_n"])
        min_n = int(cand.get("min_n", _MIN_WEAKNESS_SAMPLES))
        min_s = int(cand.get("min_s", _MIN_WEAKNESS_SERIES))

        obs = round(k1 / n1, 6) if n1 > 0 else None
        base = round(k2 / n2, 6) if n2 > 0 else None
        eff = cohens_h(obs, base) if obs is not None and base is not None else None

        classification: Literal[
            "SUPPORTED_OBSERVATION",
            "POTENTIAL_VULNERABILITY",
            "INSUFFICIENT_EVIDENCE",
            "NOT_ASSESSABLE",
        ]
        if n1 == 0 or obs is None or base is None or eff is None:
            classification = "NOT_ASSESSABLE"
            rationale = "Zero eligible observations under current filters."
        elif n1 < min_n or s_cnt < min_s:
            classification = "INSUFFICIENT_EVIDENCE"
            rationale = (
                f"Observed sample (n={n1}, series={s_cnt}) falls below minimum threshold "
                f"(n>={min_n}, series>={min_s})."
            )
        elif eff <= -0.15 and (q_val is not None and q_val <= 0.15):
            classification = "POTENTIAL_VULNERABILITY"
            deff_note = f", series DEFF={deff_val:.2f}" if deff_val is not None else ""
            rationale = (
                f"Team rate {obs:.3f} trails {cand['b_label']} ({base:.3f}) with Cohen's "
                f"h={eff:.3f} (clustered FDR q={q_val:.4f}{deff_note})."
            )
        else:
            classification = "SUPPORTED_OBSERVATION"
            deff_note = f", series DEFF={deff_val:.2f}" if deff_val is not None else ""
            rationale = (
                f"Adequate sample (n={n1}, series={s_cnt}); no statistically significant negative "
                f"vulnerability vs {cand['b_label']} ({base:.3f}{deff_note})."
            )

        lim_note = (
            "Significance uses series-clustered ratio variance with Benjamini-Hochberg FDR "
            f"(design effect DEFF={deff_val:.2f})."
            if deff_val is not None
            else "Fewer than 2 independent series clusters available; variance unestimable."
        )
        results.append(
            CorpusWeaknessFinding(
                weakness_id=str(cand["id"]),
                metric_name=str(cand["metric_name"]),
                classification=classification,
                observed_value=obs,
                baseline_value=base,
                baseline_label=str(cand["b_label"]),
                effect_size_h=eff,
                sample_size=n1,
                independent_series_count=s_cnt,
                wilson_95_interval=cand["wilson"],
                clustered_bootstrap_95_interval=cand["clustered_ci"],
                p_value=p_val,
                adjusted_p_value=q_val,
                evidence_series_ids=cand["evidence_ids"][:25],
                rationale=rationale,
                limitations=(lim_note,),
            )
        )

    order_map = {
        "POTENTIAL_VULNERABILITY": 0,
        "SUPPORTED_OBSERVATION": 1,
        "INSUFFICIENT_EVIDENCE": 2,
        "NOT_ASSESSABLE": 3,
    }
    results.sort(
        key=lambda item: (
            order_map[item.classification],
            -(abs(item.effect_size_h or 0.0)),
            item.weakness_id,
        )
    )
    return tuple(results)


def build_corpus_scouting_report(
    engine: CorpusTacticalEngine,
    filters: TacticalFilters,
    *,
    include_charts: bool = False,
    include_predictions: bool = False,
) -> CorpusScoutingReport:
    """Assemble full-corpus deterministic opponent scouting report."""
    overview = engine.team_profile(filters)
    econ = engine.economy_analysis(filters)
    post_plant = engine.post_plant_and_phase_analysis(filters)
    patterns = detect_corpus_patterns(engine, filters)
    weaknesses = detect_corpus_weaknesses(engine, filters)

    # Query top <= 8 active team players using per-match historical attribution
    repo = engine.repository
    ctes, params = repo.build_scope_ctes(
        TacticalQuerySpec(
            team_id=filters.team_id,
            opponent_id=filters.opponent_id,
            tournament_id=filters.tournament_id,
            series_id=filters.series_id,
            map_id=filters.map_id,
            season=filters.season,
            patch=filters.patch,
            starts_after=filters.starts_after,
            starts_before=filters.starts_before,
            ends_before=filters.ends_before,
            last_series=filters.last_series,
            quality_mode=filters.quality_mode,
        )
    )
    roster_rows = repo.fetch_duckdb(
        f"""
        {ctes}
        SELECT pp.player_id, COUNT(*) AS games_played
        FROM player_performances pp
        INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
        WHERE pp.team_id = ?
        GROUP BY pp.player_id
        ORDER BY games_played DESC, pp.player_id ASC
        LIMIT 8
        """,
        [*params, filters.team_id],
    )
    player_profiles: list[CorpusPlayerProfile] = []
    for row in roster_rows:
        p_filters = filters.model_copy(update={"player_id": str(row["player_id"])})
        player_profiles.append(engine.player_profile(str(row["player_id"]), filters=p_filters))

    spatial_summary: CorpusSpatialDensity | None = None
    target_map = filters.map_id or (
        overview.map_breakdown[0].map_id if overview.map_breakdown else None
    )
    if target_map is not None:
        try:
            spatial_summary = engine.spatial_density(
                filters.model_copy(update={"map_id": target_map}),
                layer="cast_origin",
                grid_size=16,
            )
        except Exception:
            spatial_summary = None

    vuln_cnt = sum(1 for w in weaknesses if w.classification == "POTENTIAL_VULNERABILITY")
    exec_summary = (
        f"{overview.team_name} ({overview.team_id}): {overview.series_won}/"
        f"{overview.series_played} series, {overview.games_won}/{overview.games_played} games, "
        f"{overview.rounds_won}/{overview.rounds_played} rounds across "
        f"{len(overview.map_breakdown)} maps under {overview.source_label.value}. "
        f"{len(patterns)} statistical tendencies and "
        f"{vuln_cnt} FDR-screened potential vulnerabilities detected."
    )

    report = CorpusScoutingReport(
        source_label=overview.source_label,
        dataset_commit_sha=overview.dataset_commit_sha,
        generated_at=datetime.now(UTC).isoformat(),
        executive_summary=exec_summary,
        team_overview=overview,
        player_profiles=tuple(player_profiles),
        economy_analysis=econ,
        post_plant_analysis=post_plant,
        spatial_summary=spatial_summary,
        patterns=patterns,
        weaknesses=weaknesses,
        unavailable_capabilities=_UNAVAILABLE_CAPABILITIES,
        chart_paths=(),
        limitations=overview.limitations,
    )

    if include_charts:
        from stratx.intelligence.tactical.visualizations import generate_tactical_charts

        charts_dir = repo.paths.root / "tactical_reports" / overview.team_id / "charts"
        weapon_spatial: CorpusSpatialDensity | None = None
        if target_map is not None:
            try:
                weapon_spatial = engine.spatial_density(
                    filters.model_copy(update={"map_id": target_map}),
                    layer="weapon_possession",
                    grid_size=16,
                )
            except Exception:
                weapon_spatial = None
        chart_paths = generate_tactical_charts(
            report, weapon_spatial=weapon_spatial, charts_dir=charts_dir
        )
        report = report.model_copy(update={"chart_paths": chart_paths})

    if include_predictions:
        pred_block = _optional_predictive_intelligence(engine, filters, overview)
        report = report.model_copy(update={"predictive_intelligence": pred_block})
    return report


def _optional_predictive_intelligence(
    engine: CorpusTacticalEngine,
    filters: TacticalFilters,
    overview: CorpusTeamOverview,
) -> dict[str, object]:
    """Attach optional ML predictions while keeping deterministic reports independent."""
    try:
        from stratx.ml.corpus_service import CorpusMLService
        from stratx.ml.inference import predict_standardized

        ml_svc = CorpusMLService(engine._settings, paths=engine.repository.paths)
        cards = [
            c
            for c in ml_svc.registry.list_cards()
            if c.prediction_task == "series"
            and c.lifecycle_state in {"APPROVED_FOR_INFERENCE", "SELECTED"}
        ]
        if not cards:
            return {
                "available": False,
                "reason": "No APPROVED_FOR_INFERENCE or SELECTED series model in local registry.",
                "deterministic_scouting_unaffected": True,
            }
        cards.sort(
            key=lambda c: (
                0 if c.lifecycle_state == "APPROVED_FOR_INFERENCE" else 1,
                float((c.validation_metrics or {}).get("log_loss", 99.0)),
            )
        )
        card = cards[0]
        if filters.opponent_id:
            from stratx.intelligence.unified.context_adapters import build_as_of_series_row
            from stratx.ml.corpus_explain import explain_single_prediction
            from stratx.ml.corpus_models import predict_calibrated_bundle

            _, bundle = ml_svc.registry.load_bundle(card.model_id)
            row, meta = build_as_of_series_row(
                engine.repository.paths,
                engine._settings,
                team1_id=overview.team_id,
                team2_id=filters.opponent_id,
                cutoff_at=filters.ends_before,
                tournament_id=filters.tournament_id,
                quality_mode=filters.quality_mode,
            )
            prob = float(predict_calibrated_bundle(bundle, [row])[0])
            expl = explain_single_prediction(
                bundle,
                row,
                probability=prob,
                team1_label=overview.team_name,
                team2_label=filters.opponent_id,
            )
            return {
                "available": True,
                "mode": "MATCHUP_AS_OF_PREDICTION",
                "model_id": card.model_id,
                "model_version": card.model_version,
                "model_family": card.model_family,
                "promotion_status": card.lifecycle_state,
                "calibration_method": bundle.calibration_method,
                "historical_baseline_elo_win_prob": row.get("elo_expected_team1_win"),
                "predicted_win_probability": round(prob, 4),
                "validation_performance": {
                    "accuracy": card.validation_metrics.get("accuracy"),
                    "roc_auc": card.validation_metrics.get("roc_auc"),
                    "log_loss": card.validation_metrics.get("log_loss"),
                    "ece_10bin": card.validation_metrics.get("ece_10bin"),
                },
                "top_contributing_features": expl.get("supporting_team1_factors", [])[:4],
                "feature_coverage": meta.get("feature_coverage"),
                "supporting_evidence": [
                    f"team:{overview.team_id}",
                    f"opponent:{filters.opponent_id}",
                ],
                "limitations": list(card.limitations),
            }

        # No opponent specified: find latest series for this team in store for context
        s_rows = ml_svc.manager.load_table_rows("series_features")
        team_rows = [
            r
            for r in s_rows
            if str(r.get("team1_id")) == overview.team_id
            or str(r.get("team2_id")) == overview.team_id
        ]
        if not team_rows:
            return {
                "available": False,
                "reason": f"No series_features rows found for team `{overview.team_id}`.",
                "deterministic_scouting_unaffected": True,
            }
        team_rows.sort(key=lambda r: (r["target_starts_at"], str(r["series_id"])))
        latest = team_rows[-1]
        std_pred = predict_standardized(
            engine._settings,
            model_id=card.model_id,
            target_id=str(latest["series_id"]),
            paths=engine.repository.paths,
        )
        return {
            "available": std_pred.availability_status.startswith("AVAILABLE"),
            "mode": "LATEST_SERIES_RETROSPECTIVE_OUTLOOK",
            "model_id": card.model_id,
            "model_version": card.model_version,
            "model_family": card.model_family,
            "promotion_status": card.lifecycle_state,
            "target_series_id": latest["series_id"],
            "team1_id": latest["team1_id"],
            "team2_id": latest["team2_id"],
            "historical_baseline_elo_win_prob": latest.get("elo_expected_team1_win"),
            "predicted_probabilities": std_pred.predicted_probabilities,
            "calibration_status": std_pred.calibration_status,
            "validation_performance": {
                "accuracy": card.validation_metrics.get("accuracy"),
                "roc_auc": card.validation_metrics.get("roc_auc"),
                "log_loss": card.validation_metrics.get("log_loss"),
                "ece_10bin": card.validation_metrics.get("ece_10bin"),
            },
            "top_contributing_features": [
                e.model_dump(mode="json") for e in std_pred.explanation_references[:4]
            ],
            "supporting_evidence": list(std_pred.historical_evidence_references),
            "limitations": list(std_pred.known_limitations),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"Optional predictive intelligence unavailable: {exc}",
            "deterministic_scouting_unaffected": True,
        }
