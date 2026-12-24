"""Knowledge document builders for historical GRID, Tactical, Utility, Operator, and ML."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.operator.reports import render_corpus_operator_markdown
from stratx.intelligence.specialized.interactions import CorpusInteractionEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import build_corpus_scouting_report
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.tactical.reports import render_corpus_markdown
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.intelligence.utility.reports import render_corpus_utility_markdown
from stratx.knowledge.schemas import KnowledgeDocument
from stratx.ml.config import PREDICTION_TASK_SPECS
from stratx.ml.corpus_service import CorpusMLService
from stratx.storage.analytical import resolve_analytical_paths


def _checksum(parts: list[str]) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:24]


def _top_stl_teams(settings: Settings, *, limit: int = 24) -> list[tuple[str, str, int]]:
    """Query top eligible teams by analytical series count, ensuring Cloud9 ('79') is included."""
    paths = resolve_analytical_paths(settings)
    if not paths.duckdb_path.is_file():
        return []
    import duckdb

    conn = duckdb.connect(str(paths.duckdb_path), read_only=True)
    try:
        rows = conn.execute(
            """
            SELECT t.team_id, COALESCE(MAX(tm.name), t.team_id) AS name, COUNT(DISTINCT s_id) AS cnt
            FROM (
                SELECT s.team1_id AS team_id, s.series_id AS s_id
                FROM series s WHERE s.session_valid = TRUE
                UNION ALL
                SELECT s.team2_id AS team_id, s.series_id AS s_id
                FROM series s WHERE s.session_valid = TRUE
            ) t
            LEFT JOIN teams tm ON tm.team_id = t.team_id
            GROUP BY t.team_id
            ORDER BY cnt DESC, t.team_id
            LIMIT ?
            """,
            [limit],
        ).fetchall()
        result = [(str(r[0]), str(r[1]), int(r[2])) for r in rows]
        if all(tid != "79" for tid, _, _ in result):
            c9 = conn.execute(
                """
                SELECT tm.team_id, tm.name,
                       (SELECT COUNT(*) FROM series s
                        WHERE s.session_valid = TRUE AND (s.team1_id = '79' OR s.team2_id = '79'))
                FROM teams tm WHERE tm.team_id = '79' LIMIT 1
                """
            ).fetchall()
            if c9:
                result.append((str(c9[0][0]), str(c9[0][1]), int(c9[0][2])))
        return result
    finally:
        conn.close()


def build_grid_historical_documents(
    settings: Settings,
    *,
    series_limit: int = 40,
    team_limit: int = 24,
) -> list[KnowledgeDocument]:
    """Build structured historical corpus overview and series summary docs."""
    paths = resolve_analytical_paths(settings)
    if not paths.duckdb_path.is_file():
        return []
    import duckdb

    now = datetime.now(UTC)
    commit_sha = "af2355877299e99b27e247951415e6fb5a40fc82"
    docs: list[KnowledgeDocument] = []
    conn = duckdb.connect(str(paths.duckdb_path), read_only=True)
    try:
        overview = conn.execute(
            """
            SELECT COUNT(*) AS valid_series,
                   COUNT(DISTINCT team1_id) + COUNT(DISTINCT team2_id) AS team_slots,
                   MIN(CAST(starts_at AS VARCHAR)) AS min_ts,
                   MAX(CAST(starts_at AS VARCHAR)) AS max_ts
            FROM series WHERE session_valid = TRUE
            """
        ).fetchone()
        game_row = conn.execute(
            "SELECT COUNT(*) FROM games g JOIN series s ON s.series_id=g.series_id "
            "WHERE s.session_valid = TRUE"
        ).fetchone()
        round_row = conn.execute(
            "SELECT COUNT(*) FROM rounds r JOIN series s ON s.series_id=r.series_id "
            "WHERE s.session_valid = TRUE"
        ).fetchone()
        game_cnt = int(game_row[0]) if game_row else 0
        round_cnt = int(round_row[0]) if round_row else 0
        valid_series = int(overview[0]) if overview else 0
        min_ts = str(overview[2]) if overview and overview[2] else None
        max_ts = str(overview[3]) if overview and overview[3] else None

        content = (
            f"GRID_STL_OFFICIAL corpus contains {valid_series} quality-verified "
            f"VALORANT series ({game_cnt} games, {round_cnt} completed rounds) across "
            f"{min_ts} to {max_ts}. 40 invalid-session series are quarantined cleanly "
            f"out of 857 cataloged series with HistoricalTeamResolver attribution (v4.1.0)."
        )
        docs.append(
            KnowledgeDocument(
                document_id="grid:corpus:overview",
                source_id="grid_historical",
                document_type="historical_series",
                title="GRID_STL_OFFICIAL Corpus Summary & Provenance Overview",
                content=content,
                structured_facts={
                    "analytical_series": valid_series,
                    "reconciled_catalog_series": 857,
                    "quarantined_series": 40,
                    "games": game_cnt,
                    "rounds": round_cnt,
                    "date_start": min_ts,
                    "date_end": max_ts,
                },
                knowledge_category="historical_match_evidence",
                date_start=min_ts,
                date_end=max_ts,
                dataset_version=commit_sha,
                evidence_refs=[f"corpus:{commit_sha[:12]}"],
                statistical_coverage=f"{valid_series} analytical series",
                limitations=[
                    "Raw files remain under HACKATHON_ONLY_GRID_STL_OFFICIAL local restriction."
                ],
                source_authority=f"GRID_STL_OFFICIAL ({commit_sha[:12]})",
                access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                content_checksum=_checksum(["grid:corpus:overview", content]),
                created_at=now,
                updated_at=now,
            )
        )

        series_rows = conn.execute(
            """
            SELECT s.series_id, s.team1_id, COALESCE(t1.name, s.team1_id) AS t1_name,
                   s.team2_id, COALESCE(t2.name, s.team2_id) AS t2_name,
                   s.winner_team_id, s.best_of, CAST(s.starts_at AS VARCHAR) AS ts,
                   COALESCE(s.stage, 'Unknown') AS stage,
                   COUNT(DISTINCT g.game_id) AS games_played,
                   STRING_AGG(DISTINCT g.map_id, ',') AS maps_csv,
                   MAX(g.patch) AS patch
            FROM series s
            LEFT JOIN teams t1 ON t1.team_id = s.team1_id
            LEFT JOIN teams t2 ON t2.team_id = s.team2_id
            LEFT JOIN games g ON g.series_id = s.series_id
            WHERE s.session_valid = TRUE
            GROUP BY s.series_id, s.team1_id, t1.name, s.team2_id, t2.name,
                     s.winner_team_id, s.best_of, s.starts_at, s.stage
            ORDER BY s.starts_at DESC, s.series_id
            LIMIT ?
            """,
            [series_limit],
        ).fetchall()
        for row in series_rows:
            sid, t1, t1n, t2, t2n, win_id, bo, ts, stage, gcnt, maps_csv, patch = row
            maps = sorted({m for m in str(maps_csv or "").split(",") if m})
            winner_name = str(t1n) if str(win_id) == str(t1) else str(t2n)
            scontent = (
                f"Historical Series {sid} ({stage}, BO{bo}) started {ts}: "
                f"{t1n} (`{t1}`) vs {t2n} (`{t2}`). Winner: {winner_name} (`{win_id}`). "
                f"Maps ({gcnt}): {', '.join(maps) or 'unknown'}; patch={patch or 'unknown'}."
            )
            docs.append(
                KnowledgeDocument(
                    document_id=f"grid:series:{sid}",
                    source_id="grid_historical",
                    document_type="historical_series",
                    title=f"Historical Series {sid}: {t1n} vs {t2n}",
                    content=scontent,
                    structured_facts={
                        "series_id": str(sid),
                        "team1_id": str(t1),
                        "team2_id": str(t2),
                        "winner_team_id": str(win_id) if win_id else None,
                        "best_of": int(bo),
                        "games_played": int(gcnt),
                        "maps": maps,
                    },
                    knowledge_category="historical_match_evidence",
                    team_ids=[str(t1), str(t2)],
                    map_ids=maps,
                    series_ids=[str(sid)],
                    date_start=str(ts) if ts else None,
                    date_end=str(ts) if ts else None,
                    game_patch=str(patch) if patch else None,
                    dataset_version=commit_sha,
                    evidence_refs=[f"series:{sid}"],
                    statistical_coverage=f"1 series ({int(gcnt)} games)",
                    limitations=["Series summary only; round timelines use structured retrieval."],
                    source_authority=f"GRID_STL_OFFICIAL ({commit_sha[:12]})",
                    access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                    content_checksum=_checksum([str(sid), scontent]),
                    created_at=now,
                    updated_at=now,
                )
            )
    finally:
        conn.close()

    _ = team_limit
    return docs


def build_tactical_scouting_documents(
    settings: Settings,
    *,
    team_limit: int = 16,
) -> list[KnowledgeDocument]:
    """Convert deterministic Phase 4/4.3 CorpusTacticalEngine reports into KnowledgeDocuments."""
    teams = _top_stl_teams(settings, limit=team_limit)
    if not teams:
        return []
    now = datetime.now(UTC)
    engine = CorpusTacticalEngine(settings)
    docs: list[KnowledgeDocument] = []
    try:
        for team_id, _team_name, series_cnt in teams:
            filters = TacticalFilters(team_id=team_id)
            report = build_corpus_scouting_report(
                engine, filters, include_charts=False, include_predictions=False
            )
            markdown = render_corpus_markdown(report)
            ov = report.team_overview
            m_map = {m.name: m for m in ov.metrics}

            def _m_val(name: str, lookup: dict[str, Any] = m_map) -> float | None:
                metric = lookup.get(name)
                if metric is not None and metric.value is not None:
                    return round(float(metric.value), 4)
                return None

            series_rate = round(ov.series_won / ov.series_played, 4) if ov.series_played else None
            facts: dict[str, Any] = {
                "team_id": team_id,
                "team_name": ov.team_name,
                "series_played": ov.series_played,
                "series_wins": ov.series_won,
                "series_win_rate": series_rate,
                "attack_round_win_rate": _m_val("attack_round_win_rate"),
                "defence_round_win_rate": _m_val("defence_round_win_rate"),
                "opening_duel_win_rate": _m_val("opening_duel_win_rate"),
                "patterns_count": len(report.patterns),
                "weaknesses_count": len(report.weaknesses),
            }
            map_ids = [m.map_id for m in ov.map_breakdown]
            recent_sids = [
                str(rs["series_id"]) for rs in ov.recent_series if rs.get("series_id") is not None
            ]
            ev_refs = [f"series:{sid}" for sid in recent_sids[:15]] or [f"team:{team_id}"]
            docs.append(
                KnowledgeDocument(
                    document_id=f"tac:team:{team_id}",
                    source_id="tactical_scouting",
                    document_type="tactical_team_profile",
                    title=f"Tactical Scouting Report: {ov.team_name} ({team_id})",
                    content=markdown,
                    structured_facts=facts,
                    knowledge_category="tactical_analytics",
                    team_ids=[team_id],
                    player_ids=[p.player_id for p in report.player_profiles[:10]],
                    map_ids=map_ids,
                    series_ids=recent_sids[:15],
                    dataset_version=report.dataset_commit_sha,
                    evidence_refs=ev_refs,
                    statistical_coverage=f"{series_cnt} series ({ov.games_played} g)",
                    limitations=list(report.limitations),
                    source_authority="CorpusTacticalEngine v4.3 (GRID_STL_OFFICIAL)",
                    access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                    content_checksum=_checksum(
                        [team_id, markdown[:400], repr(sorted(facts.items()))]
                    ),
                    created_at=now,
                    updated_at=now,
                )
            )
    finally:
        engine.close()
    return docs


def build_utility_knowledge_documents(
    settings: Settings,
    *,
    team_limit: int = 12,
    maps_for_ref_lib: tuple[str, ...] = ("haven", "ascent", "lotus", "split"),
) -> list[KnowledgeDocument]:
    """Convert Phase 5 CorpusUtilityEngine usage, origin library & sequences to docs."""
    teams = _top_stl_teams(settings, limit=team_limit)
    if not teams:
        return []
    now = datetime.now(UTC)
    engine = CorpusUtilityEngine(settings)
    docs: list[KnowledgeDocument] = []

    paths = resolve_analytical_paths(settings)
    import duckdb

    dconn = duckdb.connect(str(paths.duckdb_path), read_only=True)
    try:
        tot_casts, cast_rounds, in_bounds_casts = dconn.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT ac.round_id),
                   SUM(CASE WHEN ac.within_map_bounds THEN 1 ELSE 0 END)
            FROM ability_casts ac
            JOIN series s ON s.series_id = ac.series_id
            WHERE s.session_valid = TRUE
            """
        ).fetchone() or (0, 0, 0)
        elig_row = dconn.execute(
            "SELECT COUNT(DISTINCT r.round_id) FROM rounds r "
            "JOIN series s ON s.series_id = r.series_id WHERE s.session_valid = TRUE"
        ).fetchone()
        elig_rounds = int(elig_row[0]) if elig_row else 0
        top_ab_rows = dconn.execute(
            """
            SELECT LOWER(ac.agent_id), LOWER(ac.ability_id), COUNT(*) AS cnt
            FROM ability_casts ac
            JOIN series s ON s.series_id = ac.series_id
            WHERE s.session_valid = TRUE
            GROUP BY 1, 2
            ORDER BY cnt DESC
            LIMIT 10
            """
        ).fetchall()
    finally:
        dconn.close()

    total_casts_i = int(tot_casts or 0)
    casts_per_rd = round(total_casts_i / elig_rounds, 4) if elig_rounds else None
    global_lines = [
        "# GRID_STL_OFFICIAL Corpus Utility Overview (Activation Origins)",
        f"- Total verified ability casts: {total_casts_i} across {elig_rounds} eligible rounds "
        f"({casts_per_rd} casts/round; within_map_bounds={int(in_bounds_casts or 0)}, "
        f"rounds_with_cast={int(cast_rounds or 0)}).",
        "- Top corpus abilities by cast volume:",
        *[f"  - `{ag}:{ab}`: {cnt} casts" for ag, ab, cnt in top_ab_rows],
        "- STL Boundary: Coordinates record caster activation_origin only; landings = 0.",
    ]
    docs.append(
        KnowledgeDocument(
            document_id="util:corpus:overview",
            source_id="utility_intelligence",
            document_type="utility_intelligence",
            title="GRID_STL_OFFICIAL Corpus Utility Intelligence Overview (Activation Origins)",
            content="\n".join(global_lines),
            structured_facts={
                "total_casts": total_casts_i,
                "eligible_round_count": elig_rounds,
                "casts_per_eligible_round": casts_per_rd,
                "within_map_bounds_casts": int(in_bounds_casts or 0),
                "activation_origin_only": True,
                "landing_coordinates_available": 0,
            },
            knowledge_category="utility_intelligence",
            ability_ids=[str(ab) for _, ab, _ in top_ab_rows],
            dataset_version="af2355877299e99b27e247951415e6fb5a40fc82",
            evidence_refs=["utility:corpus_overview"],
            statistical_coverage=f"{total_casts_i} casts / {elig_rounds} rounds",
            limitations=[
                "STL records caster activation_origin coordinates only; landing & lineups absent."
            ],
            source_authority="CorpusUtilityEngine v5.0 (GRID_STL_OFFICIAL)",
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_checksum(["util:corpus:overview", str(total_casts_i)]),
            created_at=now,
            updated_at=now,
        )
    )

    for team_id, team_name, _ in teams:
        tf = TacticalFilters(team_id=team_id)
        trep = engine.build_report(tf, generate_charts=False)
        tmd = render_corpus_utility_markdown(trep)
        tu = trep.usage_profile
        top_abs = [a.ability_id for a in tu.abilities[:8]]
        top_agents = sorted({a.agent_id for a in tu.abilities[:8]})
        docs.append(
            KnowledgeDocument(
                document_id=f"util:team:{team_id}",
                source_id="utility_intelligence",
                document_type="utility_intelligence",
                title=f"Utility Intelligence Profile: {team_name} ({team_id})",
                content=tmd,
                structured_facts={
                    "team_id": team_id,
                    "total_casts": tu.total_casts,
                    "eligible_round_count": tu.eligible_round_count,
                    "casts_per_eligible_round": tu.casts_per_eligible_round,
                    "pre_first_kill_casts": tu.pre_first_kill_casts,
                    "sequence_count": len(trep.sequences),
                    "coordination_candidates": len(trep.coordination_candidates),
                    "observation_category": "ACTIVATION_ORIGIN",
                },
                knowledge_category="utility_intelligence",
                team_ids=[team_id],
                agent_ids=top_agents,
                ability_ids=top_abs,
                series_ids=list(trep.evidence_series_ids[:12]),
                dataset_version=trep.dataset_commit_sha,
                evidence_refs=[f"series:{s}" for s in trep.evidence_series_ids[:12]]
                or [f"util:team:{team_id}"],
                statistical_coverage=f"{tu.total_casts} casts / {tu.eligible_round_count} rds",
                limitations=list(trep.statistical_limitations),
                source_authority="CorpusUtilityEngine v5.0 (GRID_STL_OFFICIAL)",
                access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                content_checksum=_checksum([f"util:{team_id}", str(tu.total_casts)]),
                created_at=now,
                updated_at=now,
            )
        )

    for map_id in maps_for_ref_lib:
        lib = engine.reference_library(TacticalFilters(map_id=map_id), limit=20)
        lines = [
            f"Historical Activation-Origin Reference Library on `{map_id}` "
            f"({lib.spatial_tolerance_cm} cm x {lib.temporal_bucket_seconds} s, "
            f"min_obs={lib.min_observations}):",
            "NOTE: Caster `activation_origin` ONLY, not confirmed landings or lineups.",
        ]
        ab_list: list[str] = []
        for e in lib.entries[:15]:
            ab_list.append(e.ability_id)
            lines.append(
                f"- `{e.agent_id}:{e.ability_id}` ({e.side}, bin `{e.time_bucket_s}`): "
                f"origin=({e.mean_origin_cm[0]:.0f}, {e.mean_origin_cm[1]:.0f}) cm, "
                f"obs={e.observation_count} across {e.distinct_series_count} series"
            )
        content = "\n".join(lines)
        docs.append(
            KnowledgeDocument(
                document_id=f"util:ref_library:{map_id}",
                source_id="utility_intelligence",
                document_type="utility_intelligence",
                title=f"Historical Cast-Origin Reference Library: {map_id}",
                content=content,
                structured_facts={
                    "map_id": map_id,
                    "entry_count": len(lib.entries),
                    "spatial_tolerance_cm": lib.spatial_tolerance_cm,
                    "temporal_bucket_seconds": lib.temporal_bucket_seconds,
                    "observation_category": "ACTIVATION_ORIGIN",
                },
                knowledge_category="utility_intelligence",
                ability_ids=sorted(set(ab_list)),
                map_ids=[map_id],
                dataset_version=lib.dataset_commit_sha,
                evidence_refs=[f"util:ref_library:{map_id}"],
                statistical_coverage=f"{len(lib.entries)} clusters (>= {lib.min_observations})",
                limitations=list(lib.limitations),
                source_authority="CorpusUtilityEngine v5.0 (GRID_STL_OFFICIAL)",
                access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                content_checksum=_checksum([f"ref:{map_id}", content[:500]]),
                created_at=now,
                updated_at=now,
            )
        )
    return docs


def build_operator_knowledge_documents(
    settings: Settings,
    *,
    team_limit: int = 10,
    player_limit: int = 10,
) -> list[KnowledgeDocument]:
    """Convert Phase 5 CorpusOperatorEngine & CorpusInteractionEngine outputs to documents."""
    teams = _top_stl_teams(settings, limit=team_limit)
    if not teams:
        return []
    now = datetime.now(UTC)
    op_engine = CorpusOperatorEngine(settings)
    ix_engine = CorpusInteractionEngine(settings)
    docs: list[KnowledgeDocument] = []

    global_op = op_engine.build_report(TacticalFilters(), generate_charts=False)
    global_md = render_corpus_operator_markdown(global_op)
    gp = global_op.profile
    docs.append(
        KnowledgeDocument(
            document_id="op:corpus:overview",
            source_id="operator_intelligence",
            document_type="operator_intelligence",
            title="GRID_STL_OFFICIAL Corpus Operator Profiler Overview",
            content=global_md,
            structured_facts={
                "kill_count": gp.kill_count,
                "damage_events": gp.damage_event_count,
                "possession_count": gp.possession_count,
                "possession_coords_available": gp.possession_count,
                "kill_damage_coords_available": 0,
                "fire_purchase_equip_rows": 0,
            },
            knowledge_category="operator_intelligence",
            weapon_ids=["operator"],
            dataset_version=global_op.dataset_commit_sha,
            evidence_refs=["operator:corpus_overview"],
            statistical_coverage=f"{gp.kill_count} kills / {gp.possession_count} possessions",
            limitations=list(global_op.statistical_limitations),
            source_authority="CorpusOperatorEngine v5.0 (GRID_STL_OFFICIAL)",
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_checksum(["op:corpus:overview", str(gp.kill_count)]),
            created_at=now,
            updated_at=now,
        )
    )

    leader_ids: list[tuple[str, str]] = [
        (p.player_id, p.player_name) for p in gp.player_leaders[:player_limit]
    ]
    if all(pid != "10636" for pid, _ in leader_ids):
        leader_ids.append(("10636", "OXY"))
    for pid, pname in leader_ids:
        prep = op_engine.build_report(TacticalFilters(player_id=pid), generate_charts=False)
        pmd = render_corpus_operator_markdown(prep)
        pp = prep.profile
        docs.append(
            KnowledgeDocument(
                document_id=f"op:player:{pid}",
                source_id="operator_intelligence",
                document_type="operator_intelligence",
                title=f"Operator Player Profile: {pname} ({pid})",
                content=pmd,
                structured_facts={
                    "player_id": pid,
                    "player_name": pname,
                    "kill_count": pp.kill_count,
                    "damage_events": pp.damage_event_count,
                    "damage_total": round(pp.damage_total, 1),
                    "possession_count": pp.possession_count,
                    "opening_kills": prep.openings.operator_first_kills,
                    "carrier_opening_deaths": prep.openings.operator_carrier_first_deaths,
                },
                knowledge_category="operator_intelligence",
                player_ids=[pid],
                weapon_ids=["operator"],
                series_ids=list(prep.evidence_series_ids[:12]),
                dataset_version=prep.dataset_commit_sha,
                evidence_refs=[f"series:{s}" for s in prep.evidence_series_ids[:12]]
                or [f"op:player:{pid}"],
                statistical_coverage=f"{pp.kill_count} kills / {pp.possession_count} poss.",
                limitations=list(prep.statistical_limitations),
                source_authority="CorpusOperatorEngine v5.0 (GRID_STL_OFFICIAL)",
                access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                content_checksum=_checksum([f"op:player:{pid}", str(pp.kill_count)]),
                created_at=now,
                updated_at=now,
            )
        )

    for tid, tname, _ in teams:
        tf = TacticalFilters(team_id=tid)
        trep = op_engine.build_report(tf, generate_charts=False)
        tmd = render_corpus_operator_markdown(trep)
        tp = trep.profile
        ix = ix_engine.analyze(tf)
        ix_lines = [
            "\n## Utility x Operator Associations (TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT)",
            f"- Analyzed Operator Possession Rounds: {ix.total_operator_possession_rounds}",
        ]
        for cond in ix.conditions[:6]:
            ix_lines.append(
                f"- {cond.utility_actor_scope} / {cond.ability_category}: "
                f"win_with={cond.round_win_rate_with_utility}, "
                f"DEFF={cond.design_effect}, q={cond.adjusted_q_value}"
            )
        full_text = tmd + "\n" + "\n".join(ix_lines)
        docs.append(
            KnowledgeDocument(
                document_id=f"op:team:{tid}",
                source_id="operator_intelligence",
                document_type="operator_intelligence",
                title=f"Team Operator & Utility Interactions: {tname} ({tid})",
                content=full_text,
                structured_facts={
                    "team_id": tid,
                    "kill_count": tp.kill_count,
                    "possession_count": tp.possession_count,
                    "interaction_rounds": ix.total_operator_possession_rounds,
                    "interaction_classification": "TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT",
                },
                knowledge_category="operator_intelligence",
                team_ids=[tid],
                weapon_ids=["operator"],
                series_ids=list(trep.evidence_series_ids[:12]),
                dataset_version=trep.dataset_commit_sha,
                evidence_refs=[f"series:{s}" for s in trep.evidence_series_ids[:12]]
                or [f"op:team:{tid}"],
                statistical_coverage=f"{tp.kill_count} kills / {tp.possession_count} poss.",
                limitations=list(trep.statistical_limitations) + list(ix.limitations),
                source_authority="CorpusOperatorEngine + CorpusInteractionEngine v5.0",
                access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
                content_checksum=_checksum([f"op:team:{tid}", str(tp.kill_count)]),
                created_at=now,
                updated_at=now,
            )
        )
    return docs


def build_ml_knowledge_documents(settings: Settings) -> list[KnowledgeDocument]:
    """Index formal Phase 6 prediction tasks, approved model cards, and evaluations."""
    now = datetime.now(UTC)
    docs: list[KnowledgeDocument] = []

    task_lines = ["Formal STRAT-X Prediction Tasks & Readiness Classifications (Phase 6):"]
    task_facts: dict[str, Any] = {}
    for tid, spec in PREDICTION_TASK_SPECS.items():
        task_lines.append(
            f"- `{tid}` (`{spec.context_boundary}`): {spec.readiness_classification} | "
            f"supported={spec.supported} | target={spec.target_variable or 'NONE'} | "
            f"baseline={spec.baseline_model} | {spec.prediction_objective}"
        )
        task_facts[tid] = {
            "readiness": spec.readiness_classification,
            "supported": spec.supported,
            "context_boundary": spec.context_boundary,
        }
    task_content = "\n".join(task_lines)
    docs.append(
        KnowledgeDocument(
            document_id="ml:tasks:specification_matrix",
            source_id="ml_intelligence",
            document_type="ml_model_card",
            title="STRAT-X Prediction Task Specifications & Readiness Status",
            content=task_content,
            structured_facts=task_facts,
            knowledge_category="model_documentation",
            evidence_refs=["stratx.ml.config:PREDICTION_TASK_SPECS"],
            limitations=[
                "site_prediction, supervised strategy_classification, and IN_ROUND fail closed.",
                "Experimental models are never promoted without leakage/baseline/ECE checks.",
            ],
            source_authority="STRAT-X ML Config v6.0",
            access_classification="INTERNAL_ANALYTICAL",
            content_checksum=_checksum(["ml:tasks", task_content]),
            created_at=now,
            updated_at=now,
        )
    )

    cards_dir = settings.project_root / "docs" / "MODEL_CARDS"
    registry = CorpusMLService(settings).registry
    registered_by_id = {c.model_id: c for c in registry.list_cards()}
    if cards_dir.is_dir():
        for md_path in sorted(cards_dir.glob("*.md")):
            model_id = md_path.stem
            card_text = md_path.read_text(encoding="utf-8")
            card_obj = registered_by_id.get(model_id)
            if card_obj is not None and card_obj.source_label == "SYNTHETIC":
                continue
            val_metrics = card_obj.validation_metrics if card_obj else {}
            task_name = card_obj.prediction_task if card_obj else "ml_model"
            model_ver = card_obj.model_version if card_obj else "4.2.0"
            docs.append(
                KnowledgeDocument(
                    document_id=f"ml:card:{model_id}",
                    source_id="ml_intelligence",
                    document_type="ml_model_card",
                    title=f"ML Model Card: {model_id} ({task_name})",
                    content=card_text,
                    structured_facts={
                        "model_id": model_id,
                        "prediction_task": task_name,
                        "lifecycle_state": card_obj.lifecycle_state if card_obj else "UNKNOWN",
                        "validation_metrics": dict(val_metrics or {}),
                    },
                    knowledge_category="model_documentation",
                    model_version=model_ver,
                    evidence_refs=[f"docs/MODEL_CARDS/{md_path.name}"],
                    limitations=list(card_obj.limitations) if card_obj else [],
                    source_authority="CorpusModelRegistry + Model Cards v6.0",
                    access_classification="INTERNAL_ANALYTICAL",
                    content_checksum=_checksum([model_id, card_text[:600]]),
                    created_at=now,
                    updated_at=now,
                )
            )

    return docs
