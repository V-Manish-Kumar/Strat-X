"""Full-corpus Phase 5 Operator Profiling Engine over DuckDB + Zstd Parquet."""

from __future__ import annotations

import math
from collections import Counter, OrderedDict, defaultdict
from datetime import UTC, datetime
from statistics import median
from typing import Any, Literal

from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.intelligence.operator.models import (
    CorpusOperatorComparison,
    CorpusOperatorEconomyAnalysis,
    CorpusOperatorHeatmap,
    CorpusOperatorOpeningAnalysis,
    CorpusOperatorProfile,
    CorpusOperatorReport,
    CorpusOperatorRepositioningAnalysis,
    OperatorCapabilityItem,
    OperatorDataCapabilityMatrix,
    OperatorHeatmapCell,
    OperatorPatternFinding,
    OperatorPlayerSummary,
    OperatorSetupTransition,
    OperatorVulnerabilityFinding,
)
from stratx.intelligence.operator.weapon_registry import classify_canonical_weapon
from stratx.intelligence.tactical.confidence import (
    benjamini_hochberg_fdr,
    clustered_proportion_pvalue,
    cohens_h,
    wilson_interval,
)
from stratx.intelligence.tactical.corpus_engine import _spec_from_filters
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.models import VisualizationDataset
from stratx.repositories.tactical_queries import TacticalQueryRepository
from stratx.storage.analytical import AnalyticalStorePaths, resolve_analytical_paths

_CACHE_VERSION = "5.0.0"
_GRID_DEFAULT = 16
_GRID_MIN = 4
_GRID_MAX = 64
_RECURRING_POSS_THRESHOLD = 10
_RECURRING_KILL_THRESHOLD = 5
_RECURRING_SERIES_THRESHOLD = 2

_UNAVAILABLE_OPERATOR: dict[str, str] = {
    "firing_and_shot_accuracy": (
        "Weapon firing events (FIRE) and missed shots are absent from STL feeds (`0` rows); "
        "shot accuracy is never computed from kills."
    ),
    "kill_and_damage_coordinates": (
        "KILL and DAMAGE weapon observations carry 0 shooter/target coordinates (`0` rows), "
        "blocking engagement distance and line-of-sight analysis."
    ),
    "purchase_equip_and_death_state": (
        "PURCHASE, EQUIP, and DEATH_WHILE_POSSESSING records are 0 in STL feeds; cannot prove "
        "direct purchase vs teammate drop."
    ),
    "within_round_repositioning": (
        "Freeze-time POSSESSION captures ~1 position per player-round; continuous in-round sniper "
        "movement trajectories are absent."
    ),
}


def _buy_tier_sql(alias: str = "sr") -> str:
    return (
        f"CASE WHEN {alias}.is_pistol THEN 'PISTOL' "
        f"WHEN ee.credits_spent IS NULL THEN 'UNKNOWN' "
        f"WHEN ee.credits_spent < 7500 THEN 'ECO' "
        f"WHEN ee.credits_spent < 20000 THEN 'FORCE_HALF' "
        f"ELSE 'FULL_BUY' END"
    )


class CorpusOperatorEngine:
    """Deterministic full-corpus Operator usage, openings, economy, setup & vulnerability engine."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        paths: AnalyticalStorePaths | None = None,
        cache_maxsize: int = 48,
    ) -> None:
        self._settings = settings or load_settings()
        self._paths = paths or resolve_analytical_paths(self._settings)
        self._repo = TacticalQueryRepository(self._settings, paths=self._paths)
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_maxsize = max(1, cache_maxsize)

    @property
    def repository(self) -> TacticalQueryRepository:
        return self._repo

    def _cached(self, key: str, loader: Any) -> Any:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        val = loader()
        self._cache[key] = val
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return val

    def _source_meta(self) -> tuple[SourceLabel, str]:
        snap = self._repo.snapshot_info()
        return (
            SourceLabel(str(snap.get("source_label") or SourceLabel.GRID_STL_OFFICIAL.value)),
            str(snap.get("dataset_commit_sha") or "unknown"),
        )

    def _op_where(self, filters: TacticalFilters) -> tuple[str, list[Any]]:
        spec_wep = classify_canonical_weapon("operator")
        assert spec_wep.is_operator
        conds = ["wo.session_valid = TRUE", "LOWER(wo.weapon_id) = 'operator'"]
        params: list[Any] = []
        if filters.team_id is not None:
            conds.append("wo.team_id = ?")
            params.append(filters.team_id)
        if filters.player_id is not None:
            conds.append("wo.player_id = ?")
            params.append(filters.player_id)
        return (" AND ".join(conds), params)

    def verify_capabilities(self) -> OperatorDataCapabilityMatrix:
        """Task 1 verification of actual weapon_observations Operator coverage in DuckDB."""
        self._repo.ensure_ready()
        src, sha = self._source_meta()

        def _compute() -> OperatorDataCapabilityMatrix:
            rows = self._repo.fetch_duckdb(
                """
                SELECT
                    kind,
                    COUNT(*) AS n,
                    COUNT(occurred_at) AS ts_cnt,
                    COUNT(pos_x) AS pos_cnt,
                    COUNT(combat_event_id) AS ce_cnt,
                    COUNT(damage_amount) AS dmg_cnt
                FROM weapon_observations
                WHERE session_valid = TRUE
                  AND LOWER(weapon_id) = 'operator'
                GROUP BY 1
                """
            )
            by_k = {str(r["kind"]): r for r in rows}
            poss = int(by_k.get("POSSESSION", {}).get("n") or 0)
            dmg = int(by_k.get("DAMAGE", {}).get("n") or 0)
            kills = int(by_k.get("KILL", {}).get("n") or 0)
            tot = poss + dmg + kills

            caps = (
                OperatorCapabilityItem(
                    capability="operator_possession_freeze_time",
                    status="FULLY_SUPPORTED" if poss > 0 else "REQUIRES_ADDITIONAL_DATA",
                    observed_count=poss,
                    population_rate=1.0
                    if int(by_k.get("POSSESSION", {}).get("pos_cnt") or 0) == poss and poss > 0
                    else None,
                    semantics_note=(
                        "Confirmed freeze-time Operator possession with 3D `val_game_units_z_up` "
                        "cm position."
                    ),
                    limitation=(
                        "Freeze-end snapshot only; does not capture mid-round drops, pickups, or "
                        "continuous repositioning."
                    ),
                ),
                OperatorCapabilityItem(
                    capability="operator_confirmed_damage_and_kills",
                    status="PARTIALLY_SUPPORTED"
                    if (dmg + kills) > 0
                    else "REQUIRES_ADDITIONAL_DATA",
                    observed_count=dmg + kills,
                    population_rate=None,
                    semantics_note="Linked to `combat_events` (`occurred_at`, `target_player_id`).",
                    limitation=(
                        "`pos_x/y/z` on KILL and DAMAGE rows is 0/0 populated; reflects "
                        "confirmed hits/kills only, never total shots."
                    ),
                ),
                OperatorCapabilityItem(
                    capability="operator_purchases_equips_firing_and_deaths",
                    status="UNSUPPORTED",
                    observed_count=0,
                    population_rate=0.0 if tot > 0 else None,
                    semantics_note=(
                        "Zero `PURCHASE`, `EQUIP`, `FIRE`, or `DEATH_WHILE_POSSESSING` rows."
                    ),
                    limitation=(
                        "Shot accuracy, firing positions, and direct purchase logs unavailable."
                    ),
                ),
                OperatorCapabilityItem(
                    capability="operator_engagement_distance_and_los",
                    status="UNSUPPORTED",
                    observed_count=0,
                    population_rate=0.0 if tot > 0 else None,
                    semantics_note="Requires shooter & target positions on KILL/DAMAGE events.",
                    limitation="0 coordinates on KILL/DAMAGE rows in STL.",
                ),
            )
            return OperatorDataCapabilityMatrix(
                source_label=src,
                dataset_commit_sha=sha,
                capabilities=caps,
                limitations=tuple(_UNAVAILABLE_OPERATOR.values()),
            )

        return self._cached(f"{sha}:{_CACHE_VERSION}:caps", _compute)  # type: ignore[no-any-return]

    def profile(self, filters: TacticalFilters | None = None) -> CorpusOperatorProfile:
        """Compute deduplicated team or player Operator profile over verified observations."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        wep_meta = classify_canonical_weapon("operator")
        key = f"{sha}:{_CACHE_VERSION}:profile:{spec.canonical_hash()}"

        def _compute() -> CorpusOperatorProfile:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_op, p_op = self._op_where(clean)

            round_meta = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    COUNT(DISTINCT sr.series_id) AS n_series,
                    COUNT(DISTINCT sr.game_id) AS n_games,
                    COUNT(DISTINCT sr.round_id) AS n_rounds
                FROM scoped_rounds sr
                """,
                params,
            )[0]
            series_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT DISTINCT
                    ss.series_id,
                    CAST(COALESCE(ss.starts_at, ss.scheduled_start) AS VARCHAR) AS ts
                FROM scoped_series ss
                ORDER BY ts ASC, ss.series_id ASC
                """,
                params,
            )
            series_ids = tuple(str(r["series_id"]) for r in series_rows[:200])

            # Overall player kills for Operator share comparison
            p_conds = ["pp.session_valid = TRUE"]
            p_params: list[Any] = []
            if clean.team_id is not None:
                p_conds.append("pp.team_id = ?")
                p_params.append(clean.team_id)
            if clean.player_id is not None:
                p_conds.append("pp.player_id = ?")
                p_params.append(clean.player_id)
            overall_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT pp.player_id, SUM(pp.kills) AS tot_k
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                WHERE {" AND ".join(p_conds)}
                GROUP BY 1
                """,
                [*params, *p_params],
            )
            overall_kills = {str(r["player_id"]): int(r["tot_k"] or 0) for r in overall_rows}

            # Earliest kill per round for opening kill detection
            fk_rows = {
                str(r["combat_event_id"])
                for r in self._repo.fetch_duckdb(
                    f"""
                    {ctes},
                    rk AS (
                        SELECT
                            ce.round_id,
                            ce.combat_event_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY ce.round_id
                                ORDER BY
                                ce.occurred_at ASC NULLS LAST,
                                ce.sequence ASC,
                                ce.combat_event_id ASC
                            ) AS rn
                        FROM combat_events ce
                        INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                        WHERE ce.session_valid = TRUE AND ce.event_type = 'KILL'
                    )
                    SELECT combat_event_id FROM rk WHERE rn = 1
                    """,
                    params,
                )
            }

            obs = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    wo.observation_id,
                    wo.series_id,
                    wo.game_id,
                    wo.round_id,
                    sg.map_id,
                    wo.player_id,
                    COALESCE(pl.name, wo.player_id) AS player_name,
                    wo.team_id,
                    wo.kind,
                    wo.combat_event_id,
                    wo.damage_amount,
                    CASE
                        WHEN wo.team_id = sr.team1_id THEN sr.team1_side
                        WHEN wo.team_id = sr.team2_id THEN sr.team2_side
                        ELSE 'UNKNOWN'
                    END AS side,
                    (wo.team_id = sr.winner_team_id) AS team_won,
                    DATEDIFF('millisecond', sr.started_at, wo.occurred_at) / 1000.0 AS offset_s,
                    CAST(wo.occurred_at AS VARCHAR) AS ts_iso
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                INNER JOIN scoped_games sg ON sg.game_id = wo.game_id
                LEFT JOIN players pl ON pl.player_id = wo.player_id
                WHERE {where_op}
                ORDER BY
                    wo.series_id ASC,
                    wo.round_id ASC,
                    wo.occurred_at ASC,
                    wo.observation_id ASC
                """,
                [*params, *p_op],
            )

            seen: set[tuple[str, str]] = set()
            dedup: list[dict[str, Any]] = []
            for r in obs:
                k_val = str(r["combat_event_id"] or r["observation_id"])
                dk = (str(r["kind"]), k_val)
                if dk not in seen:
                    seen.add(dk)
                    dedup.append(r)

            counts: Counter[str] = Counter()
            dmg_total = 0.0
            poss_rnds: dict[str, bool] = {}
            act_rnds: set[str] = set()
            k_by_round_player: Counter[tuple[str, str]] = Counter()
            k_by_round: Counter[str] = Counter()
            k_by_map: Counter[str] = Counter()
            k_by_side: Counter[str] = Counter()
            k_by_phase: Counter[str] = Counter()
            p_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
            p_names: dict[str, str] = {}
            poss_by_series: Counter[str] = Counter()

            for r in dedup:
                kd = str(r["kind"])
                counts[kd] += 1
                pid = str(r["player_id"])
                rid = str(r["round_id"])
                p_rows[pid].append(r)
                p_names[pid] = str(r["player_name"] or pid)

                if kd == "POSSESSION":
                    poss_rnds[rid] = bool(r["team_won"])
                    poss_by_series[str(r["series_id"])] += 1
                elif kd == "DAMAGE":
                    dmg_total += float(r["damage_amount"] or 0.0)
                    act_rnds.add(rid)
                elif kd == "KILL":
                    act_rnds.add(rid)
                    k_by_round[rid] += 1
                    k_by_round_player[(rid, pid)] += 1
                    k_by_map[str(r["map_id"])] += 1
                    k_by_side[str(r["side"] or "UNKNOWN")] += 1
                    off = float(r["offset_s"]) if r["offset_s"] is not None else -1.0
                    ph_s = (
                        "EARLY"
                        if 0.0 <= off <= 30.0
                        else ("MID" if off <= 70.0 else ("LATE" if off > 70.0 else "UNKNOWN"))
                    )
                    k_by_phase[ph_s] += 1

            poss_wins = sum(1 for w in poss_rnds.values() if w)
            n_poss_r = len(poss_rnds)
            n_rounds = int(round_meta["n_rounds"] or 0)

            leaders: list[OperatorPlayerSummary] = []
            for pid, items in p_rows.items():
                p_poss_r: dict[str, bool] = {}
                p_act_r: set[str] = set()
                p_s: set[str] = set()
                p_teams: set[str] = set()
                pk = pdmg_n = pop_fk = 0
                pdmg = 0.0
                for it in items:
                    p_s.add(str(it["series_id"]))
                    if it["team_id"]:
                        p_teams.add(str(it["team_id"]))
                    kd = str(it["kind"])
                    rid = str(it["round_id"])
                    if kd == "POSSESSION":
                        p_poss_r[rid] = bool(it["team_won"])
                    elif kd == "DAMAGE":
                        pdmg_n += 1
                        pdmg += float(it["damage_amount"] or 0.0)
                        p_act_r.add(rid)
                    elif kd == "KILL":
                        pk += 1
                        p_act_r.add(rid)
                        if str(it["combat_event_id"] or "") in fk_rows:
                            pop_fk += 1

                is_rec = (
                    len(p_poss_r) >= _RECURRING_POSS_THRESHOLD or pk >= _RECURRING_KILL_THRESHOLD
                ) and len(p_s) >= _RECURRING_SERIES_THRESHOLD
                mk2 = sum(
                    1 for (rk_id, rp_id), c in k_by_round_player.items() if rp_id == pid and c >= 2
                )
                ov_k = overall_kills.get(pid, 0)
                n_pp = len(p_poss_r)
                leaders.append(
                    OperatorPlayerSummary(
                        player_id=pid,
                        player_name=p_names[pid],
                        team_ids=tuple(sorted(p_teams)),
                        user_classification=(
                            "RECURRING_OPERATOR_USER" if is_rec else "OCCASIONAL_OPERATOR_USER"
                        ),
                        classification_rule=(
                            f"(poss_rounds >= {_RECURRING_POSS_THRESHOLD} OR kills >= "
                            f"{_RECURRING_KILL_THRESHOLD}) AND series >= "
                            f"{_RECURRING_SERIES_THRESHOLD}"
                        ),
                        series_played=len(p_s),
                        eligible_rounds=n_rounds,
                        possession_rounds=n_pp,
                        possession_rate=round(n_pp / n_rounds, 4) if n_rounds > 0 else None,
                        action_rounds=len(p_act_r),
                        damage_events=pdmg_n,
                        damage_total=round(pdmg, 1),
                        kills=pk,
                        kills_per_possession_round=round(pk / n_pp, 4) if n_pp > 0 else None,
                        opening_kills=pop_fk,
                        multi_kill_rounds_2plus=mk2,
                        round_win_rate_when_possessing=round(
                            sum(1 for w in p_poss_r.values() if w) / n_pp, 4
                        )
                        if n_pp > 0
                        else None,
                        overall_kills=ov_k,
                        operator_share_of_kills=round(pk / ov_k, 4) if ov_k > 0 else None,
                    )
                )
            leaders.sort(key=lambda x: (-x.kills, -x.possession_rounds, x.player_id))

            chron_trend: dict[str, Any] = {"available": False}
            if len(series_rows) >= 2:
                mid = len(series_rows) // 2
                es = {str(r["series_id"]) for r in series_rows[:mid]}
                rs = {str(r["series_id"]) for r in series_rows[mid:]}
                ep = sum(poss_by_series[sid] for sid in es)
                rp = sum(poss_by_series[sid] for sid in rs)
                chron_trend = {
                    "available": True,
                    "earlier_series_count": len(es),
                    "recent_series_count": len(rs),
                    "earlier_possessions_per_series": round(ep / len(es), 2),
                    "recent_possessions_per_series": round(rp / len(rs), 2),
                }

            return CorpusOperatorProfile(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                metadata_source=wep_meta.metadata_source,
                metadata_version=wep_meta.metadata_version,
                eligible_series_count=int(round_meta["n_series"] or 0),
                eligible_game_count=int(round_meta["n_games"] or 0),
                eligible_round_count=n_rounds,
                purchase_count=counts.get("PURCHASE", 0),
                possession_count=counts.get("POSSESSION", 0),
                equip_count=counts.get("EQUIP", 0),
                firing_count=counts.get("FIRE", 0),
                damage_event_count=counts.get("DAMAGE", 0),
                damage_total=round(dmg_total, 1),
                kill_count=counts.get("KILL", 0),
                death_while_possessing_count=counts.get("DEATH_WHILE_POSSESSING", 0),
                rounds_with_confirmed_possession=n_poss_r,
                rounds_with_confirmed_action=len(act_rnds),
                multi_kill_rounds_2plus=sum(1 for c in k_by_round.values() if c >= 2),
                kills_by_map=dict(sorted(k_by_map.items(), key=lambda x: (-x[1], x[0]))),
                kills_by_side=dict(sorted(k_by_side.items())),
                kills_by_round_phase=dict(sorted(k_by_phase.items())),
                possession_round_win_rate=round(poss_wins / n_poss_r, 4) if n_poss_r > 0 else None,
                possession_wilson_95_ci=wilson_interval(poss_wins, n_poss_r),
                chronological_trend=chron_trend,
                player_leaders=tuple(leaders[:25]),
                evidence_series_ids=series_ids,
                limitations=(
                    "STL provides freeze-time POSSESSION and linked KILL/DAMAGE events; firing, "
                    "missed shots, and purchases are 0.",
                    "A player is only labelled `RECURRING_OPERATOR_USER` if they exceed both "
                    "volume and >=2-series durability thresholds.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def opening_duels(
        self, filters: TacticalFilters | None = None
    ) -> CorpusOperatorOpeningAnalysis:
        """Analyze earliest recorded round kills & freeze-time Operator carrier first deaths."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        key = f"{sha}:{_CACHE_VERSION}:openings:{spec.canonical_hash()}"

        def _compute() -> CorpusOperatorOpeningAnalysis:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_op, p_op = self._op_where(clean)

            rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                first_kills AS (
                    SELECT
                        ce.series_id,
                        ce.game_id,
                        ce.round_id,
                        sg.map_id,
                        ce.combat_event_id,
                        ce.actor_player_id,
                        ce.target_player_id,
                        pp_a.team_id AS actor_team_id,
                        pp_t.team_id AS target_team_id,
                        sr.winner_team_id,
                        sr.team1_id,
                        sr.team2_id,
                        sr.team1_side,
                        sr.team2_side,
                        DATEDIFF('millisecond', sr.started_at, ce.occurred_at) / 1000.0 AS offset_s,
                        ROW_NUMBER() OVER (
                            PARTITION BY ce.round_id
                            ORDER BY
                                ce.occurred_at ASC NULLS LAST,
                                ce.sequence ASC,
                                ce.combat_event_id ASC
                        ) AS rn
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    INNER JOIN scoped_games sg ON sg.game_id = ce.game_id
                    LEFT JOIN player_performances pp_a
                        ON pp_a.game_id = ce.game_id AND pp_a.player_id = ce.actor_player_id
                    LEFT JOIN player_performances pp_t
                        ON pp_t.game_id = ce.game_id AND pp_t.player_id = ce.target_player_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'KILL'
                ),
                op_kills AS (
                    SELECT DISTINCT wo.combat_event_id, wo.player_id, wo.team_id
                    FROM weapon_observations wo
                    INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                    WHERE {where_op} AND wo.kind = 'KILL' AND wo.combat_event_id IS NOT NULL
                ),
                op_poss AS (
                    SELECT DISTINCT wo.round_id, wo.player_id, wo.team_id
                    FROM weapon_observations wo
                    INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                    WHERE {where_op} AND wo.kind = 'POSSESSION'
                )
                SELECT
                    fk.*,
                    (ok.combat_event_id IS NOT NULL) AS is_op_fk,
                    (op.player_id IS NOT NULL) AS target_had_op_poss
                FROM first_kills fk
                LEFT JOIN op_kills ok ON ok.combat_event_id = fk.combat_event_id
                LEFT JOIN op_poss op
                    ON op.round_id = fk.round_id AND op.player_id = fk.target_player_id
                WHERE fk.rn = 1
                """,
                [*params, *p_op, *p_op],
            )

            elig_k = len(rows)
            op_fk_rows = [
                r
                for r in rows
                if r["is_op_fk"]
                and (clean.team_id is None or str(r["actor_team_id"] or "") == clean.team_id)
                and (clean.player_id is None or str(r["actor_player_id"] or "") == clean.player_id)
            ]
            op_fd_rows = [
                r
                for r in rows
                if r["target_had_op_poss"]
                and (clean.team_id is None or str(r["target_team_id"] or "") == clean.team_id)
                and (clean.player_id is None or str(r["target_player_id"] or "") == clean.player_id)
            ]

            fk_n = len(op_fk_rows)
            fk_w = sum(
                1
                for r in op_fk_rows
                if str(r["winner_team_id"] or "") == str(r["actor_team_id"] or "")
            )
            fd_n = len(op_fd_rows)
            fd_rec = sum(
                1
                for r in op_fd_rows
                if str(r["winner_team_id"] or "") == str(r["target_team_id"] or "")
            )
            fk_times = sorted(
                float(r["offset_s"])
                for r in op_fk_rows
                if r["offset_s"] is not None and 0.0 <= float(r["offset_s"]) <= 300.0
            )

            by_side: dict[str, dict[str, Any]] = {}
            by_map_ctr: dict[str, dict[str, int]] = defaultdict(
                lambda: {"op_fk": 0, "op_fk_wins": 0, "op_fd": 0}
            )
            for r in op_fk_rows:
                sd = (
                    str(r["team1_side"])
                    if str(r["actor_team_id"] or "") == str(r["team1_id"])
                    else str(r["team2_side"])
                )
                d = by_side.setdefault(
                    sd, {"op_fk": 0, "op_fk_wins": 0, "op_fd": 0, "op_fd_rec": 0}
                )
                d["op_fk"] += 1
                won = str(r["winner_team_id"] or "") == str(r["actor_team_id"] or "")
                if won:
                    d["op_fk_wins"] += 1
                mp = by_map_ctr[str(r["map_id"])]
                mp["op_fk"] += 1
                if won:
                    mp["op_fk_wins"] += 1

            for r in op_fd_rows:
                sd = (
                    str(r["team1_side"])
                    if str(r["target_team_id"] or "") == str(r["team1_id"])
                    else str(r["team2_side"])
                )
                d = by_side.setdefault(
                    sd, {"op_fk": 0, "op_fk_wins": 0, "op_fd": 0, "op_fd_rec": 0}
                )
                d["op_fd"] += 1
                if str(r["winner_team_id"] or "") == str(r["target_team_id"] or ""):
                    d["op_fd_rec"] += 1
                by_map_ctr[str(r["map_id"])]["op_fd"] += 1

            s_ids = tuple(sorted({str(r["series_id"]) for r in (*op_fk_rows, *op_fd_rows)})[:200])
            return CorpusOperatorOpeningAnalysis(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                eligible_rounds_with_kill=elig_k,
                operator_first_kills=fk_n,
                share_of_opening_kills=round(fk_n / elig_k, 4) if elig_k > 0 else None,
                operator_fk_round_wins=fk_w,
                operator_fk_conversion_rate=round(fk_w / fk_n, 4) if fk_n > 0 else None,
                operator_fk_wilson_95_ci=wilson_interval(fk_w, fk_n),
                median_time_to_op_first_kill_s=round(median(fk_times), 3) if fk_times else None,
                operator_carrier_first_deaths=fd_n,
                operator_carrier_fd_recoveries=fd_rec,
                operator_carrier_fd_recovery_rate=round(fd_rec / fd_n, 4) if fd_n > 0 else None,
                by_side=by_side,
                by_map=tuple(
                    {"map_id": m, **vals}
                    for m, vals in sorted(by_map_ctr.items(), key=lambda x: (-x[1]["op_fk"], x[0]))
                ),
                engagement_distance_status=_UNAVAILABLE_OPERATOR["kill_and_damage_coordinates"],
                line_of_sight_status=_UNAVAILABLE_OPERATOR["kill_and_damage_coordinates"],
                evidence_series_ids=s_ids,
                limitations=(
                    "Opening deaths indicate players holding an Operator at freeze end "
                    "(`POSSESSION`) who were killed first; mid-round drops/pickups are unobserved.",
                    "Earliest recorded kill uses `(occurred_at, sequence, combat_event_id)` order.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def heatmap(
        self,
        filters: TacticalFilters | None = None,
        *,
        layer: Literal["freeze_time_possession", "firing", "kill", "death_while_possessing"] = (
            "freeze_time_possession"
        ),
        grid_size: int = _GRID_DEFAULT,
    ) -> CorpusOperatorHeatmap:
        """Build map-isolated freeze-time Operator possession grid (fails closed on kill/firing)."""
        if layer != "freeze_time_possession":
            raise DataValidationError(
                f"Operator heatmap layer `{layer}` is UNSUPPORTED on GRID_STL_OFFICIAL: KILL/"
                "DAMAGE/FIRE rows carry 0 coordinates (`POSSESSION` freeze-end coords only)."
            )
        clean = filters or TacticalFilters()
        if not clean.map_id:
            raise DataValidationError("map_id is required for Operator positioning heatmaps.")
        if not (_GRID_MIN <= grid_size <= _GRID_MAX):
            raise DataValidationError(f"grid_size must fall between {_GRID_MIN} and {_GRID_MAX}.")

        self._repo.ensure_ready()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        key = f"{sha}:{_CACHE_VERSION}:op_hm:{spec.canonical_hash()}:{grid_size}"

        def _compute() -> CorpusOperatorHeatmap:
            bounds = self._repo.fetch_duckdb(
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
                (clean.map_id,),
            )
            if not bounds or bounds[0]["min_x"] is None:
                bounds = self._repo.fetch_duckdb(
                    """
                    SELECT
                        MIN(wo.pos_x) AS min_x,
                        MAX(wo.pos_x) AS max_x,
                        MIN(wo.pos_y) AS min_y,
                        MAX(wo.pos_y) AS max_y
                    FROM weapon_observations wo
                    INNER JOIN games g ON g.game_id = wo.game_id
                    WHERE g.map_id = ?
                      AND wo.kind = 'POSSESSION'
                      AND wo.pos_x IS NOT NULL
                      AND wo.pos_y IS NOT NULL
                    """,
                    (clean.map_id,),
                )
            if not bounds or bounds[0]["min_x"] is None:
                raise DataValidationError(f"Map `{clean.map_id}` lacks verified coordinate bounds.")
            min_x = float(bounds[0]["min_x"])
            max_x = float(bounds[0]["max_x"])
            min_y = float(bounds[0]["min_y"])
            max_y = float(bounds[0]["max_y"])
            span_x = max_x - min_x
            span_y = max_y - min_y

            ctes, params = self._repo.build_scope_ctes(spec)
            where_op, p_op = self._op_where(clean)
            rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT wo.series_id, wo.pos_x, wo.pos_y
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                WHERE {where_op} AND wo.kind = 'POSSESSION'
                """,
                [*params, *p_op],
            )
            tot = len(rows)
            oob = in_b = 0
            s_ids: set[str] = set()
            bins: Counter[tuple[int, int]] = Counter()
            for r in rows:
                s_ids.add(str(r["series_id"]))
                if r["pos_x"] is None or r["pos_y"] is None:
                    oob += 1
                    continue
                px = float(r["pos_x"])
                py = float(r["pos_y"])
                if not (min_x <= px <= max_x and min_y <= py <= max_y):
                    oob += 1
                    continue
                in_b += 1
                bx = min(grid_size - 1, max(0, int((px - min_x) / span_x * grid_size)))
                by = min(grid_size - 1, max(0, int((py - min_y) / span_y * grid_size)))
                bins[(bx, by)] += 1

            cells = tuple(
                OperatorHeatmapCell(
                    bin_x=bx,
                    bin_y=by,
                    center_cm_x=round(min_x + (bx + 0.5) * span_x / grid_size, 2),
                    center_cm_y=round(min_y + (by + 0.5) * span_y / grid_size, 2),
                    observation_count=cnt,
                    fraction=round(cnt / in_b, 6) if in_b > 0 else 0.0,
                )
                for (bx, by), cnt in sorted(bins.items(), key=lambda kv: (-kv[1], kv[0]))
            )
            return CorpusOperatorHeatmap(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                layer="freeze_time_possession",
                map_id=clean.map_id or "",
                grid_size=grid_size,
                bounds_cm={"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
                total_observations=tot,
                in_bounds_observations=in_b,
                out_of_bounds_excluded=oob,
                cells=cells,
                unavailable_layers={
                    "firing": _UNAVAILABLE_OPERATOR["firing_and_shot_accuracy"],
                    "kill": _UNAVAILABLE_OPERATOR["kill_and_damage_coordinates"],
                },
                evidence_series_ids=tuple(sorted(s_ids)[:200]),
                limitations=(
                    "Represents freeze-time-end `POSSESSION` setup positions only.",
                    "Does NOT show in-round firing positions or continuous movement paths.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def repositioning(
        self,
        filters: TacticalFilters | None = None,
        *,
        cell_size_cm: float = 500.0,
        shift_threshold_cm: float = 1000.0,
    ) -> CorpusOperatorRepositioningAnalysis:
        """Report missing in-round cadence while measuring freeze-end setup shifts."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        key = (
            f"{sha}:{_CACHE_VERSION}:repos:{spec.canonical_hash()}:"
            f"{cell_size_cm}:{shift_threshold_cm}"
        )

        def _compute() -> CorpusOperatorRepositioningAnalysis:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_op, p_op = self._op_where(clean)
            rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    wo.series_id,
                    wo.game_id,
                    wo.round_id,
                    sr.round_number,
                    wo.player_id,
                    wo.team_id,
                    CASE
                        WHEN wo.team_id = sr.team1_id THEN sr.team1_side
                        WHEN wo.team_id = sr.team2_id THEN sr.team2_side
                        ELSE 'UNKNOWN'
                    END AS side,
                    wo.pos_x,
                    wo.pos_y
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                WHERE {where_op} AND wo.kind = 'POSSESSION' AND wo.pos_x IS NOT NULL
                ORDER BY wo.game_id ASC, wo.player_id ASC, sr.round_number ASC
                """,
                [*params, *p_op],
            )
            pr_set = {(str(r["round_id"]), str(r["player_id"])) for r in rows}
            s_ids = tuple(sorted({str(r["series_id"]) for r in rows})[:200])

            consec_pairs = 0
            shift_cnt = 0
            trans_buckets: dict[tuple[tuple[int, int], tuple[int, int], str], list[float]] = (
                defaultdict(list)
            )
            by_gp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_gp[(str(r["game_id"]), str(r["player_id"]))].append(r)

            for items in by_gp.values():
                for prev, curr in zip(items, items[1:], strict=False):
                    if int(curr["round_number"]) != int(prev["round_number"]) + 1:
                        continue
                    if prev["side"] != curr["side"]:
                        continue
                    consec_pairs += 1
                    dist = math.hypot(
                        float(curr["pos_x"]) - float(prev["pos_x"]),
                        float(curr["pos_y"]) - float(prev["pos_y"]),
                    )
                    if dist >= shift_threshold_cm:
                        shift_cnt += 1
                        c1 = (
                            int(math.floor(float(prev["pos_x"]) / cell_size_cm)),
                            int(math.floor(float(prev["pos_y"]) / cell_size_cm)),
                        )
                        c2 = (
                            int(math.floor(float(curr["pos_x"]) / cell_size_cm)),
                            int(math.floor(float(curr["pos_y"]) / cell_size_cm)),
                        )
                        if c1 != c2:
                            trans_buckets[(c1, c2, str(curr["side"]))].append(dist)

            top_t = tuple(
                OperatorSetupTransition(
                    from_cell=c1,
                    to_cell=c2,
                    from_center_cm=(
                        round((c1[0] + 0.5) * cell_size_cm, 1),
                        round((c1[1] + 0.5) * cell_size_cm, 1),
                    ),
                    to_center_cm=(
                        round((c2[0] + 0.5) * cell_size_cm, 1),
                        round((c2[1] + 0.5) * cell_size_cm, 1),
                    ),
                    side=sd,
                    occurrences=len(dists),
                    mean_displacement_cm=round(sum(dists) / len(dists), 1),
                )
                for (c1, c2, sd), dists in sorted(
                    trans_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])
                )[:15]
            )
            return CorpusOperatorRepositioningAnalysis(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                possession_observations_count=len(rows),
                unique_player_round_count=len(pr_set),
                consecutive_round_pairs_observed=consec_pairs,
                setup_region_shift_count=shift_cnt,
                setup_shift_rate=round(shift_cnt / consec_pairs, 4) if consec_pairs > 0 else None,
                top_setup_transitions=top_t,
                evidence_series_ids=s_ids,
                limitations=(
                    "STL has ~1 freeze-time POSSESSION coordinate per round and 0 KILL coords; "
                    "within-round repositioning after engagements is unavailable.",
                    "Transitions reflect consecutive-round freeze-end setup shifts only.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def economy(self, filters: TacticalFilters | None = None) -> CorpusOperatorEconomyAnalysis:
        """Analyze freeze-time economy tiers, loadout investment & round retention with Operator."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        key = f"{sha}:{_CACHE_VERSION}:econ:{spec.canonical_hash()}"

        def _compute() -> CorpusOperatorEconomyAnalysis:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_op, p_op = self._op_where(clean)

            rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                op_poss_rt AS (
                    SELECT DISTINCT
                        wo.series_id,
                        wo.game_id,
                        wo.round_id,
                        wo.team_id,
                        sr.round_number,
                        sr.is_pistol,
                        (wo.team_id = sr.winner_team_id) AS won
                    FROM weapon_observations wo
                    INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                    WHERE {where_op} AND wo.kind = 'POSSESSION'
                ),
                team_rounds AS (
                    SELECT
                        sr.series_id,
                        sr.game_id,
                        sr.round_id,
                        sr.round_number,
                        sr.is_pistol,
                        COALESCE(?, ee.team_id) AS team_id,
                        ee.credits_spent,
                        {_buy_tier_sql("sr")} AS eco_tier,
                        (ee.team_id = sr.winner_team_id) AS won
                    FROM scoped_rounds sr
                    INNER JOIN economy_events ee ON ee.round_id = sr.round_id
                    WHERE (? IS NULL OR ee.team_id = ?)
                )
                SELECT
                    tr.*,
                    (op.round_id IS NOT NULL) AS has_op
                FROM team_rounds tr
                LEFT JOIN op_poss_rt op
                    ON op.round_id = tr.round_id AND op.team_id = tr.team_id
                ORDER BY tr.game_id ASC, tr.team_id ASC, tr.round_number ASC
                """,
                [*params, *p_op, clean.team_id, clean.team_id, clean.team_id],
            )
            op_r = [r for r in rows if r["has_op"]]
            no_op_r = [r for r in rows if not r["has_op"]]
            op_loads = [float(r["credits_spent"]) for r in op_r if r["credits_spent"] is not None]
            no_loads = [
                float(r["credits_spent"]) for r in no_op_r if r["credits_spent"] is not None
            ]

            tier_summary: dict[str, dict[str, Any]] = {}
            by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_t[str(r["eco_tier"])].append(r)
            for tk, items in sorted(by_t.items()):
                n_all = len(items)
                n_op = sum(1 for x in items if x["has_op"])
                tier_summary[tk] = {
                    "eligible_team_rounds": n_all,
                    "operator_possession_rounds": n_op,
                    "operator_possession_rate": round(n_op / n_all, 4) if n_all > 0 else None,
                }

            ret_win_opp = ret_win_cnt = op_loss_opp = op_loss_cnt = 0
            by_gt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_gt[(str(r["game_id"]), str(r["team_id"]))].append(r)
            for items in by_gt.values():
                for prev, curr in zip(items, items[1:], strict=False):
                    if int(curr["round_number"]) != int(prev["round_number"]) + 1:
                        continue
                    if prev["has_op"] and prev["won"]:
                        ret_win_opp += 1
                        if curr["has_op"]:
                            ret_win_cnt += 1
                    elif not prev["won"]:
                        op_loss_opp += 1
                        if curr["has_op"]:
                            op_loss_cnt += 1

            s_ids = tuple(sorted({str(r["series_id"]) for r in op_r})[:200])
            op_wins = sum(1 for r in op_r if r["won"])
            return CorpusOperatorEconomyAnalysis(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                possession_rounds=len(op_r),
                eligible_rounds=len(rows),
                mean_team_loadout_with_operator=round(sum(op_loads) / len(op_loads), 1)
                if op_loads
                else None,
                mean_team_loadout_without_operator=round(sum(no_loads) / len(no_loads), 1)
                if no_loads
                else None,
                by_economy_tier=tier_summary,
                retention_after_round_win_count=ret_win_cnt,
                retention_after_round_win_opportunities=ret_win_opp,
                retention_after_round_win_rate=round(ret_win_cnt / ret_win_opp, 4)
                if ret_win_opp > 0
                else None,
                operator_after_round_loss_count=op_loss_cnt,
                operator_after_round_loss_opportunities=op_loss_opp,
                operator_after_round_loss_rate=round(op_loss_cnt / op_loss_opp, 4)
                if op_loss_opp > 0
                else None,
                operator_round_win_rate=round(op_wins / len(op_r), 4) if op_r else None,
                evidence_series_ids=s_ids,
                limitations=(
                    "STL exposes end-of-freezetime loadoutValue, not per-item purchases or weapon "
                    "drops between teammates.",
                    "4,700 credits reflects standard price; recovered/dropped Operators cost 0.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def patterns_and_vulnerabilities(
        self, filters: TacticalFilters | None = None
    ) -> tuple[tuple[OperatorPatternFinding, ...], tuple[OperatorVulnerabilityFinding, ...]]:
        """Run deterministic rule-based Operator pattern discovery & cluster-FDR vulnerabilities."""
        clean = filters or TacticalFilters()
        prof = self.profile(clean)
        opn = self.opening_duels(clean)
        base_filters = TacticalFilters(
            map_id=clean.map_id, side=clean.side, quality_mode=clean.quality_mode
        )
        base_prof = self.profile(base_filters)
        base_opn = self.opening_duels(base_filters)

        # Series clusters for Operator possession rounds
        spec = _spec_from_filters(clean)
        ctes, params = self._repo.build_scope_ctes(spec)
        where_op, p_op = self._op_where(clean)
        sc_rows = self._repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                wo.series_id,
                COUNT(DISTINCT wo.round_id) AS n_op,
                SUM(CASE WHEN wo.team_id = sr.winner_team_id THEN 1 ELSE 0 END) AS w_op
            FROM (
                SELECT DISTINCT series_id, round_id, team_id
                FROM weapon_observations wo
                WHERE {where_op} AND wo.kind = 'POSSESSION'
            ) wo
            INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
            GROUP BY 1
            """,
            [*params, *p_op],
        )
        poss_clusters = [(int(r["w_op"] or 0), int(r["n_op"] or 0)) for r in sc_rows]

        patterns: list[OperatorPatternFinding] = []
        raw_vulns: list[dict[str, Any]] = []
        raw_pvals: list[float] = []

        # Pattern/vuln 1: Operator possession round win rate vs corpus baseline
        n_pr = prof.rounds_with_confirmed_possession
        base_pr = base_prof.possession_round_win_rate or 0.5
        if prof.possession_round_win_rate is not None and n_pr >= 10:
            pv, deff = clustered_proportion_pvalue(
                poss_clusters,
                round(base_pr * max(1, base_prof.rounds_with_confirmed_possession)),
                max(1, base_prof.rounds_with_confirmed_possession),
            )
            deff_r = round(deff, 2) if deff is not None else None
            h_val = round(cohens_h(prof.possession_round_win_rate, base_pr), 4)
            patterns.append(
                OperatorPatternFinding(
                    pattern_id="op_possession_round_conversion",
                    description="Round win rate in rounds with confirmed freeze-time Operator.",
                    metric_name="operator_possession_round_win_rate",
                    observed_value=prof.possession_round_win_rate,
                    baseline_value=base_pr,
                    effect_size_h=h_val,
                    sample_size=n_pr,
                    independent_series_count=len(poss_clusters),
                    clustered_p_value=round(pv, 6) if pv is not None else None,
                    adjusted_q_value=None,
                    design_effect=deff_r,
                    wilson_95_ci=prof.possession_wilson_95_ci,
                    evidence_series_ids=prof.evidence_series_ids[:50],
                )
            )
            raw_pvals.append(pv if pv is not None else 1.0)
            raw_vulns.append(
                {
                    "id": "vuln_op_possession_win_rate",
                    "metric": "operator_possession_round_win_rate",
                    "obs": prof.possession_round_win_rate,
                    "base": base_pr,
                    "h": h_val,
                    "n": n_pr,
                    "s": len(poss_clusters),
                    "pv": pv,
                    "deff": deff_r,
                }
            )
        else:
            raw_pvals.append(1.0)
            raw_vulns.append(
                {
                    "id": "vuln_op_possession_win_rate",
                    "metric": "operator_possession_round_win_rate",
                    "obs": prof.possession_round_win_rate,
                    "base": base_pr,
                    "h": None,
                    "n": n_pr,
                    "s": len(poss_clusters),
                    "pv": None,
                    "deff": None,
                }
            )

        # Pattern/vuln 2: Opening FK conversion with Operator vs baseline
        base_fk = base_opn.operator_fk_conversion_rate or 0.70
        if opn.operator_fk_conversion_rate is not None and opn.operator_first_kills >= 5:
            h_fk = round(cohens_h(opn.operator_fk_conversion_rate, base_fk), 4)
            patterns.append(
                OperatorPatternFinding(
                    pattern_id="op_opening_fk_conversion",
                    description="Round conversion after earliest round kill with Operator.",
                    metric_name="operator_fk_conversion_rate",
                    observed_value=opn.operator_fk_conversion_rate,
                    baseline_value=base_fk,
                    effect_size_h=h_fk,
                    sample_size=opn.operator_first_kills,
                    independent_series_count=len(opn.evidence_series_ids),
                    wilson_95_ci=opn.operator_fk_wilson_95_ci,
                    evidence_series_ids=opn.evidence_series_ids[:50],
                )
            )

        qvals = benjamini_hochberg_fdr(raw_pvals) if raw_pvals else []
        vulns: list[OperatorVulnerabilityFinding] = []
        for idx, item in enumerate(raw_vulns):
            qv = qvals[idx] if idx < len(qvals) else None
            if item["n"] == 0 or item["obs"] is None:
                cls: Literal[
                    "SUPPORTED_OBSERVATION",
                    "POTENTIAL_VULNERABILITY",
                    "INSUFFICIENT_EVIDENCE",
                    "NOT_ASSESSABLE",
                ] = "NOT_ASSESSABLE"
                rat = "No confirmed Operator observations under selected filters."
            elif item["n"] < 15 or item["s"] < 3:
                cls = "INSUFFICIENT_EVIDENCE"
                rat = f"Requires >=15 rounds & >=3 series (n={item['n']}, series={item['s']})."
            elif item["h"] is not None and item["h"] <= -0.15 and qv is not None and qv < 0.25:
                cls = "POTENTIAL_VULNERABILITY"
                rat = (
                    f"Operator win rate {item['obs']:.3f} trails baseline {item['base']:.3f} "
                    f"(h={item['h']}, clustered q={qv:.4f}, DEFF={item['deff']})."
                )
            else:
                cls = "SUPPORTED_OBSERVATION"
                rat = (
                    f"Adequate sample (n={item['n']}, series={item['s']}); no significant negative "
                    f"Operator vulnerability vs baseline {item['base']:.3f} (DEFF={item['deff']})."
                )
            vulns.append(
                OperatorVulnerabilityFinding(
                    vulnerability_id=item["id"],
                    metric_name=item["metric"],
                    classification=cls,
                    observed_value=item["obs"],
                    baseline_value=item["base"],
                    effect_size_h=item["h"],
                    sample_size=item["n"],
                    independent_series_count=item["s"],
                    clustered_p_value=round(item["pv"], 6) if item["pv"] is not None else None,
                    adjusted_q_value=round(qv, 6) if qv is not None else None,
                    design_effect=item["deff"],
                    rationale=rat,
                    evidence_series_ids=prof.evidence_series_ids[:50],
                    limitations=(
                        "Series-clustered variance; does not prescribe tactical counterplay.",
                    ),
                )
            )
        return (tuple(patterns), tuple(vulns))

    def compare_players(
        self,
        player_a_id: str,
        player_b_id: str,
        *,
        base_filters: TacticalFilters | None = None,
    ) -> CorpusOperatorComparison:
        """Compare two players with identical contextual filters and comparability warnings."""
        clean = (base_filters or TacticalFilters()).model_copy(update={"player_id": None})
        fa = clean.model_copy(update={"player_id": player_a_id})
        fb = clean.model_copy(update={"player_id": player_b_id})
        pa = self.profile(fa)
        pb = self.profile(fb)
        oa = self.opening_duels(fa)
        ob = self.opening_duels(fb)
        warns: list[str] = []
        if pa.rounds_with_confirmed_possession < 15 or pb.rounds_with_confirmed_possession < 15:
            warns.append("At least one player has <15 confirmed Operator possession rounds.")
        if set(pa.kills_by_map) != set(pb.kills_by_map):
            warns.append("Players differ in map distributions.")
        deltas: dict[str, float | None] = {
            "kills_delta": float(pa.kill_count - pb.kill_count),
            "possession_rounds_delta": float(
                pa.rounds_with_confirmed_possession - pb.rounds_with_confirmed_possession
            ),
            "op_first_kills_delta": float(oa.operator_first_kills - ob.operator_first_kills),
        }
        return CorpusOperatorComparison(
            source_label=pa.source_label,
            dataset_commit_sha=pa.dataset_commit_sha,
            player_a_id=player_a_id,
            player_b_id=player_b_id,
            profile_a=pa,
            profile_b=pb,
            openings_a=oa,
            openings_b=ob,
            deltas=deltas,
            comparable=len(warns) == 0,
            warnings=tuple(warns),
            limitations=(
                "Descriptive weapon-event comparison; not a complete player skill ranking.",
            ),
        )

    def build_report(
        self,
        filters: TacticalFilters | None = None,
        *,
        generate_charts: bool = False,
    ) -> CorpusOperatorReport:
        """Build complete 14-section deterministic Phase 5 Operator Profiling report."""
        from stratx.intelligence.operator.reports import generate_operator_charts

        clean = filters or TacticalFilters()
        src, sha = self._source_meta()
        prof = self.profile(clean)
        opn = self.opening_duels(clean)
        hm = self.heatmap(clean) if clean.map_id is not None else None
        repos = self.repositioning(clean)
        econ = self.economy(clean)
        pats, vulns = self.patterns_and_vulnerabilities(clean)

        viz_datasets = (
            VisualizationDataset(
                chart_id="operator_player_kills",
                title="Operator Confirmed Kills & Freeze-Time Possessions",
                chart_type="bar",
                metric_definition="confirmed Operator kills & possessions",
                units="count",
                sample_size=prof.kill_count,
                observation_category="KILL_AND_POSSESSION",
                dataset_commit_sha=sha,
                effective_filters=clean,
                data_points=tuple(
                    {
                        "player_id": p.player_id,
                        "player_name": p.player_name,
                        "kills": p.kills,
                        "damage_total": p.damage_total,
                        "possession_rounds": p.possession_rounds,
                    }
                    for p in prof.player_leaders[:12]
                ),
                evidence_series_ids=prof.evidence_series_ids[:50],
                limitations=("Unknown-weapon kills excluded strictly.",),
            ),
            VisualizationDataset(
                chart_id="operator_economy_tiers",
                title="Operator Possession Rate by Freeze-Time Economy Tier",
                chart_type="bar",
                metric_definition="Operator possession rounds / team rounds in tier",
                units="proportion",
                sample_size=econ.possession_rounds,
                observation_category="FREEZE_TIME_POSSESSION_ECONOMY",
                dataset_commit_sha=sha,
                effective_filters=clean,
                data_points=tuple({"tier": k, **v} for k, v in econ.by_economy_tier.items()),
                evidence_series_ids=econ.evidence_series_ids[:50],
                limitations=("Uses end-of-freezetime loadoutValue conventions.",),
            ),
        )

        report = CorpusOperatorReport(
            source_label=src,
            dataset_commit_sha=sha,
            generated_at=datetime.now(UTC).isoformat(),
            effective_filters=clean,
            overview={
                "team_id": clean.team_id,
                "player_id": clean.player_id,
                "map_id": clean.map_id,
                "kills": prof.kill_count,
                "damage_total": prof.damage_total,
                "possession_rounds": prof.rounds_with_confirmed_possession,
            },
            dataset_coverage={
                "eligible_series": prof.eligible_series_count,
                "eligible_games": prof.eligible_game_count,
                "eligible_rounds": prof.eligible_round_count,
                "possession_count": prof.possession_count,
                "damage_event_count": prof.damage_event_count,
                "kill_count": prof.kill_count,
            },
            profile=prof,
            purchase_and_possession_note=(
                "STL records freeze-time POSSESSION (`>=1` per round) with 0 PURCHASE rows; direct "
                "purchases vs teammate weapon drops remain indistinguishable."
            ),
            engagements_summary={
                "damage_events": prof.damage_event_count,
                "damage_total": prof.damage_total,
                "confirmed_kills": prof.kill_count,
                "multi_kill_rounds_2plus": prof.multi_kill_rounds_2plus,
                "kills_by_phase": prof.kills_by_round_phase,
                "firing_events_and_accuracy": _UNAVAILABLE_OPERATOR["firing_and_shot_accuracy"],
            },
            openings=opn,
            positioning_heatmap=hm,
            repositioning=repos,
            economy=econ,
            patterns=pats,
            vulnerabilities=vulns,
            visualization_datasets=viz_datasets,
            evidence_series_ids=prof.evidence_series_ids,
            statistical_limitations=prof.limitations + opn.limitations + econ.limitations,
            unsupported_capabilities=tuple(
                {"capability": k, "reason": v} for k, v in _UNAVAILABLE_OPERATOR.items()
            ),
        )
        if generate_charts:
            chart_paths = generate_operator_charts(self._settings, report)
            return report.model_copy(update={"chart_paths": tuple(chart_paths)})
        return report
