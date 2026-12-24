"""Full-corpus Phase 5 Utility Intelligence Engine over DuckDB + Zstd Parquet."""

from __future__ import annotations

import math
from collections import Counter, OrderedDict, defaultdict
from datetime import UTC, datetime
from statistics import median
from typing import Any, Literal

from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.intelligence.specialized.models import AbilityCategory
from stratx.intelligence.tactical.confidence import (
    benjamini_hochberg_fdr,
    clustered_proportion_pvalue,
    cohens_h,
    wilson_interval,
)
from stratx.intelligence.tactical.corpus_engine import _spec_from_filters
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.ability_registry import (
    ABILITY_REGISTRY_BY_DAMAGE_WEAPON,
    ability_ids_for_category,
    classify_ability,
)
from stratx.intelligence.utility.models import (
    AbilityUsageRow,
    CorpusUtilityComparison,
    CorpusUtilityHeatmap,
    CorpusUtilityOutcomeAnalysis,
    CorpusUtilityReport,
    CorpusUtilityUsageProfile,
    DirectAbilityDamageRow,
    OpponentUtilityTendencySummary,
    PlayerUtilitySummary,
    UtilityCapabilityItem,
    UtilityDataCapabilityMatrix,
    UtilityHeatmapCell,
    UtilityOutcomeAssociationRow,
    UtilityReferenceEntry,
    UtilityReferenceLibrary,
    UtilitySequenceFinding,
    UtilityTimingStats,
    VisualizationDataset,
)
from stratx.repositories.tactical_queries import TacticalQueryRepository
from stratx.storage.analytical import AnalyticalStorePaths, resolve_analytical_paths

_CACHE_VERSION = "5.0.0"
_GRID_DEFAULT = 16
_GRID_MIN = 4
_GRID_MAX = 64

_UNAVAILABLE_UTILITY: dict[str, str] = {
    "projectile_trajectories": (
        "STL ability supplements do not record mid-flight projectile coordinates."
    ),
    "landing_or_effect_positions": (
        "Confirmed ability landing/effect coordinates and map geometry collision meshes are absent."
    ),
    "effect_durations_and_affected_targets": (
        "Flash blind durations, smoke vision-block events, and recon scans are not recorded."
    ),
    "remaining_charges": (
        "Inventory charge counts before activation are unavailable (`charges_consumed` only)."
    ),
}


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac, 3)


def _buy_tier_sql(alias: str = "sr") -> str:
    return (
        f"CASE WHEN {alias}.is_pistol THEN 'PISTOL' "
        f"WHEN ee.credits_spent IS NULL THEN 'UNKNOWN' "
        f"WHEN ee.credits_spent < 7500 THEN 'ECO' "
        f"WHEN ee.credits_spent < 20000 THEN 'FORCE_HALF' "
        f"ELSE 'FULL_BUY' END"
    )


class CorpusUtilityEngine:
    """Deterministic full-corpus utility usage, timing, origin-grid, sequence & outcome engine."""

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

    def _cast_where(self, filters: TacticalFilters) -> tuple[str, list[Any]]:
        conds = ["ac.session_valid = TRUE"]
        params: list[Any] = []
        if filters.team_id is not None:
            conds.append("ac.team_id = ?")
            params.append(filters.team_id)
        if filters.player_id is not None:
            conds.append("ac.player_id = ?")
            params.append(filters.player_id)
        if filters.agent_ids:
            ph = ",".join("?" for _ in filters.agent_ids)
            conds.append(f"LOWER(ac.agent_id) IN ({ph})")
            params.extend(a.casefold() for a in filters.agent_ids)
        return (" AND ".join(conds), params)

    def verify_capabilities(self) -> UtilityDataCapabilityMatrix:
        """Task 1 verification of actual utility telemetry columns & coverage in DuckDB."""
        self._repo.ensure_ready()
        src, sha = self._source_meta()

        def _compute() -> UtilityDataCapabilityMatrix:
            row = self._repo.fetch_duckdb(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(occurred_at) AS ts_cnt,
                    COUNT(pos_x) AS pos_cnt,
                    COUNT(view_x) AS view_cnt,
                    COUNT(vel_x) AS vel_cnt,
                    COUNT(charges_consumed) AS charge_cnt,
                    SUM(CASE WHEN within_map_bounds THEN 1 ELSE 0 END) AS bounds_cnt
                FROM ability_casts
                WHERE session_valid = TRUE
                """
            )[0]
            ab_dmg = self._repo.fetch_duckdb(
                """
                SELECT
                    SUM(CASE WHEN kind = 'DAMAGE' THEN 1 ELSE 0 END) AS dmg_cnt,
                    SUM(CASE WHEN kind = 'KILL' THEN 1 ELSE 0 END) AS kill_cnt
                FROM weapon_observations
                WHERE session_valid = TRUE
                  AND LOWER(weapon_id) IN (
                    'aftershock','annihilation','armageddon','blade-storm','blast-pack','blaze',
                    'boom-bot','frag-ment','guided-salvo','hot-hands','hunter''s-fury',
                    'incendiary','meddle','mosh-pit','nanoswarm','orbital-strike','overdrive',
                    'paint-shells','razorvine','shock-bolt','showstopper','snake-bite',
                    'special-delivery','tour-de-force','trailblazer','trapwire','turret'
                  )
                """
            )[0]
            tot = int(row["total"] or 0)

            def _rate(v: int) -> float | None:
                return round(v / tot, 6) if tot > 0 else None

            caps = (
                UtilityCapabilityItem(
                    capability="agent_and_ability_activation_events",
                    status="FULLY_SUPPORTED" if tot > 0 else "REQUIRES_ADDITIONAL_DATA",
                    observed_count=tot,
                    population_rate=1.0 if tot > 0 else None,
                    semantics_note="Verified GRID + supplement cast activations.",
                    limitation="Joined + supplement-only (`in_grid=false`) casts combined.",
                ),
                UtilityCapabilityItem(
                    capability="ability_activation_timestamps",
                    status="FULLY_SUPPORTED" if int(row["ts_cnt"] or 0) > 0 else "UNSUPPORTED",
                    observed_count=int(row["ts_cnt"] or 0),
                    population_rate=_rate(int(row["ts_cnt"] or 0)),
                    semantics_note="UTC event occurrence timestamps.",
                    limitation="1 Hz Americas frames may snap occurrence within ~1s.",
                ),
                UtilityCapabilityItem(
                    capability="ability_activation_origin_coordinates",
                    status="PARTIALLY_SUPPORTED",
                    observed_count=int(row["bounds_cnt"] or 0),
                    population_rate=_rate(int(row["bounds_cnt"] or 0)),
                    semantics_note=(
                        "Caster 3D origin (pos_x/y/z) & aim direction (view_x/y/z) in "
                        "val_game_units_z_up cm."
                    ),
                    limitation=(
                        "NOT landing/effect locations; 1 Hz and OOB rows flagged explicitly."
                    ),
                ),
                UtilityCapabilityItem(
                    capability="charges_consumed_per_cast",
                    status="PARTIALLY_SUPPORTED",
                    observed_count=int(row["charge_cnt"] or 0),
                    population_rate=_rate(int(row["charge_cnt"] or 0)),
                    semantics_note="Charges expended on each cast event.",
                    limitation="Does not expose remaining charges or pre-round inventory.",
                ),
                UtilityCapabilityItem(
                    capability="ability_damage_and_eliminations",
                    status="PARTIALLY_SUPPORTED",
                    observed_count=int(ab_dmg["dmg_cnt"] or 0) + int(ab_dmg["kill_cnt"] or 0),
                    population_rate=None,
                    semantics_note=(
                        "Direct damage & kill attribution across 27 damaging ability weapon_ids "
                        "in weapon_observations."
                    ),
                    limitation=(
                        "Covers damaging/trap abilities only; flash blinds, recon scans & heals "
                        "remain unobserved."
                    ),
                ),
                UtilityCapabilityItem(
                    capability="projectile_trajectories_landing_and_effect_areas",
                    status="UNSUPPORTED",
                    observed_count=0,
                    population_rate=0.0 if tot > 0 else None,
                    semantics_note="Absent from STL feeds and map geometry.",
                    limitation="Never inferred from caster origin or view vector.",
                ),
                UtilityCapabilityItem(
                    capability="ability_effect_duration_and_flash_assists",
                    status="UNSUPPORTED",
                    observed_count=0,
                    population_rate=0.0 if tot > 0 else None,
                    semantics_note="Status effects and flash assist links absent from STL feeds.",
                    limitation="Sequence proximity indicates temporal association only.",
                ),
                UtilityCapabilityItem(
                    capability="ability_remaining_inventory_charges",
                    status="UNSUPPORTED",
                    observed_count=0,
                    population_rate=0.0 if tot > 0 else None,
                    semantics_note="Remaining charge counts absent from STL feeds.",
                    limitation="Never claim a player failed to use available utility.",
                ),
            )
            return UtilityDataCapabilityMatrix(
                source_label=src,
                dataset_commit_sha=sha,
                capabilities=caps,
                limitations=tuple(_UNAVAILABLE_UTILITY.values()),
            )

        return self._cached(f"{sha}:{_CACHE_VERSION}:caps", _compute)  # type: ignore[no-any-return]

    def usage_and_timing(
        self,
        filters: TacticalFilters | None = None,
        *,
        ability_id: str | None = None,
        category: AbilityCategory | None = None,
    ) -> CorpusUtilityUsageProfile:
        """Analyze team/player/ability/phase/economy usage and timing distributions."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        norm_ab = ability_id.strip().casefold() if ability_id else None
        key = (
            f"{sha}:{_CACHE_VERSION}:usage:{spec.canonical_hash()}:"
            f"{norm_ab}:{category.value if category else ''}"
        )

        def _compute() -> CorpusUtilityUsageProfile:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_ac, p_ac = self._cast_where(clean)
            extra_conds = [where_ac]
            extra_params = list(p_ac)
            if norm_ab is not None:
                extra_conds.append("LOWER(ac.ability_id) = ?")
                extra_params.append(norm_ab)
            if category is not None:
                cat_ids = ability_ids_for_category(category)
                if not cat_ids:
                    extra_conds.append("1 = 0")
                else:
                    ph = ",".join("?" for _ in cat_ids)
                    extra_conds.append(f"LOWER(ac.ability_id) IN ({ph})")
                    extra_params.extend(cat_ids)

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

            # Economy round baseline & tier distribution
            tier_rounds = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    {_buy_tier_sql("sr")} AS tier,
                    COUNT(DISTINCT sr.round_id) AS n_rounds
                FROM scoped_rounds sr
                LEFT JOIN economy_events ee
                    ON ee.round_id = sr.round_id
                   AND ee.team_id = COALESCE(?, sr.team1_id)
                GROUP BY 1
                """,
                [*params, clean.team_id],
            )
            rounds_by_tier = {str(r["tier"]): int(r["n_rounds"] or 0) for r in tier_rounds}

            map_rounds = {
                str(r["map_id"]): int(r["n_rounds"] or 0)
                for r in self._repo.fetch_duckdb(
                    f"""
                    {ctes}
                    SELECT sg.map_id, COUNT(DISTINCT sr.round_id) AS n_rounds
                    FROM scoped_rounds sr
                    INNER JOIN scoped_games sg ON sg.game_id = sr.game_id
                    GROUP BY 1
                    """,
                    params,
                )
            }

            casts = self._repo.fetch_duckdb(
                f"""
                {ctes},
                first_kills AS (
                    SELECT
                        ce.round_id,
                        MIN(ce.occurred_at) AS fk_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'KILL'
                    GROUP BY 1
                ),
                plants AS (
                    SELECT
                        ce.round_id,
                        MIN(ce.occurred_at) AS plant_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'SPIKE_PLANT'
                    GROUP BY 1
                )
                SELECT
                    ac.series_id,
                    ac.game_id,
                    ac.round_id,
                    sg.map_id,
                    ac.player_id,
                    COALESCE(pl.name, ac.player_id) AS player_name,
                    ac.team_id,
                    CASE
                        WHEN ac.team_id = sr.team1_id THEN sr.team1_side
                        WHEN ac.team_id = sr.team2_id THEN sr.team2_side
                        ELSE 'UNKNOWN'
                    END AS side,
                    LOWER(ac.agent_id) AS agent_id,
                    LOWER(ac.ability_id) AS ability_id,
                    COALESCE(ac.slot, 'UNKNOWN') AS slot,
                    COALESCE(ac.charges_consumed, 1) AS charges,
                    ac.in_grid,
                    ac.low_rate_1hz,
                    ac.within_map_bounds,
                    {_buy_tier_sql("sr")} AS eco_tier,
                    DATEDIFF('millisecond', sr.started_at, ac.occurred_at) / 1000.0 AS offset_s,
                    DATEDIFF('millisecond', ac.occurred_at, fk.fk_at) / 1000.0 AS before_fk_s,
                    DATEDIFF('millisecond', ac.occurred_at, pt.plant_at) / 1000.0 AS before_plant_s,
                    CAST(ac.occurred_at AS VARCHAR) AS ts_iso
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                INNER JOIN scoped_games sg ON sg.game_id = ac.game_id
                LEFT JOIN players pl ON pl.player_id = ac.player_id
                LEFT JOIN first_kills fk ON fk.round_id = ac.round_id
                LEFT JOIN plants pt ON pt.round_id = ac.round_id
                LEFT JOIN economy_events ee
                    ON ee.round_id = ac.round_id AND ee.team_id = ac.team_id
                WHERE {" AND ".join(extra_conds)}
                ORDER BY ac.round_id ASC, ac.occurred_at ASC
                """,
                [*params, *extra_params],
            )

            n_rounds = int(round_meta["n_rounds"] or 0)
            total_casts = len(casts)
            total_charges = sum(int(c["charges"] or 1) for c in casts)
            rounds_with_cast = {str(c["round_id"]) for c in casts}
            offsets: list[float] = []
            missing_offsets = 0
            before_fk: list[float] = []
            before_plant: list[float] = []
            inter_casts: list[float] = []

            cat_counts: Counter[str] = Counter()
            slot_counts: Counter[str] = Counter()
            phase_counts: Counter[str] = Counter()
            side_casts: Counter[str] = Counter()
            side_rounds: dict[str, set[str]] = defaultdict(set)
            map_casts: Counter[str] = Counter()
            eco_casts: Counter[str] = Counter()
            low_1hz = oob = in_grid = supp_only = pre_fk_cnt = pre_pt_cnt = post_pt_cnt = 0

            ab_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            pl_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            pl_names: dict[str, str] = {}
            casts_by_round: dict[str, list[float]] = defaultdict(list)
            casts_by_series: Counter[str] = Counter()

            for c in casts:
                ab_spec = classify_ability(str(c["ability_id"]), agent_id=str(c["agent_id"]))
                for cat in ab_spec.categories:
                    cat_counts[cat.value] += 1
                slot_counts[str(c["slot"])] += 1
                side_str = str(c["side"] or "UNKNOWN")
                side_casts[side_str] += 1
                side_rounds[side_str].add(str(c["round_id"]))
                map_casts[str(c["map_id"])] += 1
                eco_casts[str(c["eco_tier"])] += 1
                casts_by_series[str(c["series_id"])] += 1
                if c["low_rate_1hz"]:
                    low_1hz += 1
                if c["within_map_bounds"] is False:
                    oob += 1
                if c["in_grid"]:
                    in_grid += 1
                else:
                    supp_only += 1

                off = float(c["offset_s"]) if c["offset_s"] is not None else None
                if off is not None and 0.0 <= off <= 300.0:
                    offsets.append(off)
                    casts_by_round[str(c["round_id"])].append(off)
                    if off <= 30.0:
                        phase_counts["EARLY"] += 1
                    elif off <= 70.0:
                        phase_counts["MID"] += 1
                    else:
                        phase_counts["LATE"] += 1
                else:
                    missing_offsets += 1
                    phase_counts["UNKNOWN"] += 1

                bfk = float(c["before_fk_s"]) if c["before_fk_s"] is not None else None
                if bfk is not None and bfk > 0:
                    pre_fk_cnt += 1
                    before_fk.append(bfk)
                bpt = float(c["before_plant_s"]) if c["before_plant_s"] is not None else None
                if bpt is not None:
                    if bpt >= 0:
                        pre_pt_cnt += 1
                        before_plant.append(bpt)
                    else:
                        post_pt_cnt += 1

                ab_groups[(str(c["agent_id"]), str(c["ability_id"]))].append(c)
                pid = str(c["player_id"])
                pl_groups[pid].append(c)
                pl_names[pid] = str(c["player_name"] or pid)

            for r_offs in casts_by_round.values():
                if len(r_offs) > 1:
                    s_o = sorted(r_offs)
                    for a_o, b_o in zip(s_o, s_o[1:], strict=False):
                        if b_o >= a_o:
                            inter_casts.append(b_o - a_o)

            offsets.sort()
            inter_casts.sort()
            before_fk.sort()
            before_plant.sort()
            p25 = _quantile(offsets, 0.25)
            p75 = _quantile(offsets, 0.75)
            iqr = round(p75 - p25, 3) if p25 is not None and p75 is not None else None

            # 10s timing histogram
            hist_bins: list[dict[str, Any]] = []
            bin_counts: Counter[int] = Counter(min(int(o // 10), 11) for o in offsets)
            for b_idx in range(12):
                lo_s = b_idx * 10
                hi_s = lo_s + 10
                label = f"{lo_s}-{hi_s}s" if b_idx < 11 else "110s+"
                cnt = bin_counts.get(b_idx, 0)
                hist_bins.append(
                    {
                        "bin_label": label,
                        "start_s": lo_s,
                        "count": cnt,
                        "fraction": round(cnt / len(offsets), 4) if offsets else 0.0,
                    }
                )

            timing = UtilityTimingStats(
                timestamped_casts=len(offsets),
                missing_or_negative_offset_casts=missing_offsets,
                median_seconds_from_round_start=round(median(offsets), 3) if offsets else None,
                mean_seconds_from_round_start=round(sum(offsets) / len(offsets), 3)
                if offsets
                else None,
                p25_seconds_from_round_start=p25,
                p75_seconds_from_round_start=p75,
                iqr_seconds=iqr,
                median_inter_cast_seconds=round(median(inter_casts), 3) if inter_casts else None,
                median_seconds_before_first_kill=round(median(before_fk), 3) if before_fk else None,
                median_seconds_before_spike_plant=round(median(before_plant), 3)
                if before_plant
                else None,
                histogram_10s_bins=tuple(hist_bins),
            )

            ab_rows: list[AbilityUsageRow] = []
            for (ag_id, ab_id), items in sorted(
                ab_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])
            ):
                spec_ab = classify_ability(ab_id, agent_id=ag_id)
                ab_offs = sorted(
                    float(x["offset_s"])
                    for x in items
                    if x["offset_s"] is not None and 0.0 <= float(x["offset_s"]) <= 300.0
                )
                ab_rnds = {str(x["round_id"]) for x in items}
                ab_rows.append(
                    AbilityUsageRow(
                        agent_id=spec_ab.agent_id,
                        agent_name=spec_ab.agent_name,
                        agent_role=spec_ab.agent_role,
                        ability_id=spec_ab.ability_id,
                        ability_name=spec_ab.ability_name,
                        categories=tuple(c.value for c in spec_ab.categories),
                        is_known=spec_ab.is_known,
                        cast_count=len(items),
                        rounds_with_cast=len(ab_rnds),
                        casts_per_eligible_round=round(len(items) / n_rounds, 4)
                        if n_rounds > 0
                        else None,
                        distinct_players=len({str(x["player_id"]) for x in items}),
                        median_round_offset_s=round(median(ab_offs), 3) if ab_offs else None,
                        low_rate_1hz_count=sum(1 for x in items if x["low_rate_1hz"]),
                        grid_only_count=sum(1 for x in items if x["slot"] == "GRID_ONLY"),
                        slot_notes=spec_ab.slot_notes,
                    )
                )

            pl_summaries: list[PlayerUtilitySummary] = []
            for pid, items in sorted(pl_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                ab_ctr = Counter((str(x["agent_id"]), str(x["ability_id"])) for x in items)
                ult_cnt = sum(1 for x in items if str(x["slot"]) == "ULTIMATE")
                p_rnds = len({str(x["round_id"]) for x in items})
                pl_summaries.append(
                    PlayerUtilitySummary(
                        player_id=pid,
                        player_name=pl_names[pid],
                        team_ids=tuple(sorted({str(x["team_id"]) for x in items if x["team_id"]})),
                        total_casts=len(items),
                        rounds_with_cast=p_rnds,
                        eligible_rounds=n_rounds,
                        casts_per_eligible_round=round(len(items) / n_rounds, 4)
                        if n_rounds > 0
                        else None,
                        ultimate_casts=ult_cnt,
                        top_abilities=tuple(
                            {"agent_id": a, "ability_id": b, "casts": n}
                            for (a, b), n in ab_ctr.most_common(5)
                        ),
                    )
                )

            side_summary = {
                s_k: {
                    "casts": side_casts[s_k],
                    "rounds_with_casts": len(side_rounds[s_k]),
                    "casts_per_observed_round": round(side_casts[s_k] / len(side_rounds[s_k]), 4)
                    if side_rounds[s_k]
                    else None,
                }
                for s_k in sorted(side_casts)
            }
            map_breakdown = tuple(
                {
                    "map_id": m_id,
                    "casts": map_casts[m_id],
                    "eligible_rounds": map_rounds.get(m_id, 0),
                    "casts_per_round": round(map_casts[m_id] / map_rounds[m_id], 4)
                    if map_rounds.get(m_id, 0) > 0
                    else None,
                }
                for m_id in sorted(map_casts, key=lambda x: (-map_casts[x], x))
            )
            eco_summary = {
                tier: {
                    "casts": eco_casts.get(tier, 0),
                    "eligible_rounds": rounds_by_tier.get(tier, 0),
                    "casts_per_round": round(eco_casts.get(tier, 0) / rounds_by_tier[tier], 4)
                    if rounds_by_tier.get(tier, 0) > 0
                    else None,
                }
                for tier in sorted(set(rounds_by_tier) | set(eco_casts))
            }

            chron_trend: dict[str, Any] = {"available": False}
            if len(series_rows) >= 2:
                mid_idx = len(series_rows) // 2
                early_s = {str(r["series_id"]) for r in series_rows[:mid_idx]}
                recent_s = {str(r["series_id"]) for r in series_rows[mid_idx:]}
                e_cnt = sum(casts_by_series[sid] for sid in early_s)
                r_cnt = sum(casts_by_series[sid] for sid in recent_s)
                chron_trend = {
                    "available": True,
                    "earlier_series_count": len(early_s),
                    "recent_series_count": len(recent_s),
                    "earlier_casts_per_series": round(e_cnt / len(early_s), 2),
                    "recent_casts_per_series": round(r_cnt / len(recent_s), 2),
                }

            return CorpusUtilityUsageProfile(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                eligible_series_count=int(round_meta["n_series"] or 0),
                eligible_game_count=int(round_meta["n_games"] or 0),
                eligible_round_count=n_rounds,
                total_casts=total_casts,
                total_charges_consumed=total_charges,
                rounds_with_any_cast=len(rounds_with_cast),
                casts_per_eligible_round=round(total_casts / n_rounds, 4) if n_rounds > 0 else None,
                low_rate_1hz_casts=low_1hz,
                out_of_bounds_casts=oob,
                in_grid_casts=in_grid,
                supplement_only_casts=supp_only,
                timing=timing,
                by_category=dict(sorted(cat_counts.items())),
                by_slot=dict(sorted(slot_counts.items())),
                by_side=side_summary,
                by_map=map_breakdown,
                by_round_phase=dict(sorted(phase_counts.items())),
                by_economy_tier=eco_summary,
                pre_first_kill_casts=pre_fk_cnt,
                pre_plant_casts=pre_pt_cnt,
                post_plant_casts=post_pt_cnt,
                chronological_trend=chron_trend,
                abilities=tuple(ab_rows),
                players=tuple(pl_summaries[:25]),
                evidence_series_ids=series_ids,
                limitations=(
                    "Counts represent observed cast activations, not total possible charges.",
                    "Remaining utility inventory is absent from STL feeds; unused charges cannot "
                    "be inferred.",
                    "1 Hz low-rate and supplement-only (`in_grid=false`) casts remain flagged.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def heatmap(
        self,
        filters: TacticalFilters | None = None,
        *,
        layer: Literal["activation_origin", "landing", "effect"] = "activation_origin",
        ability_id: str | None = None,
        category: AbilityCategory | None = None,
        grid_size: int = _GRID_DEFAULT,
        exclude_1hz: bool = False,
    ) -> CorpusUtilityHeatmap:
        """Build map-isolated activation-origin density grid (landing/effect fail closed)."""
        if layer in {"landing", "effect"}:
            raise DataValidationError(
                f"Layer `{layer}` is UNSUPPORTED on GRID_STL_OFFICIAL: ability supplements "
                "provide caster activation origin and aim vector only, never projectile landing "
                "or effect positions."
            )
        clean = filters or TacticalFilters()
        if not clean.map_id:
            raise DataValidationError(
                "map_id is required for utility heatmaps so distinct map coordinate frames are "
                "never mixed."
            )
        if not (_GRID_MIN <= grid_size <= _GRID_MAX):
            raise DataValidationError(f"grid_size must fall between {_GRID_MIN} and {_GRID_MAX}.")

        self._repo.ensure_ready()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        norm_ab = ability_id.strip().casefold() if ability_id else None
        key = (
            f"{sha}:{_CACHE_VERSION}:heatmap:{spec.canonical_hash()}:"
            f"{norm_ab}:{category.value if category else ''}:{grid_size}:{exclude_1hz}"
        )

        def _compute() -> CorpusUtilityHeatmap:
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
            if not bounds or bounds[0]["min_x"] is None or bounds[0]["max_x"] is None:
                raise DataValidationError(
                    f"Map `{clean.map_id}` lacks verified coordinate bounds; refusing heatmap."
                )
            min_x = float(bounds[0]["min_x"])
            max_x = float(bounds[0]["max_x"])
            min_y = float(bounds[0]["min_y"])
            max_y = float(bounds[0]["max_y"])
            span_x = max_x - min_x
            span_y = max_y - min_y
            if span_x <= 0 or span_y <= 0:
                raise DataValidationError(f"Map `{clean.map_id}` has invalid zero bounds span.")

            ctes, params = self._repo.build_scope_ctes(spec)
            where_ac, p_ac = self._cast_where(clean)
            extra = [where_ac]
            ep = list(p_ac)
            if norm_ab:
                extra.append("LOWER(ac.ability_id) = ?")
                ep.append(norm_ab)
            if category is not None:
                c_ids = ability_ids_for_category(category)
                ph = ",".join("?" for _ in c_ids)
                extra.append(f"LOWER(ac.ability_id) IN ({ph})")
                ep.extend(c_ids)
            if exclude_1hz:
                extra.append("NOT COALESCE(ac.low_rate_1hz, FALSE)")

            rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    ac.series_id,
                    ac.pos_x,
                    ac.pos_y,
                    ac.view_x,
                    ac.view_y,
                    ac.within_map_bounds,
                    ac.low_rate_1hz
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                WHERE {" AND ".join(extra)}
                """,
                [*params, *ep],
            )
            tot = len(rows)
            oob = 0
            in_b = 0
            low_inc = 0
            s_ids: set[str] = set()
            bins: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                s_ids.add(str(r["series_id"]))
                if r["within_map_bounds"] is False or r["pos_x"] is None or r["pos_y"] is None:
                    oob += 1
                    continue
                px = float(r["pos_x"])
                py = float(r["pos_y"])
                if not (min_x <= px <= max_x and min_y <= py <= max_y):
                    oob += 1
                    continue
                in_b += 1
                if r["low_rate_1hz"]:
                    low_inc += 1
                bx = min(grid_size - 1, max(0, int((px - min_x) / span_x * grid_size)))
                by = min(grid_size - 1, max(0, int((py - min_y) / span_y * grid_size)))
                bins[(bx, by)].append(r)

            cells: list[UtilityHeatmapCell] = []
            for (bx, by), items in sorted(bins.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                vx_vals = [float(i["view_x"]) for i in items if i["view_x"] is not None]
                vy_vals = [float(i["view_y"]) for i in items if i["view_y"] is not None]
                mx = round(sum(vx_vals) / len(vx_vals), 4) if vx_vals else None
                my = round(sum(vy_vals) / len(vy_vals), 4) if vy_vals else None
                cells.append(
                    UtilityHeatmapCell(
                        bin_x=bx,
                        bin_y=by,
                        center_cm_x=round(min_x + (bx + 0.5) * span_x / grid_size, 2),
                        center_cm_y=round(min_y + (by + 0.5) * span_y / grid_size, 2),
                        mean_aim_dx=mx,
                        mean_aim_dy=my,
                        cast_count=len(items),
                        fraction=round(len(items) / in_b, 6) if in_b > 0 else 0.0,
                        low_rate_1hz_count=sum(1 for i in items if i["low_rate_1hz"]),
                    )
                )

            return CorpusUtilityHeatmap(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                layer="activation_origin",
                map_id=clean.map_id or "",
                grid_size=grid_size,
                bounds_cm={"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
                total_casts=tot,
                in_bounds_casts=in_b,
                out_of_bounds_excluded=oob,
                low_rate_1hz_included=low_inc,
                exclude_1hz_applied=exclude_1hz,
                cells=tuple(cells),
                unavailable_layers={
                    "landing": _UNAVAILABLE_UTILITY["landing_or_effect_positions"],
                    "effect": _UNAVAILABLE_UTILITY["effect_durations_and_affected_targets"],
                },
                evidence_series_ids=tuple(sorted(s_ids)[:200]),
                limitations=(
                    "Cells represent caster activation-origin event density in cm coordinates.",
                    "Does NOT represent confirmed projectile landings, smoke coverage area, or "
                    "unauthorized mini-map imagery.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def reference_library(
        self,
        filters: TacticalFilters | None = None,
        *,
        agent_id: str | None = None,
        ability_id: str | None = None,
        spatial_tolerance_cm: float = 500.0,
        temporal_bucket_seconds: float = 15.0,
        min_observations: int = 3,
        limit: int = 30,
    ) -> UtilityReferenceLibrary:
        """Build deterministic cast-origin reference library without ML clustering."""
        if spatial_tolerance_cm <= 0 or temporal_bucket_seconds <= 0:
            raise DataValidationError(
                "spatial_tolerance_cm and temporal_bucket_seconds must be > 0."
            )
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        if not clean.map_id:
            raise DataValidationError("map_id is required to index map-specific reference entries.")
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        norm_ag = agent_id.strip().casefold() if agent_id else None
        norm_ab = ability_id.strip().casefold() if ability_id else None
        key = (
            f"{sha}:{_CACHE_VERSION}:lib:{spec.canonical_hash()}:{norm_ag}:{norm_ab}:"
            f"{spatial_tolerance_cm}:{temporal_bucket_seconds}:{min_observations}:{limit}"
        )

        def _compute() -> UtilityReferenceLibrary:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_ac, p_ac = self._cast_where(clean)
            extra = [where_ac, "ac.within_map_bounds = TRUE", "ac.pos_x IS NOT NULL"]
            ep = list(p_ac)
            if norm_ag:
                extra.append("LOWER(ac.agent_id) = ?")
                ep.append(norm_ag)
            if norm_ab:
                extra.append("LOWER(ac.ability_id) = ?")
                ep.append(norm_ab)

            rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    ac.series_id,
                    ac.round_id,
                    sg.map_id,
                    LOWER(ac.agent_id) AS agent_id,
                    LOWER(ac.ability_id) AS ability_id,
                    ac.team_id,
                    CASE
                        WHEN ac.team_id = sr.team1_id THEN sr.team1_side
                        WHEN ac.team_id = sr.team2_id THEN sr.team2_side
                        ELSE 'UNKNOWN'
                    END AS side,
                    ac.pos_x,
                    ac.pos_y,
                    COALESCE(ac.pos_z, 0.0) AS pos_z,
                    ac.view_x,
                    ac.view_y,
                    ac.view_z,
                    ac.low_rate_1hz,
                    DATEDIFF('millisecond', sr.started_at, ac.occurred_at) / 1000.0 AS offset_s
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                INNER JOIN scoped_games sg ON sg.game_id = ac.game_id
                WHERE {" AND ".join(extra)}
                """,
                [*params, *ep],
            )
            groups: dict[tuple[str, str, str, str, int, int, int], list[dict[str, Any]]] = (
                defaultdict(list)
            )
            for r in rows:
                off = float(r["offset_s"]) if r["offset_s"] is not None else -1.0
                if off < 0 or off > 300:
                    continue
                tb = int(off // temporal_bucket_seconds)
                cx = int(math.floor(float(r["pos_x"]) / spatial_tolerance_cm))
                cy = int(math.floor(float(r["pos_y"]) / spatial_tolerance_cm))
                groups[
                    (
                        str(r["map_id"]),
                        str(r["agent_id"]),
                        str(r["ability_id"]),
                        str(r["side"]),
                        tb,
                        cx,
                        cy,
                    )
                ].append(r)

            entries: list[UtilityReferenceEntry] = []
            for idx, (gkey, items) in enumerate(
                sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            ):
                if len(items) < min_observations:
                    continue
                mid, ag, ab, sd, tb, _, _ = gkey
                ab_spec = classify_ability(ab, agent_id=ag)
                n = len(items)
                mx = round(sum(float(i["pos_x"]) for i in items) / n, 2)
                my = round(sum(float(i["pos_y"]) for i in items) / n, 2)
                mz = round(sum(float(i["pos_z"]) for i in items) / n, 2)
                v_items = [i for i in items if i["view_x"] is not None]
                aim: tuple[float, float, float] | None = None
                if v_items:
                    vx = sum(float(i["view_x"]) for i in v_items) / len(v_items)
                    vy = sum(float(i["view_y"]) for i in v_items) / len(v_items)
                    vz = sum(float(i["view_z"] or 0.0) for i in v_items) / len(v_items)
                    norm = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
                    aim = (round(vx / norm, 4), round(vy / norm, 4), round(vz / norm, 4))
                offs = [float(i["offset_s"]) for i in items]
                med_off = round(median(offs), 2)
                phase = "EARLY" if med_off <= 30.0 else ("MID" if med_off <= 70.0 else "LATE")
                t_start = int(tb * temporal_bucket_seconds)
                t_end = int((tb + 1) * temporal_bucket_seconds)
                s_ids = tuple(sorted({str(i["series_id"]) for i in items})[:25])
                r_ids = tuple(sorted({str(i["round_id"]) for i in items})[:25])
                teams = tuple(
                    tid for tid, _ in Counter(str(i["team_id"]) for i in items).most_common(3)
                )
                low_f = round(sum(1 for i in items if i["low_rate_1hz"]) / n, 4)
                entries.append(
                    UtilityReferenceEntry(
                        reference_id=f"ref_{mid}_{ab}_{sd.lower()}_{idx + 1}",
                        map_id=mid,
                        agent_id=ag,
                        ability_id=ab,
                        ability_name=ab_spec.ability_name,
                        categories=tuple(c.value for c in ab_spec.categories),
                        side=sd,
                        round_phase=phase,
                        time_bucket_s=f"{t_start}-{t_end}s",
                        mean_origin_cm=(mx, my, mz),
                        mean_aim_direction=aim,
                        median_round_offset_s=med_off,
                        observation_count=n,
                        distinct_series_count=len({str(i["series_id"]) for i in items}),
                        distinct_round_count=len({str(i["round_id"]) for i in items}),
                        low_rate_1hz_fraction=low_f,
                        top_team_ids=teams,
                        evidence_series_ids=s_ids,
                        evidence_round_ids=r_ids,
                        limitations=(
                            "Recurring activation-origin region + timing reference only; NOT a "
                            "reproducible projectile lineup or confirmed landing location.",
                        ),
                    )
                )
                if len(entries) >= limit:
                    break

            return UtilityReferenceLibrary(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                spatial_tolerance_cm=spatial_tolerance_cm,
                temporal_bucket_seconds=temporal_bucket_seconds,
                min_observations=min_observations,
                entries=tuple(entries),
                limitations=(
                    "Deterministic spatial/temporal binning (zero ML clustering).",
                    "Projectile trajectory, camera pitch/yaw instructions & landings unavailable.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def sequences_and_coordination(
        self,
        filters: TacticalFilters | None = None,
        *,
        window_seconds: float = 8.0,
        multi_player_only: bool = False,
        min_occurrences: int = 3,
        limit: int = 25,
    ) -> tuple[UtilitySequenceFinding, ...]:
        """Identify ordered ability activation pairs & multi-player coordination candidates."""
        if window_seconds <= 0 or not math.isfinite(window_seconds):
            raise DataValidationError("window_seconds must be finite and > 0.")
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        key = (
            f"{self._source_meta()[1]}:{_CACHE_VERSION}:seq:{spec.canonical_hash()}:"
            f"{window_seconds}:{multi_player_only}:{min_occurrences}:{limit}"
        )

        def _compute() -> tuple[UtilitySequenceFinding, ...]:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_ac, p_ac = self._cast_where(clean)
            n_elig_row = self._repo.fetch_duckdb(
                f"{ctes} SELECT COUNT(DISTINCT round_id) AS n FROM scoped_rounds",
                params,
            )[0]
            n_elig = int(n_elig_row["n"] or 0)

            rows = self._repo.fetch_duckdb(
                f"""
                {ctes},
                first_kills AS (
                    SELECT ce.round_id, MIN(ce.occurred_at) AS fk_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'KILL'
                    GROUP BY 1
                ),
                plants AS (
                    SELECT ce.round_id, MIN(ce.occurred_at) AS pt_at
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'SPIKE_PLANT'
                    GROUP BY 1
                )
                SELECT
                    ac.observation_id,
                    ac.series_id,
                    ac.round_id,
                    ac.team_id,
                    ac.player_id,
                    LOWER(ac.agent_id) AS agent_id,
                    LOWER(ac.ability_id) AS ability_id,
                    DATEDIFF('millisecond', sr.started_at, ac.occurred_at) / 1000.0 AS offset_s,
                    ac.pos_x,
                    ac.pos_y,
                    ac.within_map_bounds,
                    (ac.team_id = sr.winner_team_id) AS team_won,
                    (fk.fk_at IS NOT NULL AND ac.occurred_at < fk.fk_at) AS before_fk,
                    (pt.pt_at IS NOT NULL AND ac.occurred_at >= pt.pt_at) AS post_plant
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                LEFT JOIN first_kills fk ON fk.round_id = ac.round_id
                LEFT JOIN plants pt ON pt.round_id = ac.round_id
                WHERE {where_ac}
                  AND ac.occurred_at IS NOT NULL
                ORDER BY ac.round_id ASC, ac.team_id ASC, ac.occurred_at ASC, ac.observation_id ASC
                """,
                [*params, *p_ac],
            )
            by_rt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_rt[(str(r["round_id"]), str(r["team_id"]))].append(r)

            pair_events: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
            for events in by_rt.values():
                for i, first in enumerate(events):
                    t1 = first["offset_s"]
                    if t1 is None:
                        continue
                    for second in events[i + 1 :]:
                        t2 = second["offset_s"]
                        if t2 is None:
                            continue
                        dt = float(t2) - float(t1)
                        if dt > window_seconds:
                            break
                        if dt <= 0:
                            continue
                        is_mp = first["player_id"] != second["player_id"]
                        if multi_player_only and not is_mp:
                            continue
                        dist_cm: float | None = None
                        if (
                            first["within_map_bounds"]
                            and second["within_map_bounds"]
                            and first["pos_x"] is not None
                            and second["pos_x"] is not None
                        ):
                            dist_cm = math.hypot(
                                float(second["pos_x"]) - float(first["pos_x"]),
                                float(second["pos_y"]) - float(first["pos_y"]),
                            )
                        pair_events[
                            (
                                str(first["agent_id"]),
                                str(first["ability_id"]),
                                str(second["agent_id"]),
                                str(second["ability_id"]),
                            )
                        ].append(
                            {
                                "series_id": str(first["series_id"]),
                                "round_id": str(first["round_id"]),
                                "player_pair": (str(first["player_id"]), str(second["player_id"])),
                                "is_multi_player": is_mp,
                                "gap_s": dt,
                                "dist_cm": dist_cm,
                                "team_won": bool(first["team_won"]),
                                "before_fk": bool(first["before_fk"] and second["before_fk"]),
                                "post_plant": bool(first["post_plant"] and second["post_plant"]),
                            }
                        )

            out: list[UtilitySequenceFinding] = []
            for pkey, evs in sorted(pair_events.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                if len(evs) < min_occurrences:
                    continue
                ag1, ab1, ag2, ab2 = pkey
                mp_pairs = {e["player_pair"] for e in evs if e["is_multi_player"]}
                rnds_win: dict[str, bool] = {}
                for e in evs:
                    rnds_win[e["round_id"]] = e["team_won"]
                gaps = sorted(float(e["gap_s"]) for e in evs)
                dists = [float(e["dist_cm"]) for e in evs if e["dist_cm"] is not None]
                cls: Literal["OBSERVED_COORDINATION_CANDIDATE", "TEMPORAL_ASSOCIATION"] = (
                    "OBSERVED_COORDINATION_CANDIDATE" if mp_pairs else "TEMPORAL_ASSOCIATION"
                )
                n_rnds = len(rnds_win)
                out.append(
                    UtilitySequenceFinding(
                        first_agent_id=ag1,
                        first_ability_id=ab1,
                        second_agent_id=ag2,
                        second_ability_id=ab2,
                        classification=cls,
                        window_seconds=window_seconds,
                        occurrences=len(evs),
                        rounds_with_sequence=n_rnds,
                        eligible_round_count=n_elig,
                        frequency_per_eligible_round=round(n_rnds / n_elig, 4)
                        if n_elig > 0
                        else None,
                        distinct_player_pairs=len(mp_pairs),
                        median_gap_seconds=round(median(gaps), 3),
                        mean_origin_distance_cm=round(sum(dists) / len(dists), 1)
                        if dists
                        else None,
                        pre_first_kill_occurrences=sum(1 for e in evs if e["before_fk"]),
                        post_plant_occurrences=sum(1 for e in evs if e["post_plant"]),
                        round_win_rate_with_sequence=round(
                            sum(1 for w in rnds_win.values() if w) / n_rnds, 4
                        ),
                        evidence_series_ids=tuple(sorted({e["series_id"] for e in evs})[:50]),
                        evidence_round_ids=tuple(sorted(rnds_win)[:50]),
                        limitations=(
                            "Temporal proximity (`0 < gap <= window`) does NOT prove intentional "
                            "coordination or causality.",
                            "Distances reflect caster activation origins, not landing targets.",
                        ),
                    )
                )
                if len(out) >= limit:
                    break
            return tuple(out)

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def outcome_associations(
        self, filters: TacticalFilters | None = None
    ) -> CorpusUtilityOutcomeAnalysis:
        """Analyze direct `AGENT_ABILITY` damage/kills separately from outcome correlations."""
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        src, sha = self._source_meta()
        key = f"{sha}:{_CACHE_VERSION}:outcomes:{spec.canonical_hash()}"

        def _compute() -> CorpusUtilityOutcomeAnalysis:
            ctes, params = self._repo.build_scope_ctes(spec)
            dmg_wep_ids = sorted(ABILITY_REGISTRY_BY_DAMAGE_WEAPON.keys())
            ph_w = ",".join("?" for _ in dmg_wep_ids)
            w_conds = ["wo.session_valid = TRUE", f"LOWER(wo.weapon_id) IN ({ph_w})"]
            w_params: list[Any] = [*dmg_wep_ids]
            if clean.team_id is not None:
                w_conds.append("wo.team_id = ?")
                w_params.append(clean.team_id)
            if clean.player_id is not None:
                w_conds.append("wo.player_id = ?")
                w_params.append(clean.player_id)

            dmg_rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    LOWER(wo.weapon_id) AS wid,
                    SUM(CASE WHEN wo.kind = 'DAMAGE' THEN 1 ELSE 0 END) AS dmg_cnt,
                    COALESCE(
                        SUM(CASE WHEN wo.kind = 'DAMAGE' THEN wo.damage_amount ELSE 0 END),
                        0.0,
                    ) AS dmg_tot,
                    SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS kill_cnt
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                WHERE {" AND ".join(w_conds)}
                GROUP BY 1
                ORDER BY dmg_tot DESC, kill_cnt DESC
                """,
                [*params, *w_params],
            )
            direct_rows = tuple(
                DirectAbilityDamageRow(
                    ability_weapon_id=str(r["wid"]),
                    agent_id=ABILITY_REGISTRY_BY_DAMAGE_WEAPON[str(r["wid"])].agent_id
                    if str(r["wid"]) in ABILITY_REGISTRY_BY_DAMAGE_WEAPON
                    else None,
                    ability_name=ABILITY_REGISTRY_BY_DAMAGE_WEAPON[str(r["wid"])].ability_name
                    if str(r["wid"]) in ABILITY_REGISTRY_BY_DAMAGE_WEAPON
                    else None,
                    damage_events=int(r["dmg_cnt"] or 0),
                    total_damage=round(float(r["dmg_tot"] or 0.0), 1),
                    confirmed_kills=int(r["kill_cnt"] or 0),
                )
                for r in dmg_rows
            )

            # Contextual non-causal round outcome comparison for core categories
            where_ac, p_ac = self._cast_where(clean)
            round_context = self._repo.fetch_duckdb(
                f"""
                {ctes},
                fk AS (
                    SELECT DISTINCT ON (ce.round_id)
                        ce.round_id,
                        pp.team_id AS fk_team
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    INNER JOIN player_performances pp
                        ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'KILL'
                    ORDER BY ce.round_id, ce.occurred_at ASC NULLS LAST, ce.sequence ASC
                ),
                pl AS (
                    SELECT DISTINCT
                        ce.round_id,
                        pp.team_id AS plant_team
                    FROM combat_events ce
                    INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                    INNER JOIN player_performances pp
                        ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                    WHERE ce.session_valid = TRUE AND ce.event_type = 'SPIKE_PLANT'
                ),
                tr_view AS (
                    SELECT
                        sr.series_id,
                        sr.round_id,
                        sr.team1_id AS t1,
                        sr.team2_id AS t2,
                        sr.team1_side AS s1,
                        sr.team2_side AS s2,
                        (sr.winner_team_id = sr.team1_id) AS w1,
                        fk.fk_team,
                        pl.plant_team
                    FROM scoped_rounds sr
                    LEFT JOIN fk ON fk.round_id = sr.round_id
                    LEFT JOIN pl ON pl.round_id = sr.round_id
                )
                SELECT * FROM tr_view
                """,
                params,
            )
            cast_tags = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT DISTINCT
                    ac.round_id,
                    ac.team_id,
                    LOWER(ac.ability_id) AS ability_id,
                    LOWER(ac.agent_id) AS agent_id
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                WHERE {where_ac}
                """,
                [*params, *p_ac],
            )
            cats_by_rt: dict[tuple[str, str], set[str]] = defaultdict(set)
            for row in cast_tags:
                ab_spec = classify_ability(str(row["ability_id"]), agent_id=str(row["agent_id"]))
                for cat in ab_spec.categories:
                    cats_by_rt[(str(row["round_id"]), str(row["team_id"]))].add(cat.value)

            # Evaluate focal team if specified, else aggregate both sides neutrally
            focal = clean.team_id
            obs_units: list[dict[str, Any]] = []
            for r in round_context:
                rid = str(r["round_id"])
                sid = str(r["series_id"])
                pairs = (
                    ((str(r["t1"]), str(r["s1"]), bool(r["w1"])),)
                    if focal == str(r["t1"])
                    else (
                        ((str(r["t2"]), str(r["s2"]), not bool(r["w1"])),)
                        if focal == str(r["t2"])
                        else (
                            (str(r["t1"]), str(r["s1"]), bool(r["w1"])),
                            (str(r["t2"]), str(r["s2"]), not bool(r["w1"])),
                        )
                    )
                )
                for tid, sd, won in pairs:
                    obs_units.append(
                        {
                            "series_id": sid,
                            "round_id": rid,
                            "team_id": tid,
                            "side": sd,
                            "won": won,
                            "fk": str(r["fk_team"] or "") == tid,
                            "planted": str(r["plant_team"] or "") == tid,
                            "cats": cats_by_rt.get((rid, tid), set()),
                        }
                    )

            target_cats = (
                AbilityCategory.VISION_BLOCKING.value,
                AbilityCategory.RECONNAISSANCE.value,
                AbilityCategory.VISION_DISRUPTION.value,
                AbilityCategory.AREA_DENIAL.value,
                AbilityCategory.ULTIMATE.value,
            )
            raw_rows: list[dict[str, Any]] = []
            raw_pvals: list[float] = []
            for cat_v in target_cats:
                for side_v in ("ATTACK", "DEFENCE"):
                    sub = [u for u in obs_units if u["side"] == side_v]
                    w_grp = [u for u in sub if cat_v in u["cats"]]
                    wo_grp = [u for u in sub if cat_v not in u["cats"]]
                    if len(w_grp) < 10 or len(wo_grp) < 10:
                        continue
                    ww = sum(1 for u in w_grp if u["won"])
                    wn = len(w_grp)
                    wow = sum(1 for u in wo_grp if u["won"])
                    wo_n = len(wo_grp)
                    p_w = ww / wn
                    p_wo = wow / wo_n
                    cl_map: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                    for u in w_grp:
                        cl_map[u["series_id"]][1] += 1
                        if u["won"]:
                            cl_map[u["series_id"]][0] += 1
                    clusters = [(v[0], v[1]) for v in cl_map.values()]
                    pv, deff = clustered_proportion_pvalue(clusters, wow, wo_n)
                    raw_pvals.append(pv if pv is not None else 1.0)
                    fk_cnt = sum(1 for u in w_grp if u["fk"])
                    pt_grp = [u for u in w_grp if u["planted"]]
                    raw_rows.append(
                        {
                            "cat": cat_v,
                            "side": side_v,
                            "ww": ww,
                            "wn": wn,
                            "p_w": round(p_w, 4),
                            "won": wo_n,
                            "p_wo": round(p_wo, 4),
                            "fk_rate": round(fk_cnt / wn, 4),
                            "pt_rate": round(len(pt_grp) / wn, 4) if side_v == "ATTACK" else None,
                            "pp_win": round(sum(1 for u in pt_grp if u["won"]) / len(pt_grp), 4)
                            if pt_grp
                            else None,
                            "h": round(cohens_h(p_w, p_wo), 4),
                            "pv": pv,
                            "deff": round(deff, 2) if deff is not None else None,
                            "series_n": len(clusters),
                            "wilson": wilson_interval(ww, wn),
                        }
                    )

            qvals = benjamini_hochberg_fdr(raw_pvals) if raw_pvals else []
            assoc_list: list[UtilityOutcomeAssociationRow] = []
            for idx, item in enumerate(raw_rows):
                qv = qvals[idx] if idx < len(qvals) else None
                assoc_list.append(
                    UtilityOutcomeAssociationRow(
                        pattern_label=f"{item['cat']} cast in round ({item['side']})",
                        ability_category=item["cat"],
                        side=item["side"],
                        rounds_with_pattern=item["wn"],
                        round_win_rate_with=item["p_w"],
                        rounds_without_pattern=item["won"],
                        round_win_rate_without=item["p_wo"],
                        opening_kill_rate_with=item["fk_rate"],
                        plant_rate_with=item["pt_rate"],
                        post_plant_win_rate_with=item["pp_win"],
                        effect_size_h=item["h"],
                        clustered_p_value=round(item["pv"], 6) if item["pv"] is not None else None,
                        adjusted_q_value=round(qv, 6) if qv is not None else None,
                        design_effect=item["deff"],
                        independent_series_count=item["series_n"],
                        wilson_95_interval=item["wilson"],
                        limitations=(
                            "Observational round outcome correlation only; utility selection often "
                            "reflects live round length/context rather than causal win impact.",
                        ),
                    )
                )
            assocs = tuple(assoc_list)
            s_ids = tuple(sorted({u["series_id"] for u in obs_units})[:200])
            return CorpusUtilityOutcomeAnalysis(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                direct_ability_damage=direct_rows,
                pattern_associations=assocs,
                evidence_series_ids=s_ids,
                limitations=(
                    "Direct ability damage/eliminations from weapon_observations are separated "
                    "strictly from contextual round-outcome correlations.",
                    "Series-clustered DEFF p-values adjust for within-series round correlation.",
                ),
            )

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def _baseline_category_counts(
        self, baseline_filters: TacticalFilters
    ) -> tuple[int, dict[str, int]]:
        """Aggregate baseline casts by category in DuckDB without pulling 1.45M rows."""
        spec = _spec_from_filters(baseline_filters)
        _, sha = self._source_meta()
        key = f"{sha}:{_CACHE_VERSION}:base_cats:{spec.canonical_hash()}"

        def _compute() -> tuple[int, dict[str, int]]:
            ctes, params = self._repo.build_scope_ctes(spec)
            where_ac, p_ac = self._cast_where(baseline_filters)
            rows = self._repo.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    LOWER(ac.agent_id) AS agent_id,
                    LOWER(ac.ability_id) AS ability_id,
                    COUNT(*) AS cnt
                FROM ability_casts ac
                INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
                WHERE {where_ac}
                GROUP BY 1, 2
                """,
                [*params, *p_ac],
            )
            tot = 0
            cats: Counter[str] = Counter()
            for r in rows:
                cnt = int(r["cnt"] or 0)
                tot += cnt
                ag_id = str(r["agent_id"] or "")
                ab_id = str(r["ability_id"] or "")
                ab_spec = classify_ability(ab_id, agent_id=ag_id)
                for cat in ab_spec.categories:
                    cats[cat.value] += cnt
            return tot, dict(cats)

        return self._cached(key, _compute)  # type: ignore[no-any-return]

    def opponent_tendencies(self, filters: TacticalFilters) -> OpponentUtilityTendencySummary:
        """Build statistical utility concentration & tendency summary vs global corpus baseline."""
        if not filters.team_id:
            raise DataValidationError("team_id is required for opponent utility tendencies.")
        self._repo.ensure_ready()
        src, sha = self._source_meta()
        team_meta = self._repo.lookup_team(filters.team_id)
        t_name = str(team_meta["name"]) if team_meta else filters.team_id

        usage = self.usage_and_timing(filters)
        baseline_filters = filters.model_copy(
            update={"team_id": None, "opponent_id": None, "player_id": None}
        )
        base_total_casts, base_cats = self._baseline_category_counts(baseline_filters)

        ab_counts = [a.cast_count for a in usage.abilities if a.cast_count > 0]
        tot_ab = sum(ab_counts)
        entropy: float | None = None
        norm_div: float | None = None
        if tot_ab > 0 and len(ab_counts) > 1:
            entropy = round(
                -sum((c / tot_ab) * math.log2(c / tot_ab) for c in ab_counts),
                4,
            )
            norm_div = round(entropy / math.log2(len(ab_counts)), 4)

        ag_ctr: Counter[str] = Counter()
        for ab in usage.abilities:
            ag_ctr[ab.agent_id] += ab.cast_count
        top_agents = tuple(
            {
                "agent_id": ag,
                "casts": cnt,
                "share": round(cnt / tot_ab, 4) if tot_ab > 0 else 0.0,
            }
            for ag, cnt in ag_ctr.most_common(6)
        )

        # Compare category share against corpus baseline
        base_tot = max(1, base_total_casts)
        contrasts: list[dict[str, Any]] = []
        for cat_k, cnt in usage.by_category.items():
            if tot_ab < 20 or cnt < 10:
                continue
            p_team = cnt / tot_ab
            p_base = base_cats.get(cat_k, 0) / base_tot
            contrasts.append(
                {
                    "category": cat_k,
                    "team_share": round(p_team, 4),
                    "baseline_share": round(p_base, 4),
                    "effect_size_h": round(cohens_h(p_team, p_base), 4),
                    "casts": cnt,
                }
            )
        contrasts.sort(key=lambda x: -abs(float(x["effect_size_h"])))

        refs: tuple[UtilityReferenceEntry, ...] = ()
        if filters.map_id:
            refs = self.reference_library(filters, limit=10).entries
        seqs = self.sequences_and_coordination(filters, multi_player_only=True, limit=10)
        return OpponentUtilityTendencySummary(
            source_label=src,
            dataset_commit_sha=sha,
            effective_filters=filters,
            team_id=filters.team_id,
            team_name=t_name,
            shannon_entropy_bits=entropy,
            normalized_diversity=norm_div,
            top_agents=top_agents,
            top_abilities=usage.abilities[:10],
            timing=usage.timing,
            top_references=refs,
            top_coordination_candidates=seqs,
            chronological_shift=usage.chronological_trend,
            baseline_contrasts=tuple(contrasts),
            evidence_series_ids=usage.evidence_series_ids,
            limitations=(
                "Historical tendency summary only; does not claim future placement certainty.",
            ),
        )

    def compare(
        self,
        filters_a: TacticalFilters,
        filters_b: TacticalFilters,
        *,
        axis: str,
        label_a: str,
        label_b: str,
        ability_id: str | None = None,
    ) -> CorpusUtilityComparison:
        """Compare utility usage, timing & category shares across two matched cohorts."""
        self._repo.ensure_ready()
        src, sha = self._source_meta()
        prof_a = self.usage_and_timing(filters_a, ability_id=ability_id)
        prof_b = self.usage_and_timing(filters_b, ability_id=ability_id)
        warns: list[str] = []
        if prof_a.eligible_round_count < 20 or prof_b.eligible_round_count < 20:
            warns.append("At least one comparison cohort has <20 eligible rounds.")
        if filters_a.map_id != filters_b.map_id:
            warns.append("Comparison cohorts span different map filters.")
        deltas: dict[str, float | None] = {
            "casts_per_round_delta": (
                round(prof_a.casts_per_eligible_round - prof_b.casts_per_eligible_round, 4)
                if prof_a.casts_per_eligible_round is not None
                and prof_b.casts_per_eligible_round is not None
                else None
            ),
            "median_timing_delta_s": (
                round(
                    prof_a.timing.median_seconds_from_round_start
                    - prof_b.timing.median_seconds_from_round_start,
                    3,
                )
                if prof_a.timing.median_seconds_from_round_start is not None
                and prof_b.timing.median_seconds_from_round_start is not None
                else None
            ),
        }
        return CorpusUtilityComparison(
            source_label=src,
            dataset_commit_sha=sha,
            comparison_axis=axis,
            arm_a_label=label_a,
            arm_b_label=label_b,
            arm_a=prof_a,
            arm_b=prof_b,
            deltas=deltas,
            comparable=len(warns) == 0,
            warnings=tuple(warns),
            limitations=(
                "Descriptive denominator-preserving comparison; does not control for all "
                "opponent/patch/composition covariates.",
            ),
        )

    def build_report(
        self,
        filters: TacticalFilters | None = None,
        *,
        ability_id: str | None = None,
        window_seconds: float = 8.0,
        generate_charts: bool = False,
    ) -> CorpusUtilityReport:
        """Build complete 14-section Phase 5 Utility Intelligence report."""
        from stratx.intelligence.utility.reports import generate_utility_charts

        clean = filters or TacticalFilters()
        src, sha = self._source_meta()
        usage = self.usage_and_timing(clean, ability_id=ability_id)
        heatmap_res = (
            self.heatmap(clean, ability_id=ability_id) if clean.map_id is not None else None
        )
        lib_res = (
            self.reference_library(clean, ability_id=ability_id)
            if clean.map_id is not None
            else UtilityReferenceLibrary(
                source_label=src,
                dataset_commit_sha=sha,
                effective_filters=clean,
                spatial_tolerance_cm=500.0,
                temporal_bucket_seconds=15.0,
                min_observations=3,
                entries=(),
                limitations=("Supply --map-id to index map-specific activation references.",),
            )
        )
        all_seqs = self.sequences_and_coordination(clean, window_seconds=window_seconds, limit=25)
        coord = tuple(s for s in all_seqs if s.classification == "OBSERVED_COORDINATION_CANDIDATE")
        outcomes = self.outcome_associations(clean)
        opp_tend = self.opponent_tendencies(clean) if clean.team_id else None

        viz_datasets = (
            VisualizationDataset(
                chart_id="utility_ability_usage",
                title="Top Utility Activations",
                chart_type="bar",
                metric_definition="casts per eligible round",
                units="casts / casts_per_round",
                sample_size=usage.total_casts,
                observation_category="ACTIVATION",
                dataset_commit_sha=sha,
                effective_filters=clean,
                data_points=tuple(
                    {
                        "ability_id": a.ability_id,
                        "agent_id": a.agent_id,
                        "casts": a.cast_count,
                        "casts_per_round": a.casts_per_eligible_round,
                    }
                    for a in usage.abilities[:12]
                ),
                evidence_series_ids=usage.evidence_series_ids[:50],
                limitations=("Recorded casts only.",),
            ),
            VisualizationDataset(
                chart_id="utility_timing_histogram",
                title="Activation Timing Distribution (Round Start Offset)",
                chart_type="histogram",
                metric_definition="seconds from round start",
                units="seconds",
                sample_size=usage.timing.timestamped_casts,
                observation_category="ACTIVATION_TIMESTAMP",
                dataset_commit_sha=sha,
                effective_filters=clean,
                data_points=usage.timing.histogram_10s_bins,
                evidence_series_ids=usage.evidence_series_ids[:50],
                limitations=("Includes only non-negative finite round offsets.",),
            ),
        )

        report = CorpusUtilityReport(
            source_label=src,
            dataset_commit_sha=sha,
            generated_at=datetime.now(UTC).isoformat(),
            effective_filters=clean,
            dataset_coverage={
                "eligible_series": usage.eligible_series_count,
                "eligible_games": usage.eligible_game_count,
                "eligible_rounds": usage.eligible_round_count,
                "total_casts": usage.total_casts,
                "low_rate_1hz_casts": usage.low_rate_1hz_casts,
                "out_of_bounds_casts": usage.out_of_bounds_casts,
                "in_grid_casts": usage.in_grid_casts,
                "supplement_only_casts": usage.supplement_only_casts,
            },
            agent_ability_overview=usage.abilities[:20],
            usage_profile=usage,
            timing_analysis=usage.timing,
            activation_heatmap=heatmap_res,
            landing_effect_status=_UNAVAILABLE_UTILITY["landing_or_effect_positions"],
            sequences=all_seqs,
            coordination_candidates=coord,
            outcome_analysis=outcomes,
            reference_library=lib_res,
            opponent_tendencies=opp_tend,
            visualization_datasets=viz_datasets,
            evidence_series_ids=usage.evidence_series_ids,
            statistical_limitations=usage.limitations + outcomes.limitations,
            unsupported_capabilities=tuple(
                {"capability": k, "reason": v} for k, v in _UNAVAILABLE_UTILITY.items()
            ),
        )
        if generate_charts:
            chart_paths = generate_utility_charts(self._settings, report)
            return report.model_copy(update={"chart_paths": tuple(chart_paths)})
        return report
