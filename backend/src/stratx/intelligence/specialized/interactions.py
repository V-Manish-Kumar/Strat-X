"""Cross-engine Utility x Operator temporal & round-level interaction analysis."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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
from stratx.intelligence.utility.ability_registry import classify_ability
from stratx.repositories.tactical_queries import TacticalQueryRepository
from stratx.storage.analytical import AnalyticalStorePaths, resolve_analytical_paths

_CACHE_VERSION = "5.0.0"

_TARGET_CATEGORIES = (
    AbilityCategory.VISION_BLOCKING.value,
    AbilityCategory.RECONNAISSANCE.value,
    AbilityCategory.VISION_DISRUPTION.value,
    AbilityCategory.AREA_DENIAL.value,
)


class UtilityOperatorConditionRow(BaseModel):
    """Comparison of Operator rounds under a specific temporal/round utility condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    utility_actor_scope: Literal["ALLIED_UTILITY", "OPPONENT_UTILITY"]
    ability_category: str
    classification: Literal["TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT"] = (
        "TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT"
    )
    operator_rounds_with_utility: int = Field(ge=0)
    round_win_rate_with_utility: float | None = None
    operator_kill_rate_with_utility: float | None = None
    operator_rounds_without_utility: int = Field(ge=0)
    round_win_rate_without_utility: float | None = None
    pre_engagement_window_hits: int = Field(ge=0)
    effect_size_h: float | None = None
    clustered_p_value: float | None = None
    adjusted_q_value: float | None = None
    design_effect: float | None = None
    independent_series_count: int = Field(ge=0)
    wilson_95_ci: tuple[float, float] | None = None
    limitations: tuple[str, ...] = ()


class CorpusInteractionAnalysis(BaseModel):
    """Cross-engine Utility x Operator temporal & outcome association report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_commit_sha: str
    effective_filters: TacticalFilters
    window_seconds: float
    total_operator_possession_rounds: int = Field(ge=0)
    operator_kill_events_analyzed: int = Field(ge=0)
    conditions: tuple[UtilityOperatorConditionRow, ...]
    evidence_series_ids: tuple[str, ...]
    unsupported_claims: dict[str, str]
    limitations: tuple[str, ...]


class CorpusInteractionEngine:
    """Measure temporal/round Utility-Operator associations without causal effect claims."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        paths: AnalyticalStorePaths | None = None,
        cache_maxsize: int = 32,
    ) -> None:
        self._settings = settings or load_settings()
        self._paths = paths or resolve_analytical_paths(self._settings)
        self._repo = TacticalQueryRepository(self._settings, paths=self._paths)
        self._cache: OrderedDict[str, CorpusInteractionAnalysis] = OrderedDict()
        self._cache_maxsize = max(1, cache_maxsize)

    def analyze(
        self,
        filters: TacticalFilters | None = None,
        *,
        window_seconds: float = 8.0,
    ) -> CorpusInteractionAnalysis:
        """Analyze Operator possession rounds vs allied/opponent utility timing and outcomes."""
        if window_seconds <= 0:
            raise DataValidationError("window_seconds must be greater than zero.")
        self._repo.ensure_ready()
        clean = filters or TacticalFilters()
        spec = _spec_from_filters(clean)
        self._repo.validate_filter_entities(spec)
        snap = self._repo.snapshot_info()
        src = SourceLabel(str(snap.get("source_label") or SourceLabel.GRID_STL_OFFICIAL.value))
        sha = str(snap.get("dataset_commit_sha") or "unknown")
        key = f"{sha}:{_CACHE_VERSION}:inter:{spec.canonical_hash()}:{window_seconds}"
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        ctes, params = self._repo.build_scope_ctes(spec)
        op_conds = ["wo.session_valid = TRUE", "LOWER(wo.weapon_id) = 'operator'"]
        op_params: list[Any] = []
        if clean.team_id is not None:
            op_conds.append("wo.team_id = ?")
            op_params.append(clean.team_id)
        if clean.player_id is not None:
            op_conds.append("wo.player_id = ?")
            op_params.append(clean.player_id)

        op_rounds = self._repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT DISTINCT
                wo.series_id,
                wo.round_id,
                wo.team_id,
                (wo.team_id = sr.winner_team_id) AS won
            FROM weapon_observations wo
            INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
            WHERE {" AND ".join(op_conds)} AND wo.kind = 'POSSESSION'
            """,
            [*params, *op_params],
        )
        op_kill_times = self._repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                wo.round_id,
                wo.team_id,
                DATEDIFF('millisecond', sr.started_at, wo.occurred_at) / 1000.0 AS kill_s
            FROM weapon_observations wo
            INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
            WHERE {" AND ".join(op_conds)}
              AND wo.kind = 'KILL'
              AND wo.occurred_at IS NOT NULL
            """,
            [*params, *op_params],
        )

        # Ability casts in those Operator rounds (both teams to compare allied vs opponent)
        casts = self._repo.fetch_duckdb(
            f"""
            {ctes},
            op_rnds AS (
                SELECT DISTINCT wo.round_id
                FROM weapon_observations wo
                INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
                WHERE {" AND ".join(op_conds)} AND wo.kind = 'POSSESSION'
            )
            SELECT
                ac.round_id,
                ac.team_id,
                LOWER(ac.agent_id) AS agent_id,
                LOWER(ac.ability_id) AS ability_id,
                DATEDIFF('millisecond', sr.started_at, ac.occurred_at) / 1000.0 AS cast_s
            FROM ability_casts ac
            INNER JOIN op_rnds odr ON odr.round_id = ac.round_id
            INNER JOIN scoped_rounds sr ON sr.round_id = ac.round_id
            WHERE ac.session_valid = TRUE AND ac.occurred_at IS NOT NULL
            """,
            [*params, *op_params],
        )

        op_k_by_rt: dict[tuple[str, str], list[float]] = defaultdict(list)
        for k in op_kill_times:
            if k["kill_s"] is not None:
                op_k_by_rt[(str(k["round_id"]), str(k["team_id"]))].append(float(k["kill_s"]))

        casts_by_rnd: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in casts:
            ab_spec = classify_ability(str(c["ability_id"]), agent_id=str(c["agent_id"]))
            casts_by_rnd[str(c["round_id"])].append(
                {
                    "team_id": str(c["team_id"]),
                    "cats": {ct.value for ct in ab_spec.categories},
                    "cast_s": float(c["cast_s"]) if c["cast_s"] is not None else None,
                }
            )

        raw_items: list[dict[str, Any]] = []
        raw_pvals: list[float] = []
        for scope in ("ALLIED_UTILITY", "OPPONENT_UTILITY"):
            for cat_v in _TARGET_CATEGORIES:
                with_r: list[dict[str, Any]] = []
                wo_r: list[dict[str, Any]] = []
                win_hits = 0
                for opr in op_rounds:
                    rid = str(opr["round_id"])
                    tid = str(opr["team_id"])
                    rcasts = casts_by_rnd.get(rid, [])
                    matched = [
                        c
                        for c in rcasts
                        if cat_v in c["cats"]
                        and ((scope == "ALLIED_UTILITY") == (c["team_id"] == tid))
                    ]
                    k_list = op_k_by_rt.get((rid, tid), [])
                    has_kill = len(k_list) > 0
                    if matched:
                        with_r.append(
                            {
                                "series_id": str(opr["series_id"]),
                                "won": bool(opr["won"]),
                                "has_k": has_kill,
                            }
                        )
                        for ks in k_list:
                            if any(
                                mc["cast_s"] is not None
                                and 0.0 < (ks - mc["cast_s"]) <= window_seconds
                                for mc in matched
                            ):
                                win_hits += 1
                    else:
                        wo_r.append(
                            {
                                "series_id": str(opr["series_id"]),
                                "won": bool(opr["won"]),
                                "has_k": has_kill,
                            }
                        )

                if len(with_r) < 5 or len(wo_r) < 5:
                    continue
                ww = sum(1 for x in with_r if x["won"])
                wn = len(with_r)
                wow = sum(1 for x in wo_r if x["won"])
                wo_n = len(wo_r)
                kw = sum(1 for x in with_r if x["has_k"])
                p_w = ww / wn
                p_wo = wow / wo_n
                cl_map: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                for x in with_r:
                    cl_map[x["series_id"]][1] += 1
                    if x["won"]:
                        cl_map[x["series_id"]][0] += 1
                clusters = [(v[0], v[1]) for v in cl_map.values()]
                pv, deff = clustered_proportion_pvalue(clusters, wow, wo_n)
                raw_pvals.append(pv if pv is not None else 1.0)
                raw_items.append(
                    {
                        "scope": scope,
                        "cat": cat_v,
                        "wn": wn,
                        "p_w": round(p_w, 4),
                        "k_rate": round(kw / wn, 4),
                        "won": wo_n,
                        "p_wo": round(p_wo, 4),
                        "hits": win_hits,
                        "h": round(cohens_h(p_w, p_wo), 4),
                        "pv": pv,
                        "deff": round(deff, 2) if deff is not None else None,
                        "s_cnt": len(clusters),
                        "ci": wilson_interval(ww, wn),
                    }
                )

        qvals = benjamini_hochberg_fdr(raw_pvals) if raw_pvals else []
        cond_list: list[UtilityOperatorConditionRow] = []
        for idx, it in enumerate(raw_items):
            qv = qvals[idx] if idx < len(qvals) else None
            cond_list.append(
                UtilityOperatorConditionRow(
                    utility_actor_scope=it["scope"],
                    ability_category=it["cat"],
                    operator_rounds_with_utility=it["wn"],
                    round_win_rate_with_utility=it["p_w"],
                    operator_kill_rate_with_utility=it["k_rate"],
                    operator_rounds_without_utility=it["won"],
                    round_win_rate_without_utility=it["p_wo"],
                    pre_engagement_window_hits=it["hits"],
                    effect_size_h=it["h"],
                    clustered_p_value=round(it["pv"], 6) if it["pv"] is not None else None,
                    adjusted_q_value=round(qv, 6) if qv is not None else None,
                    design_effect=it["deff"],
                    independent_series_count=it["s_cnt"],
                    wilson_95_ci=it["ci"],
                    limitations=(
                        "Round-level and temporal proximity only; never proves a smoke blocked LOS "
                        "or a flash caused an Operator miss.",
                    ),
                )
            )
        conds = tuple(cond_list)
        s_ids = tuple(sorted({str(r["series_id"]) for r in op_rounds})[:200])
        res = CorpusInteractionAnalysis(
            source_label=src,
            dataset_commit_sha=sha,
            effective_filters=clean,
            window_seconds=window_seconds,
            total_operator_possession_rounds=len(op_rounds),
            operator_kill_events_analyzed=len(op_kill_times),
            conditions=conds,
            evidence_series_ids=s_ids,
            unsupported_claims={
                "smoke_los_obstruction": (
                    "Ability landing coordinates, smoke volumes, and map geometry collision meshes "
                    "are absent."
                ),
                "flash_blind_caused_miss": (
                    "Status-effect blind logs and missed Operator shots are absent from STL feeds."
                ),
            },
            limitations=(
                "Temporal/round co-occurrence between utility casts and freeze-time Operator "
                "rounds does NOT imply causal interaction.",
            ),
        )
        self._cache[key] = res
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return res
