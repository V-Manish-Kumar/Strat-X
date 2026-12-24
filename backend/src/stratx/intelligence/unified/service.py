"""Centralized Phase 4.3 Unified Intelligence orchestration, caching & graceful degradation."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any, cast

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.database.session import check_database_status
from stratx.domain.models import Dataset, SourceLabel
from stratx.intelligence.engine import IntelligenceEngine
from stratx.intelligence.tactical.confidence import (
    cohens_h,
)
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import (
    _UNAVAILABLE_CAPABILITIES,
    detect_corpus_patterns,
    detect_corpus_weaknesses,
)
from stratx.intelligence.tactical.engine import TacticalEngine
from stratx.intelligence.unified.context_adapters import (
    build_as_of_map_row,
    build_as_of_series_row,
    filter_json_dataset_as_of,
    filters_from_context,
    predict_from_bundle_row,
    resolve_stl_model_bundle,
    unavailable_outlook,
)
from stratx.intelligence.unified.contracts import (
    IntelligenceCapabilityMatrix,
    IntelligenceRequestContext,
    MapPreparationItem,
    MapPrepClassification,
    MatchPreparationBrief,
    OpponentScoutingProfile,
    PlayerThreatProfile,
    PredictiveOutlook,
    ScenarioComparisonResult,
    StatisticalUncertainty,
    UnifiedFinding,
    UnifiedRecommendation,
    UnifiedScoutingReport,
    UnifiedTeamProfile,
)
from stratx.intelligence.unified.contradictions import detect_contradictions
from stratx.intelligence.unified.narratives import (
    build_narrative_summaries,
    render_unified_findings_csv,
    render_unified_markdown,
)
from stratx.intelligence.unified.recommendations import generate_unified_recommendations
from stratx.intelligence.unified.scenarios import run_scenario_comparison
from stratx.intelligence.unified.uncertainty import (
    build_uncertainty_overview,
    classify_evidence_support,
)
from stratx.ml.corpus_service import CorpusMLService
from stratx.ml.corpus_spatial_ml import (
    detect_tactical_anomalies,
    run_spatial_cast_clustering,
)
from stratx.ml.prediction import predict_matchup
from stratx.ml.registry import ModelRegistry
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION

INTELLIGENCE_CONFIG_VERSION = "4.3.0"


def _classify_map_prep(
    own_wr: float | None,
    own_games: int,
    opp_wr: float | None,
    opp_games: int,
    *,
    has_opp: bool,
) -> tuple[MapPrepClassification, str]:
    """Classify map preparation status using documented sample and rate-gap criteria."""
    if own_games < 3 or own_wr is None or (has_opp and (opp_games < 3 or opp_wr is None)):
        return (
            "INSUFFICIENT_EVIDENCE",
            f"Minimum 3 completed games required per team (own={own_games}, opp={opp_games}).",
        )
    if has_opp and opp_wr is not None:
        gap = own_wr - opp_wr
        if gap >= 0.15:
            return (
                "POTENTIAL_ADVANTAGE",
                f"Own win rate ({own_wr:.1%}, n={own_games}) leads opponent "
                f"({opp_wr:.1%}, n={opp_games}) by {gap:+.1%}.",
            )
        if gap <= -0.15:
            return (
                "POTENTIAL_DISADVANTAGE",
                f"Own win rate ({own_wr:.1%}, n={own_games}) trails opponent "
                f"({opp_wr:.1%}, n={opp_games}) by {gap:+.1%}.",
            )
        return (
            "COMPETITIVE_MATCHUP",
            f"Own ({own_wr:.1%}, n={own_games}) and opponent "
            f"({opp_wr:.1%}, n={opp_games}) are within +/-15pp.",
        )
    if own_wr >= 0.60:
        return ("POTENTIAL_ADVANTAGE", f"Strong historical map rate ({own_wr:.1%}, n={own_games}).")
    if own_wr <= 0.40:
        return (
            "POTENTIAL_DISADVANTAGE",
            f"Below-40% historical map rate ({own_wr:.1%}, n={own_games}).",
        )
    return ("COMPETITIVE_MATCHUP", f"Balanced historical map rate ({own_wr:.1%}, n={own_games}).")


class UnifiedIntelligenceService:
    """Orchestrates tactical, specialist, feature-store, and ML services cleanly."""

    def __init__(
        self,
        settings: Settings,
        *,
        corpus_engine: CorpusTacticalEngine | None = None,
        ml_service: CorpusMLService | None = None,
        dataset_store: DatasetStore | None = None,
        json_registry: ModelRegistry | None = None,
        cache_maxsize: int = 64,
    ) -> None:
        self.settings = settings
        self.corpus_engine = corpus_engine or CorpusTacticalEngine(settings)
        self._owns_corpus = corpus_engine is None
        self.ml_service = ml_service or CorpusMLService(settings)
        self.dataset_store = dataset_store or DatasetStore(
            settings.resolve_path("data/processed/analytics")
        )
        self.json_registry = json_registry or ModelRegistry(
            settings.resolve_path("models/registry/v2")
        )
        self.json_tactical = TacticalEngine()
        self.json_intel = IntelligenceEngine()
        self._cache_maxsize = max(8, cache_maxsize)
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._last_dataset_version: str | None = None
        self._global_anomaly_cache: dict[str, dict[str, Any]] = {}
        self._spatial_ml_cache: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        if self._owns_corpus:
            self.corpus_engine.close()

    def invalidate_cache(self) -> None:
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def cache_stats(self) -> dict[str, Any]:
        total = self._cache_hits + self._cache_misses
        return {
            "entries": len(self._cache),
            "maxsize": self._cache_maxsize,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": round(self._cache_hits / total, 4) if total > 0 else 0.0,
        }

    def _resolve_backend(self, ctx: IntelligenceRequestContext) -> str:
        if ctx.source_label is SourceLabel.GRID_VERIFIED:
            raise DataValidationError(
                "GRID_VERIFIED source is disabled pending File Download permissions."
            )
        if ctx.source == "json":
            if not ctx.dataset_id:
                raise DataValidationError("--dataset-id is required when --source json.")
            return "json"
        if ctx.source == "stl":
            return "stl"
        if ctx.dataset_id is not None:
            return "json"
        series_dir = self.corpus_engine.repository.paths.parquet_dir / "series"
        if series_dir.is_dir() and any(series_dir.rglob("*.parquet")):
            return "stl"
        raise DataValidationError(
            "No STL Parquet corpus found and no --dataset-id provided for JSON snapshot mode."
        )

    def _cache_versions(
        self, ctx: IntelligenceRequestContext, backend: str
    ) -> tuple[str, str, str]:
        if backend == "json":
            ds_ver = ctx.dataset_id or "json"
            feat_ver = "json-prematch"
            model_ver = ctx.model_selection
            return (ds_ver, feat_ver, model_ver)
        try:
            snap = self.corpus_engine.repository.snapshot_info()
            ds_ver = str(snap.get("dataset_commit_sha") or "unknown")
        except Exception:
            ds_ver = "unavailable"
        try:
            inv = self.ml_service.manager.inventory()
            man = inv.get("manifest") or {}
            feat_ver = str(man.get("feature_schema_version") or FEATURE_SCHEMA_VERSION)
        except Exception:
            feat_ver = FEATURE_SCHEMA_VERSION
        card, _, _ = resolve_stl_model_bundle(
            self.ml_service, task="series", model_selection=ctx.model_selection
        )
        model_ver = card.model_id if card is not None else "none"
        return (ds_ver, feat_ver, model_ver)

    def _cached(self, op_name: str, ctx: IntelligenceRequestContext, backend: str, fn: Any) -> Any:
        ds_ver, feat_ver, model_ver = self._cache_versions(ctx, backend)
        if self._last_dataset_version is not None and self._last_dataset_version != ds_ver:
            self._cache.clear()
        self._last_dataset_version = ds_ver
        key_payload = json.dumps(
            {
                "op": op_name,
                "cfg_ver": INTELLIGENCE_CONFIG_VERSION,
                "ds_ver": ds_ver,
                "feat_ver": feat_ver,
                "model_ver": model_ver,
                "ctx": ctx.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        if key in self._cache:
            self._cache_hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self._cache_misses += 1
        val = fn()
        self._cache[key] = val
        if len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return val

    def _load_json_dataset(self, ctx: IntelligenceRequestContext) -> tuple[Dataset, str]:
        assert ctx.dataset_id is not None
        raw = self.dataset_store.load_dataset(ctx.dataset_id)
        filtered = filter_json_dataset_as_of(raw, ctx.effective_cutoff)
        return (filtered, ctx.dataset_id)

    def team_intelligence(self, ctx: IntelligenceRequestContext) -> UnifiedTeamProfile:
        """Build unified team intelligence merging tactical, specialist & quality signals."""
        if not ctx.own_team_id:
            raise DataValidationError("own_team_id is required for team intelligence.")
        backend = self._resolve_backend(ctx)
        res = self._cached(
            "team_intelligence",
            ctx,
            backend,
            lambda: (
                self._team_intelligence_json(ctx)
                if backend == "json"
                else self._team_intelligence_stl(ctx)
            ),
        )
        return cast(UnifiedTeamProfile, res)

    def _team_intelligence_stl(self, ctx: IntelligenceRequestContext) -> UnifiedTeamProfile:
        assert ctx.own_team_id is not None
        flt = filters_from_context(
            ctx,
            team_id=ctx.own_team_id,
            map_id=ctx.map_ids[0] if len(ctx.map_ids) == 1 else None,
        )
        overview = self.corpus_engine.team_profile(flt)
        cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None

        try:
            patterns = detect_corpus_patterns(self.corpus_engine, flt)
        except Exception:
            patterns = ()
        try:
            weaknesses = detect_corpus_weaknesses(self.corpus_engine, flt)
        except Exception:
            weaknesses = ()
        weak_by_metric = {w.metric_name: w for w in weaknesses}

        # Top players with match-specific attribution
        player_leaders = self._query_team_player_leaders(ctx, ctx.own_team_id, limit=5)

        # Map-scoped cast-origin clustering (development series only; fails safely if insufficient)
        target_map = flt.map_id or (
            overview.map_breakdown[0].map_id if overview.map_breakdown else None
        )
        util_summary: dict[str, Any] = {"available": False, "cast_origin_only": True}
        if target_map is not None:
            sp_key = f"{overview.dataset_commit_sha}:{ctx.own_team_id}:{target_map}:{ctx.side}"
            if sp_key in self._spatial_ml_cache:
                util_summary = self._spatial_ml_cache[sp_key]
            else:
                try:
                    cl = run_spatial_cast_clustering(
                        self.ml_service.paths,
                        map_id=target_map,
                        side=ctx.side.value if ctx.side else None,
                        team_id=ctx.own_team_id,
                        max_points=800,
                    )
                    util_summary = {
                        "available": cl.get("status") == "COMPLETED",
                        "map_id": target_map,
                        "status": cl.get("status"),
                        "cluster_count": int(str(cl.get("cluster_count") or 0)),
                        "points_used": int(str(cl.get("points_used") or 0)),
                        "cast_origin_only": True,
                    }
                    self._spatial_ml_cache[sp_key] = util_summary
                except Exception as exc:
                    util_summary = {
                        "available": False,
                        "reason": str(exc),
                        "cast_origin_only": True,
                    }

        op_summary = self._query_team_operator_summary(ctx, ctx.own_team_id)

        anom_summary: dict[str, Any] = {"available": False}
        try:
            ds_sha = overview.dataset_commit_sha
            if ds_sha not in self._global_anomaly_cache:
                self._global_anomaly_cache[ds_sha] = detect_tactical_anomalies(
                    self.ml_service.paths, top_k=30
                )
            anom = self._global_anomaly_cache[ds_sha]
            team_anoms = [
                r
                for r in anom.get("top_anomalous_team_games", [])
                if str(r.get("team_id")) == ctx.own_team_id
            ]
            anom_summary = {
                "available": True,
                "flagged_validation_games": team_anoms,
                "note": "Descriptive statistical outliers from train-fitted IsolationForest only.",
            }
        except Exception as exc:
            anom_summary = {"available": False, "reason": str(exc)}

        qcov = dict(overview.quality_coverage)
        tot_s = max(1, int(str(qcov.get("total_series") or overview.series_played or 1)))
        warn_frac = float(str(qcov.get("warning_series") or 0)) / tot_s

        findings: list[UnifiedFinding] = []
        for m in overview.metrics:
            wk = weak_by_metric.get(m.name)
            tier = classify_evidence_support(
                sample_size=m.sample_size,
                independent_series_count=m.independent_series_count,
                is_series_or_map_level=m.name
                in {
                    "series_win_rate",
                    "recent_5_series_win_rate",
                    "recent_10_series_win_rate",
                    "game_win_rate",
                },
                warning_fraction=warn_frac,
            )
            findings.append(
                UnifiedFinding(
                    finding_id=m.name,
                    category="team_tactical_metric",
                    statement=(
                        f"{overview.team_name} {m.name}: {m.value:.1%} "
                        f"({int(float(str(m.numerator or 0)))}"
                        f"/{int(float(str(m.denominator or 0)))}, "
                        f"{m.independent_series_count} series)"
                        if m.value is not None
                        else f"{overview.team_name} {m.name}: unavailable (n=0)"
                    ),
                    evidence_type="STATISTICALLY_DERIVED",
                    support_tier=tier,
                    source_label=overview.source_label,
                    dataset_version=overview.dataset_commit_sha,
                    metric_definition=m.formula,
                    observed_value=m.value,
                    comparison_baseline=m.baseline_value,
                    sample_size=m.sample_size,
                    independent_series_count=m.independent_series_count,
                    effect_size=m.effect_size_h,
                    statistical_uncertainty=StatisticalUncertainty(
                        wilson_95_interval=m.wilson_95_interval,
                        clustered_bootstrap_95_interval=m.clustered_bootstrap_95_interval,
                        p_value=wk.p_value if wk else None,
                        adjusted_p_value_fdr=wk.adjusted_p_value if wk else None,
                        clustered_series_aware=m.clustered_bootstrap_95_interval is not None,
                    ),
                    data_quality=qcov,
                    historical_cutoff=cutoff_iso,
                    evidence_references=m.evidence_series_ids,
                    limitations=m.limitations,
                )
            )

        card, _, _ = resolve_stl_model_bundle(
            self.ml_service, task="series", model_selection=ctx.model_selection
        )
        unc = build_uncertainty_overview(
            quality_coverage=qcov,
            series_count=overview.series_played,
            sample_size=overview.rounds_played,
            model_card=card.model_dump(mode="json") if card else None,
            evidence_completeness=round(
                sum(1 for f in findings if f.observed_value is not None) / max(1, len(findings)),
                4,
            ),
        )
        return UnifiedTeamProfile(
            source_label=overview.source_label,
            dataset_version=overview.dataset_commit_sha,
            team_id=overview.team_id,
            team_name=overview.team_name,
            historical_cutoff=cutoff_iso,
            series_played=overview.series_played,
            series_won=overview.series_won,
            games_played=overview.games_played,
            games_won=overview.games_won,
            rounds_played=overview.rounds_played,
            rounds_won=overview.rounds_won,
            quality_coverage=qcov,
            pass_only_round_win_rate=overview.pass_only_round_win_rate,
            findings=tuple(findings),
            top_compositions=tuple(c.model_dump(mode="json") for c in overview.top_compositions),
            map_summary=tuple(m.model_dump(mode="json") for m in overview.map_breakdown),
            player_leaders=tuple(player_leaders),
            utility_cast_summary=util_summary,
            operator_summary=op_summary,
            anomaly_summary=anom_summary,
            weaknesses=tuple(w.model_dump(mode="json") for w in weaknesses),
            patterns=tuple(p.model_dump(mode="json") for p in patterns),
            uncertainty=unc,
            unavailable_capabilities=_UNAVAILABLE_CAPABILITIES,
            limitations=overview.limitations,
        )

    def _team_intelligence_json(self, ctx: IntelligenceRequestContext) -> UnifiedTeamProfile:
        assert ctx.own_team_id is not None
        dataset, ds_id = self._load_json_dataset(ctx)
        cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None
        flt = filters_from_context(
            ctx,
            team_id=ctx.own_team_id,
            map_id=ctx.map_ids[0] if len(ctx.map_ids) == 1 else None,
        )
        prof = self.json_tactical.profile(dataset, ctx.own_team_id, filters=flt)
        ti = self.json_intel.team(dataset, ctx.own_team_id, dataset_id=None)
        pats = self.json_intel.patterns(dataset, ctx.own_team_id, dataset_id=None)

        findings = tuple(
            UnifiedFinding(
                finding_id=m.name,
                category="team_tactical_metric",
                statement=f"{prof.team_name} {m.name}: {m.value} (n={m.sample_count})",
                evidence_type="STATISTICALLY_DERIVED",
                support_tier=classify_evidence_support(
                    sample_size=m.sample_count,
                    independent_series_count=prof.completed_series_count,
                ),
                source_label=dataset.source_label,
                dataset_version=ds_id,
                metric_definition=m.formula,
                observed_value=m.value,
                sample_size=m.sample_count,
                independent_series_count=prof.completed_series_count,
                statistical_uncertainty=StatisticalUncertainty(
                    wilson_95_interval=m.wilson_95_interval,
                    clustered_series_aware=False,
                ),
                historical_cutoff=cutoff_iso,
                evidence_references=m.evidence.series_ids,
                limitations=m.limitations,
            )
            for m in prof.metrics
        )
        qcov = {
            "quality_mode": "JSON_SNAPSHOT",
            "total_series": prof.completed_series_count,
            "warning_series": 0,
        }
        unc = build_uncertainty_overview(
            quality_coverage=qcov,
            series_count=prof.completed_series_count,
            sample_size=prof.included_round_count,
            evidence_completeness=1.0,
        )
        return UnifiedTeamProfile(
            source_label=dataset.source_label,
            dataset_version=ds_id,
            team_id=prof.team_id,
            team_name=prof.team_name,
            historical_cutoff=cutoff_iso,
            series_played=prof.completed_series_count,
            series_won=0,
            games_played=prof.completed_game_count,
            games_won=0,
            rounds_played=prof.included_round_count,
            rounds_won=0,
            quality_coverage=qcov,
            pass_only_round_win_rate=None,
            findings=findings,
            top_compositions=(),
            map_summary=tuple(m.model_dump(mode="json") for m in ti.map_performance),
            player_leaders=tuple(
                {"player_id": pid, "kills": k} for pid, k in ti.key_players_by_total_kills
            ),
            utility_cast_summary={"available": False, "reason": "JSON snapshot omits coordinates."},
            operator_summary={"available": False, "reason": "JSON snapshot omits weapon logs."},
            anomaly_summary={"available": False},
            weaknesses=(),
            patterns=tuple(p.model_dump(mode="json") for p in pats),
            uncertainty=unc,
            unavailable_capabilities=_UNAVAILABLE_CAPABILITIES,
            limitations=prof.limitations,
        )

    def _query_team_player_leaders(
        self, ctx: IntelligenceRequestContext, team_id: str, *, limit: int = 8
    ) -> list[dict[str, Any]]:
        flt = filters_from_context(ctx, team_id=team_id)
        spec = self.corpus_engine.repository.build_scope_ctes
        from stratx.intelligence.tactical.corpus_engine import _spec_from_filters

        ctes, params = spec(_spec_from_filters(flt))
        rows = self.corpus_engine.repository.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                pp.player_id,
                COALESCE(MAX(pl.name), pp.player_id) AS player_name,
                COUNT(DISTINCT pp.series_id) AS series_played,
                COUNT(DISTINCT pp.game_id) AS games_played,
                SUM(pp.kills) AS kills,
                SUM(pp.deaths) AS deaths,
                ROUND(SUM(pp.kills) * 1.0 / NULLIF(SUM(pp.deaths), 0), 3) AS kd_ratio
            FROM player_performances pp
            INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
            LEFT JOIN players pl ON pl.player_id = pp.player_id
            WHERE pp.team_id = ?
            GROUP BY pp.player_id
            ORDER BY games_played DESC, kills DESC, pp.player_id ASC
            LIMIT ?
            """,
            [*params, team_id, limit],
        )
        return rows

    def _query_team_operator_summary(
        self, ctx: IntelligenceRequestContext, team_id: str
    ) -> dict[str, Any]:
        """Cutoff-safe team-scoped Operator kills, damage & freeze-time possessions."""
        from stratx.intelligence.tactical.corpus_engine import _spec_from_filters

        flt = filters_from_context(ctx, team_id=team_id)
        try:
            ctes, params = self.corpus_engine.repository.build_scope_ctes(_spec_from_filters(flt))
            rows = self.corpus_engine.repository.fetch_duckdb(
                f"""
                {ctes}
                SELECT
                    wo.player_id,
                    COALESCE(MAX(pl.name), wo.player_id) AS player_name,
                    SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS operator_kills,
                    ROUND(SUM(CASE WHEN wo.kind = 'DAMAGE'
                        THEN COALESCE(wo.damage_amount, 0.0) ELSE 0.0 END), 1)
                        AS operator_damage,
                    SUM(CASE WHEN wo.kind = 'POSSESSION' THEN 1 ELSE 0 END)
                        AS operator_possessions
                FROM weapon_observations wo
                INNER JOIN scoped_games sg ON sg.game_id = wo.game_id
                LEFT JOIN players pl ON pl.player_id = wo.player_id
                WHERE wo.team_id = ? AND LOWER(wo.weapon_id) = 'operator'
                GROUP BY wo.player_id
                ORDER BY operator_kills DESC, operator_possessions DESC
                LIMIT 5
                """,
                [*params, team_id],
            )
            return {
                "available": True,
                "team_operator_leaders": rows,
                "note": "Confirmed Operator kills/damage separated from freeze-time possessions.",
            }
        except Exception as exc:
            return {"available": False, "reason": str(exc)}

    def _query_map_supplements(
        self, ctx: IntelligenceRequestContext, team_id: str
    ) -> dict[str, dict[str, Any]]:
        """Batch per-map opening duels, full-buy rates, cast counts & comps in 3 queries."""
        from stratx.intelligence.tactical.corpus_engine import _spec_from_filters

        flt = filters_from_context(ctx, team_id=team_id)
        ctes, params = self.corpus_engine.repository.build_scope_ctes(_spec_from_filters(flt))
        repo = self.corpus_engine.repository
        duel_rows = repo.fetch_duckdb(
            f"""
            {ctes},
            rk AS (
                SELECT
                    ce.round_id,
                    sg.map_id,
                    pp.team_id AS actor_team,
                    ROW_NUMBER() OVER (
                        PARTITION BY ce.round_id
                        ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                    ) AS rn
                FROM combat_events ce
                INNER JOIN scoped_games sg ON sg.game_id = ce.game_id
                LEFT JOIN player_performances pp
                    ON pp.game_id = ce.game_id AND pp.player_id = ce.actor_player_id
                WHERE ce.event_type = 'KILL'
            )
            SELECT
                map_id,
                SUM(CASE WHEN actor_team = ? THEN 1 ELSE 0 END) AS fk,
                COUNT(*) AS tot_fk
            FROM rk
            WHERE rn = 1 AND actor_team IS NOT NULL
            GROUP BY map_id
            """,
            [*params, team_id],
        )
        econ_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                sg.map_id,
                COUNT(*) AS fb_n,
                SUM(CASE WHEN sr.winner_team_id = ? THEN 1 ELSE 0 END) AS fb_w
            FROM scoped_rounds sr
            INNER JOIN scoped_games sg ON sg.game_id = sr.game_id
            INNER JOIN economy_events ee ON ee.round_id = sr.round_id AND ee.team_id = ?
            WHERE NOT sr.is_pistol AND ee.credits_spent >= 20000
            GROUP BY sg.map_id
            """,
            [*params, team_id, team_id],
        )
        comp_rows = repo.fetch_duckdb(
            f"""
            {ctes},
            tc AS (
                SELECT
                    pp.game_id,
                    sg.map_id,
                    sg.winner_team_id,
                    STRING_AGG(pp.agent_id, '+' ORDER BY pp.agent_id ASC) AS comp_key,
                    COUNT(DISTINCT pp.player_id) AS np,
                    COUNT(DISTINCT pp.agent_id) AS na
                FROM player_performances pp
                INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
                WHERE pp.team_id = ?
                GROUP BY pp.game_id, sg.map_id, sg.winner_team_id
            )
            SELECT
                map_id,
                comp_key,
                COUNT(*) AS games_played,
                SUM(CASE WHEN winner_team_id = ? THEN 1 ELSE 0 END) AS games_won
            FROM tc
            WHERE np = 5 AND na = 5
            GROUP BY map_id, comp_key
            ORDER BY map_id ASC, games_played DESC, comp_key ASC
            """,
            [*params, team_id, team_id],
        )
        cast_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                sg.map_id,
                COUNT(DISTINCT sg.series_id) AS series_n,
                SUM(CASE WHEN ac.within_map_bounds THEN 1 ELSE 0 END) AS in_bounds_casts,
                SUM(CASE WHEN ac.low_rate_1hz THEN 1 ELSE 0 END) AS low_rate_1hz_count
            FROM scoped_games sg
            LEFT JOIN ability_casts ac ON ac.game_id = sg.game_id AND ac.team_id = ?
            GROUP BY sg.map_id
            """,
            [*params, team_id],
        )
        out: dict[str, dict[str, Any]] = {}
        for r in duel_rows:
            mid = str(r["map_id"])
            tot = int(r["tot_fk"] or 0)
            out.setdefault(mid, {})["opening_duel_rate"] = (
                round(int(r["fk"] or 0) / tot, 4) if tot > 0 else None
            )
        for r in econ_rows:
            mid = str(r["map_id"])
            fb_n = int(r["fb_n"] or 0)
            out.setdefault(mid, {})["full_buy_win_rate"] = (
                round(int(r["fb_w"] or 0) / fb_n, 4) if fb_n > 0 else None
            )
        for r in comp_rows:
            mid = str(r["map_id"])
            lst = out.setdefault(mid, {}).setdefault("comps", [])
            if len(lst) < 3:
                gp = int(r["games_played"] or 0)
                gw = int(r["games_won"] or 0)
                lst.append(
                    {
                        "composition_key": str(r["comp_key"]),
                        "games_played": gp,
                        "games_won": gw,
                        "game_win_rate": round(gw / gp, 4) if gp > 0 else None,
                    }
                )
        for r in cast_rows:
            mid = str(r["map_id"])
            d = out.setdefault(mid, {})
            d["series_count"] = int(r["series_n"] or 0)
            d["in_bounds_casts"] = int(r["in_bounds_casts"] or 0)
            d["low_rate_1hz_count"] = int(r["low_rate_1hz_count"] or 0)
        return out

    def player_threats(self, ctx: IntelligenceRequestContext) -> tuple[PlayerThreatProfile, ...]:
        """Generate opponent in-game player threat profiles with match-level attribution."""
        target_team = ctx.opponent_team_id or ctx.own_team_id
        if not target_team:
            raise DataValidationError(
                "opponent_team_id or own_team_id is required for player threats."
            )
        backend = self._resolve_backend(ctx)
        if backend == "json":
            dataset, ds_id = self._load_json_dataset(ctx)
            ti = self.json_intel.team(dataset, target_team, dataset_id=ds_id)
            out: list[PlayerThreatProfile] = []
            for pid, _ in ti.key_players_by_total_kills:
                pi = self.json_intel.player(dataset, pid, dataset_id=None)
                p_name = next((pl.display_name for pl in dataset.players if pl.id == pid), pid)
                r_played = sum(s.appearance_count for s in pi.map_slices)
                out.append(
                    PlayerThreatProfile(
                        player_id=pid,
                        player_name=p_name,
                        team_id=target_team,
                        source_label=dataset.source_label,
                        support_tier=classify_evidence_support(
                            sample_size=r_played,
                            independent_series_count=max(1, len(pi.historical_trend)),
                        ),
                        series_played=len(pi.historical_trend),
                        games_played=len(pi.historical_trend),
                        rounds_played=r_played,
                        kills=int(pi.summary.total_kills or 0),
                        deaths=int(pi.summary.total_deaths or 0),
                        kd_ratio=pi.summary.kill_death_ratio.value,
                        damage_per_round=pi.summary.average_damage_per_round.value,
                        opening_kills=int(pi.summary.first_kills or 0),
                        opening_deaths=int(pi.summary.first_deaths or 0),
                        opening_duel_win_rate=None,
                        attack_round_win_rate=None,
                        defence_round_win_rate=None,
                        operator_kills=0,
                        operator_damage=0.0,
                        operator_possessions=0,
                        total_ability_casts=0,
                        casts_per_round=None,
                        recent_games_kd=pi.recent_form.kill_death_ratio.value,
                        kd_consistency_stddev=pi.kill_death_consistency_stddev,
                        top_agents=tuple(a.model_dump(mode="json") for a in pi.agent_slices[:3]),
                        top_maps=tuple(m.model_dump(mode="json") for m in pi.map_slices[:3]),
                        historical_stints=(),
                        threat_signals=("In-game combat leader in JSON snapshot.",),
                        evidence_ids=pi.evidence.series_ids,
                        limitations=pi.limitations,
                    )
                )
            return tuple(out)

        def _compute() -> tuple[PlayerThreatProfile, ...]:
            leaders = (
                [{"player_id": pid} for pid in ctx.player_ids]
                if ctx.player_ids
                else self._query_team_player_leaders(ctx, target_team, limit=5)
            )
            pids = [str(r["player_id"]) for r in leaders]
            if not pids:
                return ()
            return self._query_batch_player_threats(ctx, target_team, pids)

        return cast(
            tuple[PlayerThreatProfile, ...],
            self._cached("player_threats", ctx, backend, _compute),
        )

    def _query_batch_player_threats(
        self,
        ctx: IntelligenceRequestContext,
        target_team: str,
        pids: list[str],
    ) -> tuple[PlayerThreatProfile, ...]:
        """Batch player threat queries across all target players in a single pass."""
        from stratx.intelligence.tactical.corpus_engine import _spec_from_filters

        flt = filters_from_context(
            ctx,
            team_id=target_team,
            map_id=ctx.map_ids[0] if len(ctx.map_ids) == 1 else None,
        )
        repo = self.corpus_engine.repository
        snap = repo.snapshot_info()
        src_label = SourceLabel(
            str(snap.get("source_label") or SourceLabel.GRID_STL_OFFICIAL.value)
        )
        ctes, params = repo.build_scope_ctes(_spec_from_filters(flt))
        ph = ",".join("?" for _ in pids)

        perf_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                pp.player_id,
                COALESCE(MAX(pl.name), pp.player_id) AS player_name,
                COUNT(DISTINCT pp.series_id) AS series_played,
                COUNT(DISTINCT pp.game_id) AS games_played,
                SUM(pp.rounds_played) AS rounds_played,
                SUM(pp.kills) AS kills,
                SUM(pp.deaths) AS deaths,
                SUM(pp.damage) AS damage
            FROM player_performances pp
            INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
            LEFT JOIN players pl ON pl.player_id = pp.player_id
            WHERE pp.team_id = ? AND pp.player_id IN ({ph})
            GROUP BY pp.player_id
            """,
            [*params, target_team, *pids],
        )
        side_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                pp.player_id,
                UPPER(CASE WHEN sr.team1_id = pp.team_id THEN sr.team1_side ELSE sr.team2_side END)
                    AS side,
                COUNT(*) AS n_rounds,
                SUM(CASE WHEN sr.winner_team_id = pp.team_id THEN 1 ELSE 0 END) AS n_wins
            FROM player_performances pp
            INNER JOIN scoped_rounds sr ON sr.game_id = pp.game_id
            WHERE pp.team_id = ? AND pp.player_id IN ({ph})
            GROUP BY 1, 2
            """,
            [*params, target_team, *pids],
        )
        duel_rows = repo.fetch_duckdb(
            f"""
            {ctes},
            rk AS (
                SELECT
                    ce.round_id,
                    ce.actor_player_id,
                    ce.target_player_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY ce.round_id
                        ORDER BY ce.occurred_at ASC, ce.sequence ASC, ce.combat_event_id ASC
                    ) AS rn
                FROM combat_events ce
                INNER JOIN scoped_rounds sr ON sr.round_id = ce.round_id
                WHERE ce.event_type = 'KILL'
            )
            SELECT
                pid,
                SUM(ok_flag) AS opening_kills,
                SUM(od_flag) AS opening_deaths
            FROM (
                SELECT actor_player_id AS pid, 1 AS ok_flag, 0 AS od_flag
                FROM rk WHERE rn = 1 AND actor_player_id IN ({ph})
                UNION ALL
                SELECT target_player_id AS pid, 0 AS ok_flag, 1 AS od_flag
                FROM rk WHERE rn = 1 AND target_player_id IN ({ph})
            ) sub
            GROUP BY pid
            """,
            [*params, *pids, *pids],
        )
        op_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                wo.player_id,
                SUM(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS op_kills,
                SUM(CASE WHEN wo.kind = 'DAMAGE' THEN COALESCE(wo.damage_amount, 0.0) ELSE 0.0 END)
                    AS op_damage,
                SUM(CASE WHEN wo.kind = 'POSSESSION' THEN 1 ELSE 0 END) AS op_poss
            FROM weapon_observations wo
            INNER JOIN scoped_rounds sr ON sr.round_id = wo.round_id
            WHERE wo.player_id IN ({ph}) AND LOWER(wo.weapon_id) = 'operator'
            GROUP BY wo.player_id
            """,
            [*params, *pids],
        )
        cast_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT ac.player_id, COUNT(*) AS casts
            FROM ability_casts ac
            INNER JOIN scoped_games sg ON sg.game_id = ac.game_id
            WHERE ac.player_id IN ({ph})
            GROUP BY ac.player_id
            """,
            [*params, *pids],
        )
        recent_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                pp.player_id,
                pp.series_id,
                pp.game_id,
                sg.map_id,
                pp.agent_id,
                pp.kills,
                pp.deaths
            FROM player_performances pp
            INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
            INNER JOIN scoped_series ss ON ss.series_id = pp.series_id
            WHERE pp.team_id = ? AND pp.player_id IN ({ph})
            ORDER BY COALESCE(ss.starts_at, ss.scheduled_start) DESC, sg.game_order DESC
            """,
            [*params, target_team, *pids],
        )
        stint_rows = repo.fetch_duckdb(
            f"""
            {ctes}
            SELECT
                pp.player_id,
                pp.team_id,
                COALESCE(MAX(t.name), pp.team_id) AS team_name,
                COUNT(DISTINCT pp.series_id) AS series_count,
                COUNT(DISTINCT pp.game_id) AS games_count
            FROM player_performances pp
            INNER JOIN scoped_games sg ON sg.game_id = pp.game_id
            LEFT JOIN teams t ON t.team_id = pp.team_id
            WHERE pp.player_id IN ({ph})
            GROUP BY pp.player_id, pp.team_id
            """,
            [*params, *pids],
        )

        by_perf = {str(r["player_id"]): r for r in perf_rows}
        by_duel = {str(r["pid"]): r for r in duel_rows}
        by_op = {str(r["player_id"]): r for r in op_rows}
        by_cast = {str(r["player_id"]): int(r["casts"] or 0) for r in cast_rows}
        side_map: dict[str, dict[str, tuple[int, int]]] = {}
        for r in side_rows:
            side_map.setdefault(str(r["player_id"]), {})[str(r["side"])] = (
                int(r["n_wins"] or 0),
                int(r["n_rounds"] or 0),
            )
        rec_map: dict[str, list[dict[str, Any]]] = {}
        for r in recent_rows:
            rec_map.setdefault(str(r["player_id"]), []).append(r)
        stint_map: dict[str, list[dict[str, Any]]] = {}
        for r in stint_rows:
            stint_map.setdefault(str(r["player_id"]), []).append(r)

        threats: list[PlayerThreatProfile] = []
        for pid in pids:
            pr = by_perf.get(pid)
            if pr is None or int(pr.get("games_played") or 0) == 0:
                continue
            s_cnt = int(pr["series_played"] or 0)
            g_cnt = int(pr["games_played"] or 0)
            r_cnt = int(pr["rounds_played"] or 0)
            kills = int(pr["kills"] or 0)
            deaths = int(pr["deaths"] or 0)
            dmg = float(pr["damage"] or 0.0)
            kd = round(kills / deaths, 3) if deaths > 0 else None
            dpr = round(dmg / r_cnt, 2) if r_cnt > 0 else None

            dr = by_duel.get(pid, {})
            ok = int(dr.get("opening_kills") or 0)
            od = int(dr.get("opening_deaths") or 0)
            od_wr = round(ok / (ok + od), 4) if (ok + od) > 0 else None

            sm = side_map.get(pid, {})
            aw, an = sm.get("ATTACK", (0, 0))
            dw, dn = sm.get("DEFENCE", (0, 0))
            atk_wr = round(aw / an, 4) if an > 0 else None
            def_wr = round(dw / dn, 4) if dn > 0 else None

            opr = by_op.get(pid, {})
            op_k = int(opr.get("op_kills") or 0)
            op_d = round(float(opr.get("op_damage") or 0.0), 1)
            op_p = int(opr.get("op_poss") or 0)
            casts = by_cast.get(pid, 0)
            cpr = round(casts / r_cnt, 3) if r_cnt > 0 else None

            recs = rec_map.get(pid, [])
            rk_sum = sum(int(str(g.get("kills") or 0)) for g in recs[:5])
            rd_sum = sum(int(str(g.get("deaths") or 0)) for g in recs[:5])
            recent_kd = round(rk_sum / rd_sum, 3) if rd_sum > 0 else None
            per_kds = [
                float(g["kills"]) / float(g["deaths"])
                for g in recs[:10]
                if isinstance(g.get("kills"), (int, float))
                and isinstance(g.get("deaths"), (int, float))
                and g["deaths"] > 0
            ]
            kd_std: float | None = None
            if len(per_kds) >= 2:
                mk = sum(per_kds) / len(per_kds)
                kd_std = round(math.sqrt(sum((x - mk) ** 2 for x in per_kds) / len(per_kds)), 3)

            ag_cnt: dict[str, int] = {}
            mp_cnt: dict[str, int] = {}
            for g in recs:
                ag_cnt[str(g["agent_id"])] = ag_cnt.get(str(g["agent_id"]), 0) + 1
                mp_cnt[str(g["map_id"])] = mp_cnt.get(str(g["map_id"]), 0) + 1
            top_agents = tuple(
                {"agent_id": k, "games_played": v}
                for k, v in sorted(ag_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            )
            top_maps = tuple(
                {"map_id": k, "games_played": v}
                for k, v in sorted(mp_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
            )
            stints = tuple(
                {
                    "team_id": str(s["team_id"]),
                    "team_name": str(s["team_name"]),
                    "series_count": int(s["series_count"] or 0),
                    "games_count": int(s["games_count"] or 0),
                }
                for s in stint_map.get(pid, [])
            )

            signals: list[str] = []
            if od_wr is not None and od_wr >= 0.54 and (ok + od) >= 15:
                signals.append(f"High opening duel rate ({od_wr:.1%})")
            if kd is not None and kd >= 1.10 and g_cnt >= 5:
                signals.append(f"Sustained positive K/D ({kd:.2f})")
            if op_k >= 10 or op_p >= 20:
                signals.append(
                    f"Confirmed Operator usage ({op_k} kills / {op_p} freeze possessions)"
                )
            if cpr is not None and cpr >= 1.5:
                signals.append(f"High cast cadence ({cpr:.2f} casts/round)")
            if len(stints) > 1:
                signals.append(f"Multi-team history ({len(stints)} verified stints)")

            threats.append(
                PlayerThreatProfile(
                    player_id=pid,
                    player_name=str(pr["player_name"]),
                    team_id=target_team,
                    source_label=src_label,
                    support_tier=classify_evidence_support(
                        sample_size=r_cnt, independent_series_count=s_cnt
                    ),
                    series_played=s_cnt,
                    games_played=g_cnt,
                    rounds_played=r_cnt,
                    kills=kills,
                    deaths=deaths,
                    kd_ratio=kd,
                    damage_per_round=dpr,
                    opening_kills=ok,
                    opening_deaths=od,
                    opening_duel_win_rate=od_wr,
                    attack_round_win_rate=atk_wr,
                    defence_round_win_rate=def_wr,
                    operator_kills=op_k,
                    operator_damage=op_d,
                    operator_possessions=op_p,
                    total_ability_casts=casts,
                    casts_per_round=cpr,
                    recent_games_kd=recent_kd,
                    kd_consistency_stddev=kd_std,
                    top_agents=top_agents,
                    top_maps=top_maps,
                    historical_stints=stints,
                    threat_signals=tuple(signals) or ("Standard in-game contributor.",),
                    evidence_ids=tuple(dict.fromkeys(str(g["series_id"]) for g in recs[:10])),
                    limitations=(
                        "Historical team attribution uses per-game player_performances.",
                        "Confirmed Operator kills/damage are separated from possessions.",
                        "Profile covers in-game tactical metrics only, never personal traits.",
                    ),
                )
            )
        threats.sort(
            key=lambda p: (
                -(p.opening_kills + p.operator_kills),
                -(p.kd_ratio or 0.0),
                p.player_id,
            )
        )
        return tuple(threats)

    def map_preparation(self, ctx: IntelligenceRequestContext) -> tuple[MapPreparationItem, ...]:
        """Combine map history, sides, economy, utility, Operator & PRE_MAP ML probabilities."""
        if not ctx.own_team_id:
            raise DataValidationError("own_team_id is required for map preparation.")
        backend = self._resolve_backend(ctx)
        if backend == "json":
            own_prof = self.team_intelligence(ctx)
            opp_prof = (
                self.team_intelligence(
                    ctx.model_copy(
                        update={"own_team_id": ctx.opponent_team_id, "opponent_team_id": None}
                    )
                )
                if ctx.opponent_team_id
                else None
            )
            opp_by_map = {str(m["map_id"]): m for m in (opp_prof.map_summary if opp_prof else ())}
            items: list[MapPreparationItem] = []
            for m in own_prof.map_summary:
                mid = str(m["map_id"])
                if ctx.map_ids and mid not in ctx.map_ids:
                    continue
                om = opp_by_map.get(mid, {})
                own_wr = (m.get("map_win_rate") or {}).get("value")
                opp_wr = (om.get("map_win_rate") or {}).get("value")
                own_g = int(m.get("completed_maps") or 0)
                opp_g = int(om.get("completed_maps") or 0)
                cls, rat = _classify_map_prep(
                    own_wr, own_g, opp_wr, opp_g, has_opp=opp_prof is not None
                )
                items.append(
                    MapPreparationItem(
                        map_id=mid,
                        classification=cls,
                        rationale=rat,
                        own_games_played=own_g,
                        own_games_won=0,
                        own_game_win_rate=own_wr,
                        own_attack_win_rate=(m.get("attack_round_win_rate") or {}).get("value"),
                        own_defence_win_rate=(m.get("defence_round_win_rate") or {}).get("value"),
                        opponent_games_played=opp_g,
                        opponent_game_win_rate=opp_wr,
                        support_tier=classify_evidence_support(
                            sample_size=own_g,
                            independent_series_count=own_g,
                            is_series_or_map_level=True,
                        ),
                        limitations=("JSON snapshot map preparation.",),
                    )
                )
            return tuple(items)

        def _compute() -> tuple[MapPreparationItem, ...]:
            assert ctx.own_team_id is not None
            own_ov = self.corpus_engine.team_profile(
                filters_from_context(ctx, team_id=ctx.own_team_id)
            )
            opp_ov = (
                self.corpus_engine.team_profile(
                    filters_from_context(ctx, team_id=ctx.opponent_team_id)
                )
                if ctx.opponent_team_id
                else None
            )
            own_by_map = {m.map_id: m for m in own_ov.map_breakdown}
            opp_by_map = {m.map_id: m for m in opp_ov.map_breakdown} if opp_ov else {}
            all_maps = sorted(
                set(ctx.map_ids)
                if ctx.map_ids
                else (set(own_by_map.keys()) | set(opp_by_map.keys()))
            )

            map_card, map_bundle, map_unavail = resolve_stl_model_bundle(
                self.ml_service, task="map", model_selection=ctx.model_selection
            )
            as_of_hist: dict[str, Any] | None = None
            if ctx.opponent_team_id and map_bundle is not None:
                try:
                    _, as_of_hist = build_as_of_series_row(
                        self.ml_service.paths,
                        self.settings,
                        team1_id=ctx.own_team_id,
                        team2_id=ctx.opponent_team_id,
                        cutoff_at=ctx.effective_cutoff,
                        best_of=ctx.best_of,
                        quality_mode=ctx.quality_mode,
                    )
                except Exception:
                    as_of_hist = None

            cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None
            own_supp = self._query_map_supplements(ctx, ctx.own_team_id)
            opp_supp = (
                self._query_map_supplements(ctx, ctx.opponent_team_id)
                if ctx.opponent_team_id
                else {}
            )
            results: list[MapPreparationItem] = []
            for mid in all_maps:
                om = own_by_map.get(mid)
                opm = opp_by_map.get(mid)
                own_g = om.games_played if om else 0
                own_w = om.games_won if om else 0
                own_wr = om.game_win_rate if om else None
                opp_g = opm.games_played if opm else 0
                opp_w = opm.games_won if opm else 0
                opp_wr = opm.game_win_rate if opm else None

                cls, rat = _classify_map_prep(
                    own_wr, own_g, opp_wr, opp_g, has_opp=ctx.opponent_team_id is not None
                )
                os_m = own_supp.get(mid, {})
                ops_m = opp_supp.get(mid, {})

                pre_map_pred: PredictiveOutlook | None = None
                if ctx.opponent_team_id:
                    if map_card is not None and map_bundle is not None and as_of_hist is not None:
                        mrow = build_as_of_map_row(
                            as_of_hist,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            map_id=mid,
                        )
                        pre_map_pred = predict_from_bundle_row(
                            map_card,
                            map_bundle,
                            mrow,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            team1_label=own_ov.team_name,
                            team2_label=opp_ov.team_name if opp_ov else ctx.opponent_team_id,
                            cutoff_iso=cutoff_iso,
                        )
                    else:
                        pre_map_pred = unavailable_outlook(
                            context_name="PRE_MAP",
                            source_label=own_ov.source_label,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            reason=map_unavail or "PRE_MAP model unavailable.",
                            cutoff_iso=cutoff_iso,
                        )

                util_src = ops_m if ctx.opponent_team_id and opp_g > 0 else os_m
                util_map: dict[str, Any] = {
                    "in_bounds_casts": util_src.get("in_bounds_casts", 0),
                    "low_rate_1hz_count": util_src.get("low_rate_1hz_count", 0),
                    "cast_origin_only": True,
                }
                ev_ids = tuple(
                    dict.fromkeys(
                        [
                            *(str(r["series_id"]) for r in own_ov.recent_series[:5]),
                            *(
                                str(r["series_id"])
                                for r in (opp_ov.recent_series[:5] if opp_ov else ())
                            ),
                        ]
                    )
                )
                results.append(
                    MapPreparationItem(
                        map_id=mid,
                        classification=cls,
                        rationale=rat,
                        own_games_played=own_g,
                        own_games_won=own_w,
                        own_game_win_rate=own_wr,
                        own_attack_win_rate=om.attack_win_rate if om else None,
                        own_defence_win_rate=om.defence_win_rate if om else None,
                        opponent_games_played=opp_g,
                        opponent_games_won=opp_w,
                        opponent_game_win_rate=opp_wr,
                        opponent_attack_win_rate=opm.attack_win_rate if opm else None,
                        opponent_defence_win_rate=opm.defence_win_rate if opm else None,
                        own_top_compositions=tuple(os_m.get("comps", ())),
                        opponent_top_compositions=tuple(ops_m.get("comps", ())),
                        own_opening_duel_rate=os_m.get("opening_duel_rate"),
                        opponent_opening_duel_rate=ops_m.get("opening_duel_rate"),
                        own_full_buy_win_rate=os_m.get("full_buy_win_rate"),
                        opponent_full_buy_win_rate=ops_m.get("full_buy_win_rate"),
                        utility_cast_summary=util_map,
                        pre_map_prediction=pre_map_pred,
                        support_tier=classify_evidence_support(
                            sample_size=max(own_g, opp_g),
                            independent_series_count=max(
                                int(os_m.get("series_count") or 0),
                                int(ops_m.get("series_count") or 0),
                            ),
                            is_series_or_map_level=True,
                        ),
                        evidence_ids=ev_ids,
                        limitations=(
                            "Map rates reflect historical participation, NOT pick/ban vetoes.",
                            "No optimal veto strategy is claimed without verified veto history.",
                        ),
                    )
                )
            results.sort(key=lambda r: (-(r.own_games_played + r.opponent_games_played), r.map_id))
            return tuple(results)

        return cast(
            tuple[MapPreparationItem, ...],
            self._cached("map_preparation", ctx, backend, _compute),
        )

    def opponent_scouting(self, ctx: IntelligenceRequestContext) -> OpponentScoutingProfile:
        """Compare own team vs opponent with H2H fallback, map prep & player threats."""
        if not ctx.own_team_id or not ctx.opponent_team_id:
            raise DataValidationError(
                "Both own_team_id and opponent_team_id are required for opponent scouting."
            )
        backend = self._resolve_backend(ctx)

        def _compute() -> OpponentScoutingProfile:
            own_prof = self.team_intelligence(ctx)
            opp_ctx = ctx.model_copy(
                update={"own_team_id": ctx.opponent_team_id, "opponent_team_id": None}
            )
            opp_prof = self.team_intelligence(opp_ctx)
            maps = self.map_preparation(ctx)
            threats = self.player_threats(ctx)

            h2h_s = 0
            h2h_w = 0
            h2h_g = 0
            h2h_gw = 0
            if backend == "stl":
                h2h_ov = self.corpus_engine.team_profile(
                    filters_from_context(
                        ctx, team_id=ctx.own_team_id, opponent_id=ctx.opponent_team_id
                    )
                )
                h2h_s = h2h_ov.series_played
                h2h_w = h2h_ov.series_won
                h2h_g = h2h_ov.games_played
                h2h_gw = h2h_ov.games_won
            fallback_used = h2h_s < 2

            own_f = {f.finding_id: f for f in own_prof.findings}
            opp_f = {f.finding_id: f for f in opp_prof.findings}
            comp_findings: list[UnifiedFinding] = []
            for m_key, label in (
                ("series_win_rate", "Series win rate contrast"),
                ("attack_round_win_rate", "Attack round win rate contrast"),
                ("defence_round_win_rate", "Defence round win rate contrast"),
                ("opening_duel_win_rate", "Opening duel contrast"),
                ("pistol_round_win_rate", "Pistol round contrast"),
            ):
                fa = own_f.get(m_key)
                fb = opp_f.get(m_key)
                if (
                    fa
                    and fb
                    and isinstance(fa.observed_value, float)
                    and isinstance(fb.observed_value, float)
                ):
                    diff = round(fa.observed_value - fb.observed_value, 4)
                    eff = cohens_h(fa.observed_value, fb.observed_value)
                    comp_findings.append(
                        UnifiedFinding(
                            finding_id=f"cmp_{m_key}",
                            category="opponent_comparison",
                            statement=(
                                f"{label}: {own_prof.team_name} {fa.observed_value:.1%} vs "
                                f"{opp_prof.team_name} {fb.observed_value:.1%} "
                                f"(diff={diff:+.1%}, h={eff:+.3f})"
                            ),
                            evidence_type="STATISTICALLY_DERIVED",
                            support_tier=min(
                                (fa.support_tier, fb.support_tier),
                                key=lambda t: {
                                    "NOT_ASSESSABLE": 0,
                                    "INSUFFICIENT_EVIDENCE": 1,
                                    "PRELIMINARY": 2,
                                    "MODERATELY_SUPPORTED": 3,
                                    "STRONGLY_SUPPORTED": 4,
                                }[t],
                            ),
                            source_label=own_prof.source_label,
                            dataset_version=own_prof.dataset_version,
                            metric_definition=(
                                f"({own_prof.team_id} - {opp_prof.team_id}) on {m_key}"
                            ),
                            observed_value=diff,
                            comparison_baseline=fb.observed_value,
                            sample_size=fa.sample_size + fb.sample_size,
                            independent_series_count=min(
                                fa.independent_series_count, fb.independent_series_count
                            ),
                            effect_size=eff,
                            historical_cutoff=own_prof.historical_cutoff,
                            evidence_references=tuple(
                                dict.fromkeys(
                                    (*fa.evidence_references[:10], *fb.evidence_references[:10])
                                )
                            ),
                            limitations=(
                                "Descriptive cross-team contrast under identical cutoff filters.",
                            ),
                        )
                    )

            shifts: list[str] = []
            for p_item in (opp_prof, own_prof):
                pf = {f.finding_id: f for f in p_item.findings}
                r5 = pf.get("recent_5_series_win_rate")
                all_s = pf.get("series_win_rate")
                if (
                    r5
                    and all_s
                    and isinstance(r5.observed_value, float)
                    and isinstance(all_s.observed_value, float)
                    and abs(r5.observed_value - all_s.observed_value) >= 0.12
                ):
                    shifts.append(
                        f"{p_item.team_name} recent 5-series rate ({r5.observed_value:.1%}) "
                        f"vs full history ({all_s.observed_value:.1%})."
                    )

            return OpponentScoutingProfile(
                source_label=own_prof.source_label,
                dataset_version=own_prof.dataset_version,
                own_team_id=own_prof.team_id,
                own_team_name=own_prof.team_name,
                opponent_team_id=opp_prof.team_id,
                opponent_team_name=opp_prof.team_name,
                historical_cutoff=own_prof.historical_cutoff,
                own_overview=own_prof,
                opponent_overview=opp_prof,
                head_to_head_series=h2h_s,
                head_to_head_own_wins=h2h_w,
                head_to_head_games=h2h_g,
                head_to_head_own_game_wins=h2h_gw,
                baseline_fallback_used=fallback_used,
                comparative_findings=tuple(comp_findings),
                map_preparation=maps,
                player_threats=threats,
                recent_form_shifts=tuple(shifts),
                limitations=(
                    "H2H sample < 2 series; broader historical baselines used alongside H2H."
                    if fallback_used
                    else "Includes direct head-to-head and overall corpus baselines.",
                ),
            )

        return cast(
            OpponentScoutingProfile,
            self._cached("opponent_scouting", ctx, backend, _compute),
        )

    def match_preparation(self, ctx: IntelligenceRequestContext) -> MatchPreparationBrief:
        """Assemble the 14-section pre-match preparation brief strictly prior to cutoff."""
        if not ctx.own_team_id or not ctx.opponent_team_id:
            raise DataValidationError(
                "Both own_team_id and opponent_team_id are required for match preparation."
            )
        backend = self._resolve_backend(ctx)

        def _compute() -> MatchPreparationBrief:
            assert ctx.own_team_id is not None and ctx.opponent_team_id is not None
            scout = self.opponent_scouting(ctx)
            cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None

            as_of_row: dict[str, Any] | None = None
            if backend == "stl":
                card, bundle, unavail = resolve_stl_model_bundle(
                    self.ml_service, task="series", model_selection=ctx.model_selection
                )
                if card is not None and bundle is not None:
                    try:
                        as_of_row, _ = build_as_of_series_row(
                            self.ml_service.paths,
                            self.settings,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            cutoff_at=ctx.effective_cutoff,
                            best_of=ctx.best_of,
                            quality_mode=ctx.quality_mode,
                        )
                        series_pred = predict_from_bundle_row(
                            card,
                            bundle,
                            as_of_row,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            team1_label=scout.own_team_name,
                            team2_label=scout.opponent_team_name,
                            cutoff_iso=cutoff_iso,
                        )
                    except Exception as exc:
                        series_pred = unavailable_outlook(
                            context_name="PRE_SERIES",
                            source_label=scout.source_label,
                            team1_id=ctx.own_team_id,
                            team2_id=ctx.opponent_team_id,
                            reason=f"As-of prediction failed cleanly: {exc}",
                            cutoff_iso=cutoff_iso,
                        )
                else:
                    series_pred = unavailable_outlook(
                        context_name="PRE_SERIES",
                        source_label=scout.source_label,
                        team1_id=ctx.own_team_id,
                        team2_id=ctx.opponent_team_id,
                        reason=unavail or "No compatible PRE_SERIES model available.",
                        cutoff_iso=cutoff_iso,
                    )
            else:
                series_pred = self._predict_json_series(ctx, scout)

            map_preds = tuple(
                m.pre_map_prediction
                for m in scout.map_preparation
                if m.pre_map_prediction is not None
            )
            recs = generate_unified_recommendations(
                own_profile=scout.own_overview,
                opponent_profile=scout.opponent_overview,
                map_items=scout.map_preparation,
                player_threats=scout.player_threats,
                findings=scout.comparative_findings,
                cutoff_iso=cutoff_iso,
            )
            conflicts = detect_contradictions(
                own_profile=scout.own_overview,
                opponent_profile=scout.opponent_overview,
                series_prediction=series_pred,
                h2h_series=scout.head_to_head_series,
                h2h_own_wins=scout.head_to_head_own_wins,
                map_items=scout.map_preparation,
                as_of_features=as_of_row,
            )

            missing_info = [
                "Confirmed A/B/C bombsite preferences and site polygons (absent from STL feeds).",
                "Continuous player movement trajectories and confirmed utility landings.",
                "Confirmed match map-veto selection order prior to series start.",
            ]
            if not series_pred.available:
                missing_info.append(
                    f"Series win probability unavailable ({series_pred.unavailable_reason})."
                )
            if scout.head_to_head_series == 0:
                missing_info.append("Zero prior head-to-head series before cutoff.")

            narr = build_narrative_summaries(
                own_profile=scout.own_overview,
                opponent_profile=scout.opponent_overview,
                opponent_scouting=scout,
                series_prediction=series_pred,
                map_items=scout.map_preparation,
                player_threats=scout.player_threats,
                recommendations=recs,
                contradictions=conflicts,
            )
            return MatchPreparationBrief(
                match_context={
                    "own_team_id": scout.own_team_id,
                    "own_team_name": scout.own_team_name,
                    "opponent_team_id": scout.opponent_team_id,
                    "opponent_team_name": scout.opponent_team_name,
                    "best_of": ctx.best_of,
                    "historical_cutoff": cutoff_iso,
                    "source_label": scout.source_label.value,
                    "dataset_version": scout.dataset_version,
                    "quality_mode": ctx.quality_mode,
                },
                own_team_profile=scout.own_overview,
                opponent_profile=scout.opponent_overview,
                series_prediction=series_pred,
                map_predictions=map_preds,
                supporting_prediction_factors=series_pred.supporting_factors,
                opposing_prediction_factors=series_pred.opposing_factors,
                historical_matchup_context={
                    "head_to_head_series": scout.head_to_head_series,
                    "head_to_head_own_wins": scout.head_to_head_own_wins,
                    "head_to_head_games": scout.head_to_head_games,
                    "head_to_head_own_game_wins": scout.head_to_head_own_game_wins,
                    "baseline_fallback_used": scout.baseline_fallback_used,
                },
                important_tactical_differences=scout.comparative_findings,
                player_threats=scout.player_threats,
                preparation_priorities=recs,
                conflicting_evidence=conflicts,
                uncertainty=scout.own_overview.uncertainty,
                missing_information=tuple(missing_info),
                narrative_summary=narr.match_preparation_summary,
            )

        return cast(
            MatchPreparationBrief,
            self._cached("match_preparation", ctx, backend, _compute),
        )

    def _predict_json_series(
        self, ctx: IntelligenceRequestContext, scout: OpponentScoutingProfile
    ) -> PredictiveOutlook:
        assert ctx.own_team_id and ctx.opponent_team_id
        cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None
        try:
            dataset, ds_id = self._load_json_dataset(ctx)
            models = self.json_registry.list_models()
            if not models:
                return unavailable_outlook(
                    context_name="PRE_SERIES",
                    source_label=scout.source_label,
                    team1_id=ctx.own_team_id,
                    team2_id=ctx.opponent_team_id,
                    reason="No registered synthetic JSON model found.",
                    cutoff_iso=cutoff_iso,
                )
            card = models[-1]
            loaded = self.json_registry.load(card.model_id)
            target_s = next(
                (
                    s
                    for s in reversed(dataset.series)
                    if {ctx.own_team_id, ctx.opponent_team_id} == set(s.team_ids)
                    and (s.starts_at is not None and loaded.model_data_cutoff < s.starts_at)
                ),
                None,
            )
            if target_s is None:
                return unavailable_outlook(
                    context_name="PRE_SERIES",
                    source_label=scout.source_label,
                    team1_id=ctx.own_team_id,
                    team2_id=ctx.opponent_team_id,
                    reason="No post-cutoff series matching pair in JSON snapshot.",
                    cutoff_iso=cutoff_iso,
                )
            pred = predict_matchup(
                loaded, dataset, inference_dataset_id=ds_id, series_id=target_s.id
            )
            p_own = (
                pred.team_a_win_probability
                if pred.team_a_id == ctx.own_team_id
                else pred.team_b_win_probability
            )
            return PredictiveOutlook(
                available=True,
                context_name="PRE_SERIES",
                model_id=loaded.model_id,
                model_family=loaded.model_kind,
                model_version=str(loaded.model_version),
                source_label=pred.source_label,
                team1_id=ctx.own_team_id,
                team2_id=ctx.opponent_team_id,
                team1_win_probability=round(p_own, 4),
                team2_win_probability=round(1.0 - p_own, 4),
                predicted_winner_team_id=ctx.own_team_id if p_own >= 0.5 else ctx.opponent_team_id,
                historical_cutoff=cutoff_iso,
                attribution_method=pred.explanation.method,
                limitations=pred.limitations,
            )
        except Exception as exc:
            return unavailable_outlook(
                context_name="PRE_SERIES",
                source_label=scout.source_label,
                team1_id=ctx.own_team_id,
                team2_id=ctx.opponent_team_id,
                reason=str(exc),
                cutoff_iso=cutoff_iso,
            )

    def recommendations(self, ctx: IntelligenceRequestContext) -> tuple[UnifiedRecommendation, ...]:
        """Return deduplicated, prioritized, evidence-backed recommendations."""
        if not ctx.own_team_id:
            raise DataValidationError("own_team_id is required for recommendations.")
        if ctx.opponent_team_id:
            brief = self.match_preparation(ctx)
            return brief.preparation_priorities
        own_prof = self.team_intelligence(ctx)
        maps = self.map_preparation(ctx)
        threats = self.player_threats(ctx)
        return generate_unified_recommendations(
            own_profile=own_prof,
            map_items=maps,
            player_threats=threats,
            findings=own_prof.findings,
            cutoff_iso=ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None,
        )

    def scenario_comparison(
        self,
        ctx: IntelligenceRequestContext,
        *,
        scenario_type: str,
        opponent_ids: tuple[str, ...] = (),
        map_ids: tuple[str, ...] = (),
    ) -> ScenarioComparisonResult:
        """Run bounded historical or conditional scenario comparison."""
        backend = self._resolve_backend(ctx)
        if backend == "json":
            own = self.team_intelligence(ctx)
            raise DataValidationError(
                f"Full scenario comparisons require STL Parquet store; JSON snapshot has "
                f"{own.series_played} series."
            )
        snap = self.corpus_engine.repository.snapshot_info()
        map_preds: dict[str, float] = {}
        if scenario_type.lower() == "maps" and ctx.opponent_team_id:
            for mp in self.map_preparation(ctx):
                if (
                    mp.pre_map_prediction
                    and mp.pre_map_prediction.team1_win_probability is not None
                ):
                    map_preds[mp.map_id] = mp.pre_map_prediction.team1_win_probability
        return run_scenario_comparison(
            engine=self.corpus_engine,
            ctx=ctx,
            scenario_type=scenario_type,
            opponent_ids=opponent_ids,
            map_ids=map_ids,
            source_label=SourceLabel(
                str(snap.get("source_label") or SourceLabel.GRID_STL_OFFICIAL.value)
            ),
            dataset_version=str(snap.get("dataset_commit_sha") or "unknown"),
            map_predictions=map_preds or None,
        )

    def unified_report(
        self,
        ctx: IntelligenceRequestContext,
        *,
        save_local: bool = False,
        include_saved_paths: bool = False,
    ) -> UnifiedScoutingReport:
        """Generate complete 21-section unified coaching intelligence report."""
        if not ctx.own_team_id:
            raise DataValidationError("own_team_id is required for unified report.")
        backend = self._resolve_backend(ctx)
        cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None

        own_prof = self.team_intelligence(ctx)
        opp_prof: UnifiedTeamProfile | None = None
        brief: MatchPreparationBrief | None = None
        if ctx.opponent_team_id:
            brief = self.match_preparation(ctx)
            opp_prof = brief.opponent_profile
            maps = self.map_preparation(ctx)
            threats = brief.player_threats
            recs = brief.preparation_priorities
            conflicts = brief.conflicting_evidence
            pred_out: PredictiveOutlook | None = brief.series_prediction
            seen_f: set[tuple[str, str, str]] = set()
            merged_f: list[UnifiedFinding] = []
            for f_item in (
                *own_prof.findings,
                *opp_prof.findings,
                *brief.important_tactical_differences,
            ):
                fkey = (f_item.finding_id, f_item.category, f_item.statement)
                if fkey not in seen_f:
                    seen_f.add(fkey)
                    merged_f.append(f_item)
            all_findings = tuple(merged_f)
        else:
            maps = self.map_preparation(ctx)
            threats = self.player_threats(ctx)
            recs = self.recommendations(ctx)
            conflicts = detect_contradictions(own_profile=own_prof, map_items=maps)
            pred_out = None
            all_findings = own_prof.findings

        # Economy, post-plant, opening duel sub-summaries
        if backend == "stl":
            flt = filters_from_context(ctx, team_id=ctx.own_team_id)
            econ = self.corpus_engine.economy_analysis(flt).model_dump(mode="json")
            pp = self.corpus_engine.post_plant_and_phase_analysis(flt).model_dump(mode="json")
        else:
            econ = {"observed_economy_rounds": 0, "total_scoped_rounds": own_prof.rounds_played}
            pp = {"available": False, "reason": "Post-plant splits require --source stl."}

        opening_intel = {
            f.finding_id: f.model_dump(mode="json")
            for f in own_prof.findings
            if "first_kill" in f.finding_id
            or "opening" in f.finding_id
            or "first_death" in f.finding_id
            or "traded" in f.finding_id
        }
        pred_exp = (
            {
                "attribution_method": pred_out.attribution_method,
                "supporting_factors": [
                    d.model_dump(mode="json") for d in pred_out.supporting_factors
                ],
                "opposing_factors": [d.model_dump(mode="json") for d in pred_out.opposing_factors],
                "missing_features": list(pred_out.missing_features),
            }
            if pred_out and pred_out.available
            else {
                "available": False,
                "reason": pred_out.unavailable_reason if pred_out else "No opponent.",
            }
        )
        narr = build_narrative_summaries(
            own_profile=own_prof,
            opponent_profile=opp_prof,
            series_prediction=pred_out,
            map_items=maps,
            player_threats=threats,
            economy_summary=econ,
            recommendations=recs,
            contradictions=conflicts,
        )
        report = UnifiedScoutingReport(
            source_label=own_prof.source_label,
            dataset_version=own_prof.dataset_version,
            generated_at=datetime.now(UTC).isoformat(),
            historical_cutoff=cutoff_iso,
            executive_summary=narr.executive_summary,
            match_context=brief.match_context
            if brief
            else {
                "own_team_id": own_prof.team_id,
                "own_team_name": own_prof.team_name,
                "historical_cutoff": cutoff_iso,
                "quality_mode": ctx.quality_mode,
            },
            own_team_overview=own_prof,
            opponent_overview=opp_prof,
            predictive_outlook=pred_out,
            prediction_explanations=pred_exp,
            map_preparation=maps,
            player_threats=threats,
            opening_duel_intelligence=opening_intel,
            economy_intelligence=econ,
            post_plant_intelligence=pp,
            agent_composition_intelligence={"top_compositions": list(own_prof.top_compositions)},
            utility_cast_origin_summary=own_prof.utility_cast_summary,
            operator_summary=own_prof.operator_summary,
            supported_vulnerabilities=own_prof.weaknesses,
            prioritized_recommendations=recs,
            conflicting_evidence=conflicts,
            data_quality=own_prof.quality_coverage,
            limitations=own_prof.limitations
            + ("Advisory recommendations only; does not guarantee win-probability gains.",),
            methodology={
                "intelligence_version": INTELLIGENCE_CONFIG_VERSION,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "attribution_version": ATTRIBUTION_VERSION,
                "statistical_testing": (
                    "Series-clustered Taylor-linearized ratio variance + BH FDR"
                ),
                "ml_selection_protocol": (
                    "Phase 4.2 validation-selected & frozen train-OOF calibrated models"
                ),
            },
            evidence_references=all_findings,
            narratives=narr,
            uncertainty=own_prof.uncertainty,
        )

        if save_local:
            out_dir = (
                self.corpus_engine.repository.paths.root / "intelligence_reports" / own_prof.team_id
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            slug = ctx.opponent_team_id or "self"
            md_path = out_dir / f"report_{slug}.md"
            json_path = out_dir / f"report_{slug}.json"
            csv_path = out_dir / f"findings_{slug}.csv"
            md_path.write_text(render_unified_markdown(report), encoding="utf-8")
            json_path.write_text(
                json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8"
            )
            csv_path.write_text(render_unified_findings_csv(report), encoding="utf-8")
            if include_saved_paths:
                report = report.model_copy(
                    update={
                        "saved_report_paths": {
                            "markdown": str(md_path),
                            "json": str(json_path),
                            "csv": str(csv_path),
                        }
                    }
                )
        return report

    def inspect_evidence(
        self,
        ctx: IntelligenceRequestContext,
        *,
        finding_id: str | None = None,
        category: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Retrieve structured findings filtered by ID or category with full provenance."""
        prof = self.team_intelligence(ctx)
        items = list(prof.findings)
        if ctx.opponent_team_id:
            scout = self.opponent_scouting(ctx)
            items.extend(scout.comparative_findings)
        if finding_id is not None:
            items = [f for f in items if f.finding_id == finding_id]
        if category is not None:
            items = [f for f in items if f.category == category]
        return {
            "source_label": prof.source_label.value,
            "dataset_version": prof.dataset_version,
            "historical_cutoff": prof.historical_cutoff,
            "count": len(items[:limit]),
            "findings": [f.model_dump(mode="json") for f in items[:limit]],
        }

    def capabilities(self) -> IntelligenceCapabilityMatrix:
        """Report live runtime availability and supported/unsupported capabilities."""
        pg_ok = False
        try:
            pg_status = check_database_status(self.settings)
            pg_ok = bool(pg_status.connected)
        except Exception:
            pg_ok = False

        series_dir = self.corpus_engine.repository.paths.parquet_dir / "series"
        duck_ok = series_dir.is_dir() and any(series_dir.rglob("*.parquet"))
        feat_ok = self.ml_service.manager.manifest_path.is_file()

        ml_avail: dict[str, str] = {}
        for t_name in ("series", "map", "round", "economy"):
            task_lit = cast(Any, t_name)
            card, _, reason = resolve_stl_model_bundle(self.ml_service, task=task_lit)
            ml_avail[t_name] = card.model_id if card else f"unavailable ({reason})"

        return IntelligenceCapabilityMatrix(
            intelligence_version=INTELLIGENCE_CONFIG_VERSION,
            source_label=SourceLabel.GRID_STL_OFFICIAL if duck_ok else SourceLabel.SYNTHETIC,
            postgresql_connected=pg_ok,
            duckdb_parquet_ready=duck_ok,
            feature_store_ready=feat_ok,
            ml_models_available=ml_avail,
            supported_capabilities={
                "team_intelligence": "Unified team tactical, quality, specialist & anomaly view.",
                "opponent_scouting": "Comparative opponent scouting with H2H fallback & map prep.",
                "match_preparation": "14-section as-of brief with PRE_SERIES & PRE_MAP ML.",
                "player_threats": "Historical team-attributed player threat & Operator profiler.",
                "recommendations": "Deduplicated, priority-scored, evidence-linked actions.",
                "contradictions": "Inter-component conflict detection without forced consensus.",
                "scenarios": "Bounded historical and conditional scenario comparisons.",
                "unified_reports": "21-section Markdown/JSON/CSV coaching intelligence reports.",
            },
            partially_supported_capabilities={
                "economy_intelligence": "Freeze-time loadoutValue & money; no item buy logs.",
                "utility_cast_origin": "Caster activation origin & aim only, NOT landings.",
                "post_plant": "SPIKE_DEFUSE vs elimination splits; no retake-attempt labels.",
            },
            unsupported_capabilities={
                "IN_ROUND": "Blocked: lacks uniform live mid-round state snapshots.",
                "SITE_PREDICTION": "Blocked: STL feeds omit A/B/C bombsite labels.",
                "UTILITY_LANDING_PREDICTION": "Blocked: supplement tracks cast origin only.",
                "ROTATION_TRAJECTORIES": "Blocked: continuous full-round movement paths absent.",
                "MAP_VETO_PREFERENCES": "Blocked: map participation does not prove veto intent.",
            },
            limitations=(
                "Live GRID File Download remains 403 Forbidden; real data uses GRID_STL_OFFICIAL.",
                "PostgreSQL unavailable degrades cleanly to DuckDB/Parquet.",
            ),
        )
