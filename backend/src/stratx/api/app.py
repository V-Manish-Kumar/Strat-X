"""FastAPI routes composed from the local model registry and intelligence engine."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Annotated, Any, Generic, Literal, TypeVar

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import DataValidationError, StorageError, StratXError
from stratx.domain.models import Dataset, Side, SourceLabel
from stratx.intelligence.engine import IntelligenceEngine
from stratx.intelligence.models import (
    CoachingRecommendation,
    MapIntelligence,
    MapMatchupComparison,
    PlayerIntelligence,
    ScoutingReport,
    TacticalPattern,
    TeamIntelligence,
)
from stratx.intelligence.operator.engine import OperatorEngine, stl_verified_operator_metadata
from stratx.intelligence.specialized.models import OperatorReport, SpecialistObservations
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import (
    build_corpus_scouting_report,
    detect_corpus_patterns,
    detect_corpus_weaknesses,
)
from stratx.intelligence.tactical.models import (
    CorpusEconomyAnalysis,
    CorpusPlayerProfile,
    CorpusPostPlantAndPhaseAnalysis,
    CorpusScoutingReport,
    CorpusSpatialDensity,
    CorpusTeamComparison,
    CorpusTeamOverview,
    TacticalFilters,
)
from stratx.intelligence.unified.contracts import (
    IntelligenceCapabilityMatrix,
    IntelligenceRequestContext,
    MapPreparationItem,
    MatchPreparationBrief,
    OpponentScoutingProfile,
    PlayerThreatProfile,
    PredictiveOutlook,
    ScenarioComparisonResult,
    UnifiedScoutingReport,
    UnifiedTeamProfile,
)
from stratx.intelligence.unified.service import UnifiedIntelligenceService
from stratx.intelligence.utility.engine import StlCastOriginAnalysis, analyze_stl_casts
from stratx.ml.corpus_service import CorpusMLService
from stratx.ml.corpus_spatial_ml import (
    compute_operator_player_tendencies,
    detect_tactical_anomalies,
    run_spatial_cast_clustering,
)
from stratx.ml.prediction import predict_matchup
from stratx.ml.registry import ModelRegistry
from stratx.ml.schemas import (
    Digest,
    MatchPrediction,
    ModelCard,
    ModelMetadata,
    TrainingReport,
)
from stratx.ml.training import ModelTrainer
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.storage.analytical import AnalyticalQueryService, resolve_analytical_paths


class MatchPredictionRequest(BaseModel):
    """Outcome-free prediction request for a scheduled or historical target series."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: Digest
    model_id: Digest
    series_id: str = Field(min_length=1)


class StlMlPredictionRequest(BaseModel):
    """Phase 4.2 calibrated prediction request over STL Parquet feature contexts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=3, max_length=128)
    target_id: str = Field(min_length=1, max_length=128)


class UnifiedPrepareRequest(BaseModel):
    """Phase 4.3 bounded pre-match preparation request with strict cutoff enforcement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    own_team_id: str = Field(min_length=1, max_length=64)
    opponent_team_id: str = Field(min_length=1, max_length=64)
    cutoff: str | None = None
    season: int | None = Field(default=None, ge=2020, le=2035)
    map_ids: tuple[str, ...] = Field(default=(), max_length=12)
    last_series: int | None = Field(default=None, ge=1, le=200)
    quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE"
    model_selection: str = Field(default="auto", max_length=128)
    best_of: int = Field(default=3, ge=1, le=5)
    requested_capabilities: tuple[str, ...] = Field(default=(), max_length=10)


class UnifiedScenarioRequest(BaseModel):
    """Phase 4.3 bounded scenario comparison request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    own_team_id: str = Field(min_length=1, max_length=64)
    opponent_team_id: str | None = Field(default=None, max_length=64)
    scenario_type: str = Field(min_length=1, max_length=64)
    opponent_ids: tuple[str, ...] = Field(default=(), max_length=10)
    map_ids: tuple[str, ...] = Field(default=(), max_length=10)
    cutoff: str | None = None
    last_series: int | None = Field(default=None, ge=1, le=200)
    quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE"


class ModelTrainingRequest(BaseModel):
    """Bounded training request; GRID data is rejected until use rights are verified."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: Digest
    random_seed: int = Field(default=17, ge=0, le=4_294_967_295)
    test_fraction: float = Field(default=0.25, ge=0.1, le=0.5)
    validation_fraction: float = Field(default=0.2, ge=0.1, le=0.5)

    @model_validator(mode="after")
    def validate_fractions(self) -> ModelTrainingRequest:
        if self.test_fraction + self.validation_fraction >= 0.7:
            raise ValueError("validation and test fractions must leave at least 30% for training")
        return self


T = TypeVar("T")


class DatasetItems(BaseModel, Generic[T]):  # noqa: UP046
    """Keep source provenance explicit even when a result contains no items."""

    source_label: SourceLabel
    dataset_id: Digest
    items: tuple[T, ...]


def create_app(
    *,
    settings: Settings | None = None,
    dataset_store: DatasetStore | None = None,
    model_registry: ModelRegistry | None = None,
    require_legacy_auth: bool = False,
) -> FastAPI:
    """Build the unified STRAT-X API preserving all legacy loopback routes + Phase 9 v1."""
    from stratx.main import build_application

    active_settings = settings or load_settings()
    return build_application(
        settings=active_settings,
        dataset_store=dataset_store,
        model_registry=model_registry,
        enable_legacy_loopback_routes=True,
        require_legacy_auth=require_legacy_auth,
    )


def register_legacy_loopback_routes(
    target_app: FastAPI,
    *,
    settings: Settings,
    dataset_store: DatasetStore | None = None,
    model_registry: ModelRegistry | None = None,
    require_auth: bool = True,
) -> None:
    """Attach preserved Phases 4-4.3 loopback routes to an existing FastAPI application."""
    app: APIRouter | FastAPI
    if require_auth:
        from stratx.api.dependencies import require_permission

        app = APIRouter(dependencies=[Depends(require_permission("analytics:read"))])
    else:
        app = target_app
    active_settings = settings
    store = dataset_store or DatasetStore(active_settings.resolve_path("data/processed/analytics"))
    stl_store = (
        DatasetStore(active_settings.resolve_path(active_settings.stl_processed_dir))
        if dataset_store is None
        else None
    )
    registry = model_registry or ModelRegistry(active_settings.resolve_path("models/registry/v2"))
    engine = IntelligenceEngine()
    operator_engine = OperatorEngine()
    prefix = active_settings.api_prefix.rstrip("/")

    def load_dataset_or_404(dataset_id: str) -> Dataset:
        for candidate in (store, stl_store):
            if candidate is None:
                continue
            try:
                return candidate.load_dataset(dataset_id)
            except DataValidationError:
                continue
        raise HTTPException(status_code=404, detail="Dataset is unavailable or invalid.")

    def load_model_or_404(model_id: str) -> ModelCard:
        try:
            return registry.load(model_id)
        except DataValidationError as exc:
            raise HTTPException(status_code=404, detail="Model is unavailable or invalid.") from exc

    @app.get(f"{prefix}/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "scope": "local development; no raw data redistribution"}

    @app.get(f"{prefix}/datasets", tags=["system"])
    def list_datasets() -> dict[str, list[dict[str, Any]]]:
        items = list(store.list_datasets())
        if stl_store is not None:
            items.extend(stl_store.list_datasets())
        return {"datasets": items}

    @app.get(f"{prefix}/stl/status", tags=["stl"])
    def stl_status() -> dict[str, Any]:
        from stratx.ingestion.stl_dataset.catalog import StlCatalog

        dataset_dir = active_settings.resolve_path(active_settings.stl_data_dir)
        try:
            catalog = StlCatalog.from_directory(dataset_dir)
        except StratXError as exc:
            return {"available": False, "dataset_dir": str(dataset_dir), "reason": str(exc)}
        return asdict(catalog.status(include_compressed_size=False))

    @app.get(f"{prefix}/stl/capabilities", tags=["stl"])
    def stl_capabilities() -> dict[str, Any]:
        from stratx.ingestion.stl_dataset.cli import _CAPABILITIES

        return {"capabilities": list(_CAPABILITIES)}

    @app.get(f"{prefix}/teams/{{team_id}}/utility-casts", response_model=StlCastOriginAnalysis)
    def team_utility_casts(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
        map_id: str | None = None,
        ability_id: str | None = None,
        side: Side | None = None,
    ) -> StlCastOriginAnalysis:
        from stratx.ingestion.stl_dataset.ability_supplement import StlCastTelemetry

        dataset = load_dataset_or_404(dataset_id)
        if team_id not in {t.id for t in dataset.teams}:
            raise HTTPException(status_code=404, detail=f"unknown team id: {team_id}")
        telemetry_path = (
            active_settings.resolve_path(active_settings.stl_processed_dir)
            / "telemetry"
            / f"{dataset_id}.json"
        )
        if not telemetry_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="STL ability cast telemetry is unavailable for this dataset.",
            )
        raw = json.loads(telemetry_path.read_text(encoding="utf-8"))
        casts = [StlCastTelemetry.model_validate(item) for item in raw.get("casts", [])]
        return analyze_stl_casts(
            dataset,
            casts,
            dataset_id=dataset_id,
            team_id=team_id,
            map_id=map_id,
            ability_id=ability_id,
            side=side,
        )

    @app.get(f"{prefix}/teams/{{team_id}}/operator-profile", response_model=OperatorReport)
    def team_operator_profile(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
        player_id: str | None = None,
    ) -> OperatorReport:
        dataset = load_dataset_or_404(dataset_id)
        if team_id not in {t.id for t in dataset.teams}:
            raise HTTPException(status_code=404, detail=f"unknown team id: {team_id}")
        spec_path = (
            active_settings.resolve_path(active_settings.stl_processed_dir)
            / "specialist"
            / f"{dataset_id}.json"
        )
        if not spec_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="STL specialist weapon observations are unavailable for this dataset.",
            )
        observations = SpecialistObservations.model_validate_json(
            spec_path.read_text(encoding="utf-8")
        )
        try:
            return operator_engine.report(
                dataset,
                observations,
                dataset_id=dataset_id,
                metadata=stl_verified_operator_metadata(),
                player_id=player_id,
                team_id=team_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(f"{prefix}/predictions/match", response_model=MatchPrediction, tags=["prediction"])
    def match_prediction(request: MatchPredictionRequest) -> MatchPrediction:
        dataset = load_dataset_or_404(request.dataset_id)
        card = load_model_or_404(request.model_id)
        try:
            return predict_matchup(
                card,
                dataset,
                inference_dataset_id=request.dataset_id,
                series_id=request.series_id,
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post(f"{prefix}/models/train", response_model=TrainingReport, tags=["models"])
    def train_model(request: ModelTrainingRequest) -> TrainingReport:
        dataset = load_dataset_or_404(request.dataset_id)
        try:
            card, report = ModelTrainer(
                random_seed=request.random_seed,
                test_fraction=request.test_fraction,
                validation_fraction=request.validation_fraction,
            ).train(dataset, dataset_id=request.dataset_id)
            registry.save(card)
            return report
        except (DataValidationError, StratXError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/models", response_model=list[ModelMetadata], tags=["models"])
    def list_models() -> list[ModelMetadata]:
        return [_model_metadata(card) for card in registry.list_models()]

    @app.get(f"{prefix}/models/{{model_id}}", response_model=ModelMetadata, tags=["models"])
    def model_metadata(model_id: str) -> ModelMetadata:
        card = load_model_or_404(model_id)
        return _model_metadata(card)

    @app.get(
        f"{prefix}/models/{{model_id}}/evaluation",
        response_model=TrainingReport,
        tags=["models"],
    )
    def model_evaluation(model_id: str) -> TrainingReport:
        card = load_model_or_404(model_id)
        return TrainingReport(
            model_id=card.model_id,
            selected_model_kind=card.model_kind,
            source_label=card.source_label,
            training_dataset_id=card.training_dataset_id,
            candidate_evaluations=card.candidate_evaluations,
            selected_evaluation=card.evaluation,
            training_series_ids=card.training_series_ids,
            evaluation_series_ids=card.evaluation_series_ids,
            selection_training_series_ids=card.selection_training_series_ids,
            validation_series_ids=card.validation_series_ids,
            validation_evaluation=card.validation_evaluation,
            limitations=card.limitations,
        )

    @app.get(f"{prefix}/teams/{{team_id}}/intelligence", response_model=TeamIntelligence)
    def team_intelligence(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> TeamIntelligence:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return engine.team(dataset, team_id, dataset_id=dataset_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(f"{prefix}/players/{{player_id}}/intelligence", response_model=PlayerIntelligence)
    def player_intelligence(
        player_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> PlayerIntelligence:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return engine.player(dataset, player_id, dataset_id=dataset_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(f"{prefix}/maps/intelligence", response_model=DatasetItems[MapIntelligence])
    def map_intelligence(
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> DatasetItems[MapIntelligence]:
        dataset = load_dataset_or_404(dataset_id)
        return DatasetItems(
            source_label=dataset.source_label,
            dataset_id=dataset_id,
            items=engine.maps(dataset, dataset_id=dataset_id),
        )

    @app.get(
        f"{prefix}/maps/matchup",
        response_model=DatasetItems[MapMatchupComparison],
    )
    def map_matchup(
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
        team_a_id: str,
        team_b_id: str,
    ) -> DatasetItems[MapMatchupComparison]:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return DatasetItems(
                source_label=dataset.source_label,
                dataset_id=dataset_id,
                items=engine.map_matchups(dataset, team_a_id, team_b_id, dataset_id=dataset_id),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(f"{prefix}/teams/{{team_id}}/patterns", response_model=DatasetItems[TacticalPattern])
    def tactical_patterns(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> DatasetItems[TacticalPattern]:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return DatasetItems(
                source_label=dataset.source_label,
                dataset_id=dataset_id,
                items=engine.patterns(dataset, team_id, dataset_id=dataset_id),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(f"{prefix}/teams/{{team_id}}/scouting", response_model=ScoutingReport)
    def scouting_report(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> ScoutingReport:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return engine.scouting_report(dataset, team_id, dataset_id=dataset_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/teams/{{team_id}}/recommendations",
        response_model=DatasetItems[CoachingRecommendation],
    )
    def recommendations(
        team_id: str,
        dataset_id: Annotated[str, Query(min_length=64, max_length=64)],
    ) -> DatasetItems[CoachingRecommendation]:
        dataset = load_dataset_or_404(dataset_id)
        try:
            return DatasetItems(
                source_label=dataset.source_label,
                dataset_id=dataset_id,
                items=engine.recommendations(dataset, team_id, dataset_id=dataset_id),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/corpus/summary")
    def stl_corpus_summary() -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        return queries.corpus_summary()

    @app.get(f"{prefix}/stl/corpus/quality")
    def stl_corpus_quality(series_id: str | None = None) -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        try:
            return queries.quality_summary(series_id=series_id)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/corpus/teams")
    def stl_corpus_teams(
        team_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 25,
    ) -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        try:
            items = queries.team_performance(team_id=team_id, limit=limit)
            return {"source_label": SourceLabel.GRID_STL_OFFICIAL.value, "items": items}
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/corpus/maps")
    def stl_corpus_maps(
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        return {
            "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
            "items": queries.map_tendencies(limit=limit),
        }

    @app.get(f"{prefix}/stl/corpus/utility")
    def stl_corpus_utility(
        team_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        try:
            items = queries.utility_cast_summary(team_id=team_id, limit=limit)
            return {
                "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
                "cast_origin_only": True,
                "items": items,
            }
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/corpus/operator")
    def stl_corpus_operator(
        team_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        paths = resolve_analytical_paths(active_settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=active_settings.stl_analytics_memory_limit_mb,
            threads=active_settings.stl_processing_workers,
        )
        queries.ensure_views()
        try:
            items = queries.operator_summary(team_id=team_id, limit=limit)
            return {"source_label": SourceLabel.GRID_STL_OFFICIAL.value, "items": items}
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/features/inventory")
    def stl_features_inventory() -> dict[str, Any]:
        manager = FeatureStoreManager(active_settings)
        return manager.inventory()

    corpus_engine = CorpusTacticalEngine(active_settings)

    def _corpus_engine() -> CorpusTacticalEngine:
        return corpus_engine

    def _build_api_filters(
        *,
        team_id: str | None = None,
        opponent_id: str | None = None,
        map_id: str | None = None,
        season: int | None = None,
        patch: str | None = None,
        last_series: int | None = None,
        side: Side | None = None,
        round_type: Literal["ALL", "PISTOL", "REGULATION", "OVERTIME"] = "ALL",
        economy_category: Literal["PISTOL", "ECO", "FORCE_HALF", "FULL_BUY"] | None = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
    ) -> TacticalFilters:
        return TacticalFilters(
            team_id=team_id,
            opponent_id=opponent_id,
            map_id=map_id,
            season=season,
            patch=patch,
            last_series=last_series,
            side=side,
            round_type=round_type,
            economy_category=economy_category,
            quality_mode=quality_mode,
        )

    @app.get(f"{prefix}/stl/scout/capabilities", tags=["tactical-stl"])
    def stl_scout_capabilities() -> dict[str, Any]:
        from stratx.intelligence.tactical.cli import _ALWAYS_UNSUPPORTED
        from stratx.preprocessing.cli import _VERIFIED_CAPABILITY_MATRIX

        return {
            "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
            "capabilities": dict(_VERIFIED_CAPABILITY_MATRIX),
            "blocked_actions": dict(_ALWAYS_UNSUPPORTED),
        }

    @app.get(
        f"{prefix}/stl/scout/teams/{{team_id}}",
        response_model=CorpusTeamOverview,
        tags=["tactical-stl"],
    )
    def stl_scout_team(
        team_id: str,
        opponent_id: str | None = None,
        map_id: str | None = None,
        season: Annotated[int | None, Query(ge=2020, le=2035)] = None,
        patch: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        side: Side | None = None,
        round_type: Literal["ALL", "PISTOL", "REGULATION", "OVERTIME"] = "ALL",
        economy_category: Literal["PISTOL", "ECO", "FORCE_HALF", "FULL_BUY"] | None = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
    ) -> CorpusTeamOverview:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(
                team_id=team_id,
                opponent_id=opponent_id,
                map_id=map_id,
                season=season,
                patch=patch,
                last_series=last_series,
                side=side,
                round_type=round_type,
                economy_category=economy_category,
                quality_mode=quality_mode,
            )
            return eng.team_profile(flt)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/players/{{player_id}}",
        response_model=CorpusPlayerProfile,
        tags=["tactical-stl"],
    )
    def stl_scout_player(
        player_id: str,
        team_id: str | None = None,
        map_id: str | None = None,
        season: Annotated[int | None, Query(ge=2020, le=2035)] = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
    ) -> CorpusPlayerProfile:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(
                team_id=team_id, map_id=map_id, season=season, last_series=last_series
            )
            return eng.player_profile(player_id, filters=flt)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/compare",
        response_model=CorpusTeamComparison,
        tags=["tactical-stl"],
    )
    def stl_scout_compare(
        team_a: str,
        team_b: str,
        map_id: str | None = None,
        season: Annotated[int | None, Query(ge=2020, le=2035)] = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
    ) -> CorpusTeamComparison:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(map_id=map_id, season=season, last_series=last_series)
            return eng.compare_teams(team_a, team_b, filters=flt)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/teams/{{team_id}}/economy",
        response_model=CorpusEconomyAnalysis,
        tags=["tactical-stl"],
    )
    def stl_scout_economy(
        team_id: str,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
    ) -> CorpusEconomyAnalysis:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id, last_series=last_series)
            return eng.economy_analysis(flt)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/teams/{{team_id}}/post-plant",
        response_model=CorpusPostPlantAndPhaseAnalysis,
        tags=["tactical-stl"],
    )
    def stl_scout_post_plant(
        team_id: str,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
    ) -> CorpusPostPlantAndPhaseAnalysis:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id, last_series=last_series)
            return eng.post_plant_and_phase_analysis(flt)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(f"{prefix}/stl/scout/teams/{{team_id}}/patterns", tags=["tactical-stl"])
    def stl_scout_patterns(
        team_id: str,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 20,
    ) -> dict[str, Any]:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id, last_series=last_series)
            items = detect_corpus_patterns(eng, flt)[:limit]
            return {
                "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
                "count": len(items),
                "patterns": [item.model_dump(mode="json") for item in items],
            }
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(f"{prefix}/stl/scout/teams/{{team_id}}/weaknesses", tags=["tactical-stl"])
    def stl_scout_weaknesses(
        team_id: str,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 25,
    ) -> dict[str, Any]:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id, last_series=last_series)
            items = detect_corpus_weaknesses(eng, flt)[:limit]
            return {
                "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
                "count": len(items),
                "weaknesses": [item.model_dump(mode="json") for item in items],
            }
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/spatial-density",
        response_model=CorpusSpatialDensity,
        tags=["tactical-stl"],
    )
    def stl_scout_spatial_density(
        map_id: str,
        team_id: str | None = None,
        layer: Literal["cast_origin", "weapon_possession"] = "cast_origin",
        grid_size: Annotated[int, Query(ge=4, le=64)] = 16,
        exclude_1hz: bool = False,
    ) -> CorpusSpatialDensity:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id)
            return eng.spatial_density(
                flt, layer=layer, grid_size=grid_size, exclude_1hz=exclude_1hz
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    @app.get(
        f"{prefix}/stl/scout/teams/{{team_id}}/report",
        response_model=CorpusScoutingReport,
        tags=["tactical-stl"],
    )
    def stl_scout_report(
        team_id: str,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
    ) -> CorpusScoutingReport:
        eng = _corpus_engine()
        try:
            flt = _build_api_filters(team_id=team_id, map_id=map_id, last_series=last_series)
            # Never generate or expose local filesystem chart paths over HTTP.
            return build_corpus_scouting_report(eng, flt, include_charts=False)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            eng.close()

    def _ml_service() -> CorpusMLService:
        return CorpusMLService(active_settings)

    @app.get(f"{prefix}/stl/ml/capabilities", tags=["ml-stl"])
    def stl_ml_capabilities() -> dict[str, Any]:
        return _ml_service().capabilities()

    @app.get(f"{prefix}/stl/ml/models", tags=["ml-stl"])
    def stl_ml_models() -> dict[str, Any]:
        svc = _ml_service()
        return {
            "count": len(svc.registry.list_cards()),
            "models": [c.model_dump(mode="json") for c in svc.registry.list_cards()],
        }

    @app.get(f"{prefix}/stl/ml/models/{{model_id}}", tags=["ml-stl"])
    def stl_ml_model_detail(model_id: str) -> dict[str, Any]:
        try:
            return _ml_service().registry.load_card(model_id).model_dump(mode="json")
        except DataValidationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(f"{prefix}/stl/ml/predict", tags=["ml-stl"])
    def stl_ml_predict(request: StlMlPredictionRequest) -> dict[str, Any]:
        try:
            return _ml_service().predict_from_store(
                model_id=request.model_id,
                target_id=request.target_id,
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/ml/models/{{model_id}}/explain", tags=["ml-stl"])
    def stl_ml_explain(model_id: str, target_id: str | None = None) -> dict[str, Any]:
        try:
            return _ml_service().explain_model_or_target(model_id=model_id, target_id=target_id)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/ml/spatial-clusters", tags=["ml-stl"])
    def stl_ml_spatial_clusters(
        map_id: str,
        side: Side | None = None,
        team_id: str | None = None,
        agent_id: str | None = None,
        max_points: Annotated[int, Query(ge=100, le=12000)] = 6000,
    ) -> dict[str, Any]:
        try:
            svc = _ml_service()
            return run_spatial_cast_clustering(
                svc.paths,
                map_id=map_id,
                side=side.value if side is not None else None,
                team_id=team_id,
                agent_id=agent_id,
                max_points=max_points,
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/ml/operator-tendencies", tags=["ml-stl"])
    def stl_ml_operator_tendencies(
        limit: Annotated[int, Query(ge=1, le=50)] = 15,
    ) -> dict[str, Any]:
        return compute_operator_player_tendencies(_ml_service().paths, limit=limit)

    @app.get(f"{prefix}/stl/ml/anomalies", tags=["ml-stl"])
    def stl_ml_anomalies(top_k: Annotated[int, Query(ge=1, le=30)] = 12) -> dict[str, Any]:
        try:
            return detect_tactical_anomalies(_ml_service().paths, top_k=top_k)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    unified_intel = UnifiedIntelligenceService(active_settings, dataset_store=store)

    def _parse_cutoff(raw: str | None) -> Any:
        if raw is None:
            return None
        from datetime import UTC, datetime

        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid ISO cutoff: {raw}") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    def _build_intel_ctx(
        *,
        own_team_id: str | None = None,
        opponent_team_id: str | None = None,
        cutoff: str | None = None,
        map_id: str | None = None,
        season: int | None = None,
        last_series: int | None = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
        model_selection: str = "auto",
        best_of: int = 3,
        requested_capabilities: tuple[str, ...] = (),
    ) -> IntelligenceRequestContext:
        try:
            return IntelligenceRequestContext(
                own_team_id=own_team_id,
                opponent_team_id=opponent_team_id,
                prediction_timestamp=_parse_cutoff(cutoff),
                source="stl",
                season=season,
                map_ids=(map_id,) if map_id else (),
                last_series=last_series,
                quality_mode=quality_mode,
                model_selection=model_selection,
                best_of=best_of,
                requested_capabilities=requested_capabilities,
            )
        except (DataValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/capabilities",
        response_model=IntelligenceCapabilityMatrix,
        tags=["intelligence-stl"],
    )
    def stl_intel_capabilities() -> IntelligenceCapabilityMatrix:
        return unified_intel.capabilities()

    @app.get(
        f"{prefix}/stl/intelligence/teams/{{team_id}}",
        response_model=UnifiedTeamProfile,
        tags=["intelligence-stl"],
    )
    def stl_intel_team(
        team_id: str,
        cutoff: str | None = None,
        map_id: str | None = None,
        season: Annotated[int | None, Query(ge=2020, le=2035)] = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
        model_selection: str = "auto",
    ) -> UnifiedTeamProfile:
        ctx = _build_intel_ctx(
            own_team_id=team_id,
            cutoff=cutoff,
            map_id=map_id,
            season=season,
            last_series=last_series,
            quality_mode=quality_mode,
            model_selection=model_selection,
        )
        try:
            return unified_intel.team_intelligence(ctx)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/opponent",
        response_model=OpponentScoutingProfile,
        tags=["intelligence-stl"],
    )
    def stl_intel_opponent(
        own_team_id: str,
        opponent_team_id: str,
        cutoff: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
    ) -> OpponentScoutingProfile:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
            last_series=last_series,
            quality_mode=quality_mode,
        )
        try:
            return unified_intel.opponent_scouting(ctx)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(
        f"{prefix}/stl/intelligence/prepare",
        response_model=MatchPreparationBrief,
        tags=["intelligence-stl"],
    )
    def stl_intel_prepare(request: UnifiedPrepareRequest) -> MatchPreparationBrief:
        try:
            ctx = IntelligenceRequestContext(
                own_team_id=request.own_team_id,
                opponent_team_id=request.opponent_team_id,
                prediction_timestamp=_parse_cutoff(request.cutoff),
                source="stl",
                season=request.season,
                map_ids=request.map_ids,
                last_series=request.last_series,
                quality_mode=request.quality_mode,
                model_selection=request.model_selection,
                best_of=request.best_of,
                requested_capabilities=request.requested_capabilities,
            )
            return unified_intel.match_preparation(ctx)
        except (DataValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/maps",
        response_model=tuple[MapPreparationItem, ...],
        tags=["intelligence-stl"],
    )
    def stl_intel_maps(
        own_team_id: str,
        opponent_team_id: str | None = None,
        cutoff: str | None = None,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
    ) -> tuple[MapPreparationItem, ...]:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
            map_id=map_id,
            last_series=last_series,
            quality_mode=quality_mode,
        )
        try:
            return unified_intel.map_preparation(ctx)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/players",
        response_model=tuple[PlayerThreatProfile, ...],
        tags=["intelligence-stl"],
    )
    def stl_intel_players(
        team_id: str,
        cutoff: str | None = None,
        map_id: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        limit: Annotated[int, Query(ge=1, le=20)] = 6,
    ) -> tuple[PlayerThreatProfile, ...]:
        ctx = _build_intel_ctx(
            opponent_team_id=team_id,
            cutoff=cutoff,
            map_id=map_id,
            last_series=last_series,
        )
        try:
            return unified_intel.player_threats(ctx)[:limit]
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/intelligence/recommendations", tags=["intelligence-stl"])
    def stl_intel_recommendations(
        own_team_id: str,
        opponent_team_id: str | None = None,
        cutoff: str | None = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
        limit: Annotated[int, Query(ge=1, le=50)] = 15,
        offset: Annotated[int, Query(ge=0, le=200)] = 0,
    ) -> dict[str, Any]:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
            quality_mode=quality_mode,
        )
        try:
            recs = unified_intel.recommendations(ctx)
            page = recs[offset : offset + limit]
            return {
                "total": len(recs),
                "limit": limit,
                "offset": offset,
                "items": [r.model_dump(mode="json") for r in page],
            }
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(
        f"{prefix}/stl/intelligence/compare",
        response_model=ScenarioComparisonResult,
        tags=["intelligence-stl"],
    )
    def stl_intel_compare(request: UnifiedScenarioRequest) -> ScenarioComparisonResult:
        try:
            ctx = IntelligenceRequestContext(
                own_team_id=request.own_team_id,
                opponent_team_id=request.opponent_team_id,
                prediction_timestamp=_parse_cutoff(request.cutoff),
                source="stl",
                last_series=request.last_series,
                quality_mode=request.quality_mode,
            )
            return unified_intel.scenario_comparison(
                ctx,
                scenario_type=request.scenario_type,
                opponent_ids=request.opponent_ids,
                map_ids=request.map_ids,
            )
        except (DataValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/predictions/explain",
        response_model=PredictiveOutlook,
        tags=["intelligence-stl"],
    )
    def stl_intel_predict_explain(
        own_team_id: str,
        opponent_team_id: str,
        cutoff: str | None = None,
        model_selection: str = "auto",
    ) -> PredictiveOutlook:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
            model_selection=model_selection,
        )
        try:
            return unified_intel.match_preparation(ctx).series_prediction
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(f"{prefix}/stl/intelligence/evidence", tags=["intelligence-stl"])
    def stl_intel_evidence(
        own_team_id: str,
        opponent_team_id: str | None = None,
        finding_id: str | None = None,
        category: str | None = None,
        cutoff: str | None = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 25,
    ) -> dict[str, Any]:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
        )
        try:
            return unified_intel.inspect_evidence(
                ctx, finding_id=finding_id, category=category, limit=limit
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        f"{prefix}/stl/intelligence/report",
        response_model=UnifiedScoutingReport,
        tags=["intelligence-stl"],
    )
    def stl_intel_report(
        own_team_id: str,
        opponent_team_id: str | None = None,
        cutoff: str | None = None,
        last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
        quality_mode: Literal["ELIGIBLE", "PASS_ONLY"] = "ELIGIBLE",
        model_selection: str = "auto",
    ) -> UnifiedScoutingReport:
        ctx = _build_intel_ctx(
            own_team_id=own_team_id,
            opponent_team_id=opponent_team_id,
            cutoff=cutoff,
            last_series=last_series,
            quality_mode=quality_mode,
            model_selection=model_selection,
        )
        try:
            return unified_intel.unified_report(ctx, save_local=False, include_saved_paths=False)
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    if isinstance(app, APIRouter):
        target_app.include_router(app)


app = create_app()


def _model_metadata(card: ModelCard) -> ModelMetadata:
    return ModelMetadata(
        model_id=card.model_id,
        model_version=card.model_version,
        lifecycle_stage=card.lifecycle_stage,
        model_kind=card.model_kind,
        source_label=card.source_label,
        training_dataset_id=card.training_dataset_id,
        feature_names=card.feature_names,
        trained_at=card.trained_at,
        model_data_cutoff=card.model_data_cutoff,
        evaluation=card.evaluation,
        candidate_evaluations=card.candidate_evaluations,
        validation_evaluation=card.validation_evaluation,
        selection_training_series_ids=card.selection_training_series_ids,
        validation_series_ids=card.validation_series_ids,
        evaluation_series_ids=card.evaluation_series_ids,
        global_feature_importance=card.global_feature_importance,
        artifact_sha256=card.artifact_sha256,
        limitations=card.limitations,
    )
