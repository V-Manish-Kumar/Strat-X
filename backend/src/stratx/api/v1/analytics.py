"""Tasks 16-19 & 36: Tactical scouting, Utility intelligence, Operator profiler & spatial."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from stratx.api.dependencies import AnalyticsReadDep, ContainerDep, HeavyRateLimitDep
from stratx.api.schemas_v1 import OperatorCompareRequest, TacticalCompareRequest
from stratx.core.exceptions import DataValidationError
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.specialized.interactions import CorpusInteractionEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import (
    build_corpus_scouting_report,
    detect_corpus_patterns,
    detect_corpus_weaknesses,
)
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.repositories.discovery import ensure_spatial_grid_contract, parse_filter_context

router = APIRouter(tags=["analytics-and-intelligence"])


def _run_tactical(
    container: ContainerDep,
    namespace: str,
    params: dict[str, Any],
    fn: Callable[[CorpusTacticalEngine], dict[str, Any]],
) -> dict[str, Any]:
    def _compute() -> dict[str, Any]:
        eng = CorpusTacticalEngine(container.settings)
        try:
            return fn(eng)
        finally:
            eng.close()

    return container.cached_dataset_value(namespace, params=params, compute_fn=_compute)


@router.get("/tactical/teams/{team_id}/overview")
def tactical_overview(
    team_id: str,
    _rl: HeavyRateLimitDep,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    patch: str | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    _ = (_rl, principal)
    tf = parse_filter_context(
        team_id=team_id, map_id=map_id, side=side, patch=patch, last_series=last_series
    )
    return _run_tactical(
        container,
        "tactical_overview",
        {
            "team_id": team_id,
            "map_id": map_id,
            "side": side,
            "patch": patch,
            "last_series": last_series,
        },
        lambda eng: build_corpus_scouting_report(
            eng, tf, include_charts=False, include_predictions=False
        ).model_dump(mode="json"),
    )


@router.get("/tactical/teams/{team_id}/attack")
def tactical_attack(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    patch: str | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(
        team_id=team_id, map_id=map_id, side="ATTACK", patch=patch, last_series=last_series
    )
    return _run_tactical(
        container,
        "tactical_side",
        {
            "team_id": team_id,
            "map_id": map_id,
            "side": "ATTACK",
            "patch": patch,
            "last_series": last_series,
        },
        lambda eng: {
            "team_id": team_id,
            "side": "ATTACK",
            "overview": eng.team_profile(tf).model_dump(mode="json"),
            "post_plant": eng.post_plant_and_phase_analysis(tf).model_dump(mode="json"),
        },
    )


@router.get("/tactical/teams/{team_id}/defence")
def tactical_defence(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    patch: str | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(
        team_id=team_id, map_id=map_id, side="DEFENCE", patch=patch, last_series=last_series
    )
    return _run_tactical(
        container,
        "tactical_side",
        {
            "team_id": team_id,
            "map_id": map_id,
            "side": "DEFENCE",
            "patch": patch,
            "last_series": last_series,
        },
        lambda eng: {
            "team_id": team_id,
            "side": "DEFENCE",
            "overview": eng.team_profile(tf).model_dump(mode="json"),
            "post_plant": eng.post_plant_and_phase_analysis(tf).model_dump(mode="json"),
        },
    )


@router.get("/tactical/teams/{team_id}/site-preferences")
def tactical_site_preferences(team_id: str, principal: AnalyticsReadDep) -> dict[str, Any]:
    _ = principal
    raise DataValidationError(
        f"UNSUPPORTED_CAPABILITY: A/B/C site preference analysis for team `{team_id}` "
        "is unavailable; official GRID_STL_OFFICIAL feeds omit bombsite identifiers (0 rows)."
    )


@router.get("/tactical/teams/{team_id}/rotations")
def tactical_rotations(team_id: str, principal: AnalyticsReadDep) -> dict[str, Any]:
    _ = principal
    raise DataValidationError(
        f"UNSUPPORTED_CAPABILITY: Continuous rotation path analysis for team `{team_id}` "
        "is unavailable; GRID_STL_OFFICIAL omits continuous mid-round trajectories."
    )


@router.get("/tactical/teams/{team_id}/retakes")
def tactical_retakes(team_id: str, principal: AnalyticsReadDep) -> dict[str, Any]:
    _ = principal
    raise DataValidationError(
        f"UNSUPPORTED_CAPABILITY: Retake intent inference for team `{team_id}` is unavailable; "
        "use `/tactical/teams/{team_id}/post-plant` for verified defuse vs elimination splits."
    )


@router.get("/tactical/teams/{team_id}/opening-engagements")
def tactical_opening_engagements(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)

    def _compute(eng: CorpusTacticalEngine) -> dict[str, Any]:
        ov = eng.team_profile(tf).model_dump(mode="json")
        return {
            "team_id": team_id,
            "team_name": ov["team_name"],
            "metrics": [
                m
                for m in ov["metrics"]
                if m["name"]
                in {
                    "opening_duel_win_rate",
                    "first_kill_round_conversion",
                    "round_recovery_after_first_death",
                    "traded_death_rate",
                }
            ],
            "limitations": ov["limitations"],
        }

    return _run_tactical(
        container,
        "tactical_opening_engagements",
        {"team_id": team_id, "map_id": map_id, "side": side},
        _compute,
    )


@router.get("/tactical/teams/{team_id}/round-pacing")
def tactical_round_pacing(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return _run_tactical(
        container,
        "tactical_round_pacing",
        {"team_id": team_id, "map_id": map_id, "side": side},
        lambda eng: {
            "team_id": team_id,
            "phase_and_pacing": eng.post_plant_and_phase_analysis(tf).model_dump(mode="json"),
            "patterns": [p.model_dump(mode="json") for p in detect_corpus_patterns(eng, tf)],
            "weaknesses": [w.model_dump(mode="json") for w in detect_corpus_weaknesses(eng, tf)],
        },
    )


@router.get("/tactical/teams/{team_id}/economy")
def tactical_economy(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return _run_tactical(
        container,
        "tactical_economy",
        {"team_id": team_id, "map_id": map_id, "side": side},
        lambda eng: eng.economy_analysis(tf).model_dump(mode="json"),
    )


@router.get("/tactical/teams/{team_id}/post-plant")
def tactical_post_plant(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return _run_tactical(
        container,
        "tactical_post_plant",
        {"team_id": team_id, "map_id": map_id, "side": side},
        lambda eng: eng.post_plant_and_phase_analysis(tf).model_dump(mode="json"),
    )


@router.post("/tactical/compare")
def tactical_compare(
    body: TacticalCompareRequest,
    principal: AnalyticsReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(map_id=body.map_id, side=body.side, last_series=body.last_series)
    return _run_tactical(
        container,
        "tactical_compare",
        {
            "team_a_id": body.team_a_id,
            "team_b_id": body.team_b_id,
            "map_id": body.map_id,
            "side": body.side,
            "last_series": body.last_series,
        },
        lambda eng: eng.compare_teams(body.team_a_id, body.team_b_id, filters=tf).model_dump(
            mode="json"
        ),
    )


@router.get("/utility/teams/{team_id}/overview")
@router.get("/utility/teams/{team_id}/usage")
@router.get("/utility/teams/{team_id}/timing")
@router.get("/utility/teams/{team_id}/outcomes")
def utility_team_report(
    team_id: str,
    _rl: HeavyRateLimitDep,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    agent_id: str | None = None,
    ability_id: str | None = None,
) -> dict[str, Any]:
    _ = (_rl, principal)
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    if agent_id:
        tf = tf.model_copy(update={"agent_ids": (agent_id,)})
    rep = container.cached_dataset_value(
        "utility_team_report",
        params={"team_id": team_id, "map_id": map_id, "side": side, "agent_id": agent_id},
        compute_fn=lambda: (
            CorpusUtilityEngine(container.settings)
            .build_report(tf, generate_charts=False)
            .model_dump(mode="json")
        ),
    )
    if ability_id:
        return {**rep, "ability_filter": ability_id}
    return rep


@router.get("/utility/teams/{team_id}/sequences")
@router.get("/utility/teams/{team_id}/coordination")
def utility_sequences(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    window_seconds: Annotated[float, Query(ge=1.0, le=30.0)] = 8.0,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)

    def _compute() -> dict[str, Any]:
        seqs = CorpusUtilityEngine(container.settings).sequences_and_coordination(
            tf, window_seconds=window_seconds
        )
        seq_items = [s.model_dump(mode="json") for s in seqs[:25]]
        coord_items = [
            s.model_dump(mode="json")
            for s in seqs[:25]
            if s.median_gap_seconds is not None and s.median_gap_seconds <= window_seconds
        ]
        return {
            "team_id": team_id,
            "window_seconds": window_seconds,
            "observation_category": "TEMPORAL_CAST_SEQUENCE",
            "sequences": seq_items,
            "coordination_candidates": coord_items,
            "limitations": [
                "Sequential casts are temporal co-occurrences, not proven coordinated executes."
            ],
        }

    return container.cached_dataset_value(
        "utility_sequences",
        params={
            "team_id": team_id,
            "map_id": map_id,
            "side": side,
            "window_seconds": window_seconds,
        },
        compute_fn=_compute,
    )


@router.get("/utility/players/{player_id}")
def utility_player(
    player_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(player_id=player_id, map_id=map_id, side=side)
    return container.cached_dataset_value(
        "utility_player",
        params={"player_id": player_id, "map_id": map_id, "side": side},
        compute_fn=lambda: (
            CorpusUtilityEngine(container.settings)
            .build_report(tf, generate_charts=False)
            .model_dump(mode="json")
        ),
    )


@router.get("/utility/placements")
def utility_placements(
    map_id: Annotated[str, Query(min_length=2, max_length=64)],
    principal: AnalyticsReadDep,
    container: ContainerDep,
    team_id: str | None = None,
    ability_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    observation_category: Literal["ACTIVATION_ORIGIN", "LANDING", "EFFECT"] = "ACTIVATION_ORIGIN",
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> dict[str, Any]:
    _ = principal
    if observation_category in {"LANDING", "EFFECT"}:
        raise DataValidationError(
            f"UNSUPPORTED_CAPABILITY: Utility `{observation_category}` coordinates are absent in "
            "GRID_STL_OFFICIAL feeds; request `observation_category=ACTIVATION_ORIGIN` instead."
        )
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return container.cached_dataset_value(
        "utility_placements",
        params={
            "map_id": map_id,
            "team_id": team_id,
            "ability_id": ability_id,
            "side": side,
            "limit": limit,
        },
        compute_fn=lambda: (
            CorpusUtilityEngine(container.settings)
            .reference_library(tf, ability_id=ability_id, limit=limit)
            .model_dump(mode="json")
        ),
    )


@router.get("/utility/heatmap")
def utility_heatmap(
    map_id: Annotated[str, Query(min_length=2, max_length=64)],
    principal: AnalyticsReadDep,
    container: ContainerDep,
    team_id: str | None = None,
    cell_size_cm: Annotated[float, Query(ge=100.0, le=2000.0)] = 500.0,
    layer: Literal["cast_origin", "landing", "effect"] = "cast_origin",
) -> dict[str, Any]:
    _ = principal
    if layer != "cast_origin":
        raise DataValidationError(
            f"UNSUPPORTED_CAPABILITY: `{layer}` spatial layer is unavailable in STL feeds; "
            "only `cast_origin` (`ACTIVATION_ORIGIN`) observations exist."
        )
    return container.cached_dataset_value(
        "utility_heatmap",
        params={"map_id": map_id, "team_id": team_id, "cell_size_cm": cell_size_cm, "layer": layer},
        compute_fn=lambda: ensure_spatial_grid_contract(
            container.settings,
            map_id=map_id,
            team_id=team_id,
            layer="cast_origin",
            cell_size_cm=cell_size_cm,
        ),
    )


@router.get("/operator/teams/{team_id}/overview")
def operator_team_overview(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return container.cached_dataset_value(
        "operator_team_overview",
        params={"team_id": team_id, "map_id": map_id, "side": side},
        compute_fn=lambda: (
            CorpusOperatorEngine(container.settings)
            .build_report(tf, generate_charts=False)
            .model_dump(mode="json")
        ),
    )


@router.get("/operator/players/{player_id}/profile")
@router.get("/operator/players/{player_id}/engagements")
@router.get("/operator/players/{player_id}/positions")
@router.get("/operator/players/{player_id}/economy")
@router.get("/operator/players/{player_id}/opening-kills")
def operator_player_profile(
    player_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(player_id=player_id, map_id=map_id, side=side)

    def _compute() -> dict[str, Any]:
        eng = CorpusOperatorEngine(container.settings)
        prof = eng.profile(tf).model_dump(mode="json")
        pats, vulns = eng.patterns_and_vulnerabilities(tf)
        shifts = eng.repositioning(tf).model_dump(mode="json")
        return {
            "player_id": player_id,
            "observation_categories_present": [
                "POSSESSION_FREEZE_TIME",
                "KILL_ASSOCIATED",
                "DAMAGE_ASSOCIATED",
            ],
            "observation_categories_absent": ["PURCHASE", "EQUIP", "FIRING", "KILL_COORDINATES"],
            "profile": prof,
            "patterns": [p.model_dump(mode="json") for p in pats],
            "vulnerabilities": [v.model_dump(mode="json") for v in vulns],
            "freeze_end_setup_shifts": shifts,
        }

    return container.cached_dataset_value(
        "operator_player_profile",
        params={"player_id": player_id, "map_id": map_id, "side": side},
        compute_fn=_compute,
    )


@router.get("/operator/heatmap")
def operator_heatmap(
    map_id: Annotated[str, Query(min_length=2, max_length=64)],
    principal: AnalyticsReadDep,
    container: ContainerDep,
    team_id: str | None = None,
    cell_size_cm: Annotated[float, Query(ge=100.0, le=2000.0)] = 500.0,
    layer: Literal["weapon_possession", "firing", "kill"] = "weapon_possession",
) -> dict[str, Any]:
    _ = principal
    if layer != "weapon_possession":
        raise DataValidationError(
            f"UNSUPPORTED_CAPABILITY: Operator `{layer}` coordinates are absent in STL (0 rows); "
            "only freeze-time `weapon_possession` positions are available."
        )
    return container.cached_dataset_value(
        "operator_heatmap",
        params={"map_id": map_id, "team_id": team_id, "cell_size_cm": cell_size_cm, "layer": layer},
        compute_fn=lambda: ensure_spatial_grid_contract(
            container.settings,
            map_id=map_id,
            team_id=team_id,
            layer="weapon_possession",
            cell_size_cm=cell_size_cm,
        ),
    )


@router.get("/operator/utility-interactions")
def operator_utility_interactions(
    principal: AnalyticsReadDep,
    container: ContainerDep,
    team_id: str | None = None,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(team_id=team_id, map_id=map_id, side=side)
    return container.cached_dataset_value(
        "operator_utility_interactions",
        params={"team_id": team_id, "map_id": map_id, "side": side},
        compute_fn=lambda: (
            CorpusInteractionEngine(container.settings).analyze(tf).model_dump(mode="json")
        ),
    )


@router.post("/operator/compare")
def operator_compare(
    body: OperatorCompareRequest,
    principal: AnalyticsReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(map_id=body.map_id, side=body.side)
    return container.cached_dataset_value(
        "operator_compare",
        params={
            "player_a_id": body.player_a_id,
            "player_b_id": body.player_b_id,
            "map_id": body.map_id,
            "side": body.side,
        },
        compute_fn=lambda: (
            CorpusOperatorEngine(container.settings)
            .compare_players(body.player_a_id, body.player_b_id, base_filters=tf)
            .model_dump(mode="json")
        ),
    )
