"""Tasks 11-15, 20 & 33-35: Discovery, match/round replay, metadata, search & dashboard."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from stratx.api.dependencies import (
    AnalyticsReadDep,
    ContainerDep,
    DashboardReadDep,
    DiscoveryReadDep,
    SearchRateLimitDep,
)
from stratx.api.schemas_v1 import PaginatedResponse
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.repositories.discovery import parse_filter_context

router = APIRouter(tags=["discovery-and-metadata"])

_STL_SCOPE_LIMITATIONS = [
    "Local corpus reflects verified GRID_STL_OFFICIAL starter matches (817 valid series), "
    "not every pro VALORANT tournament."
]


@router.get("/tournaments", response_model=PaginatedResponse)
def list_tournaments(
    principal: DiscoveryReadDep,
    container: ContainerDep,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort_by: Literal["series_count", "first_scheduled", "tournament_name"] = "series_count",
    sort_order: Literal["asc", "desc"] = "desc",
) -> PaginatedResponse:
    _ = principal
    items, total = container.discovery.list_tournaments(
        q=q, limit=limit, offset=offset, sort_by=sort_by, sort_order=sort_order
    )
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
        limitations=_STL_SCOPE_LIMITATIONS,
    )


@router.get("/tournaments/{tournament_id}")
def get_tournament(
    tournament_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_tournament(tournament_id)


@router.get("/tournaments/{tournament_id}/series", response_model=PaginatedResponse)
def list_tournament_series(
    tournament_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse:
    _ = principal
    container.discovery.get_tournament(tournament_id)
    items, total = container.discovery.list_series(
        tournament_id=tournament_id, limit=limit, offset=offset
    )
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
    )


@router.get("/series", response_model=PaginatedResponse)
@router.get("/matches", response_model=PaginatedResponse)
def list_series(
    principal: DiscoveryReadDep,
    container: ContainerDep,
    tournament_id: str | None = None,
    team_id: str | None = None,
    completed: bool | None = None,
    starts_after: datetime | None = None,
    starts_before: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort_by: Literal[
        "scheduled_start", "series_id", "tournament_name", "best_of"
    ] = "scheduled_start",
    sort_order: Literal["asc", "desc"] = "desc",
) -> PaginatedResponse:
    _ = principal
    items, total = container.discovery.list_series(
        tournament_id=tournament_id,
        team_id=team_id,
        completed=completed,
        starts_after=starts_after,
        starts_before=starts_before,
        limit=limit,
        offset=offset,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
        limitations=_STL_SCOPE_LIMITATIONS,
    )


@router.get("/series/{series_id}")
@router.get("/matches/{series_id}")
def get_series(
    series_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_series(series_id)


@router.get("/matches/{series_id}/games")
def list_match_games(
    series_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    games = container.discovery.list_match_games(series_id)
    return {"series_id": series_id, "games": games, "count": len(games)}


@router.get("/games/{game_id}")
def get_game(
    game_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_game(game_id)


@router.get("/games/{game_id}/rounds")
def list_game_rounds(
    game_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    rounds = container.discovery.list_game_rounds(game_id)
    return {"game_id": game_id, "rounds": rounds, "count": len(rounds)}


@router.get("/rounds/{round_id}")
def get_round(
    round_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_round(round_id)


@router.get("/rounds/{round_id}/timeline")
@router.get("/rounds/{round_id}/events")
@router.get("/rounds/{round_id}/replay")
def get_round_replay(
    round_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_round_timeline(round_id, limit=limit, offset=offset)


# --- Task 12: Teams ---


@router.get("/teams/search", response_model=PaginatedResponse)
@router.get("/teams", response_model=PaginatedResponse)
def list_teams(
    principal: DiscoveryReadDep,
    container: ContainerDep,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort_by: Literal["series_count", "name", "team_id"] = "series_count",
    sort_order: Literal["asc", "desc"] = "desc",
) -> PaginatedResponse:
    _ = principal
    items, total = container.discovery.list_teams(
        q=q, limit=limit, offset=offset, sort_by=sort_by, sort_order=sort_order
    )
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
    )


@router.get("/teams/{team_id}")
def get_team(
    team_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_team(team_id)


@router.get("/teams/{team_id}/roster")
def get_team_roster(
    team_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return {"team_id": team_id, "players": container.discovery.get_team_roster(team_id)}


@router.get("/teams/{team_id}/matches", response_model=PaginatedResponse)
def get_team_matches(
    team_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse:
    _ = principal
    container.discovery.get_team(team_id)
    items, total = container.discovery.list_series(team_id=team_id, limit=limit, offset=offset)
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
    )


@router.get("/teams/{team_id}/overview")
@router.get("/teams/{team_id}/historical-performance")
def get_team_overview(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    patch: str | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    _ = principal
    ckey = container.cache.make_key(
        "team_overview",
        dataset_version=container.discovery.dataset_version(),
        params={
            "team_id": team_id,
            "map_id": map_id,
            "side": side,
            "patch": patch,
            "last_series": last_series,
        },
    )
    hit, val = container.cache.get(ckey)
    if hit:
        return val  # type: ignore[no-any-return]
    tf = parse_filter_context(
        team_id=team_id, map_id=map_id, side=side, patch=patch, last_series=last_series
    )
    eng = CorpusTacticalEngine(container.settings)
    try:
        out = eng.team_profile(tf).model_dump(mode="json")
    finally:
        eng.close()
    container.cache.set(ckey, out)
    return out


@router.get("/teams/{team_id}/map-performance")
def get_team_map_performance(
    team_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    ov = get_team_overview(
        team_id=team_id,
        principal=principal,
        container=container,
        map_id=None,
        side=side,
        patch=None,
        last_series=last_series,
    )
    return {
        "team_id": team_id,
        "team_name": ov["team_name"],
        "dataset_commit_sha": ov["dataset_commit_sha"],
        "map_breakdown": ov["map_breakdown"],
        "top_compositions": ov["top_compositions"],
        "limitations": ov["limitations"],
    }


# --- Task 13: Players ---


@router.get("/players/search", response_model=PaginatedResponse)
@router.get("/players", response_model=PaginatedResponse)
def list_players(
    principal: DiscoveryReadDep,
    container: ContainerDep,
    q: str | None = None,
    team_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort_by: Literal["series_count", "name", "player_id"] = "series_count",
    sort_order: Literal["asc", "desc"] = "desc",
) -> PaginatedResponse:
    _ = principal
    items, total = container.discovery.list_players(
        q=q, team_id=team_id, limit=limit, offset=offset, sort_by=sort_by, sort_order=sort_order
    )
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
    )


@router.get("/players/{player_id}")
def get_player(
    player_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_player(player_id)


@router.get("/players/{player_id}/matches", response_model=PaginatedResponse)
def get_player_matches(
    player_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse:
    _ = principal
    items, total = container.discovery.list_player_matches(player_id, limit=limit, offset=offset)
    return PaginatedResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        dataset_version=container.discovery.dataset_version(),
    )


@router.get("/players/{player_id}/overview")
@router.get("/players/{player_id}/agent-performance")
@router.get("/players/{player_id}/historical-performance")
def get_player_overview(
    player_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
    last_series: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(
        player_id=player_id, map_id=map_id, side=side, last_series=last_series
    )
    eng = CorpusTacticalEngine(container.settings)
    try:
        return eng.player_profile(player_id, filters=tf).model_dump(mode="json")
    finally:
        eng.close()


@router.get("/players/{player_id}/weapon-performance")
def get_player_weapon_performance(
    player_id: str,
    principal: AnalyticsReadDep,
    container: ContainerDep,
    map_id: str | None = None,
    side: Literal["ATTACK", "DEFENCE"] | None = None,
) -> dict[str, Any]:
    _ = principal
    tf = parse_filter_context(player_id=player_id, map_id=map_id, side=side)
    return CorpusOperatorEngine(container.settings).profile(tf).model_dump(mode="json")


# --- Task 15: Maps & Game Metadata ---


@router.get("/maps")
def list_maps(
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    ckey = container.cache.make_key(
        "maps_list", dataset_version=container.discovery.dataset_version()
    )
    hit, val = container.cache.get(ckey)
    if hit:
        return val  # type: ignore[no-any-return]
    maps = container.discovery.list_maps()
    out = {
        "items": maps,
        "count": len(maps),
        "dataset_version": container.discovery.dataset_version(),
    }
    container.cache.set(ckey, out)
    return out


@router.get("/maps/{map_id}")
@router.get("/maps/{map_id}/regions")
@router.get("/maps/{map_id}/coordinate-system")
def get_map_metadata(
    map_id: str,
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.get_map_metadata(map_id)


@router.get("/game/agents")
def list_game_agents(
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    agents = container.discovery.list_game_agents()
    return {"items": agents, "count": len(agents)}


@router.get("/game/abilities")
def list_game_abilities(
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    abilities = container.discovery.list_game_abilities()
    return {"items": abilities, "count": len(abilities)}


@router.get("/game/weapons")
def list_game_weapons(
    principal: DiscoveryReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    weapons = container.discovery.list_game_weapons()
    return {"items": weapons, "count": len(weapons)}


# --- Task 33 & 34: Dashboard Aggregation & Unified Search ---


@router.get("/search")
def unified_search(
    q: Annotated[str, Query(min_length=1, max_length=200)],
    _: SearchRateLimitDep,
    principal: DiscoveryReadDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> dict[str, Any]:
    reports = container.platform.list_reports(principal, search=q, limit=10)
    items = container.discovery.unified_search(query=q, limit=limit, accessible_reports=reports)
    return {"query": q, "items": items, "count": len(items)}


@router.get("/dashboard/overview")
def dashboard_overview(
    principal: DashboardReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    ckey = container.cache.make_key(
        "dashboard_overview_counts",
        dataset_version=container.discovery.dataset_version(),
    )
    hit, counts = container.cache.get(ckey)
    if not hit:
        counts = container.discovery.dashboard_overview_counts()
        container.cache.set(ckey, counts)
    caps = container.capabilities_registry()
    readiness = container.readiness_snapshot()
    reports = container.platform.list_reports(principal, limit=5) if not principal.is_demo else []
    workflows = (
        container.platform.list_workflows(principal, limit=5) if not principal.is_demo else []
    )
    return {
        "corpus": counts,
        "approved_ml_models": readiness["approved_ml_models"],
        "knowledge_documents": readiness["knowledge_documents"],
        "capabilities_summary": {k: v["status"] for k, v in caps.items() if isinstance(v, dict)},
        "recent_reports": reports,
        "active_workflows": [
            w for w in workflows if w["status"] in {"QUEUED", "RUNNING", "WAITING_FOR_REVIEW"}
        ],
    }


@router.get("/dashboard/teams/{team_id}")
def dashboard_team(
    team_id: str,
    principal: DashboardReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    ov = get_team_overview(team_id=team_id, principal=principal, container=container)
    roster = container.discovery.get_team_roster(team_id)
    recent_matches, _ = container.discovery.list_series(team_id=team_id, limit=5)
    return {"overview": ov, "roster": roster, "recent_matches": recent_matches}


@router.get("/dashboard/players/{player_id}")
def dashboard_player(
    player_id: str,
    principal: DashboardReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    ov = get_player_overview(player_id=player_id, principal=principal, container=container)
    matches, _ = container.discovery.list_player_matches(player_id, limit=5)
    return {"overview": ov, "recent_matches": matches}


@router.get("/dashboard/maps/{map_id}")
def dashboard_map(
    map_id: str,
    principal: DashboardReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.discovery.dashboard_map_summary(map_id)


@router.get("/dashboard/activity")
def dashboard_activity(
    principal: DashboardReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    if principal.is_demo:
        return {"workflows": [], "jobs": [], "reports": []}
    return {
        "workflows": container.platform.list_workflows(principal, limit=15),
        "jobs": container.platform.list_jobs(principal, limit=15),
        "reports": container.platform.list_reports(principal, limit=15),
    }
