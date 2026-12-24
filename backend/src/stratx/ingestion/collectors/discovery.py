"""Team discovery from documented series participant fields."""

from __future__ import annotations

from typing import Any

from stratx.ingestion.grid.central_data import CentralDataClient


def teams_for_tournament(
    client: CentralDataClient,
    tournament_id: str,
    *,
    page_size: int,
    series_limit: int,
) -> list[dict[str, Any]]:
    """Deduplicate team baseInfo records observed in documented series responses."""
    series = client.series_for_tournament(tournament_id, page_size=page_size, limit=series_limit)
    teams: dict[str, dict[str, Any]] = {}
    for reference in series:
        participants = reference.raw.get("teams", [])
        if not isinstance(participants, list):
            continue
        for participant in participants:
            if not isinstance(participant, dict):
                continue
            base_info = participant.get("baseInfo")
            if isinstance(base_info, dict) and base_info.get("id") is not None:
                teams.setdefault(str(base_info["id"]), base_info)
    return list(teams.values())
