"""Shared filtering and bounded evidence helpers for specialist engines."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import Dataset, Player
from stratx.intelligence.specialized.models import (
    AbilityObservation,
    SpecialistEvidence,
    SpecialistObservations,
    WeaponObservation,
)

EVIDENCE_LIMIT = 200


def observation_team(
    observation: AbilityObservation | WeaponObservation,
    players: Mapping[str, Player],
    *,
    resolver: HistoricalTeamResolver | None = None,
) -> str | None:
    """Use match-level historical attribution first, avoiding wrong latest-team overrides."""
    if resolver is not None:
        return resolver.resolve_team_id(
            observation.player_id,
            match_id=observation.match_id,
            explicit_team_id=observation.team_id,
        )
    if observation.team_id is not None:
        return observation.team_id
    if observation.player_id is None:
        return None
    player = players.get(observation.player_id)
    return player.team_id if player is not None else None


def team_round_ids(dataset: Dataset, team_id: str | None) -> set[str]:
    """Return rounds in which the requested team is an explicit participant."""
    return {
        record.id for record in dataset.rounds if team_id is None or team_id in record.team_sides
    }


def build_evidence(
    observations: SpecialistObservations,
    selected: Iterable[AbilityObservation | WeaponObservation],
    dataset_id: str,
) -> SpecialistEvidence:
    """Create bounded record references; do not copy source records or coordinates."""
    records = tuple(selected)
    ids = sorted({item.id for item in records})
    truncated = len(ids) > EVIDENCE_LIMIT
    selected_ids = set(ids[:EVIDENCE_LIMIT])
    bounded = [item for item in records if item.id in selected_ids]
    return SpecialistEvidence(
        source_label=observations.source_label,
        dataset_id=dataset_id,
        observations_sha256=hashlib.sha256(
            json.dumps(
                observations.model_dump(mode="json"),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        observation_ids=tuple(sorted(selected_ids)),
        series_ids=tuple(sorted({item.series_id for item in bounded})),
        match_ids=tuple(sorted({item.match_id for item in bounded})),
        round_ids=tuple(sorted({item.round_id for item in bounded})),
        truncated=truncated,
    )
