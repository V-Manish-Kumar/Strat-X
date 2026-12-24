"""Centralized, conflict-aware historical team attribution across match contexts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from stratx.domain.models import Dataset

AttributionSource = Literal[
    "EXPLICIT_EVENT",
    "PLAYER_PERFORMANCE",
    "HISTORICAL_ROSTER",
    "UNAMBIGUOUS_MATCH_CONTEXT",
    "UNRESOLVED",
    "CONFLICT",
]


@dataclass(frozen=True)
class AttributionResult:
    """Resolved historical team identity without silently guessing conflicts."""

    team_id: str | None
    source: AttributionSource
    conflict_reason: str | None = None


class HistoricalTeamResolver:
    """Resolve historical player -> team attribution using match-level evidence only.

    Precedence:
    1. Explicit event team attribution.
    2. Match-specific `PlayerPerformance.team_id`.
    3. Verified external historical roster mapping `(match_id, player_id) -> team_id`.
    4. Unambiguous match participation context (when `player.team_id` is unambiguous
       inside that match and no historical evidence contradicts it).
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        historical_roster: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        self._player_latest_team = {p.id: p.team_id for p in dataset.players}
        self._match_teams = {m.id: set(m.team_ids) for m in dataset.matches}
        self._perf_team: dict[tuple[str, str], str] = {}
        self._conflicts: dict[tuple[str, str], str] = {}

        for row in dataset.player_performances:
            key = (row.match_id, row.player_id)
            if row.team_id is None:
                continue
            existing = self._perf_team.get(key)
            if existing is not None and existing != row.team_id:
                self._conflicts[key] = (
                    f"conflicting PlayerPerformance team_ids ({existing} vs {row.team_id})"
                )
            else:
                self._perf_team[key] = row.team_id

        self._roster_team: dict[tuple[str, str], str] = {}
        if historical_roster:
            for (match_id, player_id), roster_team_id in historical_roster.items():
                key = (match_id, player_id)
                perf_tid = self._perf_team.get(key)
                if perf_tid is not None and perf_tid != roster_team_id:
                    self._conflicts[key] = (
                        f"PlayerPerformance={perf_tid} conflicts with roster={roster_team_id}"
                    )
                else:
                    self._roster_team[key] = roster_team_id

    @property
    def conflict_count(self) -> int:
        return len(self._conflicts)

    def resolve(
        self,
        player_id: str | None,
        *,
        match_id: str | None = None,
        explicit_team_id: str | None = None,
        allow_latest_fallback: bool = True,
    ) -> AttributionResult:
        """Resolve team_id for `(player_id, match_id)` without guessing conflicts."""
        if not player_id:
            if explicit_team_id:
                return AttributionResult(explicit_team_id, "EXPLICIT_EVENT")
            return AttributionResult(None, "UNRESOLVED")

        key = (match_id, player_id) if match_id is not None else None
        if key is not None and key in self._conflicts:
            return AttributionResult(None, "CONFLICT", self._conflicts[key])

        perf_tid = self._perf_team.get(key) if key is not None else None
        roster_tid = self._roster_team.get(key) if key is not None else None
        expected_match_team = perf_tid or roster_tid

        if explicit_team_id is not None:
            if expected_match_team is not None and explicit_team_id != expected_match_team:
                return AttributionResult(
                    None,
                    "CONFLICT",
                    f"explicit_team_id={explicit_team_id} conflicts with "
                    f"match roster={expected_match_team}",
                )
            return AttributionResult(explicit_team_id, "EXPLICIT_EVENT")

        if perf_tid is not None:
            return AttributionResult(perf_tid, "PLAYER_PERFORMANCE")

        if roster_tid is not None:
            return AttributionResult(roster_tid, "HISTORICAL_ROSTER")

        if not allow_latest_fallback or match_id is None:
            return AttributionResult(None, "UNRESOLVED")

        # Legacy internal contracts without PlayerPerformance.team_id may fall back ONLY when
        # the player's base team_id belongs unambiguously to one team in this specific match.
        if player_id not in self._player_latest_team:
            return AttributionResult(None, "UNRESOLVED")
        candidate = self._player_latest_team[player_id]
        participants = self._match_teams.get(match_id)
        if participants is not None and candidate in participants:
            return AttributionResult(candidate, "UNAMBIGUOUS_MATCH_CONTEXT")
        return AttributionResult(None, "UNRESOLVED")

    def resolve_team_id(
        self,
        player_id: str | None,
        *,
        match_id: str | None = None,
        explicit_team_id: str | None = None,
        allow_latest_fallback: bool = True,
    ) -> str | None:
        return self.resolve(
            player_id,
            match_id=match_id,
            explicit_team_id=explicit_team_id,
            allow_latest_fallback=allow_latest_fallback,
        ).team_id
