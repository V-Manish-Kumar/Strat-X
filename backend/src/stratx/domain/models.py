"""Validated internal esports models; these are not GRID response schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/'-]*$",
    ),
]


class SourceLabel(StrEnum):
    """Origin label carried by every domain record and dataset artifact."""

    SYNTHETIC = "SYNTHETIC"
    LOCAL_FIXTURE = "LOCAL_FIXTURE"
    GRID_VERIFIED = "GRID_VERIFIED"
    GRID_STL_OFFICIAL = "GRID_STL_OFFICIAL"


class Side(StrEnum):
    """The two sides represented by an internal round record."""

    ATTACK = "ATTACK"
    DEFENCE = "DEFENCE"


class RoundEndCondition(StrEnum):
    """Normalized round result category used by the internal contract."""

    ELIMINATION = "ELIMINATION"
    SPIKE_DETONATION = "SPIKE_DETONATION"
    SPIKE_DEFUSE = "SPIKE_DEFUSE"
    TIME = "TIME"


class CombatEventType(StrEnum):
    """Supported event kinds in the internal model, not a GRID event enum."""

    KILL = "KILL"
    DAMAGE = "DAMAGE"
    SPIKE_PLANT = "SPIKE_PLANT"
    SPIKE_DEFUSE = "SPIKE_DEFUSE"
    SPIKE_DETONATE = "SPIKE_DETONATE"


class DomainRecord(BaseModel):
    """Common immutable, explicitly sourced record base."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Identifier
    source_label: SourceLabel


class Tournament(DomainRecord):
    name: str = Field(min_length=1)
    starts_at: datetime | None = None

    @field_validator("starts_at")
    @classmethod
    def validate_start_time(cls, value: datetime | None) -> datetime | None:
        _validate_time_range(value, None)
        return value


class Team(DomainRecord):
    name: str = Field(min_length=1)


class Player(DomainRecord):
    display_name: str = Field(min_length=1)
    team_id: Identifier


class Agent(DomainRecord):
    name: str = Field(min_length=1)


class Map(DomainRecord):
    name: str = Field(min_length=1)


class Series(DomainRecord):
    tournament_id: Identifier
    team_ids: tuple[Identifier, Identifier]
    best_of: Literal[1, 3, 5] = 3
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    completed: bool = True
    winner_team_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_teams_and_result(self) -> Series:
        if self.team_ids[0] == self.team_ids[1]:
            raise ValueError("a series must contain two distinct teams")
        _validate_time_range(self.starts_at, self.ends_at)
        if self.winner_team_id is not None and self.winner_team_id not in self.team_ids:
            raise ValueError("series winner must be one of its participating teams")
        if self.completed != (self.winner_team_id is not None):
            raise ValueError("completed series must have a winner; incomplete series must not")
        return self


class Match(DomainRecord):
    """One map/game within a series; retained separately from series identity."""

    series_id: Identifier
    map_id: Identifier
    order: int = Field(ge=1)
    team_ids: tuple[Identifier, Identifier]
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    completed: bool = True
    winner_team_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_match_result(self) -> Match:
        if self.team_ids[0] == self.team_ids[1]:
            raise ValueError("a match must contain two distinct teams")
        _validate_time_range(self.starts_at, self.ends_at)
        if self.winner_team_id is not None and self.winner_team_id not in self.team_ids:
            raise ValueError("match winner must be one of its participating teams")
        if self.completed != (self.winner_team_id is not None):
            raise ValueError("completed match must have a winner; incomplete match must not")
        return self


class Round(DomainRecord):
    match_id: Identifier
    number: int = Field(ge=1)
    team_sides: dict[Identifier, Side]
    winner_team_id: Identifier
    end_condition: RoundEndCondition
    started_at: datetime
    ended_at: datetime
    is_pistol: bool = False

    @model_validator(mode="after")
    def validate_round(self) -> Round:
        _validate_time_range(self.started_at, self.ended_at)
        if len(self.team_sides) != 2 or len(set(self.team_sides.values())) != 2:
            raise ValueError("round sides must assign two participating teams to opposite sides")
        if self.winner_team_id not in self.team_sides:
            raise ValueError("round winner must be one of the round's teams")
        return self


class PlayerPerformance(DomainRecord):
    player_id: Identifier
    match_id: Identifier
    agent_id: Identifier
    team_id: Identifier | None = None
    rounds_played: int = Field(ge=0)
    kills: int | None = Field(default=None, ge=0)
    deaths: int | None = Field(default=None, ge=0)
    assists: int | None = Field(default=None, ge=0)
    damage: float | None = Field(default=None, ge=0)


class CombatEvent(DomainRecord):
    match_id: Identifier
    round_id: Identifier
    sequence: int = Field(ge=1)
    event_type: CombatEventType
    timestamp: datetime
    actor_player_id: Identifier | None = None
    target_player_id: Identifier | None = None
    assisting_player_ids: tuple[Identifier, ...] = ()
    damage: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_event(self) -> CombatEvent:
        _validate_time_range(self.timestamp, self.timestamp)
        if self.event_type is CombatEventType.KILL:
            if self.actor_player_id is None or self.target_player_id is None:
                raise ValueError("kill events require an actor and target")
            if self.actor_player_id == self.target_player_id:
                raise ValueError("a player cannot be the actor and target of the same kill")
        if self.event_type is CombatEventType.DAMAGE and (
            self.actor_player_id is None or self.target_player_id is None or self.damage is None
        ):
            raise ValueError("damage events require actor, target, and damage")
        if (
            self.event_type
            in {
                CombatEventType.SPIKE_PLANT,
                CombatEventType.SPIKE_DEFUSE,
                CombatEventType.SPIKE_DETONATE,
            }
            and self.actor_player_id is None
        ):
            raise ValueError("spike events require an actor")
        if self.actor_player_id in self.assisting_player_ids:
            raise ValueError("the actor cannot also be listed as an assist")
        return self


class EconomyEvent(DomainRecord):
    round_id: Identifier
    team_id: Identifier
    credits_before: int = Field(ge=0)
    credits_spent: int = Field(ge=0)
    credits_awarded: int = Field(ge=0)
    credits_after: int = Field(ge=0)
    equipment_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_balance(self) -> EconomyEvent:
        if self.credits_spent > self.credits_before:
            raise ValueError("credits spent cannot exceed credits before purchase")
        expected = self.credits_before - self.credits_spent + self.credits_awarded
        if self.credits_after != expected:
            raise ValueError("credits after must equal before minus spent plus awarded")
        return self


class MatchOutcome(DomainRecord):
    match_id: Identifier
    winner_team_id: Identifier
    team_round_scores: dict[Identifier, int]

    @model_validator(mode="after")
    def validate_score(self) -> MatchOutcome:
        if len(self.team_round_scores) != 2 or any(
            score < 0 for score in self.team_round_scores.values()
        ):
            raise ValueError("match outcome requires non-negative scores for exactly two teams")
        highest = max(self.team_round_scores.values())
        winners = [team_id for team_id, score in self.team_round_scores.items() if score == highest]
        if winners != [self.winner_team_id]:
            raise ValueError("match winner must be the unique team with the highest round score")
        return self


class DatasetProvenance(BaseModel):
    """Provider and generator metadata; contains no GRID credentials or response claims."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["synthetic", "local_fixture", "grid", "grid_stl_official"]
    source_label: SourceLabel
    generator_version: str | None = None
    seed: int | None = None
    dataset_commit_sha: str | None = None
    source_series_ids: tuple[str, ...] = ()


class Dataset(BaseModel):
    """A single-origin normalized dataset with cross-record integrity validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1"] = "1"
    source_label: SourceLabel
    provenance: DatasetProvenance
    tournaments: tuple[Tournament, ...] = ()
    teams: tuple[Team, ...] = ()
    players: tuple[Player, ...] = ()
    agents: tuple[Agent, ...] = ()
    maps: tuple[Map, ...] = ()
    series: tuple[Series, ...] = ()
    matches: tuple[Match, ...] = ()
    rounds: tuple[Round, ...] = ()
    player_performances: tuple[PlayerPerformance, ...] = ()
    combat_events: tuple[CombatEvent, ...] = ()
    economy_events: tuple[EconomyEvent, ...] = ()
    match_outcomes: tuple[MatchOutcome, ...] = ()

    @model_validator(mode="after")
    def validate_integrity(self) -> Dataset:
        if self.provenance.source_label is not self.source_label:
            raise ValueError("dataset and provenance source labels must match")
        provider_labels = {
            "synthetic": SourceLabel.SYNTHETIC,
            "local_fixture": SourceLabel.LOCAL_FIXTURE,
            "grid": SourceLabel.GRID_VERIFIED,
            "grid_stl_official": SourceLabel.GRID_STL_OFFICIAL,
        }
        if provider_labels[self.provenance.provider] is not self.source_label:
            raise ValueError("dataset source label must match its provider provenance")

        collections: tuple[tuple[str, tuple[DomainRecord, ...]], ...] = (
            ("tournament", self.tournaments),
            ("team", self.teams),
            ("player", self.players),
            ("agent", self.agents),
            ("map", self.maps),
            ("series", self.series),
            ("match", self.matches),
            ("round", self.rounds),
            ("player performance", self.player_performances),
            ("combat event", self.combat_events),
            ("economy event", self.economy_events),
            ("match outcome", self.match_outcomes),
        )
        for name, records in collections:
            ids = [record.id for record in records]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {name} identifiers are not allowed")
            if any(record.source_label is not self.source_label for record in records):
                raise ValueError("dataset cannot mix records from different source labels")

        tournament_ids = {record.id for record in self.tournaments}
        team_ids = {record.id for record in self.teams}
        player_by_id = {record.id: record for record in self.players}
        agent_ids = {record.id for record in self.agents}
        map_ids = {record.id for record in self.maps}
        series_by_id = {record.id: record for record in self.series}
        match_by_id = {record.id: record for record in self.matches}
        round_by_id = {record.id: record for record in self.rounds}

        for player_record in self.players:
            if player_record.team_id not in team_ids:
                raise ValueError(f"player {player_record.id} references an unknown team")
        for series_record in self.series:
            if (
                series_record.tournament_id not in tournament_ids
                or not set(series_record.team_ids) <= team_ids
            ):
                raise ValueError(
                    f"series {series_record.id} references an unknown tournament or team"
                )
        for match_record in self.matches:
            parent_series = series_by_id.get(match_record.series_id)
            if parent_series is None or match_record.map_id not in map_ids:
                raise ValueError(f"match {match_record.id} references an unknown series or map")
            if match_record.team_ids != parent_series.team_ids:
                raise ValueError(f"match {match_record.id} participants differ from its series")
        for round_record in self.rounds:
            parent_match = match_by_id.get(round_record.match_id)
            if parent_match is None or set(round_record.team_sides) != set(parent_match.team_ids):
                raise ValueError(f"round {round_record.id} references an unknown match or teams")
            if (
                parent_match.starts_at is not None
                and round_record.started_at < parent_match.starts_at
            ) or (
                parent_match.ends_at is not None and round_record.ended_at > parent_match.ends_at
            ):
                raise ValueError(f"round {round_record.id} timestamp is outside its match")
        match_order_keys = [(record.series_id, record.order) for record in self.matches]
        if len(match_order_keys) != len(set(match_order_keys)):
            raise ValueError("match order must be unique within each series")
        round_number_keys = [(record.match_id, record.number) for record in self.rounds]
        if len(round_number_keys) != len(set(round_number_keys)):
            raise ValueError("round numbers must be unique within each match")
        performance_team_by_player_match: dict[tuple[str, str], str] = {}
        for performance_record in self.player_performances:
            performance_match = match_by_id.get(performance_record.match_id)
            performance_player = player_by_id.get(performance_record.player_id)
            effective_team_id = (
                performance_record.team_id
                if performance_record.team_id is not None
                else (performance_player.team_id if performance_player is not None else None)
            )
            if (
                performance_player is None
                or effective_team_id is None
                or effective_team_id not in team_ids
                or performance_record.agent_id not in agent_ids
                or performance_match is None
                or effective_team_id not in performance_match.team_ids
            ):
                raise ValueError(
                    f"player performance {performance_record.id} has an invalid reference"
                )
            performance_team_by_player_match[
                (performance_record.player_id, performance_record.match_id)
            ] = effective_team_id
        performance_keys = [
            (record.player_id, record.match_id) for record in self.player_performances
        ]
        if len(performance_keys) != len(set(performance_keys)):
            raise ValueError("a player may have only one performance record per match")
        event_sequence_keys: set[tuple[str, int]] = set()
        for event_record in self.combat_events:
            event_round = round_by_id.get(event_record.round_id)
            event_match = match_by_id.get(event_record.match_id)
            if (
                event_round is None
                or event_match is None
                or event_round.match_id != event_record.match_id
            ):
                raise ValueError(
                    f"combat event {event_record.id} has an invalid round/match reference"
                )
            referenced_players = {
                player_id
                for player_id in (
                    event_record.actor_player_id,
                    event_record.target_player_id,
                    *event_record.assisting_player_ids,
                )
                if player_id is not None
            }
            if not referenced_players <= player_by_id.keys():
                raise ValueError(f"combat event {event_record.id} references an unknown player")
            if any(
                performance_team_by_player_match.get(
                    (player_id, event_match.id), player_by_id[player_id].team_id
                )
                not in event_match.team_ids
                for player_id in referenced_players
            ):
                raise ValueError(
                    f"combat event {event_record.id} references a non-participating player"
                )
            if (
                event_record.timestamp < event_round.started_at
                or event_record.timestamp > event_round.ended_at
            ):
                raise ValueError(f"combat event {event_record.id} timestamp is outside its round")
            sequence_key = (event_record.round_id, event_record.sequence)
            if sequence_key in event_sequence_keys:
                raise ValueError("combat event sequence numbers must be unique within a round")
            event_sequence_keys.add(sequence_key)
        economy_keys: set[tuple[str, str]] = set()
        for economy_record in self.economy_events:
            economy_round = round_by_id.get(economy_record.round_id)
            economy_match = (
                match_by_id.get(economy_round.match_id) if economy_round is not None else None
            )
            key = (economy_record.round_id, economy_record.team_id)
            if (
                economy_round is None
                or economy_match is None
                or economy_record.team_id not in economy_match.team_ids
            ):
                raise ValueError(
                    f"economy event {economy_record.id} has an invalid round/team reference"
                )
            if key in economy_keys:
                raise ValueError("only one economy event per team and round is allowed")
            economy_keys.add(key)

        outcome_by_match: dict[str, MatchOutcome] = {}
        for outcome in self.match_outcomes:
            match = match_by_id.get(outcome.match_id)
            if match is None or set(outcome.team_round_scores) != set(match.team_ids):
                raise ValueError(f"outcome {outcome.id} references an unknown match or team")
            if outcome.winner_team_id != match.winner_team_id:
                raise ValueError(f"outcome {outcome.id} winner disagrees with match")
            actual_scores = {team_id: 0 for team_id in match.team_ids}
            for round_record in self.rounds:
                if round_record.match_id == match.id:
                    actual_scores[round_record.winner_team_id] += 1
            if actual_scores != outcome.team_round_scores:
                raise ValueError(f"outcome {outcome.id} scores disagree with rounds")
            if match.id in outcome_by_match:
                raise ValueError("a match may have only one outcome record")
            outcome_by_match[match.id] = outcome

        for match in self.matches:
            if match.completed and match.id not in outcome_by_match:
                raise ValueError(f"completed match {match.id} must have an outcome")
            if (
                match.id in outcome_by_match
                and outcome_by_match[match.id].winner_team_id != match.winner_team_id
            ):
                raise ValueError(f"match {match.id} winner disagrees with its outcome")

        for series in self.series:
            series_matches = sorted(
                (match for match in self.matches if match.series_id == series.id),
                key=lambda match: match.order,
            )
            if not series_matches:
                raise ValueError(f"series {series.id} must reference at least one match")
            if [match.order for match in series_matches] != list(range(1, len(series_matches) + 1)):
                raise ValueError(f"series {series.id} match order must be contiguous from one")
            wins = {team_id: 0 for team_id in series.team_ids}
            clinch_threshold = series.best_of // 2 + 1
            for match_index, match in enumerate(series_matches):
                if match.winner_team_id is not None:
                    wins[match.winner_team_id] += 1
                if (
                    series.completed
                    and match_index < len(series_matches) - 1
                    and max(wins.values()) >= clinch_threshold
                ):
                    raise ValueError(f"series {series.id} continues after a team has clinched")
            if series.completed:
                if any(not match.completed for match in series_matches):
                    raise ValueError(f"completed series {series.id} contains an incomplete match")
                if series.winner_team_id != max(wins, key=lambda team_id: wins[team_id]):
                    raise ValueError(f"series {series.id} winner disagrees with match outcomes")
                if wins[series.winner_team_id] < (series.best_of // 2 + 1):
                    raise ValueError(
                        f"series {series.id} winner has not reached the required map wins"
                    )
                if len(series_matches) > series.best_of:
                    raise ValueError(
                        f"series {series.id} contains more matches than its best-of format"
                    )
        return self


def _validate_time_range(start: datetime | None, end: datetime | None) -> None:
    for value in (start, end):
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("timestamps must include a timezone")
    if start is not None and end is not None and end < start:
        raise ValueError("end timestamp cannot precede start timestamp")
