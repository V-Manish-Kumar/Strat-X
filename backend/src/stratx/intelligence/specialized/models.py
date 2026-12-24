"""Explicit specialist observations; these are internal contracts, not GRID mappings."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratx.domain.models import CombatEventType, Dataset, Identifier, Side, SourceLabel

_DATASET_ID = re.compile(r"^[0-9a-f]{64}$")


class AbilityObservationKind(StrEnum):
    """Semantically distinct ability records; position fields never imply effects."""

    ACTIVATION = "ACTIVATION"
    PROJECTILE_ORIGIN = "PROJECTILE_ORIGIN"
    PROJECTILE_TRAJECTORY_SAMPLE = "PROJECTILE_TRAJECTORY_SAMPLE"
    LANDING_POSITION = "LANDING_POSITION"
    EFFECT_POSITION = "EFFECT_POSITION"
    EFFECT_AREA_SAMPLE = "EFFECT_AREA_SAMPLE"


class WeaponObservationKind(StrEnum):
    """Explicit weapon-state or weapon-related observations."""

    PURCHASE = "PURCHASE"
    POSSESSION = "POSSESSION"
    EQUIP = "EQUIP"
    FIRE = "FIRE"
    DAMAGE = "DAMAGE"
    KILL = "KILL"
    DEATH_WHILE_POSSESSING = "DEATH_WHILE_POSSESSING"


class CoverageStatus(StrEnum):
    """Scope-level declaration of whether absence may be interpreted as non-occurrence."""

    UNKNOWN = "UNKNOWN"
    DECLARED_COMPLETE = "DECLARED_COMPLETE"
    DECLARED_PARTIAL = "DECLARED_PARTIAL"


class AbilityCategory(StrEnum):
    """Flexible, potentially multi-label ability categories from supplied metadata."""

    VISION_BLOCKING = "VISION_BLOCKING"
    RECONNAISSANCE = "RECONNAISSANCE"
    VISION_DISRUPTION = "VISION_DISRUPTION"
    AREA_DENIAL = "AREA_DENIAL"
    MOVEMENT = "MOVEMENT"
    DEFENSIVE = "DEFENSIVE"
    HEALING_SUPPORT = "HEALING_SUPPORT"
    DAMAGE = "DAMAGE"
    ULTIMATE = "ULTIMATE"


class WeaponCategory(StrEnum):
    """Exact metadata categories; weapon names are never substring-classified."""

    OPERATOR = "OPERATOR"
    OTHER_SNIPER = "OTHER_SNIPER"
    OTHER_WEAPON = "OTHER_WEAPON"
    AGENT_ABILITY = "AGENT_ABILITY"
    UNKNOWN = "UNKNOWN"


class CoordinateObservation(BaseModel):
    """Raw coordinates with an explicit source frame, without an implied map transform."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    z: float | None = Field(default=None, allow_inf_nan=False)
    coordinate_system_id: Identifier


class SpecialistObservationBase(BaseModel):
    """Shared references to a single internal dataset observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Identifier
    source_label: SourceLabel
    series_id: Identifier
    match_id: Identifier
    round_id: Identifier
    timestamp: datetime | None = None
    player_id: Identifier | None = None
    team_id: Identifier | None = None
    game_patch: str | None = None

    @model_validator(mode="after")
    def require_aware_timestamp(self) -> SpecialistObservationBase:
        if self.timestamp is not None and self.timestamp.utcoffset() is None:
            raise ValueError("specialist observation timestamps must include a timezone")
        return self


class AbilityObservation(SpecialistObservationBase):
    """One activation or separately identified spatial/effect observation."""

    ability_id: Identifier
    agent_id: Identifier | None = None
    kind: AbilityObservationKind
    position: CoordinateObservation | None = None
    affected_player_id: Identifier | None = None

    @model_validator(mode="after")
    def require_time_for_activation(self) -> AbilityObservation:
        if self.kind is AbilityObservationKind.ACTIVATION and self.timestamp is None:
            raise ValueError("ability activation observations require an occurrence timestamp")
        if self.kind is AbilityObservationKind.EFFECT_AREA_SAMPLE and self.position is None:
            raise ValueError("effect-area samples require an explicit coordinate observation")
        return self


class WeaponObservation(SpecialistObservationBase):
    """One explicitly observed weapon state, action, damage or elimination association."""

    player_id: Identifier
    weapon_id: Identifier
    kind: WeaponObservationKind
    target_player_id: Identifier | None = None
    combat_event_id: Identifier | None = None
    damage_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    position: CoordinateObservation | None = None

    @model_validator(mode="after")
    def validate_event_links(self) -> WeaponObservation:
        if self.kind in {WeaponObservationKind.DAMAGE, WeaponObservationKind.KILL}:
            if self.target_player_id is None or self.combat_event_id is None:
                raise ValueError(
                    "weapon damage and kill observations require a linked combat event"
                )
            if self.timestamp is None:
                raise ValueError("weapon damage and kill observations require an event timestamp")
        elif self.combat_event_id is not None or self.target_player_id is not None:
            raise ValueError("combat-event links are only valid for weapon damage and kill records")
        if self.kind is WeaponObservationKind.DAMAGE and self.damage_amount is None:
            raise ValueError("weapon damage observations require an explicit damage amount")
        if self.kind is not WeaponObservationKind.DAMAGE and self.damage_amount is not None:
            raise ValueError("damage_amount is only valid for weapon damage observations")
        return self


class ObservationCoverage(BaseModel):
    """Explicit per-round feed completeness declarations; unknown is the safe default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: CoverageStatus = CoverageStatus.UNKNOWN
    complete_round_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_complete_rounds(self) -> ObservationCoverage:
        if len(set(self.complete_round_ids)) != len(self.complete_round_ids):
            raise ValueError("complete_round_ids must not contain duplicates")
        if self.status is not CoverageStatus.DECLARED_COMPLETE and self.complete_round_ids:
            raise ValueError("complete_round_ids require DECLARED_COMPLETE coverage status")
        return self


class SpecialistObservations(BaseModel):
    """Versioned companion data bound to one source-labelled base dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1"] = "1"
    dataset_id: str
    source_label: SourceLabel
    ability_coverage: ObservationCoverage = Field(default_factory=ObservationCoverage)
    weapon_coverage: ObservationCoverage = Field(default_factory=ObservationCoverage)
    ability_observations: tuple[AbilityObservation, ...] = ()
    weapon_observations: tuple[WeaponObservation, ...] = ()

    @model_validator(mode="after")
    def validate_envelope(self) -> SpecialistObservations:
        if not _DATASET_ID.fullmatch(self.dataset_id):
            raise ValueError("dataset_id must be a lowercase SHA-256 identifier")
        observations: tuple[SpecialistObservationBase, ...] = (
            *self.ability_observations,
            *self.weapon_observations,
        )
        ids = [observation.id for observation in observations]
        if len(ids) != len(set(ids)):
            raise ValueError("specialist observation identifiers must be unique")
        if any(observation.source_label is not self.source_label for observation in observations):
            raise ValueError("specialist observations cannot mix source labels")
        return self

    def validate_against(self, dataset: Dataset, *, dataset_id: str) -> None:
        """Reject references or labels that do not belong to the supplied base dataset."""
        canonical = json.dumps(
            dataset.model_dump(mode="json"),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        actual_dataset_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if dataset_id != actual_dataset_id:
            raise ValueError("dataset_id does not match the base dataset content")
        if self.dataset_id != dataset_id:
            raise ValueError("specialist observations are bound to a different dataset version")
        if dataset.source_label is not self.source_label:
            raise ValueError("specialist observation source label differs from the base dataset")

        matches = {record.id: record for record in dataset.matches}
        rounds = {record.id: record for record in dataset.rounds}
        series = {record.id: record for record in dataset.series}
        players = {record.id: record for record in dataset.players}
        agents = {record.id for record in dataset.agents}
        performances = {
            (record.player_id, record.match_id): record.agent_id
            for record in dataset.player_performances
        }
        performance_teams = {
            (record.player_id, record.match_id): record.team_id
            for record in dataset.player_performances
            if record.team_id is not None
        }
        combat_events = {record.id: record for record in dataset.combat_events}

        def _player_team_in_match(pid: str, mid: str) -> str | None:
            player_obj = players.get(pid)
            if player_obj is None:
                return None
            return performance_teams.get((pid, mid), player_obj.team_id)

        for covered_round_id in (
            *self.ability_coverage.complete_round_ids,
            *self.weapon_coverage.complete_round_ids,
        ):
            if covered_round_id not in rounds:
                raise ValueError("specialist coverage references an unknown round")

        for observation in (*self.ability_observations, *self.weapon_observations):
            match = matches.get(observation.match_id)
            round_record = rounds.get(observation.round_id)
            series_record = series.get(observation.series_id)
            if (
                match is None
                or round_record is None
                or series_record is None
                or round_record.match_id != match.id
                or match.series_id != series_record.id
            ):
                raise ValueError("specialist observation has an invalid series/match/round link")
            if observation.team_id is not None and observation.team_id not in match.team_ids:
                raise ValueError("specialist observation references a non-participating team")
            if observation.player_id is not None:
                player_team = _player_team_in_match(observation.player_id, match.id)
                if player_team is None or player_team not in match.team_ids:
                    raise ValueError("specialist observation references a non-participating player")
                if observation.team_id is not None and observation.team_id != player_team:
                    raise ValueError("specialist observation team does not match its player")
            if observation.timestamp is not None and not (
                round_record.started_at <= observation.timestamp <= round_record.ended_at
            ):
                raise ValueError("specialist observation timestamp is outside its round")

            if isinstance(observation, AbilityObservation):
                if observation.agent_id is not None:
                    if observation.agent_id not in agents:
                        raise ValueError("ability observation references an unknown agent")
                    if (
                        observation.player_id is not None
                        and performances.get((observation.player_id, match.id))
                        != observation.agent_id
                    ):
                        raise ValueError("ability agent does not match the player's match record")
                if observation.affected_player_id is not None:
                    affected_team = _player_team_in_match(observation.affected_player_id, match.id)
                    if affected_team is None or affected_team not in match.team_ids:
                        raise ValueError(
                            "ability observation references an unknown affected player"
                        )
                continue

            if not isinstance(observation, WeaponObservation):
                raise ValueError("unsupported specialist observation type")

            player_team = _player_team_in_match(observation.player_id, match.id)
            if player_team is None or player_team not in match.team_ids:
                raise ValueError("weapon observation player did not participate in its match")
            if observation.target_player_id is not None:
                target_team = _player_team_in_match(observation.target_player_id, match.id)
                if target_team is None or target_team not in match.team_ids:
                    raise ValueError("weapon observation references an unknown target player")
            if observation.combat_event_id is not None:
                linked_event = combat_events.get(observation.combat_event_id)
                expected_type = (
                    CombatEventType.KILL
                    if observation.kind.value == "KILL"
                    else CombatEventType.DAMAGE
                )
                if (
                    linked_event is None
                    or linked_event.event_type is not expected_type
                    or linked_event.match_id != match.id
                    or linked_event.round_id != round_record.id
                    or linked_event.actor_player_id != observation.player_id
                    or linked_event.target_player_id != observation.target_player_id
                    or linked_event.timestamp != observation.timestamp
                    or (
                        observation.kind is WeaponObservationKind.DAMAGE
                        and linked_event.damage != observation.damage_amount
                    )
                ):
                    raise ValueError("weapon observation does not match its linked combat event")


class AgentAbilityMetadata(BaseModel):
    """Explicitly sourced ability metadata; no bundled mapping is asserted as verified."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: Identifier
    agent_name: str = Field(min_length=1)
    ability_id: Identifier
    ability_name: str = Field(min_length=1)
    categories: tuple[AbilityCategory, ...] = ()
    ability_slot: str | None = None
    game_patch: str | None = None
    metadata_source: str = Field(min_length=1)
    metadata_version: str = Field(min_length=1)
    verification_status: Literal["UNVERIFIED", "HUMAN_VERIFIED"] = "UNVERIFIED"


class WeaponMetadata(BaseModel):
    """Exact weapon identifier mapping with source and patch provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weapon_id: Identifier
    weapon_name: str = Field(min_length=1)
    category: WeaponCategory
    game_patch: str | None = None
    equipment_cost: int | None = Field(default=None, ge=0)
    metadata_source: str = Field(min_length=1)
    metadata_version: str = Field(min_length=1)
    verification_status: Literal["UNVERIFIED", "HUMAN_VERIFIED"] = "UNVERIFIED"


class SpecialistEvidence(BaseModel):
    """Bounded reproducible observation references without copying restricted records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    observations_sha256: str
    observation_ids: tuple[Identifier, ...] = ()
    series_ids: tuple[Identifier, ...] = ()
    match_ids: tuple[Identifier, ...] = ()
    round_ids: tuple[Identifier, ...] = ()
    truncated: bool = False


class UtilitySummary(BaseModel):
    """Observed utility counts and timing, not inferred capability or tactical intent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    team_id: str | None = None
    player_id: str | None = None
    ability_id: str | None = None
    map_id: str | None = None
    side: Side | None = None
    activation_count: int = Field(ge=0)
    rounds_with_recorded_activation: int = Field(ge=0)
    eligible_round_count: int = Field(ge=0)
    activations_in_eligible_rounds: int = Field(ge=0)
    activations_per_eligible_round: float | None = None
    timestamped_activation_count: int = Field(ge=0)
    coverage_status: CoverageStatus
    median_seconds_from_round_start: float | None = None
    p25_seconds_from_round_start: float | None = None
    p75_seconds_from_round_start: float | None = None
    categories: tuple[tuple[str, int], ...] = ()
    evidence: SpecialistEvidence
    limitations: tuple[str, ...]


class UtilityPairFinding(BaseModel):
    """A temporal pair/coordination candidate, not a verified team strategy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_ability_id: str
    second_ability_id: str
    window_seconds: float = Field(gt=0, allow_inf_nan=False)
    team_id: str | None = None
    map_id: str | None = None
    side: Side | None = None
    occurrences: int = Field(ge=0)
    rounds_with_sequence: int = Field(ge=0)
    eligible_round_count: int = Field(ge=0)
    eligible_rounds_with_sequence: int = Field(ge=0)
    frequency_per_eligible_round: float | None = None
    distinct_player_pairs: int = Field(ge=0)
    median_seconds_between: float | None = None
    coverage_status: CoverageStatus
    evidence: SpecialistEvidence
    classification: Literal["TEMPORAL_ASSOCIATION", "OBSERVED_COORDINATION_CANDIDATE"]
    limitations: tuple[str, ...]


class OperatorProfile(BaseModel):
    """Player-specific exact-identifier Operator observations with explicit denominators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    player_id: str | None = None
    team_id: str | None = None
    operator_weapon_id: str
    weapon_metadata_source: str
    weapon_metadata_version: str
    game_patch: str | None = None
    purchase_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    equip_count: int = Field(ge=0)
    firing_count: int = Field(ge=0)
    damage_event_count: int = Field(ge=0)
    damage_total: float = Field(ge=0)
    kill_count: int = Field(ge=0)
    death_while_possessing_count: int = Field(ge=0)
    rounds_with_confirmed_possession: int = Field(ge=0)
    eligible_round_count: int = Field(ge=0)
    kill_observation_count: int = Field(ge=0)
    unique_series_count: int = Field(ge=0)
    unique_round_count: int = Field(ge=0)
    opening_recorded_kill_count: int = Field(ge=0)
    kills_by_map: tuple[tuple[str, int], ...] = ()
    kills_by_side: tuple[tuple[str, int], ...] = ()
    coverage_status: CoverageStatus
    evidence: SpecialistEvidence
    limitations: tuple[str, ...]


class PositionObservationSummary(BaseModel):
    """Coordinate summaries retain source semantics and do not claim heatmap coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    observation_kind: str
    map_id: str
    coordinate_system_id: str
    distinct_positions: int = Field(ge=0)
    observation_count: int = Field(ge=0)
    evidence: SpecialistEvidence
    limitations: tuple[str, ...]


class UtilityReport(BaseModel):
    """Deterministic utility report with unsupported spatial claims kept explicit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: UtilitySummary
    placement_observations: tuple[PositionObservationSummary, ...]
    sequences: tuple[UtilityPairFinding, ...]
    unavailable_capabilities: tuple[str, ...]


class OperatorReport(BaseModel):
    """Deterministic Operator report; sparse observed positions are not trajectories."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: OperatorProfile
    position_observations: tuple[PositionObservationSummary, ...]
    unavailable_capabilities: tuple[str, ...]
