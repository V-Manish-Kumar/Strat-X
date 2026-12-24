"""Exact-identifier Operator analysis over explicit weapon observations."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import CombatEventType, Dataset, SourceLabel
from stratx.intelligence.specialized.models import (
    OperatorProfile,
    OperatorReport,
    PositionObservationSummary,
    SpecialistObservations,
    WeaponCategory,
    WeaponMetadata,
    WeaponObservation,
    WeaponObservationKind,
)
from stratx.intelligence.specialized.support import build_evidence, observation_team


def stl_verified_operator_metadata() -> tuple[WeaponMetadata, ...]:
    """Return exact Operator metadata verified against official GRID kills/damage."""
    return (
        WeaponMetadata(
            weapon_id="operator",
            weapon_name="Operator",
            category=WeaponCategory.OPERATOR,
            metadata_source="GRID_STL_OFFICIAL:weaponKills+damageDealtSources",
            metadata_version="stl-2026",
            verification_status="HUMAN_VERIFIED",
        ),
    )


_UNAVAILABLE = (
    "Possession and firing positions are only observation counts; no verified map coordinate "
    "transform is supplied for heatmaps.",
    "No complete position cadence or map-region mapping is supplied; repositioning and continuous "
    "movement are not inferred.",
    "Economy links, purchase transfer/recovery, and patch-aware equipment costs are not "
    "established "
    "by weapon observations alone.",
    "Recorded firing/damage/kill events do not establish complete engagements, shot accuracy, "
    "line of sight, or all Operator attempts.",
)


class OperatorEngine:
    """Produce source-labelled Operator profiles from verified exact weapon identifiers."""

    def profile(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        metadata: Iterable[WeaponMetadata],
        operator_weapon_id: str | None = None,
        player_id: str | None = None,
        team_id: str | None = None,
        game_patch: str | None = None,
    ) -> OperatorProfile:
        """Summarize explicitly recorded Operator states/actions without name heuristics."""
        observations.validate_against(dataset, dataset_id=dataset_id)
        if team_id is not None and team_id not in {record.id for record in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        if player_id is not None and player_id not in {record.id for record in dataset.players}:
            raise ValueError(f"unknown player id: {player_id}")
        weapon_metadata = tuple(metadata)
        if not weapon_metadata and dataset.source_label is SourceLabel.GRID_STL_OFFICIAL:
            weapon_metadata = stl_verified_operator_metadata()
        _validate_weapon_metadata(weapon_metadata)
        verified_operators = [
            item
            for item in weapon_metadata
            if item.category is WeaponCategory.OPERATOR
            and item.verification_status == "HUMAN_VERIFIED"
            and (game_patch is None or item.game_patch == game_patch)
        ]
        verified_ids = {item.weapon_id for item in verified_operators}
        if operator_weapon_id is None:
            if len(verified_ids) != 1:
                raise ValueError(
                    "supply exactly one human-verified Operator weapon identifier and metadata "
                    "entry"
                )
            operator_weapon_id = next(iter(verified_ids))
        matching_metadata = [
            item for item in verified_operators if item.weapon_id == operator_weapon_id
        ]
        if not matching_metadata:
            raise ValueError("Operator weapon id has no human-verified exact metadata mapping")
        if game_patch is None and any(item.game_patch is not None for item in matching_metadata):
            raise ValueError("a game_patch is required for patch-specific Operator metadata")
        if game_patch is None and len(matching_metadata) > 1:
            raise ValueError(
                "a game_patch is required when verified Operator mappings are patch-specific"
            )
        metadata_item = matching_metadata[0]
        if any(
            (item.metadata_source, item.metadata_version, item.category)
            != (
                metadata_item.metadata_source,
                metadata_item.metadata_version,
                metadata_item.category,
            )
            for item in matching_metadata[1:]
        ):
            raise ValueError("conflicting verified weapon metadata exists for the selected patch")

        players = {record.id: record for record in dataset.players}
        resolver = HistoricalTeamResolver(dataset)
        matches = {record.id: record for record in dataset.matches}
        rounds = {record.id: record for record in dataset.rounds}
        selected = [
            item
            for item in observations.weapon_observations
            if item.weapon_id == operator_weapon_id
            and (game_patch is None or item.game_patch == game_patch)
            and (player_id is None or item.player_id == player_id)
            and (team_id is None or observation_team(item, players, resolver=resolver) == team_id)
        ]
        deduplicated = _deduplicate(selected)
        by_kind: dict[WeaponObservationKind, list[WeaponObservation]] = defaultdict(list)
        for item in deduplicated:
            by_kind[item.kind].append(item)

        operator_kill_event_ids = {
            item.combat_event_id
            for item in by_kind[WeaponObservationKind.KILL]
            if item.combat_event_id is not None
        }
        earliest_kills: dict[str, str] = {}
        for event in sorted(
            (item for item in dataset.combat_events if item.event_type is CombatEventType.KILL),
            key=lambda item: (item.round_id, item.timestamp, item.sequence, item.id),
        ):
            earliest_kills.setdefault(event.round_id, event.id)
        opening_count = sum(
            event_id in operator_kill_event_ids for event_id in earliest_kills.values()
        )

        kills_by_map: Counter[str] = Counter()
        kills_by_side: Counter[str] = Counter()
        combat_events = {record.id: record for record in dataset.combat_events}
        for item in by_kind[WeaponObservationKind.KILL]:
            linked_event = combat_events.get(item.combat_event_id or "")
            if linked_event is None:
                continue
            kills_by_map[matches[item.match_id].map_id] += 1
            actor_team = observation_team(item, players, resolver=resolver)
            side = (
                rounds[item.round_id].team_sides.get(actor_team) if actor_team is not None else None
            )
            if side is not None:
                kills_by_side[side.value] += 1

        eligible_rounds = set(observations.weapon_coverage.complete_round_ids)
        eligible_rounds = {
            round_id
            for round_id in eligible_rounds
            if (team_id is None or team_id in rounds[round_id].team_sides)
            and (
                player_id is None
                or any(
                    performance.player_id == player_id
                    and performance.match_id == rounds[round_id].match_id
                    for performance in dataset.player_performances
                )
            )
        }
        presence_rounds = {item.round_id for item in by_kind[WeaponObservationKind.POSSESSION]}
        evidence = build_evidence(observations, deduplicated, dataset_id)
        return OperatorProfile(
            source_label=dataset.source_label,
            dataset_id=dataset_id,
            player_id=player_id,
            team_id=team_id,
            operator_weapon_id=operator_weapon_id,
            weapon_metadata_source=metadata_item.metadata_source,
            weapon_metadata_version=metadata_item.metadata_version,
            game_patch=metadata_item.game_patch,
            purchase_count=len(by_kind[WeaponObservationKind.PURCHASE]),
            possession_count=len(by_kind[WeaponObservationKind.POSSESSION]),
            equip_count=len(by_kind[WeaponObservationKind.EQUIP]),
            firing_count=len(by_kind[WeaponObservationKind.FIRE]),
            damage_event_count=len(by_kind[WeaponObservationKind.DAMAGE]),
            damage_total=math.fsum(
                item.damage_amount or 0.0 for item in by_kind[WeaponObservationKind.DAMAGE]
            ),
            kill_count=len(by_kind[WeaponObservationKind.KILL]),
            death_while_possessing_count=len(by_kind[WeaponObservationKind.DEATH_WHILE_POSSESSING]),
            rounds_with_confirmed_possession=len(presence_rounds),
            eligible_round_count=len(eligible_rounds),
            kill_observation_count=len(by_kind[WeaponObservationKind.KILL]),
            unique_series_count=len({item.series_id for item in deduplicated}),
            unique_round_count=len({item.round_id for item in deduplicated}),
            opening_recorded_kill_count=opening_count,
            kills_by_map=tuple(sorted(kills_by_map.items())),
            kills_by_side=tuple(sorted(kills_by_side.items())),
            coverage_status=observations.weapon_coverage.status,
            evidence=evidence,
            limitations=(
                "Only exact weapon identifiers with HUMAN_VERIFIED metadata are classified as "
                "Operator; metadata provenance must be reviewed by a human.",
                "Event counts are observations, not complete purchases, possessions, shots, or "
                "engagements unless source coverage is independently established.",
                "Opening Operator kills mean Operator-linked kills matching the earliest recorded "
                "kill event in a round; combat-feed completeness is unknown.",
                "A purchase record does not establish subsequent possession, transfer, or "
                "retention.",
            ),
        )

    def position_observations(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        operator_weapon_id: str,
        metadata: Iterable[WeaponMetadata],
        player_id: str | None = None,
        team_id: str | None = None,
        observation_kind: WeaponObservationKind | None = None,
        game_patch: str | None = None,
    ) -> tuple[PositionObservationSummary, ...]:
        """Count explicit weapon-linked coordinate observations by state/action category."""
        observations.validate_against(dataset, dataset_id=dataset_id)
        metadata_item = _verified_operator_metadata(
            tuple(metadata), operator_weapon_id, game_patch=game_patch
        )
        if player_id is not None and player_id not in {record.id for record in dataset.players}:
            raise ValueError(f"unknown player id: {player_id}")
        if team_id is not None and team_id not in {record.id for record in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        players = {record.id: record for record in dataset.players}
        resolver = HistoricalTeamResolver(dataset)
        matches = {record.id: record for record in dataset.matches}
        selected = [
            item
            for item in observations.weapon_observations
            if item.weapon_id == operator_weapon_id
            and item.position is not None
            and (game_patch is None or item.game_patch == game_patch)
            and (player_id is None or item.player_id == player_id)
            and (team_id is None or observation_team(item, players, resolver=resolver) == team_id)
            and (observation_kind is None or item.kind is observation_kind)
        ]
        groups: dict[tuple[str, WeaponObservationKind, str], list[WeaponObservation]] = defaultdict(
            list
        )
        for item in selected:
            assert item.position is not None
            groups[
                (matches[item.match_id].map_id, item.kind, item.position.coordinate_system_id)
            ].append(item)
        return tuple(
            PositionObservationSummary(
                source_label=dataset.source_label,
                dataset_id=dataset_id,
                observation_kind=kind.value,
                map_id=map_id,
                coordinate_system_id=coordinate_system,
                distinct_positions=len(
                    {
                        (item.position.x, item.position.y, item.position.z)
                        for item in items
                        if item.position is not None
                    }
                ),
                observation_count=len(items),
                evidence=build_evidence(observations, items, dataset_id),
                limitations=(
                    f"Weapon mapping: {metadata_item.metadata_source} "
                    f"({metadata_item.metadata_version}); "
                    "HUMAN_VERIFIED status is caller-supplied.",
                    f"Positions describe {kind.value.lower()} observations only, not complete "
                    "player "
                    "position coverage.",
                    "No verified map transform, orientation, bounds, or observation cadence is "
                    "supplied; this is not a heatmap or movement trajectory.",
                ),
            )
            for (map_id, kind, coordinate_system), items in sorted(
                groups.items(), key=lambda entry: (entry[0][0], entry[0][1].value, entry[0][2])
            )
        )

    def report(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        metadata: Iterable[WeaponMetadata],
        operator_weapon_id: str | None = None,
        player_id: str | None = None,
        team_id: str | None = None,
        game_patch: str | None = None,
    ) -> OperatorReport:
        weapon_metadata = tuple(metadata)
        if not weapon_metadata and dataset.source_label is SourceLabel.GRID_STL_OFFICIAL:
            weapon_metadata = stl_verified_operator_metadata()
        profile = self.profile(
            dataset,
            observations,
            dataset_id=dataset_id,
            metadata=weapon_metadata,
            operator_weapon_id=operator_weapon_id,
            player_id=player_id,
            team_id=team_id,
            game_patch=game_patch,
        )
        return OperatorReport(
            profile=profile,
            position_observations=self.position_observations(
                dataset,
                observations,
                dataset_id=dataset_id,
                operator_weapon_id=profile.operator_weapon_id,
                metadata=weapon_metadata,
                player_id=player_id,
                team_id=team_id,
                game_patch=game_patch,
            ),
            unavailable_capabilities=_UNAVAILABLE,
        )


def _validate_weapon_metadata(metadata: tuple[WeaponMetadata, ...]) -> None:
    keys = [(item.weapon_id, item.game_patch) for item in metadata]
    if len(keys) != len(set(keys)):
        raise ValueError("weapon metadata has duplicate exact identifier/patch mappings")


def _verified_operator_metadata(
    metadata: tuple[WeaponMetadata, ...],
    weapon_id: str,
    *,
    game_patch: str | None,
) -> WeaponMetadata:
    _validate_weapon_metadata(metadata)
    mappings = [
        item
        for item in metadata
        if item.weapon_id == weapon_id
        and item.category is WeaponCategory.OPERATOR
        and item.verification_status == "HUMAN_VERIFIED"
        and (game_patch is None or item.game_patch == game_patch)
    ]
    if not mappings:
        raise ValueError("position analysis requires a human-verified exact Operator mapping")
    if game_patch is None and len(mappings) > 1:
        raise ValueError("a game_patch is required for patch-specific Operator metadata")
    return mappings[0]


def _deduplicate(
    observations: list[WeaponObservation],
) -> list[WeaponObservation]:
    seen: set[tuple[WeaponObservationKind, str]] = set()
    result = []
    for item in sorted(
        observations,
        key=lambda record: (record.timestamp.isoformat() if record.timestamp else "", record.id),
    ):
        key_value = item.combat_event_id or item.id
        key = (item.kind, key_value)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result
