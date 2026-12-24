"""Deterministic utility summaries over explicit, source-labelled observations."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from statistics import median
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import Dataset, Side, SourceLabel

if TYPE_CHECKING:
    from stratx.ingestion.stl_dataset.ability_supplement import StlCastTelemetry
from stratx.intelligence.specialized.models import (
    AbilityObservation,
    AbilityObservationKind,
    AgentAbilityMetadata,
    PositionObservationSummary,
    SpecialistObservations,
    UtilityPairFinding,
    UtilityReport,
    UtilitySummary,
)
from stratx.intelligence.specialized.support import (
    build_evidence,
    observation_team,
    team_round_ids,
)

_UNAVAILABLE = (
    "No verified map coordinate transform is supplied; coordinate observations are not rendered "
    "as map heatmaps or coverage areas.",
    "Utility outcome and damage/assist effects are not attributable from temporal association "
    "alone.",
    "Intent, lineups, tactical phases, landing trajectories, and charge availability are not "
    "inferred.",
)


class UtilityEngine:
    """Produce evidence-linked ability summaries without inventing ability semantics."""

    def summary(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        team_id: str | None = None,
        player_id: str | None = None,
        ability_id: str | None = None,
        map_id: str | None = None,
        side: Side | None = None,
        metadata: Iterable[AgentAbilityMetadata] = (),
    ) -> UtilitySummary:
        """Count recorded activations and their observed timing, not total possible usage."""
        observations.validate_against(dataset, dataset_id=dataset_id)
        all_metadata = tuple(metadata)
        _validate_ability_metadata(all_metadata)
        if team_id is not None and team_id not in {record.id for record in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        if player_id is not None and player_id not in {record.id for record in dataset.players}:
            raise ValueError(f"unknown player id: {player_id}")
        if map_id is not None and map_id not in {record.id for record in dataset.maps}:
            raise ValueError(f"unknown map id: {map_id}")
        if side is not None and team_id is None:
            raise ValueError("a team_id is required when filtering by side")
        players = {record.id: record for record in dataset.players}
        resolver = HistoricalTeamResolver(dataset)
        rounds = {record.id: record for record in dataset.rounds}
        matches = {record.id: record for record in dataset.matches}
        eligible_team_rounds = team_round_ids(dataset, team_id)
        selected = [
            item
            for item in observations.ability_observations
            if item.kind is AbilityObservationKind.ACTIVATION
            and (team_id is None or observation_team(item, players, resolver=resolver) == team_id)
            and (player_id is None or item.player_id == player_id)
            and (ability_id is None or item.ability_id == ability_id)
            and item.round_id in eligible_team_rounds
            and (map_id is None or matches[item.match_id].map_id == map_id)
            and (
                side is None
                or (team_id is not None and rounds[item.round_id].team_sides.get(team_id) is side)
            )
        ]
        eligible_rounds = (
            set(observations.ability_coverage.complete_round_ids) & eligible_team_rounds
        )
        eligible_rounds = {
            round_id
            for round_id in eligible_rounds
            if (map_id is None or matches[rounds[round_id].match_id].map_id == map_id)
            and (
                side is None
                or (team_id is not None and rounds[round_id].team_sides.get(team_id) is side)
            )
        }
        if player_id is not None:
            player_matches = {
                performance.match_id
                for performance in dataset.player_performances
                if performance.player_id == player_id
            }
            eligible_rounds = {
                round_id
                for round_id in eligible_rounds
                if rounds[round_id].match_id in player_matches
            }

        offsets = [
            (item.timestamp - rounds[item.round_id].started_at).total_seconds()
            for item in selected
            if item.timestamp is not None
        ]
        verified_metadata = {
            (item.agent_id, item.ability_id, item.game_patch): item
            for item in all_metadata
            if item.verification_status == "HUMAN_VERIFIED"
        }
        category_counts: Counter[str] = Counter()
        for item in selected:
            metadata_item = None
            if item.agent_id is not None:
                metadata_item = verified_metadata.get(
                    (item.agent_id, item.ability_id, item.game_patch)
                ) or verified_metadata.get((item.agent_id, item.ability_id, None))
            if metadata_item is not None:
                category_counts.update(category.value for category in metadata_item.categories)

        evidence = build_evidence(observations, selected, dataset_id)
        limits = [
            "Counts represent recorded activations, not all available/possible ability uses.",
            "Missing event-feed coverage is not interpreted as non-usage.",
            "Time values are occurrence timestamps relative to internal round start fields; GRID "
            "semantics are unverified.",
        ]
        if not category_counts and selected:
            limits.append("No human-verified ability metadata was supplied for these identifiers.")
        return UtilitySummary(
            source_label=dataset.source_label,
            dataset_id=dataset_id,
            team_id=team_id,
            player_id=player_id,
            ability_id=ability_id,
            map_id=map_id,
            side=side,
            activation_count=len(selected),
            rounds_with_recorded_activation=len({item.round_id for item in selected}),
            eligible_round_count=len(eligible_rounds),
            activations_in_eligible_rounds=sum(
                item.round_id in eligible_rounds for item in selected
            ),
            activations_per_eligible_round=(
                sum(item.round_id in eligible_rounds for item in selected) / len(eligible_rounds)
                if eligible_rounds
                else None
            ),
            timestamped_activation_count=len(offsets),
            median_seconds_from_round_start=median(offsets) if offsets else None,
            p25_seconds_from_round_start=_quantile(offsets, 0.25),
            p75_seconds_from_round_start=_quantile(offsets, 0.75),
            categories=tuple(sorted(category_counts.items())),
            coverage_status=observations.ability_coverage.status,
            evidence=evidence,
            limitations=tuple(limits),
        )

    def placement_observations(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        team_id: str | None = None,
        player_id: str | None = None,
        ability_id: str | None = None,
        map_id: str | None = None,
        side: Side | None = None,
    ) -> tuple[PositionObservationSummary, ...]:
        """Summarize supplied coordinates by exact semantic kind and coordinate frame."""
        observations.validate_against(dataset, dataset_id=dataset_id)
        players = {record.id: record for record in dataset.players}
        matches = {record.id: record for record in dataset.matches}
        rounds = {record.id: record for record in dataset.rounds}
        if team_id is not None and team_id not in {record.id for record in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        if player_id is not None and player_id not in players:
            raise ValueError(f"unknown player id: {player_id}")
        if map_id is not None and map_id not in {record.id for record in dataset.maps}:
            raise ValueError(f"unknown map id: {map_id}")
        if side is not None and team_id is None:
            raise ValueError("a team_id is required when filtering by side")
        resolver = HistoricalTeamResolver(dataset)
        selected = [
            item
            for item in observations.ability_observations
            if item.position is not None
            and (team_id is None or observation_team(item, players, resolver=resolver) == team_id)
            and (player_id is None or item.player_id == player_id)
            and (ability_id is None or item.ability_id == ability_id)
            and (map_id is None or matches[item.match_id].map_id == map_id)
            and (side is None or rounds[item.round_id].team_sides.get(team_id or "") is side)
        ]
        groups: dict[tuple[str, str, str], list[AbilityObservation]] = defaultdict(list)
        for item in selected:
            assert item.position is not None
            groups[
                (matches[item.match_id].map_id, item.kind.value, item.position.coordinate_system_id)
            ].append(item)
        results = []
        for (map_id, kind, coordinate_system), items in sorted(groups.items()):
            positions = {
                (item.position.x, item.position.y, item.position.z)
                for item in items
                if item.position is not None
            }
            results.append(
                PositionObservationSummary(
                    source_label=dataset.source_label,
                    dataset_id=dataset_id,
                    observation_kind=kind,
                    map_id=map_id,
                    coordinate_system_id=coordinate_system,
                    distinct_positions=len(positions),
                    observation_count=len(items),
                    evidence=build_evidence(observations, items, dataset_id),
                    limitations=(
                        "Raw coordinate observations are summarized without exposing coordinate "
                        "values.",
                        "No verified map transform, orientation, bounds, or coordinate semantics "
                        "are supplied; this is not a heatmap.",
                    ),
                )
            )
        return tuple(results)

    def sequences(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        team_id: str | None = None,
        player_id: str | None = None,
        ability_id: str | None = None,
        map_id: str | None = None,
        side: Side | None = None,
        window_seconds: float = 8.0,
    ) -> tuple[UtilityPairFinding, ...]:
        """Count ordered recorded activation pairs within a window; equal times are unordered."""
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero")
        if not math.isfinite(window_seconds):
            raise ValueError("window_seconds must be finite")
        observations.validate_against(dataset, dataset_id=dataset_id)
        players = {record.id: record for record in dataset.players}
        rounds = {record.id: record for record in dataset.rounds}
        matches = {record.id: record for record in dataset.matches}
        if team_id is not None and team_id not in {record.id for record in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        if player_id is not None and player_id not in players:
            raise ValueError(f"unknown player id: {player_id}")
        if map_id is not None and map_id not in {record.id for record in dataset.maps}:
            raise ValueError(f"unknown map id: {map_id}")
        if side is not None and team_id is None:
            raise ValueError("a team_id is required when filtering by side")
        eligible_rounds = set(observations.ability_coverage.complete_round_ids) & team_round_ids(
            dataset, team_id
        )
        eligible_rounds = {
            round_id
            for round_id in eligible_rounds
            if (map_id is None or matches[rounds[round_id].match_id].map_id == map_id)
            and (side is None or rounds[round_id].team_sides.get(team_id or "") is side)
        }
        resolver = HistoricalTeamResolver(dataset)
        grouped: dict[str, list[AbilityObservation]] = defaultdict(list)
        for item in observations.ability_observations:
            if (
                item.kind is AbilityObservationKind.ACTIVATION
                and item.timestamp is not None
                and (
                    team_id is None or observation_team(item, players, resolver=resolver) == team_id
                )
                and (player_id is None or item.player_id == player_id)
                and (ability_id is None or item.ability_id == ability_id)
                and (map_id is None or matches[item.match_id].map_id == map_id)
                and (
                    side is None
                    or (
                        team_id is not None
                        and rounds[item.round_id].team_sides.get(team_id) is side
                    )
                )
            ):
                grouped[item.round_id].append(item)

        pairs: dict[tuple[str, str], list[tuple[AbilityObservation, AbilityObservation]]] = (
            defaultdict(list)
        )
        for items in grouped.values():
            ordered = sorted(items, key=lambda item: (item.timestamp, item.id))
            for index, first in enumerate(ordered):
                assert first.timestamp is not None
                for second in ordered[index + 1 :]:
                    assert second.timestamp is not None
                    delta = (second.timestamp - first.timestamp).total_seconds()
                    if delta > window_seconds:
                        break
                    if delta <= 0:
                        continue
                    pairs[(first.ability_id, second.ability_id)].append((first, second))

        results = []
        for (first_id, second_id), events in sorted(pairs.items()):
            player_pairs = {
                (first.player_id, second.player_id)
                for first, second in events
                if first.player_id is not None
                and second.player_id is not None
                and first.player_id != second.player_id
                and observation_team(first, players, resolver=resolver) is not None
                and observation_team(first, players, resolver=resolver)
                == observation_team(second, players, resolver=resolver)
            }
            flattened = [item for pair in events for item in pair]
            gaps = [
                (second.timestamp - first.timestamp).total_seconds()
                for first, second in events
                if first.timestamp is not None and second.timestamp is not None
            ]
            results.append(
                UtilityPairFinding(
                    first_ability_id=first_id,
                    second_ability_id=second_id,
                    window_seconds=window_seconds,
                    team_id=team_id,
                    map_id=map_id,
                    side=side,
                    occurrences=len(events),
                    rounds_with_sequence=len({item.round_id for item in flattened}),
                    eligible_round_count=len(eligible_rounds),
                    eligible_rounds_with_sequence=len(
                        {item.round_id for item in flattened} & eligible_rounds
                    ),
                    frequency_per_eligible_round=(
                        len({item.round_id for item in flattened} & eligible_rounds)
                        / len(eligible_rounds)
                        if eligible_rounds
                        else None
                    ),
                    distinct_player_pairs=len(player_pairs),
                    median_seconds_between=median(gaps) if gaps else None,
                    coverage_status=observations.ability_coverage.status,
                    evidence=build_evidence(observations, flattened, dataset_id),
                    classification=(
                        "OBSERVED_COORDINATION_CANDIDATE"
                        if player_pairs
                        else "TEMPORAL_ASSOCIATION"
                    ),
                    limitations=(
                        "A temporal sequence is an association, not proof of intent or causation.",
                        "Only timestamped recorded activation events are included; feed "
                        "completeness is not established.",
                        "No tactical phase, opponent presence, ability effect, or outcome is "
                        "inferred.",
                    ),
                )
            )
        return tuple(results)

    def report(
        self,
        dataset: Dataset,
        observations: SpecialistObservations,
        *,
        dataset_id: str,
        team_id: str | None = None,
        player_id: str | None = None,
        ability_id: str | None = None,
        map_id: str | None = None,
        side: Side | None = None,
        metadata: Iterable[AgentAbilityMetadata] = (),
        sequence_window_seconds: float = 8.0,
    ) -> UtilityReport:
        summary = self.summary(
            dataset,
            observations,
            dataset_id=dataset_id,
            team_id=team_id,
            player_id=player_id,
            ability_id=ability_id,
            map_id=map_id,
            side=side,
            metadata=metadata,
        )
        return UtilityReport(
            summary=summary,
            placement_observations=self.placement_observations(
                dataset,
                observations,
                dataset_id=dataset_id,
                team_id=team_id,
                player_id=player_id,
                ability_id=ability_id,
                map_id=map_id,
                side=side,
            ),
            sequences=self.sequences(
                dataset,
                observations,
                dataset_id=dataset_id,
                team_id=team_id,
                player_id=player_id,
                ability_id=ability_id,
                map_id=map_id,
                side=side,
                window_seconds=sequence_window_seconds,
            ),
            unavailable_capabilities=_UNAVAILABLE,
        )


def _validate_ability_metadata(metadata: tuple[AgentAbilityMetadata, ...]) -> None:
    keys = [(item.agent_id, item.ability_id, item.game_patch) for item in metadata]
    if len(keys) != len(set(keys)):
        raise ValueError("ability metadata contains duplicate agent/ability/patch mappings")


def _quantile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


class StlCastOriginCluster(BaseModel):
    """Deterministic spatial cluster of caster origin coordinates (never a landing lineup)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    map_id: str
    ability_id: str
    side: str
    centroid_cm: tuple[float, float, float]
    mean_aim_direction: tuple[float, float, float]
    cast_count: int = Field(ge=1)
    interpolated_count: int = Field(ge=0)
    low_rate_1hz_count: int = Field(ge=0)
    classification: Literal["OBSERVED_CAST_ORIGIN_CLUSTER"] = "OBSERVED_CAST_ORIGIN_CLUSTER"


class StlCastOriginAnalysis(BaseModel):
    """Quality-aware cast-origin summary keeping casts separate from unconfirmed landings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    dataset_id: str
    total_casts: int = Field(ge=0)
    observed_grid_events: int = Field(ge=0)
    supplement_only_casts: int = Field(ge=0)
    interpolated_positions: int = Field(ge=0)
    extrapolated_positions: int = Field(ge=0)
    fallback_positions: int = Field(ge=0)
    unknown_positions: int = Field(ge=0)
    low_rate_1hz_casts: int = Field(ge=0)
    out_of_bounds_casts: int = Field(ge=0)
    quality_counts: dict[str, int]
    by_team: dict[str, int]
    by_agent: dict[str, int]
    by_map: dict[str, int]
    by_side: dict[str, int]
    by_ability: dict[str, int]
    median_seconds_from_round_start: float | None = None
    cast_origin_clusters: tuple[StlCastOriginCluster, ...]
    confirmed_landing_positions_available: bool = False
    estimated_landing_status: str = (
        "DISABLED_UNCONFIRMED_LANDINGS: GRID and the Cloud9 ability supplement provide caster "
        "origin, aim direction, and velocity only; confirmed utility landing/effect locations "
        "are absent and map geometry is unavailable for trajectory collision."
    )
    limitations: tuple[str, ...]


def analyze_stl_casts(
    dataset: Dataset,
    telemetry: Sequence[StlCastTelemetry],
    *,
    dataset_id: str,
    team_id: str | None = None,
    map_id: str | None = None,
    ability_id: str | None = None,
    side: Side | None = None,
    cluster_bin_cm: float = 500.0,
    min_cluster_casts: int = 2,
) -> StlCastOriginAnalysis:
    """Summarize real GRID ability cast origins with strict precision and landing boundaries."""
    if cluster_bin_cm <= 0:
        raise ValueError("cluster_bin_cm must be positive")
    if min_cluster_casts < 1:
        raise ValueError("min_cluster_casts must be positive")
    if side is not None and team_id is None:
        raise ValueError("a team_id is required when filtering by side")

    matches = {m.id: m for m in dataset.matches}
    rounds = {r.id: r for r in dataset.rounds}

    quality_counts: Counter[str] = Counter()
    by_team: Counter[str] = Counter()
    by_agent: Counter[str] = Counter()
    by_map: Counter[str] = Counter()
    by_side: Counter[str] = Counter()
    by_ability: Counter[str] = Counter()
    offsets: list[float] = []

    observed_grid = 0
    supplement_only = 0
    interpolated = 0
    extrapolated = 0
    fallback = 0
    unknown = 0
    low_rate = 0
    out_of_bounds = 0
    total = 0

    bins: dict[tuple[str, str, str, int, int], list[StlCastTelemetry]] = defaultdict(list)

    for item in telemetry:
        match_obj = matches.get(item.game_id)
        item_map = match_obj.map_id if match_obj is not None else "unknown"
        round_obj = rounds.get(item.round_id) if item.round_id is not None else None
        item_side: Side | None = None
        if round_obj is not None and item.team_id is not None:
            item_side = round_obj.team_sides.get(item.team_id)

        if team_id is not None and item.team_id != team_id:
            continue
        if map_id is not None and item_map != map_id:
            continue
        if ability_id is not None and item.ability_id != ability_id:
            continue
        if side is not None and item_side is not side:
            continue

        total += 1
        if item.in_grid:
            observed_grid += 1
        else:
            supplement_only += 1
        if item.precision == "interpolated":
            interpolated += 1
        elif item.precision == "extrapolated":
            extrapolated += 1
        elif item.precision in {"nearest_frame_gap_exceeded", "single_frame_fallback"}:
            fallback += 1
        else:
            unknown += 1
        if item.low_rate_1hz:
            low_rate += 1
        if item.within_map_bounds is False:
            out_of_bounds += 1

        quality_counts[item.quality] += 1
        if item.team_id:
            by_team[item.team_id] += 1
        if item.agent_id:
            by_agent[item.agent_id] += 1
        by_map[item_map] += 1
        if item_side is not None:
            by_side[item_side.value] += 1
        by_ability[item.ability_id] += 1

        if round_obj is not None:
            delta_s = (item.occurred_at - round_obj.started_at).total_seconds()
            if delta_s >= 0:
                offsets.append(delta_s)

        if (
            item.precision == "interpolated"
            and item.position is not None
            and item.view_direction is not None
            and item.within_map_bounds is not False
        ):
            bx = int(math.floor(item.position[0] / cluster_bin_cm))
            by = int(math.floor(item.position[1] / cluster_bin_cm))
            side_label = item_side.value if item_side is not None else "UNKNOWN"
            bins[(item_map, item.ability_id, side_label, bx, by)].append(item)

    clusters: list[StlCastOriginCluster] = []
    for (cmap, cability, cside, _, _), group in sorted(
        bins.items(), key=lambda entry: (-len(entry[1]), entry[0])
    ):
        if len(group) < min_cluster_casts:
            continue
        n = len(group)
        cx = sum(g.position[0] for g in group if g.position is not None) / n
        cy = sum(g.position[1] for g in group if g.position is not None) / n
        cz = sum(g.position[2] for g in group if g.position is not None) / n
        vx = sum(g.view_direction[0] for g in group if g.view_direction is not None) / n
        vy = sum(g.view_direction[1] for g in group if g.view_direction is not None) / n
        vz = sum(g.view_direction[2] for g in group if g.view_direction is not None) / n
        norm = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
        clusters.append(
            StlCastOriginCluster(
                map_id=cmap,
                ability_id=cability,
                side=cside,
                centroid_cm=(round(cx, 2), round(cy, 2), round(cz, 2)),
                mean_aim_direction=(round(vx / norm, 4), round(vy / norm, 4), round(vz / norm, 4)),
                cast_count=n,
                interpolated_count=n,
                low_rate_1hz_count=sum(1 for g in group if g.low_rate_1hz),
            )
        )

    return StlCastOriginAnalysis(
        source_label=dataset.source_label,
        dataset_id=dataset_id,
        total_casts=total,
        observed_grid_events=observed_grid,
        supplement_only_casts=supplement_only,
        interpolated_positions=interpolated,
        extrapolated_positions=extrapolated,
        fallback_positions=fallback,
        unknown_positions=unknown,
        low_rate_1hz_casts=low_rate,
        out_of_bounds_casts=out_of_bounds,
        quality_counts=dict(sorted(quality_counts.items())),
        by_team=dict(sorted(by_team.items())),
        by_agent=dict(sorted(by_agent.items())),
        by_map=dict(sorted(by_map.items())),
        by_side=dict(sorted(by_side.items())),
        by_ability=dict(sorted(by_ability.items())),
        median_seconds_from_round_start=round(median(offsets), 3) if offsets else None,
        cast_origin_clusters=tuple(clusters[:50]),
        limitations=(
            "Cast-origin clusters aggregate interpolated caster positions (quality='ok' or "
            "valid bounds) and do NOT represent ability landing or effect locations.",
            "Low-rate 1 Hz VCT Americas 2025 casts have up to ~1s frame gaps and lower spatial "
            "precision.",
            "Supplement-only casts (in_grid=false) are preserved separately from GRID-joined "
            "casts without double counting.",
        ),
    )
