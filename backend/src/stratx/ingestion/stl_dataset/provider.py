"""Official Cloud9 STL starter dataset provider and normalization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import (
    Agent,
    CombatEvent,
    Dataset,
    DatasetProvenance,
    EconomyEvent,
    Map,
    Match,
    MatchOutcome,
    Player,
    PlayerPerformance,
    Round,
    Series,
    SourceLabel,
    Team,
    Tournament,
)
from stratx.ingestion.stl_dataset.ability_supplement import (
    StlCastTelemetry,
    StlSupplementResult,
    load_and_join_ability_supplement,
)
from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlSeriesIndexEntry
from stratx.ingestion.stl_dataset.event_parser import ReconstructedSeries, parse_series_feed
from stratx.intelligence.specialized.models import (
    AbilityObservation,
    CoverageStatus,
    ObservationCoverage,
    SpecialistObservations,
    WeaponObservation,
)


@dataclass
class StlLoadedBundle:
    """Validated official dataset together with specialist observations and diagnostics."""

    dataset: Dataset
    series_entries: tuple[StlSeriesIndexEntry, ...]
    reconstructed: tuple[ReconstructedSeries, ...]
    supplements: tuple[StlSupplementResult, ...]
    ability_observations: tuple[AbilityObservation, ...]
    weapon_observations: tuple[WeaponObservation, ...]
    cast_telemetry: tuple[StlCastTelemetry, ...]
    complete_round_ids: tuple[str, ...]
    unsupported_event_counts: dict[str, int] = field(default_factory=dict)
    anomalies: tuple[str, ...] = ()

    def build_specialist_observations(self, *, dataset_id: str) -> SpecialistObservations:
        """Build a dataset-hash-bound SpecialistObservations envelope."""
        return SpecialistObservations(
            dataset_id=dataset_id,
            source_label=SourceLabel.GRID_STL_OFFICIAL,
            ability_coverage=ObservationCoverage(
                status=(
                    CoverageStatus.DECLARED_PARTIAL
                    if self.ability_observations
                    else CoverageStatus.UNKNOWN
                ),
            ),
            weapon_coverage=ObservationCoverage(
                status=(
                    CoverageStatus.DECLARED_PARTIAL
                    if self.weapon_observations
                    else CoverageStatus.UNKNOWN
                ),
            ),
            ability_observations=self.ability_observations,
            weapon_observations=self.weapon_observations,
        )


class StlGridDataProvider:
    """DataProvider implementation backed by the local official Cloud9 STL starter dataset."""

    source_label = SourceLabel.GRID_STL_OFFICIAL

    def __init__(
        self,
        dataset_dir: Path,
        *,
        series_ids: tuple[str, ...] = (),
        event: str | None = None,
        team: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
        map_name: str | None = None,
        require_supplement: bool = False,
        enable_ability_supplements: bool = True,
        exclude_invalid_sessions: bool = True,
        limit: int = 5,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.dataset_dir = dataset_dir
        self.series_ids = series_ids
        self.event = event
        self.team = team
        self.start_after = start_after
        self.start_before = start_before
        self.map_name = map_name
        self.require_supplement = require_supplement
        self.enable_ability_supplements = enable_ability_supplements
        self.exclude_invalid_sessions = exclude_invalid_sessions
        self.limit = limit

    def load_dataset(self) -> Dataset:
        """Load and validate a bounded official dataset slice."""
        return self.load_bundle().dataset

    def load_bundle(self) -> StlLoadedBundle:
        """Stream selected series feeds, join ability supplements, and validate domain integrity."""
        catalog = StlCatalog.from_directory(self.dataset_dir)
        entries = catalog.discover_series(
            series_ids=self.series_ids,
            event=self.event,
            team=self.team,
            start_after=self.start_after,
            start_before=self.start_before,
            map_name=self.map_name,
            require_supplement=self.require_supplement,
            valid_only=self.exclude_invalid_sessions,
            limit=self.limit,
        )
        if not entries:
            raise DataValidationError("No official STL series matched the requested selection")

        tournaments: dict[str, Tournament] = {}
        teams: dict[str, Team] = {}
        players: dict[str, Player] = {}
        agents: dict[str, Agent] = {}
        maps: dict[str, Map] = {}
        series_list: list[Series] = []
        matches: list[Match] = []
        rounds: list[Round] = []
        performances: list[PlayerPerformance] = []
        combat_events: list[CombatEvent] = []
        economy_events: list[EconomyEvent] = []
        match_outcomes: list[MatchOutcome] = []
        ability_observations: list[AbilityObservation] = []
        weapon_observations: list[WeaponObservation] = []
        cast_telemetry: list[StlCastTelemetry] = []
        complete_round_ids: set[str] = set()
        reconstructed_list: list[ReconstructedSeries] = []
        supplements_list: list[StlSupplementResult] = []
        unsupported_totals: Counter[str] = Counter()
        anomalies: list[str] = []

        for entry in entries:
            rec = parse_series_feed(
                entry,
                catalog=catalog,
                exclude_invalid_sessions=self.exclude_invalid_sessions,
            )
            reconstructed_list.append(rec)
            unsupported_totals.update(rec.unsupported_event_counts)
            anomalies.extend(f"{entry.series_id}: {msg}" for msg in rec.anomalies)

            if rec.series is None or not rec.matches:
                continue

            tournaments.setdefault(
                rec.tournament_id,
                Tournament(
                    id=rec.tournament_id,
                    source_label=SourceLabel.GRID_STL_OFFICIAL,
                    name=rec.tournament_name,
                ),
            )
            for tid, tname in rec.teams.items():
                teams.setdefault(
                    tid,
                    Team(id=tid, source_label=SourceLabel.GRID_STL_OFFICIAL, name=tname),
                )
            for pid, (pname, tid) in rec.players.items():
                players.setdefault(
                    pid,
                    Player(
                        id=pid,
                        source_label=SourceLabel.GRID_STL_OFFICIAL,
                        display_name=pname,
                        team_id=tid,
                    ),
                )
            for aid, aname in rec.agents.items():
                agents.setdefault(
                    aid,
                    Agent(id=aid, source_label=SourceLabel.GRID_STL_OFFICIAL, name=aname),
                )
            for mid, mname in rec.maps.items():
                maps.setdefault(
                    mid,
                    Map(id=mid, source_label=SourceLabel.GRID_STL_OFFICIAL, name=mname),
                )

            series_list.append(rec.series)
            matches.extend(rec.matches)
            rounds.extend(rec.rounds)
            performances.extend(rec.performances)
            combat_events.extend(rec.combat_events)
            economy_events.extend(rec.economy_events)
            match_outcomes.extend(rec.match_outcomes)
            weapon_observations.extend(rec.weapon_observations)
            complete_round_ids.update(rec.complete_round_ids)

            if self.enable_ability_supplements:
                supp = load_and_join_ability_supplement(entry.supplement_path, rec)
                supplements_list.append(supp)
                ability_observations.extend(supp.ability_observations)
                cast_telemetry.extend(supp.cast_telemetry)

        if not series_list:
            raise DataValidationError(
                "Selected official STL series contained no valid completed matches"
            )

        dataset = Dataset(
            source_label=SourceLabel.GRID_STL_OFFICIAL,
            provenance=DatasetProvenance(
                provider="grid_stl_official",
                source_label=SourceLabel.GRID_STL_OFFICIAL,
                generator_version="stl-2026-phase2.1",
                dataset_commit_sha=catalog.commit_sha,
                source_series_ids=tuple(s.id for s in series_list),
            ),
            tournaments=tuple(tournaments[k] for k in sorted(tournaments)),
            teams=tuple(teams[k] for k in sorted(teams)),
            players=tuple(players[k] for k in sorted(players)),
            agents=tuple(agents[k] for k in sorted(agents)),
            maps=tuple(maps[k] for k in sorted(maps)),
            series=tuple(series_list),
            matches=tuple(matches),
            rounds=tuple(rounds),
            player_performances=tuple(performances),
            combat_events=tuple(combat_events),
            economy_events=tuple(economy_events),
            match_outcomes=tuple(match_outcomes),
        )
        return StlLoadedBundle(
            dataset=dataset,
            series_entries=tuple(entries),
            reconstructed=tuple(reconstructed_list),
            supplements=tuple(supplements_list),
            ability_observations=tuple(ability_observations),
            weapon_observations=tuple(weapon_observations),
            cast_telemetry=tuple(cast_telemetry),
            complete_round_ids=tuple(sorted(complete_round_ids)),
            unsupported_event_counts=dict(sorted(unsupported_totals.items())),
            anomalies=tuple(anomalies),
        )
