"""Evidence-preserving tactical analysis using only existing domain fields."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime

from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import (
    CombatEvent,
    CombatEventType,
    Dataset,
    Match,
    PlayerPerformance,
    Round,
    Series,
    Side,
    SourceLabel,
)
from stratx.intelligence.engine import IntelligenceEngine
from stratx.intelligence.tactical.models import (
    RoundTimeline,
    TacticalCapability,
    TacticalComparison,
    TacticalEvidence,
    TacticalFilters,
    TacticalMetric,
    TacticalProfile,
    TacticalScoutingReport,
    TimelineEvent,
)

_EVIDENCE_LIMIT = 200
_WILSON_Z = 1.959963984540054
_MIN_DESCRIPTIVE_SAMPLE = 5

_CAPABILITIES = (
    TacticalCapability(
        capability="team_series_game_round_and_side_rates",
        status="SUPPORTED_INTERNAL_CONTRACT",
        required_evidence="Completed series, matches, rounds, outcomes, and explicit team sides.",
        limitation="Internal contract support is not GRID schema or real-data validation.",
    ),
    TacticalCapability(
        capability="opening_engagements_and_conversion",
        status="SUPPORTED_INTERNAL_CONTRACT",
        required_evidence="Timestamped ordered kill events linked to players and rounds.",
        limitation="The dataset does not establish event completeness or player tactical roles.",
    ),
    TacticalCapability(
        capability="round_duration_and_recorded_event_timing",
        status="SUPPORTED_INTERNAL_CONTRACT",
        required_evidence="Round boundaries and timestamped combat events.",
        limitation="Timing fields are internal contracts and are not verified GRID semantics.",
    ),
    TacticalCapability(
        capability="agent_selection_and_observed_composition_results",
        status="PARTIALLY_SUPPORTED_INTERNAL_CONTRACT",
        required_evidence=(
            "Player-match agent assignments with complete observed five-player lineups."
        ),
        limitation=("Results are descriptive associations, not causal composition effectiveness."),
    ),
    TacticalCapability(
        capability="economy_spend_and_outcome_association",
        status="PARTIALLY_SUPPORTED_INTERNAL_CONTRACT",
        required_evidence="Credits spent with a round reference and team outcome.",
        limitation="No patch-aware official buy categories or GRID economy mappings are verified.",
    ),
    TacticalCapability(
        capability="spike_plant_round_outcome",
        status="PARTIALLY_SUPPORTED_INTERNAL_CONTRACT",
        required_evidence="Recorded spike plant events linked to actor team and round result.",
        limitation="Plant outcome is not site preference or a measure of every attack attempt.",
    ),
    TacticalCapability(
        capability="site_preference_and_site_conversion",
        status="BLOCKED_MISSING_DATA",
        required_evidence="Verified site identifiers or plant coordinates with map/site mapping.",
        limitation="CombatEvent has no site or coordinate field; no site inference is made.",
    ),
    TacticalCapability(
        capability="position_heatmaps_map_control_and_rotations",
        status="BLOCKED_MISSING_DATA",
        required_evidence=(
            "Verified map coordinates, transforms, region mappings, and observation cadence."
        ),
        limitation=(
            "No positions or map-region contract exists; transitions/control are not inferred."
        ),
    ),
    TacticalCapability(
        capability="retake_success_and_post_plant_phase_analysis",
        status="UNSUPPORTED_INTERNAL_CONTRACT",
        required_evidence=(
            "Verified retake attempts, game-state transitions, and completion semantics."
        ),
        limitation=(
            "A plant event and round result do not identify retake attempts or phase state."
        ),
    ),
    TacticalCapability(
        capability="round_phase_segmentation",
        status="UNSUPPORTED_INTERNAL_CONTRACT",
        required_evidence=(
            "Verified game-state transitions or documented configurable phase thresholds."
        ),
        limitation="The engine reports event timing but does not assign tactical phase labels.",
    ),
    TacticalCapability(
        capability="map_pick_selection_preference",
        status="BLOCKED_MISSING_DATA",
        required_evidence="Verified map veto or selection records.",
        limitation="Match participation is not a map pick/ban record.",
    ),
)


class TacticalEngine:
    """Calculate deterministic, source-labelled metrics over validated datasets."""

    def __init__(self, *, minimum_sample: int = _MIN_DESCRIPTIVE_SAMPLE) -> None:
        if minimum_sample < 1:
            raise ValueError("minimum_sample must be positive")
        self.minimum_sample = minimum_sample

    def capabilities(self) -> tuple[TacticalCapability, ...]:
        """Return supported and blocked tactical areas for the current model contract."""
        return _CAPABILITIES

    def profile(
        self,
        dataset: Dataset,
        team_id: str,
        *,
        filters: TacticalFilters | None = None,
        dataset_id: str | None = None,
    ) -> TacticalProfile:
        """Build a team profile; side/outcome/economy filters apply to round metrics."""
        active_filters = filters or TacticalFilters(team_id=team_id)
        if active_filters.team_id is not None and active_filters.team_id != team_id:
            raise ValueError("team_id conflicts with filters.team_id")
        if team_id not in {team.id for team in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        if active_filters.opponent_id == team_id:
            raise ValueError("opponent_id must differ from team_id")
        if active_filters.opponent_id and active_filters.opponent_id not in {
            team.id for team in dataset.teams
        }:
            raise ValueError(f"unknown opponent id: {active_filters.opponent_id}")
        actual_dataset_id = _dataset_version(dataset)
        if dataset_id is not None and dataset_id != actual_dataset_id:
            raise ValueError("dataset_id does not match the supplied dataset content")
        resolved_dataset_id = dataset_id or actual_dataset_id
        series_filters = _applicable_filters(
            active_filters, include_map=False, include_agents=False
        )
        game_filters = _applicable_filters(active_filters, include_map=True, include_agents=True)
        series = self._select_series(dataset, team_id, active_filters)
        series_ids = {record.id for record in series}
        matches = [
            record
            for record in dataset.matches
            if record.completed
            and record.series_id in series_ids
            and (active_filters.map_id is None or record.map_id == active_filters.map_id)
        ]
        matches = self._filter_matches_by_agents(dataset, matches, team_id, active_filters)
        if active_filters.map_id and active_filters.map_id not in {row.id for row in dataset.maps}:
            raise ValueError(f"unknown map id: {active_filters.map_id}")
        match_ids = {record.id for record in matches}
        all_rounds = [record for record in dataset.rounds if record.match_id in match_ids]
        rounds = self._filter_rounds(dataset, all_rounds, team_id, active_filters)
        match_by_id = {record.id: record for record in matches}
        round_ids = {record.id for record in rounds}
        metrics: list[TacticalMetric] = []

        completed_series = [record for record in series if record.id in series_ids]
        metrics.append(
            self._proportion(
                dataset,
                "series_win_rate",
                sum(record.winner_team_id == team_id for record in completed_series),
                len(completed_series),
                eligible_count=len(completed_series),
                formula="completed series won / completed series played",
                dataset_id=resolved_dataset_id,
                series_ids=(record.id for record in completed_series),
                filters=series_filters,
                limitations=(
                    "Historical descriptive rate; opponent and tournament context may differ.",
                ),
            )
        )
        maps_by_id = {record.id: record for record in dataset.maps}
        for map_id in sorted({record.map_id for record in matches}):
            map_matches = [record for record in matches if record.map_id == map_id]
            metrics.append(
                self._proportion(
                    dataset,
                    f"map_win_rate:{map_id}",
                    sum(record.winner_team_id == team_id for record in map_matches),
                    len(map_matches),
                    eligible_count=len(map_matches),
                    formula="completed games won on map / completed games played on map",
                    dataset_id=resolved_dataset_id,
                    series_ids=(record.series_id for record in map_matches),
                    match_ids=(record.id for record in map_matches),
                    filters=game_filters,
                    limitations=(
                        f"Participation on {maps_by_id[map_id].name} does not establish "
                        "map selection preference.",
                        "Map rates are descriptive and context may differ across samples.",
                    ),
                )
            )
        metrics.append(
            self._proportion(
                dataset,
                "game_win_rate",
                sum(record.winner_team_id == team_id for record in matches),
                len(matches),
                eligible_count=len(matches),
                formula="completed games won / completed games played",
                dataset_id=resolved_dataset_id,
                series_ids=(record.series_id for record in matches),
                match_ids=match_ids,
                filters=game_filters,
                limitations=(
                    "Games are clustered within series; Wilson intervals do not model clustering.",
                ),
            )
        )
        metrics.append(
            self._proportion(
                dataset,
                "round_win_rate",
                sum(record.winner_team_id == team_id for record in rounds),
                len(rounds),
                eligible_count=len(rounds),
                formula="rounds won / rounds included by applicable round filters",
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in rounds),
                match_ids=(r.match_id for r in rounds),
                round_ids=round_ids,
                filters=active_filters,
                limitations=("Rounds within a game/series are not independent observations.",),
            )
        )

        for side in (Side.ATTACK, Side.DEFENCE):
            side_rounds = [r for r in rounds if r.team_sides[team_id] is side]
            metrics.append(
                self._proportion(
                    dataset,
                    f"{side.value.lower()}_round_win_rate",
                    sum(r.winner_team_id == team_id for r in side_rounds),
                    len(side_rounds),
                    eligible_count=len(side_rounds),
                    formula=(
                        f"{side.value.lower()} rounds won / observed {side.value.lower()} rounds"
                    ),
                    dataset_id=resolved_dataset_id,
                    series_ids=(match_by_id[r.match_id].series_id for r in side_rounds),
                    match_ids=(r.match_id for r in side_rounds),
                    round_ids=(r.id for r in side_rounds),
                    filters=active_filters,
                    limitations=(
                        "Uses explicit internal side assignments; GRID side semantics are "
                        "unverified.",
                    ),
                )
            )

        resolver = HistoricalTeamResolver(dataset)
        kill_events_by_round: dict[str, list[CombatEvent]] = defaultdict(list)
        event_by_round: dict[str, list[CombatEvent]] = defaultdict(list)
        for event in dataset.combat_events:
            if event.round_id in round_ids:
                event_by_round[event.round_id].append(event)
                if event.event_type is CombatEventType.KILL:
                    kill_events_by_round[event.round_id].append(event)
        first_kills: dict[str, CombatEvent] = {}
        first_killer_teams: dict[str, str] = {}
        for round_id, events in kill_events_by_round.items():
            ordered = sorted(events, key=lambda event: (event.timestamp, event.sequence, event.id))
            round_match_id = ordered[0].match_id
            killer_team_id = resolver.resolve_team_id(
                ordered[0].actor_player_id, match_id=round_match_id
            )
            if killer_team_id is not None:
                first_kills[round_id] = ordered[0]
                first_killer_teams[round_id] = killer_team_id

        team_opening_rounds = [r for r in rounds if first_killer_teams.get(r.id) == team_id]
        enemy_opening_rounds = [
            r for r in rounds if first_killer_teams.get(r.id) not in {None, team_id}
        ]
        event_ids_for_first = [first_kills[r.id].id for r in rounds if r.id in first_kills]
        metrics.append(
            self._proportion(
                dataset,
                "first_kill_round_conversion",
                sum(r.winner_team_id == team_id for r in team_opening_rounds),
                len(team_opening_rounds),
                eligible_count=len(rounds),
                observed_count=len(first_kills),
                formula=(
                    "rounds won after team's recorded first kill / rounds with team's first kill"
                ),
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in team_opening_rounds),
                match_ids=(r.match_id for r in team_opening_rounds),
                round_ids=(r.id for r in team_opening_rounds),
                event_ids=(first_kills[r.id].id for r in team_opening_rounds),
                filters=active_filters,
                limitations=(
                    "Only rounds with a recorded kill are observed; event completeness "
                    "is not known.",
                    "Wilson interval does not account for within-series dependence.",
                ),
            )
        )
        metrics.append(
            self._proportion(
                dataset,
                "round_recovery_after_first_death",
                sum(r.winner_team_id == team_id for r in enemy_opening_rounds),
                len(enemy_opening_rounds),
                eligible_count=len(rounds),
                observed_count=len(first_kills),
                formula=(
                    "rounds won after opponent's recorded first kill / rounds with "
                    "opponent's first kill"
                ),
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in enemy_opening_rounds),
                match_ids=(r.match_id for r in enemy_opening_rounds),
                round_ids=(r.id for r in enemy_opening_rounds),
                event_ids=(first_kills[r.id].id for r in enemy_opening_rounds),
                filters=active_filters,
                limitations=(
                    "Describes round outcomes; it does not measure a tactical recovery mechanism.",
                ),
            )
        )
        metrics.append(
            self._average(
                dataset,
                "time_to_first_kill_seconds",
                (
                    (first_kills[r.id].timestamp - r.started_at).total_seconds()
                    for r in rounds
                    if r.id in first_kills
                ),
                eligible_count=len(rounds),
                observed_count=len(first_kills),
                formula="mean(recorded first kill timestamp - round start timestamp)",
                dataset_id=resolved_dataset_id,
                series_ids=(
                    match_by_id[r.match_id].series_id for r in rounds if r.id in first_kills
                ),
                match_ids=(r.match_id for r in rounds if r.id in first_kills),
                round_ids=first_kills,
                event_ids=event_ids_for_first,
                filters=active_filters,
                limitations=(
                    "Recorded first-kill timing only; not a tactical phase or intent label.",
                ),
            )
        )

        plant_rounds: list[Round] = []
        plant_event_ids: list[str] = []
        for round_record in rounds:
            plants = [
                event
                for event in event_by_round.get(round_record.id, ())
                if event.event_type is CombatEventType.SPIKE_PLANT
                and resolver.resolve_team_id(event.actor_player_id, match_id=event.match_id)
                == team_id
                and round_record.team_sides[team_id] is Side.ATTACK
            ]
            if plants:
                plant_rounds.append(round_record)
                plant_event_ids.extend(event.id for event in plants)
        metrics.append(
            self._proportion(
                dataset,
                "round_win_after_recorded_spike_plant",
                sum(r.winner_team_id == team_id for r in plant_rounds),
                len(plant_rounds),
                eligible_count=len(rounds),
                observed_count=len(plant_rounds),
                formula=(
                    "rounds won with a recorded team spike plant / rounds with a "
                    "recorded team spike plant"
                ),
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in plant_rounds),
                match_ids=(r.match_id for r in plant_rounds),
                round_ids=(r.id for r in plant_rounds),
                event_ids=plant_event_ids,
                filters=active_filters,
                limitations=(
                    "This is not site preference and excludes attacks without a recorded plant.",
                    "The result does not identify a retake or post-plant phase.",
                ),
            )
        )

        pistol_rounds = [r for r in rounds if r.is_pistol]
        metrics.append(
            self._proportion(
                dataset,
                "pistol_round_win_rate",
                sum(r.winner_team_id == team_id for r in pistol_rounds),
                len(pistol_rounds),
                eligible_count=len(pistol_rounds),
                formula="pistol rounds won / observed pistol rounds",
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in pistol_rounds),
                match_ids=(r.match_id for r in pistol_rounds),
                round_ids=(r.id for r in pistol_rounds),
                filters=active_filters,
                limitations=("Pistol classification is taken from the internal fixture contract.",),
            )
        )

        economy_rows = [
            event
            for event in dataset.economy_events
            if event.round_id in round_ids and event.team_id == team_id
        ]
        economy_by_round = {event.round_id: event for event in economy_rows}
        economy_rounds = [r for r in rounds if r.id in economy_by_round]
        economy_event_ids = [economy_by_round[r.id].id for r in economy_rounds]
        metrics.append(
            self._average(
                dataset,
                "average_recorded_credits_spent",
                (float(economy_by_round[r.id].credits_spent) for r in economy_rounds),
                eligible_count=len(rounds),
                observed_count=len(economy_rounds),
                formula="mean recorded credits_spent for team-round economy records",
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in economy_rounds),
                match_ids=(r.match_id for r in economy_rounds),
                round_ids=(r.id for r in economy_rounds),
                event_ids=economy_event_ids,
                filters=active_filters,
                limitations=(
                    "Credits and purchase semantics are internal; no official buy tier "
                    "is inferred.",
                ),
            )
        )
        metrics.append(
            self._proportion(
                dataset,
                "round_win_rate_with_recorded_economy",
                sum(r.winner_team_id == team_id for r in economy_rounds),
                len(economy_rounds),
                eligible_count=len(rounds),
                observed_count=len(economy_rounds),
                formula="rounds won with a team economy record / rounds with a team economy record",
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in economy_rounds),
                match_ids=(r.match_id for r in economy_rounds),
                round_ids=(r.id for r in economy_rounds),
                event_ids=economy_event_ids,
                filters=active_filters,
                limitations=(
                    "Descriptive association only; no economy tier or causal effect is inferred.",
                ),
            )
        )

        durations = [(r.ended_at - r.started_at).total_seconds() for r in rounds]
        metrics.append(
            self._average(
                dataset,
                "average_round_duration_seconds",
                durations,
                eligible_count=len(rounds),
                observed_count=len(durations),
                formula="mean(round ended_at - round started_at)",
                dataset_id=resolved_dataset_id,
                series_ids=(match_by_id[r.match_id].series_id for r in rounds),
                match_ids=(r.match_id for r in rounds),
                round_ids=round_ids,
                filters=active_filters,
                limitations=(
                    "Internal round boundaries are not verified against GRID event semantics.",
                ),
            )
        )

        team_performances = [
            row
            for row in dataset.player_performances
            if row.match_id in match_ids
            and resolver.resolve_team_id(
                row.player_id, match_id=row.match_id, explicit_team_id=row.team_id
            )
            == team_id
        ]
        agent_counts = Counter(row.agent_id for row in team_performances)
        performance_count = len(team_performances)
        for agent_id, count in sorted(agent_counts.items()):
            metrics.append(
                self._proportion(
                    dataset,
                    f"agent_selection_rate:{agent_id}",
                    count,
                    performance_count,
                    eligible_count=performance_count,
                    formula="player-map selections of agent / observed team player-map selections",
                    dataset_id=resolved_dataset_id,
                    series_ids=(match_by_id[row.match_id].series_id for row in team_performances),
                    match_ids=(row.match_id for row in team_performances),
                    filters=active_filters,
                    limitations=(
                        "Selection frequency is not evidence of agent effectiveness or role.",
                    ),
                )
            )

        profiles_by_match: dict[str, list[PlayerPerformance]] = defaultdict(list)
        for row in team_performances:
            profiles_by_match[row.match_id].append(row)
        composition_rounds: dict[tuple[str, ...], list[Match]] = defaultdict(list)
        for match_id, rows in profiles_by_match.items():
            # Only a complete, observed five-player composition gets a composition key.
            if (
                len(rows) == 5
                and len({row.player_id for row in rows}) == 5
                and len({row.agent_id for row in rows}) == 5
            ):
                composition = tuple(sorted(row.agent_id for row in rows))
                composition_rounds[composition].append(match_by_id[match_id])
        for composition, composition_matches in sorted(composition_rounds.items()):
            key = "+".join(composition)
            metrics.append(
                self._proportion(
                    dataset,
                    f"observed_composition_game_win_rate:{key}",
                    sum(match.winner_team_id == team_id for match in composition_matches),
                    len(composition_matches),
                    eligible_count=len(matches),
                    formula=(
                        "games won with observed five-player agent signature / games "
                        "with that signature"
                    ),
                    dataset_id=resolved_dataset_id,
                    series_ids=(match.series_id for match in composition_matches),
                    match_ids=(match.id for match in composition_matches),
                    filters=active_filters,
                    limitations=(
                        "Small-sample descriptive association; not composition effectiveness "
                        "or causality.",
                        "Roster and patch history are not time-versioned in the internal model.",
                    ),
                )
            )

        if dataset.source_label is SourceLabel.GRID_STL_OFFICIAL:
            profile_limitations = [
                "Computed from official Cloud9 STL starter snapshot under GRID_STL_OFFICIAL.",
                "Per-match historical roster attribution resolves player team switches.",
                "Use the DuckDB/Parquet corpus tactical service (`stratx scout ... --source stl`) "
                "for full 817-series coverage, economy tiers, spatial density, and baselines.",
                "Wilson intervals are descriptive and ignore series-clustered round correlation.",
            ]
        else:
            profile_limitations = [
                "All calculations use provider-independent records; no GRID mapping is verified.",
                "Synthetic/local results are demonstrations, not professional match evidence.",
                "Wilson intervals are descriptive and ignore series-clustered round correlation.",
            ]
        return TacticalProfile(
            source_label=dataset.source_label,
            dataset_id=resolved_dataset_id,
            team_id=team_id,
            team_name=next(team.name for team in dataset.teams if team.id == team_id),
            filters=active_filters,
            completed_series_count=len(completed_series),
            completed_game_count=len(matches),
            included_round_count=len(rounds),
            metrics=tuple(metrics),
            capabilities=self.capabilities(),
            limitations=tuple(profile_limitations),
        )

    def compare(
        self,
        dataset: Dataset,
        team_a_id: str,
        team_b_id: str,
        *,
        filters: TacticalFilters | None = None,
        dataset_id: str | None = None,
    ) -> TacticalComparison:
        """Compare two teams using the same explicit filters and dataset version."""
        if team_a_id == team_b_id:
            raise ValueError("team comparison requires two different teams")
        active_filters = filters or TacticalFilters()
        team_a_filters = active_filters.model_copy(update={"team_id": team_a_id})
        team_b_filters = active_filters.model_copy(update={"team_id": team_b_id})
        team_a = self.profile(dataset, team_a_id, filters=team_a_filters, dataset_id=dataset_id)
        team_b = self.profile(dataset, team_b_id, filters=team_b_filters, dataset_id=dataset_id)
        comparable = team_a.completed_game_count > 0 and team_b.completed_game_count > 0
        return TacticalComparison(
            source_label=dataset.source_label,
            dataset_id=team_a.dataset_id,
            team_a=team_a,
            team_b=team_b,
            comparable=comparable,
            limitations=(
                "Identical filters do not guarantee equivalent opponents, tournaments, "
                "patches, or rosters.",
                "A missing metric is unavailable evidence, not a zero-valued result.",
                "This descriptive comparison is not a prediction or tactical recommendation.",
            ),
        )

    def round_timeline(
        self,
        dataset: Dataset,
        *,
        series_id: str,
        match_id: str,
        round_id: str,
        dataset_id: str | None = None,
    ) -> RoundTimeline:
        """Return observed round boundaries and combat events in deterministic order."""
        match = next((row for row in dataset.matches if row.id == match_id), None)
        round_record = next((row for row in dataset.rounds if row.id == round_id), None)
        series = next((row for row in dataset.series if row.id == series_id), None)
        if match is None or round_record is None or series is None:
            raise ValueError("series, match, or round identifier is unknown")
        if match.series_id != series_id or round_record.match_id != match_id:
            raise ValueError("round, match, and series identifiers do not form one relationship")
        actual_dataset_id = _dataset_version(dataset)
        if dataset_id is not None and dataset_id != actual_dataset_id:
            raise ValueError("dataset_id does not match the supplied dataset content")
        resolved_dataset_id = dataset_id or actual_dataset_id
        timeline: list[TimelineEvent] = [
            TimelineEvent(
                kind="ROUND_START",
                occurred_at=round_record.started_at,
                relative_seconds=0.0,
                sequence=0,
            )
        ]
        round_events = [event for event in dataset.combat_events if event.round_id == round_id]
        for event in round_events:
            timeline.append(
                TimelineEvent(
                    event_id=event.id,
                    kind="COMBAT_EVENT",
                    occurred_at=event.timestamp,
                    relative_seconds=(event.timestamp - round_record.started_at).total_seconds(),
                    sequence=event.sequence,
                    actor_player_id=event.actor_player_id,
                    target_player_id=event.target_player_id,
                    event_type=event.event_type.value,
                )
            )
        timeline.append(
            TimelineEvent(
                kind="ROUND_END",
                occurred_at=round_record.ended_at,
                relative_seconds=(round_record.ended_at - round_record.started_at).total_seconds(),
                sequence=max((event.sequence for event in round_events), default=0) + 1,
            )
        )
        timeline.sort(key=lambda event: (event.occurred_at, event.sequence, event.event_id or ""))
        timeline_evidence = _evidence(
            dataset,
            resolved_dataset_id,
            (series_id,),
            (match_id,),
            (round_id,),
            (event.id for event in round_events),
        )
        return RoundTimeline(
            source_label=dataset.source_label,
            dataset_id=resolved_dataset_id,
            series_id=series_id,
            match_id=match_id,
            round_id=round_id,
            round_number=round_record.number,
            winner_team_id=round_record.winner_team_id,
            events=tuple(timeline),
            evidence=timeline_evidence,
            limitations=(
                "This timeline contains only recorded contract fields; it is not a "
                "complete gameplay replay.",
                "No positions, intermediate movement, or unobserved game states are generated.",
            ),
        )

    def report(
        self,
        dataset: Dataset,
        team_id: str,
        *,
        filters: TacticalFilters | None = None,
        dataset_id: str | None = None,
    ) -> TacticalScoutingReport:
        """Assemble deterministic profile and legacy rule screens without LLM use."""
        active_filters = filters or TacticalFilters(team_id=team_id)
        profile = self.profile(dataset, team_id, filters=active_filters, dataset_id=dataset_id)
        filter_values = active_filters.model_dump(
            exclude={"team_id"}, exclude_none=True, exclude_defaults=True
        )
        patterns = (
            IntelligenceEngine().patterns(dataset, team_id, dataset_id=profile.dataset_id)
            if not filter_values
            else ()
        )
        pattern_payload = tuple(pattern.model_dump(mode="json") for pattern in patterns)
        pattern_scope_notice = (
            ()
            if not filter_values
            else (
                "Existing rule screens were omitted because they do not accept "
                "this report's filters.",
            )
        )
        return TacticalScoutingReport(
            source_label=dataset.source_label,
            dataset_id=profile.dataset_id,
            profile=profile,
            patterns=pattern_payload,
            limitations=profile.limitations
            + (
                "Existing rule screens are threshold-based prompts, not confirmed tactical "
                "weaknesses.",
                "No unsupported site, rotation, positional, map-control, utility, or "
                "causal claims are produced.",
            )
            + pattern_scope_notice,
        )

    def _select_series(
        self, dataset: Dataset, team_id: str, filters: TacticalFilters
    ) -> list[Series]:
        tournament_ids = {row.id for row in dataset.tournaments}
        if filters.tournament_id and filters.tournament_id not in tournament_ids:
            raise ValueError(f"unknown tournament id: {filters.tournament_id}")
        if filters.round_winner_team_id and filters.round_winner_team_id not in {
            team.id for team in dataset.teams
        }:
            raise ValueError(f"unknown round winner team id: {filters.round_winner_team_id}")
        series_ids = {row.id for row in dataset.series}
        if filters.series_id and filters.series_id not in series_ids:
            raise ValueError(f"unknown series id: {filters.series_id}")
        output: list[Series] = []
        for record in dataset.series:
            if not record.completed or team_id not in record.team_ids:
                continue
            if filters.opponent_id and filters.opponent_id not in record.team_ids:
                continue
            if filters.tournament_id and record.tournament_id != filters.tournament_id:
                continue
            if filters.series_id and record.id != filters.series_id:
                continue
            if filters.starts_after or filters.starts_before:
                if record.starts_at is None:
                    continue
                if filters.starts_after and record.starts_at < filters.starts_after:
                    continue
                if filters.starts_before and record.starts_at > filters.starts_before:
                    continue
            output.append(record)
        ordered = sorted(output, key=lambda row: (row.starts_at or _MIN_TIME, row.id))
        if filters.last_series is not None:
            ordered = ordered[-filters.last_series :]
        return ordered

    @staticmethod
    def _filter_matches_by_agents(
        dataset: Dataset,
        matches: list[Match],
        team_id: str,
        filters: TacticalFilters,
    ) -> list[Match]:
        if not filters.agent_ids:
            return matches
        known_agents = {agent.id for agent in dataset.agents}
        unknown = set(filters.agent_ids) - known_agents
        if unknown:
            raise ValueError(f"unknown agent id: {sorted(unknown)[0]}")
        resolver = HistoricalTeamResolver(dataset)
        match_agents: dict[str, set[str]] = defaultdict(set)
        for performance in dataset.player_performances:
            resolved_team = resolver.resolve_team_id(
                performance.player_id,
                match_id=performance.match_id,
                explicit_team_id=performance.team_id,
            )
            if resolved_team == team_id:
                match_agents[performance.match_id].add(performance.agent_id)
        requested = set(filters.agent_ids)
        return [match for match in matches if requested <= match_agents.get(match.id, set())]

    @staticmethod
    def _filter_rounds(
        dataset: Dataset,
        rounds: list[Round],
        team_id: str,
        filters: TacticalFilters,
    ) -> list[Round]:
        output = [
            record
            for record in rounds
            if (filters.side is None or record.team_sides[team_id] is filters.side)
            and (
                filters.round_winner_team_id is None
                or record.winner_team_id == filters.round_winner_team_id
            )
        ]
        if filters.economy_spend_min is not None or filters.economy_spend_max is not None:
            matching_round_ids = {
                event.round_id
                for event in dataset.economy_events
                if event.team_id == team_id
                and (
                    filters.economy_spend_min is None
                    or event.credits_spent >= filters.economy_spend_min
                )
                and (
                    filters.economy_spend_max is None
                    or event.credits_spent <= filters.economy_spend_max
                )
            }
            output = [record for record in output if record.id in matching_round_ids]
        return sorted(
            output, key=lambda record: (record.started_at, record.match_id, record.number)
        )

    def _proportion(
        self,
        dataset: Dataset,
        name: str,
        numerator: int,
        denominator: int,
        *,
        eligible_count: int,
        formula: str,
        dataset_id: str,
        filters: TacticalFilters,
        observed_count: int | None = None,
        series_ids: Iterable[str] = (),
        match_ids: Iterable[str] = (),
        round_ids: Iterable[str] = (),
        event_ids: Iterable[str] = (),
        limitations: tuple[str, ...] = (),
    ) -> TacticalMetric:
        sample_count = denominator
        return TacticalMetric(
            name=name,
            value=(numerator / denominator if denominator else None),
            numerator=float(numerator),
            denominator=float(denominator),
            formula=formula,
            sample_count=sample_count,
            eligible_count=eligible_count,
            observation_coverage=(
                min(
                    1.0,
                    (observed_count if observed_count is not None else denominator)
                    / eligible_count,
                )
                if eligible_count
                else None
            ),
            wilson_95_interval=_wilson_interval(numerator, denominator) if denominator else None,
            reliability=(
                "DESCRIPTIVE_ONLY"
                if denominator >= self.minimum_sample
                else "INSUFFICIENT_EVIDENCE"
            ),
            evidence=_evidence(
                dataset,
                dataset_id,
                series_ids,
                match_ids,
                round_ids,
                event_ids,
            ),
            filters=filters,
            limitations=limitations,
        )

    def _average(
        self,
        dataset: Dataset,
        name: str,
        values: Iterable[float],
        *,
        eligible_count: int,
        observed_count: int,
        formula: str,
        dataset_id: str,
        filters: TacticalFilters,
        series_ids: Iterable[str] = (),
        match_ids: Iterable[str] = (),
        round_ids: Iterable[str] = (),
        event_ids: Iterable[str] = (),
        limitations: tuple[str, ...] = (),
    ) -> TacticalMetric:
        values_tuple = tuple(values)
        total = sum(values_tuple)
        count = len(values_tuple)
        return TacticalMetric(
            name=name,
            value=(total / count if count else None),
            numerator=(total if count else None),
            denominator=(float(count) if count else None),
            formula=formula,
            sample_count=count,
            eligible_count=eligible_count,
            observation_coverage=(observed_count / eligible_count if eligible_count else None),
            wilson_95_interval=None,
            reliability=(
                "DESCRIPTIVE_ONLY" if count >= self.minimum_sample else "INSUFFICIENT_EVIDENCE"
            ),
            evidence=_evidence(
                dataset,
                dataset_id,
                series_ids,
                match_ids,
                round_ids,
                event_ids,
            ),
            filters=filters,
            limitations=limitations,
        )


def _wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson score interval for a binomial proportion."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval requires 0 <= successes <= positive trials")
    proportion = successes / trials
    z_squared = _WILSON_Z**2
    denominator = 1 + z_squared / trials
    center = (proportion + z_squared / (2 * trials)) / denominator
    margin = (
        _WILSON_Z
        * math.sqrt(proportion * (1 - proportion) / trials + z_squared / (4 * trials**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _applicable_filters(
    filters: TacticalFilters,
    *,
    include_map: bool,
    include_agents: bool,
) -> TacticalFilters:
    updates: dict[str, object] = {
        "side": None,
        "round_winner_team_id": None,
        "economy_spend_min": None,
        "economy_spend_max": None,
    }
    if not include_map:
        updates["map_id"] = None
    if not include_agents:
        updates["agent_ids"] = ()
    return filters.model_copy(update=updates)


def _evidence(
    dataset: Dataset,
    dataset_id: str,
    series_ids: Iterable[str] = (),
    match_ids: Iterable[str] = (),
    round_ids: Iterable[str] = (),
    event_ids: Iterable[str] = (),
) -> TacticalEvidence:
    def bounded(values: Iterable[str]) -> tuple[tuple[str, ...], bool]:
        result = tuple(sorted(set(values)))
        return result[:_EVIDENCE_LIMIT], len(result) > _EVIDENCE_LIMIT

    series, series_truncated = bounded(series_ids)
    matches, matches_truncated = bounded(match_ids)
    rounds, rounds_truncated = bounded(round_ids)
    events, events_truncated = bounded(event_ids)
    return TacticalEvidence(
        source_label=dataset.source_label,
        dataset_id=dataset_id,
        series_ids=series,
        match_ids=matches,
        round_ids=rounds,
        event_ids=events,
        truncated=series_truncated or matches_truncated or rounds_truncated or events_truncated,
    )


def _dataset_version(dataset: Dataset) -> str:
    payload = json.dumps(
        dataset.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_MIN_TIME = datetime.min.replace(tzinfo=UTC)
