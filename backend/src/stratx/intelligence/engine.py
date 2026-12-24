"""Rule-based, descriptive intelligence built only from validated internal records."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Literal, cast

from stratx.analytics.engine import AnalyticsEngine, MetricValue
from stratx.domain.attribution import HistoricalTeamResolver
from stratx.domain.models import (
    CombatEvent,
    CombatEventType,
    Dataset,
    Match,
    PlayerPerformance,
    Side,
    SourceLabel,
)
from stratx.intelligence.models import (
    CoachingRecommendation,
    EvidenceMetric,
    EvidenceReference,
    MapIntelligence,
    MapMatchupComparison,
    PlayerIntelligence,
    PlayerSlice,
    PlayerTrendPoint,
    ScoutingReport,
    TacticalPattern,
    TeamIntelligence,
    TeamMapPerformance,
)

_MIN_SIDE_ROUNDS = 8
_MIN_MAP_GAMES = 3
_MIN_PISTOL_ROUNDS = 3
_RATE_SCREEN = 0.45


class IntelligenceEngine:
    """Produce reproducible summaries and coaching investigation prompts."""

    def __init__(self) -> None:
        self.analytics = AnalyticsEngine()

    def team(
        self, dataset: Dataset, team_id: str, *, dataset_id: str | None = None
    ) -> TeamIntelligence:
        """Summarize supported team, side, map, agent-selection and player evidence."""
        team = next((record for record in dataset.teams if record.id == team_id), None)
        if team is None:
            raise ValueError(f"unknown team id: {team_id}")
        summary = self.analytics.summarize_team(dataset, team_id)
        completed_series = [
            record for record in dataset.series if record.completed and team_id in record.team_ids
        ]
        dated_series = sorted(
            (record for record in completed_series if record.starts_at is not None),
            key=lambda record: (record.starts_at, record.id),
        )
        recent_series = dated_series[-3:]
        recent_wins = sum(record.winner_team_id == team_id for record in recent_series)
        team_map_performance = tuple(
            performance
            for map_record in sorted(dataset.maps, key=lambda record: record.id)
            if (performance := _map_performance(dataset, team_id, map_record.id)) is not None
        )
        rates = [
            item
            for item in team_map_performance
            if item.map_win_rate.value is not None and item.completed_maps > 0
        ]
        map_rates = [value for item in rates if (value := item.map_win_rate.value) is not None]
        best_rate = max(map_rates, default=None)
        worst_rate = min(map_rates, default=None)
        strongest = tuple(item.map_id for item in rates if item.map_win_rate.value == best_rate)
        weakest = tuple(item.map_id for item in rates if item.map_win_rate.value == worst_rate)

        match_ids = {
            match.id for match in dataset.matches if match.completed and team_id in match.team_ids
        }
        resolver = HistoricalTeamResolver(dataset)
        player_kills: Counter[str] = Counter()
        players_with_missing_kills: set[str] = set()
        for player_performance in dataset.player_performances:
            resolved_team = resolver.resolve_team_id(
                player_performance.player_id,
                match_id=player_performance.match_id,
                explicit_team_id=player_performance.team_id,
            )
            if player_performance.match_id in match_ids and resolved_team == team_id:
                if player_performance.kills is None:
                    players_with_missing_kills.add(player_performance.player_id)
                else:
                    player_kills[player_performance.player_id] += player_performance.kills
        for player_id in players_with_missing_kills:
            player_kills.pop(player_id, None)
        key_players = tuple(sorted(player_kills.items(), key=lambda item: (-item[1], item[0]))[:3])
        agent_names = {record.id: record.name for record in dataset.agents}
        agent_rates = {
            f"{agent_names.get(agent_id, agent_id)} [{agent_id}]": _from_metric(
                metric, sample_count=int(metric.denominator or 0)
            )
            for agent_id, metric in summary.agent_pick_rates.items()
        }
        team_matches = [match for match in dataset.matches if match.id in match_ids]
        team_round_ids = {record.id for record in dataset.rounds if record.match_id in match_ids}
        series_ids = {record.id for record in completed_series}
        return TeamIntelligence(
            source_label=dataset.source_label,
            team_id=team_id,
            team_name=team.name,
            completed_series=len(completed_series),
            series_win_rate=_from_metric(
                summary.series_win_rate, sample_count=len(completed_series)
            ),
            recent_series_win_rate=_metric(
                "recent_series_win_rate",
                float(recent_wins),
                float(len(recent_series)),
                "wins in last at most three dated completed series / available dated series",
            ),
            attack_round_win_rate=_from_metric(
                summary.attack_round_win_rate,
                sample_count=int(summary.attack_round_win_rate.denominator or 0),
            ),
            defence_round_win_rate=_from_metric(
                summary.defence_round_win_rate,
                sample_count=int(summary.defence_round_win_rate.denominator or 0),
            ),
            economy_efficiency=_from_metric(
                summary.economy_efficiency,
                sample_count=len(
                    [
                        event
                        for event in dataset.economy_events
                        if event.round_id in team_round_ids and event.team_id == team_id
                    ]
                ),
            ),
            agent_pick_rates=agent_rates,
            map_performance=team_map_performance,
            strongest_map_ids=strongest,
            weakest_map_ids=weakest,
            key_players_by_total_kills=key_players,
            evidence=_reference(
                dataset,
                dataset_id,
                series_ids=series_ids,
                match_ids={match.id for match in team_matches},
                round_ids=team_round_ids,
            ),
            limitations=_source_limitations(dataset.source_label)
            + (
                "Team and player membership is the static internal dataset contract.",
                "Recent results exclude undated series; player kill totals cover observed "
                "performance records and exclude players with missing kill values.",
            ),
        )

    def player(
        self, dataset: Dataset, player_id: str, *, dataset_id: str | None = None
    ) -> PlayerIntelligence:
        """Profile a player's observed summaries and map/agent slices without rating them."""
        player = next((record for record in dataset.players if record.id == player_id), None)
        if player is None:
            raise ValueError(f"unknown player id: {player_id}")
        summary = self.analytics.summarize_player(dataset, player_id)
        performances = [row for row in dataset.player_performances if row.player_id == player_id]
        matches = {record.id: record for record in dataset.matches}
        by_map: dict[str, list[PlayerPerformance]] = defaultdict(list)
        by_agent: dict[str, list[PlayerPerformance]] = defaultdict(list)
        for row in performances:
            match = matches.get(row.match_id)
            if match is not None:
                by_map[match.map_id].append(row)
            by_agent[row.agent_id].append(row)
        map_slices = tuple(
            _player_slice(group_id, rows) for group_id, rows in sorted(by_map.items())
        )
        agent_slices = tuple(
            _player_slice(group_id, rows) for group_id, rows in sorted(by_agent.items())
        )
        dated = [
            (matches[row.match_id].ends_at, row)
            for row in performances
            if row.match_id in matches
            and matches[row.match_id].completed
            and matches[row.match_id].ends_at is not None
        ]
        dated.sort(key=lambda item: (item[0], item[1].match_id))
        trend = tuple(
            PlayerTrendPoint(
                match_id=row.match_id,
                completed_at=completed_at,
                performance=_player_slice(row.match_id, [row]),
            )
            for completed_at, row in dated
            if completed_at is not None
        )
        recent_form = _player_slice(
            "last_up_to_three_completed_maps", [row for _, row in dated[-3:]]
        )
        ratios = [
            row.kills / row.deaths
            for row in performances
            if row.kills is not None and row.deaths is not None and row.deaths > 0
        ]
        match_ids = {row.match_id for row in performances}
        series_by_match = {match.id: match.series_id for match in dataset.matches}
        series_ids = {
            series_by_match[match_id] for match_id in match_ids if match_id in series_by_match
        }
        round_ids = {record.id for record in dataset.rounds if record.match_id in match_ids}
        return PlayerIntelligence(
            source_label=dataset.source_label,
            summary=summary,
            map_slices=map_slices,
            agent_slices=agent_slices,
            recent_form=recent_form,
            historical_trend=trend,
            kill_death_consistency_stddev=(statistics.pstdev(ratios) if len(ratios) >= 2 else None),
            consistency_sample_count=len(ratios),
            evidence=_reference(
                dataset,
                dataset_id,
                series_ids=series_ids,
                match_ids=match_ids,
                round_ids=round_ids,
            ),
            limitations=_source_limitations(dataset.source_label)
            + (
                "Consistency is the population standard deviation of observed per-map K/D ratios; "
                "zero-death maps are excluded.",
                "Recent form and trends exclude incomplete matches and matches without end times.",
                "No definitive skill rating or role adjustment is inferred.",
            ),
        )

    def maps(
        self, dataset: Dataset, *, dataset_id: str | None = None
    ) -> tuple[MapIntelligence, ...]:
        """Compare historical map, side, and agent-presence results by team."""
        reports: list[MapIntelligence] = []
        for map_record in sorted(dataset.maps, key=lambda record: record.id):
            team_performance = tuple(
                item
                for team in sorted(dataset.teams, key=lambda record: record.id)
                if (item := _map_performance(dataset, team.id, map_record.id)) is not None
            )
            map_matches = [
                match
                for match in dataset.matches
                if match.completed and match.map_id == map_record.id
            ]
            match_ids = {match.id for match in map_matches}
            series_ids = {match.series_id for match in map_matches}
            round_ids = {record.id for record in dataset.rounds if record.match_id in match_ids}
            reports.append(
                MapIntelligence(
                    source_label=dataset.source_label,
                    map_id=map_record.id,
                    map_name=map_record.name,
                    teams=team_performance,
                    evidence=_reference(
                        dataset,
                        dataset_id,
                        series_ids=series_ids,
                        match_ids=match_ids,
                        round_ids=round_ids,
                    ),
                    limitations=_source_limitations(dataset.source_label)
                    + (
                        "Agent-present map win rates are descriptive overlapping "
                        "groups, not agent effects.",
                        "Historical map rates are not future matchup probabilities "
                        "or ban/pick advice.",
                    ),
                )
            )
        return tuple(reports)

    def map_matchups(
        self,
        dataset: Dataset,
        team_a_id: str,
        team_b_id: str,
        *,
        dataset_id: str | None = None,
    ) -> tuple[MapMatchupComparison, ...]:
        """Compare two teams' historical map rates without treating gaps as forecasts."""
        known_teams = {team.id for team in dataset.teams}
        if team_a_id == team_b_id or team_a_id not in known_teams or team_b_id not in known_teams:
            raise ValueError("map matchup requires two distinct known team identifiers")
        comparisons: list[MapMatchupComparison] = []
        for map_record in sorted(dataset.maps, key=lambda record: record.id):
            team_a = _map_performance(dataset, team_a_id, map_record.id)
            team_b = _map_performance(dataset, team_b_id, map_record.id)
            if team_a is None or team_b is None:
                continue
            rate_a = team_a.map_win_rate.value
            rate_b = team_b.map_win_rate.value
            if (
                team_a.completed_maps >= _MIN_MAP_GAMES
                and team_b.completed_maps >= _MIN_MAP_GAMES
                and rate_a is not None
                and rate_b is not None
            ):
                sufficient = True
                difference = rate_a - rate_b
            else:
                sufficient = False
                difference = None
            map_matches = [
                match
                for match in dataset.matches
                if match.completed
                and match.map_id == map_record.id
                and (team_a_id in match.team_ids or team_b_id in match.team_ids)
            ]
            match_ids = {match.id for match in map_matches}
            series_ids = {match.series_id for match in map_matches}
            round_ids = {record.id for record in dataset.rounds if record.match_id in match_ids}
            comparisons.append(
                MapMatchupComparison(
                    source_label=dataset.source_label,
                    map_id=map_record.id,
                    map_name=map_record.name,
                    team_a=team_a,
                    team_b=team_b,
                    historical_rate_difference=EvidenceMetric(
                        name="team_a_minus_team_b_historical_map_win_rate",
                        value=difference,
                        numerator=difference,
                        denominator=1.0 if difference is not None else None,
                        formula=(
                            "Team A historical map win rate minus Team B historical map win rate"
                        ),
                        sample_count=team_a.completed_maps + team_b.completed_maps,
                        unavailable_reason=(
                            None if sufficient else "each team needs at least three completed maps"
                        ),
                    ),
                    comparison_status=(
                        "DESCRIPTIVE_COMPARISON" if sufficient else "INSUFFICIENT_EVIDENCE"
                    ),
                    evidence=_reference(
                        dataset,
                        dataset_id,
                        series_ids=series_ids,
                        match_ids=match_ids,
                        round_ids=round_ids,
                    ),
                    limitations=_source_limitations(dataset.source_label)
                    + (
                        "This is a historical rate contrast, not a predicted map outcome "
                        "or ban/pick recommendation.",
                        "Teams may have faced different opponents, rosters, patches, "
                        "and match contexts.",
                    ),
                )
            )
        return tuple(comparisons)

    def patterns(
        self, dataset: Dataset, team_id: str, *, dataset_id: str | None = None
    ) -> tuple[TacticalPattern, ...]:
        """Detect only fixed-threshold patterns whose underlying records are present."""
        team_report = self.team(dataset, team_id, dataset_id=dataset_id)
        summary = self.analytics.summarize_team(dataset, team_id)
        matches = [
            match for match in dataset.matches if match.completed and team_id in match.team_ids
        ]
        match_ids = {match.id for match in matches}
        series_ids = {match.series_id for match in matches}
        team_rounds = [record for record in dataset.rounds if record.match_id in match_ids]
        patterns: list[TacticalPattern] = []

        for side, metric in (
            ("attack", team_report.attack_round_win_rate),
            ("defence", team_report.defence_round_win_rate),
        ):
            if (
                metric.value is not None
                and metric.denominator is not None
                and metric.denominator >= _MIN_SIDE_ROUNDS
                and metric.value < _RATE_SCREEN
            ):
                side_rounds = [
                    record
                    for record in team_rounds
                    if record.team_sides[team_id]
                    is (Side.ATTACK if side == "attack" else Side.DEFENCE)
                ]
                patterns.append(
                    _pattern(
                        dataset,
                        dataset_id,
                        team_id,
                        f"low_{side}_round_conversion",
                        f"Historical {side}-side round conversion is below the "
                        "screening threshold.",
                        (metric,),
                        len(side_rounds),
                        _reference(
                            dataset,
                            dataset_id,
                            series_ids=series_ids,
                            match_ids=match_ids,
                            round_ids={record.id for record in side_rounds},
                        ),
                        (
                            f"Review the referenced {side}-side rounds with coach-defined context; "
                            "the rate alone does not identify a cause."
                        ),
                    )
                )

        pistol_rounds = [record for record in team_rounds if record.is_pistol]
        pistol_wins = sum(record.winner_team_id == team_id for record in pistol_rounds)
        pistol_losses = len(pistol_rounds) - pistol_wins
        if len(pistol_rounds) >= _MIN_PISTOL_ROUNDS and pistol_losses / len(pistol_rounds) > 0.5:
            pistol_metric = _metric(
                "pistol_round_loss_rate",
                float(pistol_losses),
                float(len(pistol_rounds)),
                "pistol rounds lost / observed pistol rounds",
            )
            patterns.append(
                _pattern(
                    dataset,
                    dataset_id,
                    team_id,
                    "repeated_pistol_losses",
                    "More than half of the observed pistol rounds were lost.",
                    (pistol_metric,),
                    len(pistol_rounds),
                    _reference(
                        dataset,
                        dataset_id,
                        series_ids=series_ids,
                        match_ids=match_ids,
                        round_ids={record.id for record in pistol_rounds},
                    ),
                    (
                        "Review the opening-round evidence and decision context; "
                        "this descriptive result does not establish an economy cause."
                    ),
                )
            )

        pistol_conversion = summary.pistol_round_conversion
        if (
            pistol_conversion.value is not None
            and pistol_conversion.denominator is not None
            and pistol_conversion.denominator >= _MIN_PISTOL_ROUNDS
            and pistol_conversion.value < 0.5
        ):
            rounds_by_match_number = {(row.match_id, row.number): row for row in team_rounds}
            pairs = [
                (row, next_round)
                for row in team_rounds
                if row.is_pistol and row.winner_team_id == team_id
                if (next_round := rounds_by_match_number.get((row.match_id, row.number + 1)))
                is not None
            ]
            pair_match_ids = {row.match_id for pair in pairs for row in pair}
            metric = _from_metric(
                pistol_conversion,
                sample_count=int(pistol_conversion.denominator),
            )
            patterns.append(
                _pattern(
                    dataset,
                    dataset_id,
                    team_id,
                    "low_post_pistol_conversion",
                    "The team won fewer than half of observed follow-up rounds "
                    "after winning a pistol round.",
                    (metric,),
                    metric.sample_count,
                    _reference(
                        dataset,
                        dataset_id,
                        series_ids={
                            match.series_id for match in matches if match.id in pair_match_ids
                        },
                        match_ids=pair_match_ids,
                        round_ids={row.id for pair in pairs for row in pair},
                    ),
                    (
                        "Review the recorded follow-up rounds and economy context; "
                        "the association is not a causal explanation."
                    ),
                )
            )

        first_conversion = _from_metric(
            summary.first_kill_round_conversion,
            sample_count=int(summary.first_kill_round_conversion.denominator or 0),
        )
        if (
            first_conversion.value is not None
            and first_conversion.denominator is not None
            and first_conversion.denominator >= 4
            and first_conversion.value < 0.5
        ):
            kills_by_round: dict[str, list[CombatEvent]] = defaultdict(list)
            for event in dataset.combat_events:
                if event.match_id in match_ids and event.event_type is CombatEventType.KILL:
                    kills_by_round[event.round_id].append(event)
            resolver = HistoricalTeamResolver(dataset)
            first_kill_round_ids = set()
            for round_id, events in kills_by_round.items():
                first = min(events, key=lambda event: (event.timestamp, event.sequence, event.id))
                if (
                    resolver.resolve_team_id(first.actor_player_id, match_id=first.match_id)
                    == team_id
                ):
                    first_kill_round_ids.add(round_id)
            first_match_ids = {
                row.match_id for row in team_rounds if row.id in first_kill_round_ids
            }
            patterns.append(
                _pattern(
                    dataset,
                    dataset_id,
                    team_id,
                    "low_first_kill_conversion",
                    "Fewer than half of rounds with an observed team first kill were converted.",
                    (first_conversion,),
                    first_conversion.sample_count,
                    _reference(
                        dataset,
                        dataset_id,
                        series_ids={
                            match.series_id for match in matches if match.id in first_match_ids
                        },
                        match_ids=first_match_ids,
                        round_ids=first_kill_round_ids,
                    ),
                    (
                        "Review rounds with an observed opening kill, without assuming "
                        "that the opening event alone caused the result."
                    ),
                )
            )

        patterns.extend(_map_inconsistency_patterns(dataset, team_id, dataset_id, matches))
        patterns.extend(_recent_decline_patterns(dataset, team_id, dataset_id))
        if dataset.source_label is SourceLabel.SYNTHETIC:
            patterns.extend(_player_concentration_patterns(dataset, team_id, dataset_id, matches))
        return tuple(patterns)

    def recommendations(
        self, dataset: Dataset, team_id: str, *, dataset_id: str | None = None
    ) -> tuple[CoachingRecommendation, ...]:
        """Translate each supported rule finding into a review prompt, not a promise."""
        return tuple(
            _recommendation(pattern)
            for pattern in self.patterns(dataset, team_id, dataset_id=dataset_id)
        )

    def scouting_report(
        self, dataset: Dataset, team_id: str, *, dataset_id: str | None = None
    ) -> ScoutingReport:
        """Generate a reproducible opponent report from current deterministic analytics."""
        team = self.team(dataset, team_id, dataset_id=dataset_id)
        patterns = self.patterns(dataset, team_id, dataset_id=dataset_id)
        recommendations = tuple(_recommendation(pattern) for pattern in patterns)
        return ScoutingReport(
            source_label=dataset.source_label,
            team=team,
            detected_patterns=patterns,
            recommendations=recommendations,
            evidence=team.evidence,
            limitations=_source_limitations(dataset.source_label)
            + (
                "Recommendations suggest video/data review or practice investigation; "
                "they do not guarantee improvement.",
                "No rotation, positioning, utility landing, or causal tactical "
                "conclusion is inferred.",
            ),
        )


def _map_performance(dataset: Dataset, team_id: str, map_id: str) -> TeamMapPerformance | None:
    matches = [
        match
        for match in dataset.matches
        if match.completed and match.map_id == map_id and team_id in match.team_ids
    ]
    match_ids = {match.id for match in matches}
    won_maps = sum(match.winner_team_id == team_id for match in matches)
    rounds = [record for record in dataset.rounds if record.match_id in match_ids]
    attack_rounds = [record for record in rounds if record.team_sides[team_id] is Side.ATTACK]
    defence_rounds = [record for record in rounds if record.team_sides[team_id] is Side.DEFENCE]
    resolver = HistoricalTeamResolver(dataset)
    performances = [
        row
        for row in dataset.player_performances
        if row.match_id in match_ids
        and resolver.resolve_team_id(
            row.player_id, match_id=row.match_id, explicit_team_id=row.team_id
        )
        == team_id
    ]
    agent_names = {agent.id: agent.name for agent in dataset.agents}
    present_agents = {row.agent_id for row in performances}
    agent_rates: dict[str, EvidenceMetric] = {}
    for agent_id in sorted(present_agents):
        agent_match_ids = {row.match_id for row in performances if row.agent_id == agent_id}
        # A map contributes once per match even when several teammates select the same agent.
        agent_matches = [match for match in matches if match.id in agent_match_ids]
        agent_wins = sum(match.winner_team_id == team_id for match in agent_matches)
        agent_rates[f"{agent_names.get(agent_id, agent_id)} [{agent_id}]"] = _metric(
            f"map_win_rate_with_agent:{agent_id}",
            float(agent_wins),
            float(len(agent_matches)),
            "team maps won where at least one player selected agent / team maps with agent present",
        )
    map_record = next((record for record in dataset.maps if record.id == map_id), None)
    if map_record is None:
        return None
    return TeamMapPerformance(
        team_id=team_id,
        map_id=map_id,
        map_name=map_record.name,
        completed_maps=len(matches),
        map_win_rate=_metric(
            "map_win_rate",
            float(won_maps),
            float(len(matches)),
            "completed maps won / completed maps played on map",
        ),
        attack_round_win_rate=_metric(
            "attack_round_win_rate",
            float(sum(record.winner_team_id == team_id for record in attack_rounds)),
            float(len(attack_rounds)),
            "attack rounds won / observed attack rounds on map",
        ),
        defence_round_win_rate=_metric(
            "defence_round_win_rate",
            float(sum(record.winner_team_id == team_id for record in defence_rounds)),
            float(len(defence_rounds)),
            "defence rounds won / observed defence rounds on map",
        ),
        agent_present_map_win_rates=agent_rates,
    )


def _player_slice(group_id: str, rows: list[PlayerPerformance]) -> PlayerSlice:
    complete_kills = _sum_complete(row.kills for row in rows)
    complete_deaths = _sum_complete(row.deaths for row in rows)
    complete_assists = _sum_complete(row.assists for row in rows)
    complete_damage = _sum_complete_float(row.damage for row in rows)
    total_rounds = sum(row.rounds_played for row in rows)
    return PlayerSlice(
        group_id=group_id,
        appearance_count=len(rows),
        kills=complete_kills,
        deaths=complete_deaths,
        assists=complete_assists,
        kill_death_ratio=_metric(
            "kill_death_ratio",
            float(complete_kills) if complete_kills is not None else None,
            float(complete_deaths) if complete_deaths is not None else None,
            "sum(kills) / sum(deaths)",
            sample_count=len(rows),
        ),
        average_damage_per_round=_metric(
            "average_damage_per_round",
            complete_damage,
            float(total_rounds),
            "sum(damage) / sum(rounds played)",
            sample_count=len(rows),
        ),
    )


def _map_inconsistency_patterns(
    dataset: Dataset,
    team_id: str,
    dataset_id: str | None,
    matches: list[Match],
) -> list[TacticalPattern]:
    performances = [
        item
        for item in (
            _map_performance(dataset, team_id, map_record.id) for map_record in dataset.maps
        )
        if item is not None
        and item.completed_maps >= _MIN_MAP_GAMES
        and item.map_win_rate.value is not None
    ]
    if len(performances) < 2:
        return []
    weakest = min(performances, key=lambda item: (item.map_win_rate.value or 0, item.map_id))
    strongest = max(performances, key=lambda item: (item.map_win_rate.value or 0, item.map_id))
    difference = (strongest.map_win_rate.value or 0) - (weakest.map_win_rate.value or 0)
    if difference < 0.3:
        return []
    relevant = [match for match in matches if match.map_id in {weakest.map_id, strongest.map_id}]
    match_ids = {match.id for match in relevant}
    series_ids = {match.series_id for match in relevant}
    round_ids = {record.id for record in dataset.rounds if record.match_id in match_ids}
    metric = _metric(
        "map_win_rate_gap",
        difference,
        1.0,
        "highest adequately sampled map win rate minus lowest adequately sampled map win rate",
        sample_count=weakest.completed_maps + strongest.completed_maps,
    )
    return [
        _pattern(
            dataset,
            dataset_id,
            team_id,
            "map_performance_variation",
            "Historical map win rates differ across maps with at least three "
            "completed appearances each.",
            (
                metric,
                weakest.map_win_rate.model_copy(update={"name": f"map_win_rate:{weakest.map_id}"}),
                strongest.map_win_rate.model_copy(
                    update={"name": f"map_win_rate:{strongest.map_id}"}
                ),
            ),
            weakest.completed_maps + strongest.completed_maps,
            _reference(
                dataset,
                dataset_id,
                series_ids=series_ids,
                match_ids=match_ids,
                round_ids=round_ids,
            ),
            (
                "Review whether map-specific preparation or context explains the "
                "observed difference; do not treat it as a guaranteed map pick or ban."
            ),
        )
    ]


def _recent_decline_patterns(
    dataset: Dataset, team_id: str, dataset_id: str | None
) -> list[TacticalPattern]:
    series = sorted(
        (
            item
            for item in dataset.series
            if item.completed and team_id in item.team_ids and item.starts_at is not None
        ),
        key=lambda item: (item.starts_at, item.id),
    )
    if len(series) < 4:
        return []
    split = len(series) // 2
    earlier, recent = series[:split], series[split:]
    earlier_wins = sum(item.winner_team_id == team_id for item in earlier)
    recent_wins = sum(item.winner_team_id == team_id for item in recent)
    earlier_rate, recent_rate = earlier_wins / len(earlier), recent_wins / len(recent)
    if earlier_rate - recent_rate < 0.25:
        return []
    metric_earlier = _metric(
        "earlier_series_win_rate",
        float(earlier_wins),
        float(len(earlier)),
        "wins in earlier chronological half / series in earlier half",
    )
    metric_recent = _metric(
        "recent_series_win_rate",
        float(recent_wins),
        float(len(recent)),
        "wins in later chronological half / series in later half",
    )
    return [
        _pattern(
            dataset,
            dataset_id,
            team_id,
            "recent_series_results_lower",
            "The later chronological half has a lower series win rate than the earlier half.",
            (metric_earlier, metric_recent),
            len(series),
            _reference(
                dataset,
                dataset_id,
                series_ids={item.id for item in series},
                match_ids={
                    match.id
                    for match in dataset.matches
                    if match.series_id in {item.id for item in series}
                },
            ),
            (
                "Review the match context and roster/patch history before "
                "attributing the change to a team tendency."
            ),
        )
    ]


def _player_concentration_patterns(
    dataset: Dataset, team_id: str, dataset_id: str | None, matches: list[Match]
) -> list[TacticalPattern]:
    """Detect fictional roster kill concentration where the fixture defines stable teams."""
    match_ids = {match.id for match in matches}
    players = {player.id: player for player in dataset.players}
    team_kills: Counter[str] = Counter()
    complete_rows = [
        row
        for row in dataset.player_performances
        if row.match_id in match_ids
        and players.get(row.player_id, None) is not None
        and players[row.player_id].team_id == team_id
    ]
    if not complete_rows or any(row.kills is None for row in complete_rows):
        return []
    for row in complete_rows:
        if row.kills is not None:
            team_kills[row.player_id] += row.kills
    total_kills = sum(team_kills.values())
    if total_kills < 20 or not team_kills:
        return []
    player_id, leading_kills = max(team_kills.items(), key=lambda item: (item[1], item[0]))
    share = leading_kills / total_kills
    if share <= 0.4:
        return []
    match_ids = {row.match_id for row in complete_rows}
    referenced_series = {match.series_id for match in matches if match.id in match_ids}
    rounds = {record.id for record in dataset.rounds if record.match_id in match_ids}
    metric = _metric(
        "leading_player_kill_share",
        float(leading_kills),
        float(total_kills),
        "leading player's recorded kills / kills in observed team player-performance records",
        sample_count=len(complete_rows),
    )
    return [
        _pattern(
            dataset,
            dataset_id,
            team_id,
            "synthetic_player_kill_concentration",
            f"Fictional player {player_id} accounts for more than 40% of kills in observed "
            "team player-performance records.",
            (metric,),
            len(complete_rows),
            _reference(
                dataset,
                dataset_id,
                series_ids=referenced_series,
                match_ids=match_ids,
                round_ids=rounds,
            ),
            "Review whether the observed kill distribution is relevant to team planning; "
            "the summary is not a role or dependency diagnosis.",
        ).model_copy(
            update={
                "limitations": _source_limitations(dataset.source_label)
                + (
                    "Missing player-performance records can make the observed kill "
                    "distribution incomplete.",
                    "Rule thresholds are screening heuristics, not inferential or causal cutoffs.",
                    "Evidence-strength tier reflects sample count only, not statistical certainty.",
                )
            }
        )
    ]


def _pattern(
    dataset: Dataset,
    dataset_id: str | None,
    team_id: str,
    pattern_id: str,
    description: str,
    metrics: tuple[EvidenceMetric, ...],
    sample_size: int,
    reference: EvidenceReference,
    investigation: str,
) -> TacticalPattern:
    strength: Literal["LIMITED", "MODERATE"] = "MODERATE" if sample_size >= 8 else "LIMITED"
    limitations = [
        "Rule thresholds are screening heuristics, not inferential or causal cutoffs.",
        "Evidence-strength tier reflects sample count only, not statistical certainty.",
    ]
    limitations.extend(_source_limitations(dataset.source_label))
    return TacticalPattern(
        pattern_id=pattern_id,
        team_id=team_id,
        description=description,
        supporting_metrics=metrics,
        sample_size=sample_size,
        evidence_strength=strength,
        evidence=reference,
        limitations=tuple(limitations),
        suggested_investigation=investigation,
    )


def _recommendation(pattern: TacticalPattern) -> CoachingRecommendation:
    if pattern.pattern_id.startswith("low_attack"):
        category, action = (
            "SIDE_REVIEW",
            "Review the referenced attack-side rounds and identify "
            "coach-verified practice questions.",
        )
        priority = "PRACTICE_REVIEW"
        area = "Attack-side preparation"
    elif pattern.pattern_id.startswith("low_defence"):
        category, action = (
            "SIDE_REVIEW",
            "Review the referenced defence-side rounds and identify "
            "coach-verified practice questions.",
        )
        priority = "PRACTICE_REVIEW"
        area = "Defence-side preparation"
    elif "pistol" in pattern.pattern_id:
        category, action = (
            "ROUND_REVIEW",
            "Review the cited pistol or follow-up rounds alongside available economy records.",
        )
        priority = "REVIEW"
        area = "Opening-round and follow-up review"
    elif "first_kill" in pattern.pattern_id:
        category, action = (
            "CONVERSION_REVIEW",
            "Review rounds with an observed opening kill and compare the "
            "subsequent recorded outcome.",
        )
        priority = "REVIEW"
        area = "Opening-advantage conversion review"
    elif "map" in pattern.pattern_id:
        category, action = (
            "MAP_PREPARATION",
            "Compare cited map samples and review context before making map-selection decisions.",
        )
        priority = "PRACTICE_REVIEW"
        area = "Map-specific preparation"
    elif pattern.pattern_id == "synthetic_player_kill_concentration":
        category, action = (
            "PLAYER_DISTRIBUTION_REVIEW",
            "Review the recorded kill distribution with role, opponent, and round context.",
        )
        priority = "REVIEW"
        area = "Team contribution review"
    else:
        category, action = (
            "TREND_REVIEW",
            "Review the chronological series samples with roster and patch "
            "context before changing practice priorities.",
        )
        priority = "REVIEW"
        area = "Recent-results investigation"
    return CoachingRecommendation(
        recommendation_id=f"review:{pattern.pattern_id}:{pattern.team_id}",
        team_id=pattern.team_id,
        priority=cast(Literal["REVIEW", "PRACTICE_REVIEW"], priority),
        category=category,
        explanation=pattern.description,
        suggested_action=action,
        expected_area_of_improvement=area,
        supporting_evidence=pattern.supporting_metrics,
        evidence=pattern.evidence,
        limitations=pattern.limitations
        + ("This is an investigation prompt, not a causal claim or guaranteed improvement.",),
    )


def _from_metric(metric: MetricValue, *, sample_count: int) -> EvidenceMetric:
    return EvidenceMetric(
        name=metric.formula,
        value=metric.value,
        numerator=metric.numerator,
        denominator=metric.denominator,
        formula=metric.formula,
        sample_count=sample_count,
        unavailable_reason=metric.unavailable_reason,
    )


def _metric(
    name: str,
    numerator: float | None,
    denominator: float | None,
    formula: str,
    *,
    sample_count: int | None = None,
) -> EvidenceMetric:
    value = (
        numerator / denominator
        if numerator is not None and denominator is not None and denominator > 0
        else None
    )
    return EvidenceMetric(
        name=name,
        value=value,
        numerator=numerator,
        denominator=denominator,
        formula=formula,
        sample_count=(
            int(denominator)
            if sample_count is None and denominator is not None
            else sample_count or 0
        ),
        unavailable_reason="no observed denominator" if value is None else None,
    )


def _reference(
    dataset: Dataset,
    dataset_id: str | None,
    *,
    series_ids: Iterable[str] = (),
    match_ids: Iterable[str] = (),
    round_ids: Iterable[str] = (),
) -> EvidenceReference:
    return EvidenceReference(
        source_label=dataset.source_label,
        dataset_id=dataset_id,
        series_ids=tuple(sorted(set(series_ids))),
        match_ids=tuple(sorted(set(match_ids))),
        round_ids=tuple(sorted(set(round_ids))),
    )


def _sum_complete(values: Iterable[int | None]) -> int | None:
    items = tuple(values)
    return (
        sum(value for value in items if value is not None)
        if items and all(value is not None for value in items)
        else None
    )


def _sum_complete_float(values: Iterable[float | None]) -> float | None:
    items = tuple(values)
    return (
        sum(value for value in items if value is not None)
        if items and all(value is not None for value in items)
        else None
    )


def _source_limitations(source_label: SourceLabel) -> tuple[str, ...]:
    if source_label is SourceLabel.SYNTHETIC:
        return (
            "SYNTHETIC fixture only; not GRID data or evidence of real professional performance.",
        )
    if source_label is SourceLabel.LOCAL_FIXTURE:
        return ("LOCAL_FIXTURE results are user-provided and are not verified GRID evidence.",)
    if source_label is SourceLabel.GRID_STL_OFFICIAL:
        return (
            "Official Cloud9 STL 2026 GRID starter dataset; licensed for hackathon-scoped use "
            "only (no redistribution, commercial use, or post-hackathon use).",
        )
    return ("GRID source semantics and data-use permissions require independent verification.",)
