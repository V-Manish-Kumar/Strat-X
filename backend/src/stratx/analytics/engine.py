"""Deterministic descriptive metrics over validated internal domain datasets."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from stratx.domain.models import (
    CombatEvent,
    CombatEventType,
    Dataset,
    SourceLabel,
)


class MetricValue(BaseModel):
    """A formula result with explicit numerator, denominator, and unavailable reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float | None
    numerator: float | None
    denominator: float | None
    formula: str
    unavailable_reason: str | None = None


class PlayerSummary(BaseModel):
    """Aggregated player performance with missing measurements represented explicitly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    player_id: str
    match_count: int
    total_kills: int | None
    total_deaths: int | None
    total_assists: int | None
    kill_death_ratio: MetricValue
    average_damage_per_round: MetricValue
    first_kills: int | None
    first_deaths: int | None


class TeamSummary(BaseModel):
    """Team win, side, agent, first-engagement, and economy summaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    team_id: str
    completed_series: int
    series_win_rate: MetricValue
    map_win_rates: dict[str, MetricValue]
    attack_round_win_rate: MetricValue
    defence_round_win_rate: MetricValue
    round_win_rate: MetricValue
    agent_pick_rates: dict[str, MetricValue]
    first_kills: int | None
    first_deaths: int | None
    first_kill_round_conversion: MetricValue
    economy_efficiency: MetricValue
    pistol_round_conversion: MetricValue


class AnalyticsReport(BaseModel):
    """Portable analytics result whose top-level label blocks silent source mixing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_label: SourceLabel
    notice: str | None = None
    teams: tuple[TeamSummary, ...]
    players: tuple[PlayerSummary, ...]


class AnalyticsEngine:
    """Compute deterministic descriptive metrics without external dependencies."""

    def summarize_player(self, dataset: Dataset, player_id: str) -> PlayerSummary:
        """Aggregate a player's recorded match summaries; missing fields stay unavailable."""
        if player_id not in {player.id for player in dataset.players}:
            raise ValueError(f"unknown player id: {player_id}")
        rows = [row for row in dataset.player_performances if row.player_id == player_id]
        kills = _sum_if_complete(row.kills for row in rows)
        deaths = _sum_if_complete(row.deaths for row in rows)
        assists = _sum_if_complete(row.assists for row in rows)
        kill_death = _ratio(
            float(kills) if kills is not None else None,
            float(deaths) if deaths is not None else None,
            formula="sum(kills) / sum(deaths)",
            missing_reason=(
                "player has no match performance records"
                if not rows
                else "one or more match summaries omit kills or deaths"
            ),
        )
        damage_complete = bool(rows) and all(row.damage is not None for row in rows)
        damage = sum(row.damage or 0.0 for row in rows) if damage_complete else None
        rounds_played = sum(row.rounds_played for row in rows)
        adr = _ratio(
            damage,
            float(rounds_played),
            formula="sum(damage) / sum(rounds_played)",
            missing_reason=(
                "player has no match performance records"
                if not rows
                else "one or more match summaries omit damage"
            ),
        )
        match_ids = {row.match_id for row in rows}
        first_kills_by_round: dict[str, CombatEvent] = {}
        for event in sorted(
            (
                event
                for event in dataset.combat_events
                if event.match_id in match_ids and event.event_type is CombatEventType.KILL
            ),
            key=lambda event: (event.timestamp, event.sequence, event.id),
        ):
            first_kills_by_round.setdefault(event.round_id, event)
        return PlayerSummary(
            source_label=dataset.source_label,
            player_id=player_id,
            match_count=len(rows),
            total_kills=kills,
            total_deaths=deaths,
            total_assists=assists,
            kill_death_ratio=kill_death,
            average_damage_per_round=adr,
            first_kills=(
                sum(event.actor_player_id == player_id for event in first_kills_by_round.values())
                if first_kills_by_round
                else None
            ),
            first_deaths=(
                sum(event.target_player_id == player_id for event in first_kills_by_round.values())
                if first_kills_by_round
                else None
            ),
        )

    def summarize_team(self, dataset: Dataset, team_id: str) -> TeamSummary:
        """Calculate team metrics using only completed series, matches, and rounds."""
        if team_id not in {team.id for team in dataset.teams}:
            raise ValueError(f"unknown team id: {team_id}")
        team_series = [
            series for series in dataset.series if series.completed and team_id in series.team_ids
        ]
        series_wins = sum(series.winner_team_id == team_id for series in team_series)
        series_win_rate = _ratio(
            float(series_wins),
            float(len(team_series)),
            formula="completed series won / completed series played",
            missing_reason="team has no completed series",
        )

        team_matches = [
            match for match in dataset.matches if match.completed and team_id in match.team_ids
        ]
        map_ids = sorted({map_record.id for map_record in dataset.maps})
        map_win_rates = {
            map_id: _ratio(
                float(
                    sum(
                        match.winner_team_id == team_id
                        for match in team_matches
                        if match.map_id == map_id
                    )
                ),
                float(sum(match.map_id == map_id for match in team_matches)),
                formula="maps won / completed maps played on this map",
                missing_reason="team has no completed map records for this map",
            )
            for map_id in map_ids
        }

        match_ids = {match.id for match in team_matches}
        team_rounds = [
            round_record for round_record in dataset.rounds if round_record.match_id in match_ids
        ]
        won_rounds = sum(round_record.winner_team_id == team_id for round_record in team_rounds)
        attack_rounds = [
            round_record
            for round_record in team_rounds
            if round_record.team_sides[team_id].value == "ATTACK"
        ]
        defence_rounds = [
            round_record
            for round_record in team_rounds
            if round_record.team_sides[team_id].value == "DEFENCE"
        ]
        attack_wins = sum(round_record.winner_team_id == team_id for round_record in attack_rounds)
        defence_wins = sum(
            round_record.winner_team_id == team_id for round_record in defence_rounds
        )
        rounds_with_first_kill: dict[str, str] = {}
        for round_record in team_rounds:
            kills = sorted(
                (
                    event
                    for event in dataset.combat_events
                    if event.round_id == round_record.id
                    and event.event_type is CombatEventType.KILL
                ),
                key=lambda event: (event.timestamp, event.sequence, event.id),
            )
            if kills and kills[0].actor_player_id is not None:
                first_killer = next(
                    player for player in dataset.players if player.id == kills[0].actor_player_id
                )
                rounds_with_first_kill[round_record.id] = first_killer.team_id
        first_kills = (
            sum(value == team_id for value in rounds_with_first_kill.values())
            if rounds_with_first_kill
            else None
        )
        first_deaths = (
            sum(value != team_id for value in rounds_with_first_kill.values())
            if rounds_with_first_kill
            else None
        )
        rounds_by_id = {record.id: record for record in team_rounds}
        first_kill_wins = sum(
            rounds_by_id[round_id].winner_team_id == team_id
            for round_id, first_team in rounds_with_first_kill.items()
            if first_team == team_id
        )
        first_kill_conversion = _ratio(
            float(first_kill_wins) if first_kills is not None else None,
            float(first_kills) if first_kills is not None else None,
            formula="rounds won after team's first kill / rounds where team got first kill",
            missing_reason="team has no rounds with an observed first kill",
        )

        players_by_id = {player.id: player for player in dataset.players}
        team_performances = [
            row
            for row in dataset.player_performances
            if row.match_id in match_ids
            and (row.team_id or players_by_id[row.player_id].team_id) == team_id
        ]
        agent_counts = Counter(row.agent_id for row in team_performances)
        agent_ids = sorted({agent.id for agent in dataset.agents})
        agent_pick_rates = {
            agent_id: _ratio(
                float(agent_counts[agent_id]),
                float(len(team_performances)),
                formula="team player-map selections of agent / all team player-map selections",
                missing_reason="team has no player performance records",
            )
            for agent_id in agent_ids
        }
        team_round_ids = {round_record.id for round_record in team_rounds}
        team_economy = [
            event
            for event in dataset.economy_events
            if event.round_id in team_round_ids and event.team_id == team_id
        ]
        economy_round_ids = {event.round_id for event in team_economy}
        economy_covered_rounds = [
            round_record for round_record in team_rounds if round_record.id in economy_round_ids
        ]
        economy_covered_wins = sum(
            round_record.winner_team_id == team_id for round_record in economy_covered_rounds
        )
        credits_spent = sum(event.credits_spent for event in team_economy)
        economy_efficiency = _ratio(
            float(economy_covered_wins),
            float(credits_spent),
            formula="rounds won with recorded economy / recorded credits spent * 10,000",
            missing_reason="team has no positive, observed credits-spent denominator",
            scale=10_000.0,
        )
        rounds_by_match_number = {
            (round_record.match_id, round_record.number): round_record
            for round_record in team_rounds
        }
        follow_up_rounds = [
            next_round
            for round_record in team_rounds
            if round_record.is_pistol and round_record.winner_team_id == team_id
            if (
                next_round := rounds_by_match_number.get(
                    (round_record.match_id, round_record.number + 1)
                )
            )
            is not None
        ]
        converted_pistols = sum(
            round_record.winner_team_id == team_id for round_record in follow_up_rounds
        )

        return TeamSummary(
            source_label=dataset.source_label,
            team_id=team_id,
            completed_series=len(team_series),
            series_win_rate=series_win_rate,
            map_win_rates=map_win_rates,
            attack_round_win_rate=_ratio(
                float(attack_wins),
                float(len(attack_rounds)),
                formula="attack rounds won / attack rounds played",
                missing_reason="no observed attack rounds",
            ),
            defence_round_win_rate=_ratio(
                float(defence_wins),
                float(len(defence_rounds)),
                formula="defence rounds won / defence rounds played",
                missing_reason="no observed defence rounds",
            ),
            round_win_rate=_ratio(
                float(won_rounds),
                float(len(team_rounds)),
                formula="rounds won / rounds played",
                missing_reason="no completed rounds",
            ),
            agent_pick_rates=agent_pick_rates,
            first_kills=first_kills,
            first_deaths=first_deaths,
            first_kill_round_conversion=first_kill_conversion,
            economy_efficiency=economy_efficiency,
            pistol_round_conversion=_ratio(
                float(converted_pistols),
                float(len(follow_up_rounds)),
                formula="following rounds won / observed rounds following pistol wins",
                missing_reason="no observed round immediately following a pistol win",
            ),
        )

    def analyze_dataset(self, dataset: Dataset) -> AnalyticsReport:
        """Produce all team/player summaries with a visible source notice."""
        notice: str | None = None
        if dataset.source_label is SourceLabel.SYNTHETIC:
            notice = "SYNTHETIC fixture results only; not GRID data or real player performance."
        elif dataset.source_label is SourceLabel.GRID_STL_OFFICIAL:
            notice = (
                "Official Cloud9 STL 2026 GRID starter dataset; hackathon-scoped use only, "
                "not live File Download API output."
            )
        return AnalyticsReport(
            source_label=dataset.source_label,
            notice=notice,
            teams=tuple(self.summarize_team(dataset, team.id) for team in dataset.teams),
            players=tuple(self.summarize_player(dataset, player.id) for player in dataset.players),
        )

    def compare_teams(self, dataset: Dataset, team_ids: tuple[str, ...]) -> tuple[TeamSummary, ...]:
        """Return source-consistent summaries for an explicit list of teams."""
        if len(team_ids) < 2 or len(set(team_ids)) != len(team_ids):
            raise ValueError("team comparison requires at least two unique team identifiers")
        return tuple(self.summarize_team(dataset, team_id) for team_id in team_ids)


def _sum_if_complete(values: Iterable[int | None]) -> int | None:
    items = tuple(values)
    if not items or any(value is None for value in items):
        return None
    return sum(value for value in items if value is not None)


def _ratio(
    numerator: float | None,
    denominator: float | None,
    *,
    formula: str,
    missing_reason: str,
    scale: float = 1.0,
) -> MetricValue:
    """Calculate a rounded ratio, returning an explicit unavailable result otherwise."""
    if numerator is None or denominator is None:
        return MetricValue(
            value=None,
            numerator=numerator,
            denominator=denominator,
            formula=formula,
            unavailable_reason=missing_reason,
        )
    if denominator <= 0:
        reason = "denominator is zero" if denominator == 0 else "denominator is negative"
        return MetricValue(
            value=None,
            numerator=numerator,
            denominator=denominator,
            formula=formula,
            unavailable_reason=reason,
        )
    return MetricValue(
        value=round(numerator / denominator * scale, 6),
        numerator=numerator,
        denominator=denominator,
        formula=formula,
    )
