"""Seeded synthetic dataset generation for offline development and testing only."""

from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, datetime, timedelta

from stratx.domain.models import (
    Agent,
    CombatEvent,
    CombatEventType,
    Dataset,
    DatasetProvenance,
    EconomyEvent,
    Map,
    Match,
    MatchOutcome,
    Player,
    PlayerPerformance,
    Round,
    RoundEndCondition,
    Series,
    Side,
    SourceLabel,
    Team,
    Tournament,
)

GENERATOR_VERSION = "2"
_TEAM_NAMES = ("Northstar Foxes", "Harbor Owls", "Copper Wolves", "Cedar Comets", "River Lynx")
_AGENT_NAMES = (
    "Brimstone",
    "Sage",
    "Sova",
    "Raze",
    "Omen",
    "Jett",
    "Killjoy",
    "Skye",
    "Viper",
    "Phoenix",
)
_MAP_NAMES = ("Ascent", "Bind", "Haven", "Split", "Lotus", "Sunset")


def generate_dataset(
    *,
    seed: int = 7,
    series_count: int = 6,
    team_count: int = 4,
    map_count: int = 3,
) -> Dataset:
    """Generate a reproducible synthetic best-of-three dataset.

    Names and timestamps are fictional fixture values. This output is not GRID data or
    representative evidence of professional player performance.
    """
    if series_count < 1:
        raise ValueError("series_count must be at least one")
    if not 2 <= team_count <= len(_TEAM_NAMES):
        raise ValueError(f"team_count must be between 2 and {len(_TEAM_NAMES)}")
    if not 3 <= map_count <= len(_MAP_NAMES):
        raise ValueError(f"map_count must be between 3 and {len(_MAP_NAMES)}")

    rng = random.Random(seed)
    label = SourceLabel.SYNTHETIC
    tournament_id = "syn-tournament-001"
    tournament_start = datetime(2025, 1, 1, tzinfo=UTC)
    tournament = Tournament(
        id=tournament_id,
        source_label=label,
        name="SYNTHETIC Invitational",
        starts_at=tournament_start,
    )
    teams = tuple(
        Team(id=f"syn-team-{index + 1:02d}", source_label=label, name=_TEAM_NAMES[index])
        for index in range(team_count)
    )
    players = tuple(
        Player(
            id=f"syn-player-{team_index + 1:02d}-{player_index + 1:02d}",
            source_label=label,
            display_name=f"Synthetic Player {team_index + 1:02d}-{player_index + 1:02d}",
            team_id=teams[team_index].id,
        )
        for team_index in range(team_count)
        for player_index in range(5)
    )
    agents = tuple(
        Agent(id=f"syn-agent-{index + 1:02d}", source_label=label, name=name)
        for index, name in enumerate(_AGENT_NAMES)
    )
    maps = tuple(
        Map(id=f"syn-map-{index + 1:02d}", source_label=label, name=name)
        for index, name in enumerate(_MAP_NAMES[:map_count])
    )

    series_records: list[Series] = []
    match_records: list[Match] = []
    round_records: list[Round] = []
    event_records: list[CombatEvent] = []
    economy_records: list[EconomyEvent] = []
    performance_records: list[PlayerPerformance] = []
    outcome_records: list[MatchOutcome] = []

    players_by_team = {
        team.id: tuple(player for player in players if player.team_id == team.id) for team in teams
    }

    for series_index in range(series_count):
        first_team_index = series_index % team_count
        pair_offset = 1 + (series_index // team_count) % (team_count - 1)
        second_team_index = (first_team_index + pair_offset) % team_count
        team_ids = (teams[first_team_index].id, teams[second_team_index].id)
        series_id = f"syn-series-{series_index + 1:04d}"
        starts_at = tournament_start + timedelta(days=series_index)
        map_wins: Counter[str] = Counter()
        series_matches: list[Match] = []

        for map_index in range(3):
            if max(map_wins.values(), default=0) == 2:
                break
            match_id = f"syn-match-{series_index + 1:04d}-{map_index + 1}"
            map_id = maps[(series_index + map_index) % len(maps)].id
            match_start = starts_at + timedelta(hours=map_index * 2)
            match_winner = rng.choice(team_ids)
            losing_team = next(team_id for team_id in team_ids if team_id != match_winner)
            losing_score = rng.randint(0, 12)
            round_winners = _round_winner_sequence(
                rng,
                match_winner,
                losing_team,
                losing_score,
            )
            round_scores = Counter(round_winners)
            match_end = match_start + timedelta(minutes=100)
            match = Match(
                id=match_id,
                source_label=label,
                series_id=series_id,
                map_id=map_id,
                order=map_index + 1,
                team_ids=team_ids,
                starts_at=match_start,
                ends_at=match_end,
                completed=True,
                winner_team_id=match_winner,
            )
            series_matches.append(match)
            match_records.append(match)
            map_wins[match_winner] += 1

            local_rounds, local_events, local_economy = _generate_match_records(
                rng,
                match=match,
                round_winners=round_winners,
                players_by_team=players_by_team,
                team_ids=team_ids,
                starting_side=team_ids[series_index % 2],
                label=label,
            )
            round_records.extend(local_rounds)
            event_records.extend(local_events)
            economy_records.extend(local_economy)
            outcome_records.append(
                MatchOutcome(
                    id=f"syn-outcome-{match_id}",
                    source_label=label,
                    match_id=match_id,
                    winner_team_id=match_winner,
                    team_round_scores={team_id: round_scores[team_id] for team_id in team_ids},
                )
            )
            performance_records.extend(
                _match_performances(
                    rng,
                    match=match,
                    rounds_played=len(local_rounds),
                    events=local_events,
                    players_by_team=players_by_team,
                    agents=agents,
                    label=label,
                )
            )

        series_winner = max(team_ids, key=lambda team_id: map_wins[team_id])
        series_records.append(
            Series(
                id=series_id,
                source_label=label,
                tournament_id=tournament_id,
                team_ids=team_ids,
                best_of=3,
                starts_at=starts_at,
                ends_at=series_matches[-1].ends_at,
                completed=True,
                winner_team_id=series_winner,
            )
        )

    return Dataset(
        source_label=label,
        provenance=DatasetProvenance(
            provider="synthetic",
            source_label=label,
            generator_version=GENERATOR_VERSION,
            seed=seed,
        ),
        tournaments=(tournament,),
        teams=teams,
        players=players,
        agents=agents,
        maps=maps,
        series=tuple(series_records),
        matches=tuple(match_records),
        rounds=tuple(round_records),
        player_performances=tuple(performance_records),
        combat_events=tuple(event_records),
        economy_events=tuple(economy_records),
        match_outcomes=tuple(outcome_records),
    )


def _round_winner_sequence(
    rng: random.Random,
    winner_team_id: str,
    losing_team_id: str,
    losing_score: int,
) -> list[str]:
    winners = [winner_team_id] * 12 + [losing_team_id] * losing_score
    rng.shuffle(winners)
    return [*winners, winner_team_id]


def _generate_match_records(
    rng: random.Random,
    *,
    match: Match,
    round_winners: list[str],
    players_by_team: dict[str, tuple[Player, ...]],
    team_ids: tuple[str, str],
    starting_side: str,
    label: SourceLabel,
) -> tuple[list[Round], list[CombatEvent], list[EconomyEvent]]:
    rounds: list[Round] = []
    events: list[CombatEvent] = []
    economy: list[EconomyEvent] = []
    credits = {team_id: 8_000 for team_id in team_ids}
    if match.starts_at is None:
        raise ValueError("synthetic match must have a start timestamp")
    match_start = match.starts_at

    for round_number, winner_team_id in enumerate(round_winners, start=1):
        round_id = f"syn-round-{match.id.removeprefix('syn-match-')}-{round_number:02d}"
        starts_at = match_start + timedelta(minutes=2 * round_number)
        ends_at = starts_at + timedelta(seconds=90)
        other_team_id = next(team_id for team_id in team_ids if team_id != starting_side)
        if round_number <= 12 or round_number > 24 and round_number % 2 == 1:
            team_sides = {starting_side: Side.ATTACK, other_team_id: Side.DEFENCE}
        else:
            team_sides = {starting_side: Side.DEFENCE, other_team_id: Side.ATTACK}

        plant_probability = rng.random()
        planted = plant_probability < 0.35
        winning_side = team_sides[winner_team_id]
        if planted and winning_side is Side.ATTACK:
            end_condition = RoundEndCondition.SPIKE_DETONATION
        elif planted and winning_side is Side.DEFENCE:
            end_condition = RoundEndCondition.SPIKE_DEFUSE
        else:
            end_condition = RoundEndCondition.ELIMINATION

        round_record = Round(
            id=round_id,
            source_label=label,
            match_id=match.id,
            number=round_number,
            team_sides=team_sides,
            winner_team_id=winner_team_id,
            end_condition=end_condition,
            started_at=starts_at,
            ended_at=ends_at,
            is_pistol=round_number in {1, 13},
        )
        rounds.append(round_record)

        alive = {
            team_id: [player.id for player in players_by_team[team_id]] for team_id in team_ids
        }
        kill_count = 5 if not planted else rng.randint(1, 4)
        sequence = 0
        for kill_index in range(kill_count):
            possible_teams = [team_id for team_id in team_ids if alive[team_id]]
            if len(possible_teams) < 2:
                break
            killer_team = winner_team_id if not planted else rng.choice(possible_teams)
            victim_team = next(team_id for team_id in team_ids if team_id != killer_team)
            if not alive[victim_team]:
                killer_team, victim_team = victim_team, killer_team
            killer = rng.choice(alive[killer_team])
            victim = rng.choice(alive[victim_team])
            alive[victim_team].remove(victim)
            assists = tuple(
                player_id
                for player_id in alive[killer_team]
                if player_id != killer and rng.random() < 0.12
            )
            sequence += 1
            events.append(
                CombatEvent(
                    id=f"syn-event-{round_id}-{sequence:02d}",
                    source_label=label,
                    match_id=match.id,
                    round_id=round_id,
                    sequence=sequence,
                    event_type=CombatEventType.KILL,
                    timestamp=starts_at + timedelta(seconds=10 + kill_index * 8),
                    actor_player_id=killer,
                    target_player_id=victim,
                    assisting_player_ids=assists,
                    damage=float(rng.randint(40, 160)),
                )
            )

        if planted:
            attackers = next(team_id for team_id in team_ids if team_sides[team_id] is Side.ATTACK)
            defenders = next(team_id for team_id in team_ids if team_sides[team_id] is Side.DEFENCE)
            sequence += 1
            events.append(
                CombatEvent(
                    id=f"syn-event-{round_id}-{sequence:02d}",
                    source_label=label,
                    match_id=match.id,
                    round_id=round_id,
                    sequence=sequence,
                    event_type=CombatEventType.SPIKE_PLANT,
                    timestamp=starts_at + timedelta(seconds=60),
                    actor_player_id=rng.choice(alive[attackers]),
                )
            )
            if winner_team_id == attackers:
                spike_type = CombatEventType.SPIKE_DETONATE
                spike_team = attackers
            else:
                spike_type = CombatEventType.SPIKE_DEFUSE
                spike_team = defenders
            sequence += 1
            events.append(
                CombatEvent(
                    id=f"syn-event-{round_id}-{sequence:02d}",
                    source_label=label,
                    match_id=match.id,
                    round_id=round_id,
                    sequence=sequence,
                    event_type=spike_type,
                    timestamp=starts_at + timedelta(seconds=75),
                    actor_player_id=rng.choice(alive[spike_team]),
                )
            )

        for team_id in team_ids:
            before = credits[team_id]
            spent = rng.randint(0, min(before, 4_500))
            awarded = 1_900 + (1_000 if winner_team_id == team_id else 0)
            after = before - spent + awarded
            credits[team_id] = after
            equipment = (
                ("syn-equipment-rifle", "syn-equipment-shield")
                if spent >= 2_500
                else ("syn-equipment-sidearm",)
            )
            economy.append(
                EconomyEvent(
                    id=f"syn-economy-{round_id}-{team_id}",
                    source_label=label,
                    round_id=round_id,
                    team_id=team_id,
                    credits_before=before,
                    credits_spent=spent,
                    credits_awarded=awarded,
                    credits_after=after,
                    equipment_ids=equipment,
                )
            )
    return rounds, events, economy


def _match_performances(
    rng: random.Random,
    *,
    match: Match,
    rounds_played: int,
    events: list[CombatEvent],
    players_by_team: dict[str, tuple[Player, ...]],
    agents: tuple[Agent, ...],
    label: SourceLabel,
) -> list[PlayerPerformance]:
    performances: list[PlayerPerformance] = []
    for team_id in match.team_ids:
        for player, agent in zip(players_by_team[team_id], rng.sample(agents, 5), strict=True):
            kills = sum(
                event.actor_player_id == player.id
                for event in events
                if event.event_type is CombatEventType.KILL
            )
            deaths = sum(
                event.target_player_id == player.id
                for event in events
                if event.event_type is CombatEventType.KILL
            )
            assists = sum(player.id in event.assisting_player_ids for event in events)
            damage = sum(
                event.damage or 0
                for event in events
                if event.actor_player_id == player.id and event.event_type is CombatEventType.KILL
            )
            performances.append(
                PlayerPerformance(
                    id=f"syn-performance-{match.id}-{player.id}",
                    source_label=label,
                    player_id=player.id,
                    match_id=match.id,
                    agent_id=agent.id,
                    rounds_played=rounds_played,
                    kills=kills,
                    deaths=deaths,
                    assists=assists,
                    damage=float(damage),
                )
            )
    return performances
