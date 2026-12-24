"""Stream-oriented GRID JSONL event parser and state reconstructor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import (
    CombatEvent,
    CombatEventType,
    EconomyEvent,
    Match,
    MatchOutcome,
    PlayerPerformance,
    Round,
    RoundEndCondition,
    Series,
    Side,
    SourceLabel,
)
from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlGameMeta, StlSeriesIndexEntry
from stratx.ingestion.stl_dataset.stream_reader import sha256_file, stream_jsonl_zst
from stratx.intelligence.specialized.models import (
    CoordinateObservation,
    WeaponObservation,
    WeaponObservationKind,
)

_KNOWN_PREFIXES = (
    "grid-",
    "tournament-",
    "series-",
    "game-",
    "round-",
    "team-",
    "player-",
)

_END_CONDITION_MAP = {
    "opponentEliminated": RoundEndCondition.ELIMINATION,
    "bombExploded": RoundEndCondition.SPIKE_DETONATION,
    "bombDefused": RoundEndCondition.SPIKE_DEFUSE,
    "timeExpired": RoundEndCondition.TIME,
}

_SIDE_MAP = {
    "attacker": Side.ATTACK,
    "attack": Side.ATTACK,
    "defender": Side.DEFENCE,
    "defence": Side.DEFENCE,
    "defense": Side.DEFENCE,
}

_NON_WEAPON_ITEMS = {"spike", "melee"}


@dataclass(frozen=True)
class ParsedAbilityEvent:
    """One GRID player-used-ability event retained for supplement joining."""

    event_id: str
    series_id: str
    game_id: str
    round_id: str | None
    player_id: str
    team_id: str | None
    agent_id: str | None
    ability_id: str | None
    occurred_at: datetime
    grid_position: tuple[float, float] | None


@dataclass
class ReconstructedSeries:
    """Normalized records and diagnostics from streaming one series .jsonl.zst feed."""

    series_id: str
    feed_sha256: str
    envelopes_processed: int
    events_processed: int
    sessions_seen: int
    valid_sessions: int
    invalid_sessions: int
    duplicate_events: int
    reversal_events: int
    rolled_back_games: tuple[str, ...]
    invalid_session_games: tuple[str, ...]
    unsupported_event_counts: dict[str, int]
    tournament_id: str
    tournament_name: str
    teams: dict[str, str]
    players: dict[str, tuple[str, str]]
    agents: dict[str, str]
    maps: dict[str, str]
    map_bounds: dict[str, dict[str, dict[str, float]]]
    series: Series | None
    matches: list[Match] = field(default_factory=list)
    rounds: list[Round] = field(default_factory=list)
    performances: list[PlayerPerformance] = field(default_factory=list)
    combat_events: list[CombatEvent] = field(default_factory=list)
    economy_events: list[EconomyEvent] = field(default_factory=list)
    match_outcomes: list[MatchOutcome] = field(default_factory=list)
    ability_events: dict[str, ParsedAbilityEvent] = field(default_factory=dict)
    weapon_observations: list[WeaponObservation] = field(default_factory=list)
    complete_round_ids: set[str] = field(default_factory=set)
    anomalies: list[str] = field(default_factory=list)


def _parse_ts(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _merge_state(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge partial GRID seriesState/delta into base without dropping omitted keys."""
    merged = dict(base)
    for key, value in delta.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_state(merged[key], value)
        elif (
            isinstance(value, list)
            and isinstance(merged.get(key), list)
            and all(isinstance(item, dict) and "id" in item for item in value)
            and all(isinstance(item, dict) and "id" in item for item in merged[key])
        ):
            existing_by_id = {str(item["id"]): dict(item) for item in merged[key]}
            ordered_ids = [str(item["id"]) for item in merged[key]]
            for item in value:
                item_id = str(item["id"])
                if item_id in existing_by_id:
                    existing_by_id[item_id] = _merge_state(existing_by_id[item_id], item)
                else:
                    existing_by_id[item_id] = dict(item)
                    ordered_ids.append(item_id)
            merged[key] = [existing_by_id[item_id] for item_id in ordered_ids]
        else:
            merged[key] = value
    return merged


def _current_game_state(state: dict[str, Any]) -> dict[str, Any] | None:
    games = state.get("games")
    if not isinstance(games, list) or not games:
        return None
    for game in reversed(games):
        if isinstance(game, dict) and game.get("started") and not game.get("finished"):
            return game
    last = games[-1]
    return last if isinstance(last, dict) else None


def _extract_round_number(event: dict[str, Any], game_state: dict[str, Any] | None) -> int | None:
    target = event.get("target") or {}
    target_id = str(target.get("id") or "")
    if target_id.startswith("round-") and target_id[6:].isdigit():
        return int(target_id[6:])
    target_state = target.get("state") or {}
    seq = target_state.get("sequenceNumber")
    if isinstance(seq, int) and seq >= 1:
        return seq
    if game_state is not None:
        segments = game_state.get("segments")
        if isinstance(segments, list) and segments:
            last_seg = segments[-1]
            if isinstance(last_seg, dict) and isinstance(last_seg.get("sequenceNumber"), int):
                return int(last_seg["sequenceNumber"])
    return None


@dataclass
class _RoundBuffer:
    round_number: int
    started_at: datetime | None = None
    ended_at: datetime | None = None
    team_sides: dict[str, Side] = field(default_factory=dict)
    winner_team_id: str | None = None
    end_condition: RoundEndCondition | None = None
    combat_events: list[dict[str, Any]] = field(default_factory=list)
    economy_by_team: dict[str, tuple[int, int]] = field(default_factory=dict)
    possessions: list[tuple[str, str, str, datetime, tuple[float, float] | None]] = field(
        default_factory=list
    )


@dataclass
class _SessionBuffer:
    session_number: int
    seen_sequences: set[int] = field(default_factory=set)
    seen_event_ids: set[str] = field(default_factory=set)
    latest_state: dict[str, Any] = field(default_factory=dict)
    last_full_state: dict[str, Any] | None = None
    rolled_back_games: set[str] = field(default_factory=set)
    game_rounds: dict[str, dict[int, _RoundBuffer]] = field(default_factory=dict)
    game_start_times: dict[str, datetime] = field(default_factory=dict)
    game_end_times: dict[str, datetime] = field(default_factory=dict)
    active_round_by_game: dict[str, int] = field(default_factory=dict)
    ability_events: list[tuple[str, ParsedAbilityEvent]] = field(default_factory=list)
    weapon_observations: list[tuple[str, WeaponObservation]] = field(default_factory=list)
    started_at: datetime | None = None
    ended_at: datetime | None = None


def parse_series_feed(
    entry: StlSeriesIndexEntry,
    *,
    catalog: StlCatalog | None = None,
    exclude_invalid_sessions: bool = True,
    max_envelopes: int | None = None,
) -> ReconstructedSeries:
    """Stream and reconstruct one series .jsonl.zst file without loading it into memory."""
    feed_path: Path = entry.feed_path
    digest = sha256_file(feed_path)

    sessions: list[_SessionBuffer] = []
    current: _SessionBuffer | None = None
    envelopes_processed = 0
    events_processed = 0
    duplicate_events = 0
    reversal_events = 0
    unsupported_counts: Counter[str] = Counter()

    for envelope in stream_jsonl_zst(feed_path, max_lines=max_envelopes):
        envelopes_processed += 1
        env_series_id = str(envelope.get("seriesId") or "")
        if env_series_id and env_series_id != entry.series_id:
            raise DataValidationError(
                f"Envelope seriesId {env_series_id!r} disagrees with {entry.series_id!r}"
            )
        occurred_at = _parse_ts(str(envelope["occurredAt"]))
        seq = int(envelope["sequenceNumber"])
        events = envelope.get("events")
        if not isinstance(events, list):
            raise DataValidationError("GRID envelope events field must be a list")

        starts_feed = any(
            isinstance(ev, dict) and ev.get("type") == "grid-started-feed" for ev in events
        )
        if current is None or starts_feed:
            current = _SessionBuffer(session_number=len(sessions) + 1, started_at=occurred_at)
            sessions.append(current)

        if seq in current.seen_sequences:
            duplicate_events += len(events)
            continue
        current.seen_sequences.add(seq)
        current.ended_at = occurred_at

        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_id = str(ev.get("id") or "")
            if ev_id and ev_id in current.seen_event_ids:
                duplicate_events += 1
                continue
            if ev_id:
                current.seen_event_ids.add(ev_id)

            events_processed += 1
            ev_type = str(ev.get("type") or "")
            action = str(ev.get("action") or "")
            if action.startswith("!"):
                reversal_events += 1

            includes_full = bool(ev.get("includesFullState"))
            raw_state = ev.get("seriesState")
            raw_delta = ev.get("seriesStateDelta")
            if includes_full and isinstance(raw_state, dict):
                current.latest_state = dict(raw_state)
                current.last_full_state = dict(raw_state)
            elif isinstance(raw_state, dict):
                current.latest_state = _merge_state(current.latest_state, raw_state)
            elif isinstance(raw_delta, dict):
                current.latest_state = _merge_state(current.latest_state, raw_delta)

            if not ev_type.startswith(_KNOWN_PREFIXES):
                unsupported_counts[ev_type or "<unknown>"] += 1

            if ev_type == "series-!started-game":
                rolled_game = str((ev.get("target") or {}).get("id") or "")
                if rolled_game:
                    current.rolled_back_games.add(rolled_game)
                continue

            game_state = _current_game_state(current.latest_state)
            game_id = str(game_state.get("id") or "") if game_state else ""
            if ev_type in {"series-started-game", "series-ended-game"}:
                target_id = str((ev.get("target") or {}).get("id") or "")
                if target_id:
                    game_id = target_id
                if ev_type == "series-started-game" and game_id:
                    current.game_start_times.setdefault(game_id, occurred_at)
                elif ev_type == "series-ended-game" and game_id:
                    current.game_end_times[game_id] = occurred_at
                continue

            if not game_id or game_id in current.rolled_back_games:
                continue

            if ev_type == "game-started-round":
                rnum = _extract_round_number(ev, game_state)
                if rnum is None:
                    continue
                current.active_round_by_game[game_id] = rnum
                rbuf = current.game_rounds.setdefault(game_id, {}).setdefault(
                    rnum, _RoundBuffer(round_number=rnum)
                )
                rbuf.started_at = occurred_at
                _capture_round_sides(rbuf, game_state)
                continue

            if ev_type == "game-ended-round":
                rnum = _extract_round_number(ev, game_state) or current.active_round_by_game.get(
                    game_id
                )
                if rnum is None:
                    continue
                rbuf = current.game_rounds.setdefault(game_id, {}).setdefault(
                    rnum, _RoundBuffer(round_number=rnum)
                )
                rbuf.ended_at = occurred_at
                _capture_round_sides(rbuf, game_state)
                continue

            if ev_type == "team-won-round":
                rnum = current.active_round_by_game.get(game_id)
                if rnum is None:
                    continue
                rbuf = current.game_rounds.setdefault(game_id, {}).setdefault(
                    rnum, _RoundBuffer(round_number=rnum)
                )
                actor = ev.get("actor") or {}
                team_id = str(actor.get("id") or "")
                delta_round = (actor.get("stateDelta") or {}).get("round") or {}
                win_type = str(delta_round.get("winType") or "")
                if team_id:
                    rbuf.winner_team_id = team_id
                rbuf.end_condition = _END_CONDITION_MAP.get(win_type, RoundEndCondition.ELIMINATION)
                continue

            if ev_type == "team-!won-round":
                rnum = current.active_round_by_game.get(game_id)
                if rnum is not None and rnum in current.game_rounds.get(game_id, {}):
                    rbuf = current.game_rounds[game_id][rnum]
                    rbuf.winner_team_id = None
                    rbuf.end_condition = None
                continue

            if ev_type == "round-ended-freezetime":
                rnum = current.active_round_by_game.get(game_id)
                if rnum is None or game_state is None:
                    continue
                rbuf = current.game_rounds.setdefault(game_id, {}).setdefault(
                    rnum, _RoundBuffer(round_number=rnum)
                )
                _capture_round_sides(rbuf, game_state)
                _capture_economy_and_inventory(rbuf, game_state, occurred_at)
                continue

            if ev_type in {
                "player-killed-player",
                "player-damaged-player",
                "player-completed-plantBomb",
                "player-completed-defuseBomb",
                "player-completed-explodeBomb",
            }:
                rnum = current.active_round_by_game.get(game_id)
                if rnum is None:
                    continue
                rbuf = current.game_rounds.setdefault(game_id, {}).setdefault(
                    rnum, _RoundBuffer(round_number=rnum)
                )
                _record_combat_event(
                    rbuf,
                    ev,
                    ev_id=ev_id,
                    ev_type=ev_type,
                    occurred_at=occurred_at,
                    game_id=game_id,
                    series_id=entry.series_id,
                    session=current,
                )
                continue

            if ev_type == "player-used-ability":
                _record_ability_event(
                    ev,
                    ev_id=ev_id,
                    occurred_at=occurred_at,
                    game_id=game_id,
                    series_id=entry.series_id,
                    round_num=current.active_round_by_game.get(game_id),
                    session=current,
                )

    return _finalize_reconstructed_series(
        entry=entry,
        catalog=catalog,
        digest=digest,
        sessions=sessions,
        envelopes_processed=envelopes_processed,
        events_processed=events_processed,
        duplicate_events=duplicate_events,
        reversal_events=reversal_events,
        unsupported_counts=dict(unsupported_counts),
        exclude_invalid_sessions=exclude_invalid_sessions,
    )


def _capture_round_sides(rbuf: _RoundBuffer, game_state: dict[str, Any] | None) -> None:
    if not isinstance(game_state, dict):
        return
    teams = game_state.get("teams")
    if not isinstance(teams, list):
        return
    for team in teams:
        if not isinstance(team, dict) or team.get("id") is None:
            continue
        side_raw = str(team.get("side") or "").casefold()
        if side_raw in _SIDE_MAP:
            rbuf.team_sides[str(team["id"])] = _SIDE_MAP[side_raw]


def _capture_economy_and_inventory(
    rbuf: _RoundBuffer,
    game_state: dict[str, Any],
    occurred_at: datetime,
) -> None:
    teams = game_state.get("teams")
    if not isinstance(teams, list):
        return
    for team in teams:
        if not isinstance(team, dict) or team.get("id") is None:
            continue
        team_id = str(team["id"])
        money = team.get("money")
        loadout = team.get("loadoutValue")
        if isinstance(money, int) and isinstance(loadout, int) and money >= 0 and loadout >= 0:
            rbuf.economy_by_team[team_id] = (money, loadout)
        players = team.get("players")
        if not isinstance(players, list):
            continue
        for player in players:
            if not isinstance(player, dict) or player.get("id") is None:
                continue
            player_id = str(player["id"])
            pos_raw = player.get("position")
            pos = (
                (float(pos_raw["x"]), float(pos_raw["y"]))
                if isinstance(pos_raw, dict)
                and isinstance(pos_raw.get("x"), (int, float))
                and isinstance(pos_raw.get("y"), (int, float))
                else None
            )
            inv = player.get("inventory")
            items = inv.get("items") if isinstance(inv, dict) else None
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or item.get("id") is None:
                    continue
                item_id = str(item["id"]).strip()
                if item_id and item_id.casefold() not in _NON_WEAPON_ITEMS:
                    rbuf.possessions.append((player_id, team_id, item_id, occurred_at, pos))


def _record_combat_event(
    rbuf: _RoundBuffer,
    ev: dict[str, Any],
    *,
    ev_id: str,
    ev_type: str,
    occurred_at: datetime,
    game_id: str,
    series_id: str,
    session: _SessionBuffer,
) -> None:
    actor = ev.get("actor") or {}
    target = ev.get("target") or {}
    actor_id = str(actor.get("id") or "") or None
    target_id = str(target.get("id") or "") or None
    actor_state = actor.get("state") or {}
    actor_team = str(actor_state.get("teamId") or "") or None

    if ev_type == "player-killed-player":
        if not actor_id or not target_id or actor_id == target_id:
            return
        round_delta = (actor.get("stateDelta") or {}).get("round") or {}
        weapon_kills = round_delta.get("weaponKills")
        rbuf.combat_events.append(
            {
                "id": ev_id,
                "type": CombatEventType.KILL,
                "timestamp": occurred_at,
                "actor_id": actor_id,
                "target_id": target_id,
                "damage": None,
            }
        )
        if isinstance(weapon_kills, dict) and len(weapon_kills) == 1:
            weapon_id, count = next(iter(weapon_kills.items()))
            if isinstance(count, int) and count > 0 and weapon_id:
                session.weapon_observations.append(
                    (
                        game_id,
                        WeaponObservation(
                            id=f"stl-wk-{ev_id}",
                            source_label=SourceLabel.GRID_STL_OFFICIAL,
                            series_id=series_id,
                            match_id=game_id,
                            round_id=f"{game_id}:round-{rbuf.round_number}",
                            timestamp=occurred_at,
                            player_id=actor_id,
                            team_id=actor_team,
                            weapon_id=str(weapon_id),
                            kind=WeaponObservationKind.KILL,
                            target_player_id=target_id,
                            combat_event_id=ev_id,
                        ),
                    )
                )
        return

    if ev_type == "player-damaged-player":
        if not actor_id or not target_id or actor_id == target_id:
            return
        game_delta = (actor.get("stateDelta") or {}).get("game") or {}
        sources = game_delta.get("damageDealtSources")
        target_round = (target.get("stateDelta") or {}).get("round") or {}
        dmg_taken = target_round.get("damageTaken")
        dmg_total: float | None = None
        if isinstance(dmg_taken, (int, float)) and dmg_taken >= 0:
            dmg_total = float(dmg_taken)
        elif isinstance(sources, list):
            amounts = [
                float(src["damageAmount"])
                for src in sources
                if isinstance(src, dict) and isinstance(src.get("damageAmount"), (int, float))
            ]
            if amounts:
                dmg_total = sum(amounts)
        if dmg_total is None or dmg_total < 0:
            return
        rbuf.combat_events.append(
            {
                "id": ev_id,
                "type": CombatEventType.DAMAGE,
                "timestamp": occurred_at,
                "actor_id": actor_id,
                "target_id": target_id,
                "damage": dmg_total,
            }
        )
        if isinstance(sources, list) and len(sources) == 1 and isinstance(sources[0], dict):
            src_name = ((sources[0].get("source") or {}).get("name")) or ""
            src_amt = sources[0].get("damageAmount")
            if src_name and isinstance(src_amt, (int, float)) and src_amt >= 0:
                session.weapon_observations.append(
                    (
                        game_id,
                        WeaponObservation(
                            id=f"stl-wd-{ev_id}",
                            source_label=SourceLabel.GRID_STL_OFFICIAL,
                            series_id=series_id,
                            match_id=game_id,
                            round_id=f"{game_id}:round-{rbuf.round_number}",
                            timestamp=occurred_at,
                            player_id=actor_id,
                            team_id=actor_team,
                            weapon_id=str(src_name),
                            kind=WeaponObservationKind.DAMAGE,
                            target_player_id=target_id,
                            combat_event_id=ev_id,
                            damage_amount=float(src_amt),
                        ),
                    )
                )
        return

    spike_map = {
        "player-completed-plantBomb": CombatEventType.SPIKE_PLANT,
        "player-completed-defuseBomb": CombatEventType.SPIKE_DEFUSE,
        "player-completed-explodeBomb": CombatEventType.SPIKE_DETONATE,
    }
    if actor_id:
        rbuf.combat_events.append(
            {
                "id": ev_id,
                "type": spike_map[ev_type],
                "timestamp": occurred_at,
                "actor_id": actor_id,
                "target_id": None,
                "damage": None,
            }
        )


def _record_ability_event(
    ev: dict[str, Any],
    *,
    ev_id: str,
    occurred_at: datetime,
    game_id: str,
    series_id: str,
    round_num: int | None,
    session: _SessionBuffer,
) -> None:
    actor = ev.get("actor") or {}
    target = ev.get("target") or {}
    player_id = str(actor.get("id") or "")
    if not ev_id or not player_id:
        return
    actor_state = actor.get("state") or {}
    actor_game = actor_state.get("game") or {}
    char_obj = actor_game.get("character") or {}
    pos_obj = actor_game.get("position")
    grid_pos = (
        (float(pos_obj["x"]), float(pos_obj["y"]))
        if isinstance(pos_obj, dict)
        and isinstance(pos_obj.get("x"), (int, float))
        and isinstance(pos_obj.get("y"), (int, float))
        else None
    )
    ability_id = str(target.get("id") or "") or None
    parsed = ParsedAbilityEvent(
        event_id=ev_id,
        series_id=series_id,
        game_id=game_id,
        round_id=f"{game_id}:round-{round_num}" if round_num is not None else None,
        player_id=player_id,
        team_id=str(actor_state.get("teamId") or "") or None,
        agent_id=str(char_obj.get("id") or "") or None,
        ability_id=ability_id,
        occurred_at=occurred_at,
        grid_position=grid_pos,
    )
    session.ability_events.append((game_id, parsed))


def _finalize_reconstructed_series(
    *,
    entry: StlSeriesIndexEntry,
    catalog: StlCatalog | None,
    digest: str,
    sessions: list[_SessionBuffer],
    envelopes_processed: int,
    events_processed: int,
    duplicate_events: int,
    reversal_events: int,
    unsupported_counts: dict[str, int],
    exclude_invalid_sessions: bool,
) -> ReconstructedSeries:
    meta_games_by_session: dict[int, list[StlGameMeta]] = {}
    if catalog is not None:
        for gm in catalog.games_for_series(entry.series_id):
            meta_games_by_session.setdefault(gm.session, []).append(gm)

    valid_sessions = 0
    invalid_sessions = 0
    rolled_back_all: set[str] = set()
    invalid_games_all: set[str] = set()
    anomalies: list[str] = []

    teams_dict: dict[str, str] = {}
    players_dict: dict[str, tuple[str, str]] = {}
    agents_dict: dict[str, str] = {}
    maps_dict: dict[str, str] = {}
    map_bounds: dict[str, dict[str, dict[str, float]]] = {}

    matches: list[Match] = []
    rounds: list[Round] = []
    performances: list[PlayerPerformance] = []
    combat_events: list[CombatEvent] = []
    economy_events: list[EconomyEvent] = []
    match_outcomes: list[MatchOutcome] = []
    ability_events: dict[str, ParsedAbilityEvent] = {}
    weapon_observations: list[WeaponObservation] = []
    complete_round_ids: set[str] = set()

    tournament_id = f"stl-event-{abs(hash(entry.event))}"
    tournament_name = entry.event or "Unknown Event"
    if catalog is not None:
        for tm in catalog.tournaments:
            if tm.event == entry.event:
                tournament_id = tm.event_tournament_id or tm.tournament_id
                tournament_name = tm.event
                break

    series_team_ids: tuple[str, str] | None = None
    series_starts_at: datetime | None = None
    series_ends_at: datetime | None = None
    series_best_of = 3

    for session in sessions:
        rolled_back_all.update(session.rolled_back_games)
        final_state = session.last_full_state or session.latest_state
        feed_valid = bool(final_state.get("valid", False))
        meta_sess_games = meta_games_by_session.get(session.session_number, [])
        if meta_sess_games:
            meta_valid = all(gm.session_valid for gm in meta_sess_games)
            is_valid = feed_valid and meta_valid
        else:
            is_valid = feed_valid

        if not is_valid:
            invalid_sessions += 1
            anomalies.append(f"session {session.session_number} marked valid=false")
            for g in final_state.get("games") or []:
                if isinstance(g, dict) and g.get("id"):
                    invalid_games_all.add(str(g["id"]))
            for g_id in session.game_rounds:
                invalid_games_all.add(g_id)
            if exclude_invalid_sessions:
                continue
        else:
            valid_sessions += 1

        raw_tourn = final_state.get("tournament")
        if isinstance(raw_tourn, dict) and raw_tourn.get("id"):
            tournament_id = str(raw_tourn["id"])
            if raw_tourn.get("name"):
                tournament_name = str(raw_tourn["name"])

        fmt = str(final_state.get("format") or "")
        if "best-of-1" in fmt or "bo1" in fmt.casefold():
            series_best_of = 1
        elif "best-of-5" in fmt or "bo5" in fmt.casefold():
            series_best_of = 5
        else:
            series_best_of = 3

        raw_series_teams = final_state.get("teams")
        if isinstance(raw_series_teams, list) and len(raw_series_teams) == 2:
            t0, t1 = raw_series_teams[0], raw_series_teams[1]
            if isinstance(t0, dict) and isinstance(t1, dict):
                id0, id1 = str(t0["id"]), str(t1["id"])
                teams_dict[id0] = str(t0.get("name") or id0)
                teams_dict[id1] = str(t1.get("name") or id1)
                series_team_ids = (id0, id1)

        games = final_state.get("games")
        if not isinstance(games, list):
            continue

        valid_game_ids: set[str] = set()
        for game in games:
            if not isinstance(game, dict) or not game.get("id"):
                continue
            game_id = str(game["id"])
            if game_id in session.rolled_back_games:
                continue
            if not bool(game.get("finished")):
                anomalies.append(f"game {game_id} unfinished in session {session.session_number}")
                continue
            game_teams = game.get("teams")
            if not isinstance(game_teams, list) or len(game_teams) != 2:
                continue
            gt0, gt1 = str(game_teams[0]["id"]), str(game_teams[1]["id"])
            teams_dict.setdefault(gt0, str(game_teams[0].get("name") or gt0))
            teams_dict.setdefault(gt1, str(game_teams[1].get("name") or gt1))
            if series_team_ids is None:
                series_team_ids = (gt0, gt1)
            if set((gt0, gt1)) != set(series_team_ids):
                anomalies.append(f"game {game_id} teams differ from series teams")
                continue

            map_obj = game.get("map") or {}
            map_name = str(map_obj.get("name") or "unknown").strip()
            map_id = map_name.casefold()
            maps_dict[map_id] = map_name
            if isinstance(map_obj.get("bounds"), dict):
                map_bounds[map_id] = map_obj["bounds"]

            raw_rounds = session.game_rounds.get(game_id, {})
            game_round_objs: list[Round] = []
            round_scores = {series_team_ids[0]: 0, series_team_ids[1]: 0}
            for rnum in sorted(raw_rounds):
                rbuf = raw_rounds[rnum]
                if (
                    rbuf.started_at is None
                    or rbuf.ended_at is None
                    or rbuf.winner_team_id is None
                    or len(rbuf.team_sides) != 2
                    or len(set(rbuf.team_sides.values())) != 2
                    or set(rbuf.team_sides) != set(series_team_ids)
                ):
                    continue
                if rbuf.ended_at < rbuf.started_at:
                    continue
                rid = f"{game_id}:round-{rnum}"
                rnd = Round(
                    id=rid,
                    source_label=SourceLabel.GRID_STL_OFFICIAL,
                    match_id=game_id,
                    number=rnum,
                    team_sides=dict(rbuf.team_sides),
                    winner_team_id=rbuf.winner_team_id,
                    end_condition=rbuf.end_condition or RoundEndCondition.ELIMINATION,
                    started_at=rbuf.started_at,
                    ended_at=rbuf.ended_at,
                    is_pistol=rnum in {1, 13},
                )
                game_round_objs.append(rnd)
                complete_round_ids.add(rid)
                round_scores[rbuf.winner_team_id] += 1

                for team_id, (money, loadout) in rbuf.economy_by_team.items():
                    if team_id in series_team_ids:
                        economy_events.append(
                            EconomyEvent(
                                id=f"{rid}:econ:{team_id}",
                                source_label=SourceLabel.GRID_STL_OFFICIAL,
                                round_id=rid,
                                team_id=team_id,
                                credits_before=money + loadout,
                                credits_spent=loadout,
                                credits_awarded=0,
                                credits_after=money,
                            )
                        )
                for idx, (pid, tid, item_id, ts, pos) in enumerate(rbuf.possessions, start=1):
                    coord = (
                        CoordinateObservation(
                            x=pos[0],
                            y=pos[1],
                            coordinate_system_id=f"grid-val-{map_id}-cm",
                        )
                        if pos is not None
                        else None
                    )
                    weapon_observations.append(
                        WeaponObservation(
                            id=f"stl-wp-{rid}-{pid}-{idx}",
                            source_label=SourceLabel.GRID_STL_OFFICIAL,
                            series_id=entry.series_id,
                            match_id=game_id,
                            round_id=rid,
                            timestamp=ts,
                            player_id=pid,
                            team_id=tid,
                            weapon_id=item_id,
                            kind=WeaponObservationKind.POSSESSION,
                            position=coord,
                        )
                    )

            if not game_round_objs:
                anomalies.append(f"game {game_id} produced zero complete rounds")
                continue

            winner_counts = sorted(round_scores.items(), key=lambda kv: kv[1], reverse=True)
            if winner_counts[0][1] == winner_counts[1][1]:
                anomalies.append(f"game {game_id} ended in tied reconstructed score")
                continue
            game_winner = winner_counts[0][0]

            match_start = min(r.started_at for r in game_round_objs)
            match_end = max(r.ended_at for r in game_round_objs)
            if (
                game_id in session.game_start_times
                and session.game_start_times[game_id] < match_start
            ):
                match_start = session.game_start_times[game_id]
            if game_id in session.game_end_times and session.game_end_times[game_id] > match_end:
                match_end = session.game_end_times[game_id]

            match_order = len(matches) + 1
            if match_order > series_best_of:
                series_best_of = 5 if match_order <= 5 else series_best_of

            matches.append(
                Match(
                    id=game_id,
                    source_label=SourceLabel.GRID_STL_OFFICIAL,
                    series_id=entry.series_id,
                    map_id=map_id,
                    order=match_order,
                    team_ids=series_team_ids,
                    starts_at=match_start,
                    ends_at=match_end,
                    completed=True,
                    winner_team_id=game_winner,
                )
            )
            match_outcomes.append(
                MatchOutcome(
                    id=f"outcome:{game_id}",
                    source_label=SourceLabel.GRID_STL_OFFICIAL,
                    match_id=game_id,
                    winner_team_id=game_winner,
                    team_round_scores=round_scores,
                )
            )
            rounds.extend(game_round_objs)
            valid_game_ids.add(game_id)

            if series_starts_at is None or match_start < series_starts_at:
                series_starts_at = match_start
            if series_ends_at is None or match_end > series_ends_at:
                series_ends_at = match_end

            # Extract player performances and verify all combat event participants exist.
            match_player_ids: set[str] = set()
            for team in game_teams:
                tid = str(team["id"])
                for p in team.get("players") or []:
                    if not isinstance(p, dict) or not p.get("id"):
                        continue
                    pid = str(p["id"])
                    pname = str(p.get("name") or pid)
                    char = p.get("character") or {}
                    agent_id = str(char.get("id") or "unknown").strip()
                    agent_name = str(char.get("name") or agent_id).strip()
                    agents_dict[agent_id] = agent_name
                    players_dict[pid] = (pname, tid)
                    match_player_ids.add(pid)
                    performances.append(
                        PlayerPerformance(
                            id=f"{game_id}:{pid}",
                            source_label=SourceLabel.GRID_STL_OFFICIAL,
                            player_id=pid,
                            match_id=game_id,
                            agent_id=agent_id,
                            team_id=tid,
                            rounds_played=len(game_round_objs),
                            kills=p.get("kills") if isinstance(p.get("kills"), int) else None,
                            deaths=p.get("deaths") if isinstance(p.get("deaths"), int) else None,
                            assists=(
                                p.get("killAssistsGiven")
                                if isinstance(p.get("killAssistsGiven"), int)
                                else None
                            ),
                            damage=(
                                float(p["damageDealt"])
                                if isinstance(p.get("damageDealt"), (int, float))
                                else None
                            ),
                        )
                    )

            valid_round_numbers = {r.number for r in game_round_objs}
            round_bounds = {r.id: (r.started_at, r.ended_at) for r in game_round_objs}
            for rnum in sorted(valid_round_numbers):
                rbuf = raw_rounds[rnum]
                rid = f"{game_id}:round-{rnum}"
                r_start, r_end = round_bounds[rid]
                seq_num = 1
                for ce in rbuf.combat_events:
                    if ce["actor_id"] not in match_player_ids:
                        continue
                    if ce["target_id"] is not None and ce["target_id"] not in match_player_ids:
                        continue
                    if ce["timestamp"] < r_start or ce["timestamp"] > r_end:
                        continue
                    combat_events.append(
                        CombatEvent(
                            id=ce["id"],
                            source_label=SourceLabel.GRID_STL_OFFICIAL,
                            match_id=game_id,
                            round_id=rid,
                            sequence=seq_num,
                            event_type=ce["type"],
                            timestamp=ce["timestamp"],
                            actor_player_id=ce["actor_id"],
                            target_player_id=ce["target_id"],
                            damage=ce["damage"],
                        )
                    )
                    seq_num += 1

        emitted_combat_ids = {event.id for event in combat_events}
        for gid, parsed_ev in session.ability_events:
            if gid in valid_game_ids:
                ability_events[parsed_ev.event_id] = parsed_ev
        for gid, wobs in session.weapon_observations:
            if gid not in valid_game_ids or wobs.round_id not in complete_round_ids:
                continue
            if wobs.combat_event_id is not None and wobs.combat_event_id not in emitted_combat_ids:
                continue
            weapon_observations.append(wobs)

    series_obj: Series | None = None
    if matches and series_team_ids is not None:
        wins = {series_team_ids[0]: 0, series_team_ids[1]: 0}
        for match in matches:
            if match.winner_team_id is not None:
                wins[match.winner_team_id] += 1
        clinch = series_best_of // 2 + 1
        top_team = max(wins, key=lambda tid: wins[tid])
        if wins[top_team] >= clinch:
            series_obj = Series(
                id=entry.series_id,
                source_label=SourceLabel.GRID_STL_OFFICIAL,
                tournament_id=tournament_id,
                team_ids=series_team_ids,
                best_of=series_best_of,  # type: ignore[arg-type]
                starts_at=series_starts_at,
                ends_at=series_ends_at,
                completed=True,
                winner_team_id=top_team,
            )
        else:
            anomalies.append(
                f"series {entry.series_id} map wins {wins} did not reach clinch {clinch}"
            )
            series_obj = Series(
                id=entry.series_id,
                source_label=SourceLabel.GRID_STL_OFFICIAL,
                tournament_id=tournament_id,
                team_ids=series_team_ids,
                best_of=series_best_of,  # type: ignore[arg-type]
                starts_at=series_starts_at,
                ends_at=series_ends_at,
                completed=False,
                winner_team_id=None,
            )

    return ReconstructedSeries(
        series_id=entry.series_id,
        feed_sha256=digest,
        envelopes_processed=envelopes_processed,
        events_processed=events_processed,
        sessions_seen=len(sessions),
        valid_sessions=valid_sessions,
        invalid_sessions=invalid_sessions,
        duplicate_events=duplicate_events,
        reversal_events=reversal_events,
        rolled_back_games=tuple(sorted(rolled_back_all)),
        invalid_session_games=tuple(sorted(invalid_games_all)),
        unsupported_event_counts=unsupported_counts,
        tournament_id=tournament_id,
        tournament_name=tournament_name,
        teams=teams_dict,
        players=players_dict,
        agents=agents_dict,
        maps=maps_dict,
        map_bounds=map_bounds,
        series=series_obj,
        matches=matches,
        rounds=rounds,
        performances=performances,
        combat_events=combat_events,
        economy_events=economy_events,
        match_outcomes=match_outcomes,
        ability_events=ability_events,
        weapon_observations=weapon_observations,
        complete_round_ids=complete_round_ids,
        anomalies=anomalies,
    )
