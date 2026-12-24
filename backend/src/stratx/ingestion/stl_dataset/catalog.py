"""Index and metadata catalog for the Cloud9 Sky's The Limit 2026 starter dataset."""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from stratx.core.exceptions import DataValidationError, StorageError


@dataclass(frozen=True)
class StlSeriesIndexEntry:
    """One row from val/series.csv with safe resolved paths."""

    series_id: str
    event: str
    stage: str
    scheduled_start: datetime
    teams: str
    file_rel: str
    supplement_rel: str | None
    feed_path: Path
    supplement_path: Path | None


@dataclass(frozen=True)
class StlTournamentMeta:
    """VALORANT tournament metadata from meta/tournaments.csv."""

    tournament_id: str
    tournament_name: str
    event: str
    event_tournament_id: str
    stage: str
    series_count: int
    first_scheduled: str
    last_scheduled: str


@dataclass(frozen=True)
class StlTeamMeta:
    """VALORANT team metadata from meta/teams.csv."""

    team_id: str
    name: str
    other_names: tuple[str, ...]
    series_count: int
    events: tuple[str, ...]


@dataclass(frozen=True)
class StlGameMeta:
    """VALORANT game/session row from meta/games.csv."""

    series_id: str
    game_id: str
    game_number: int
    map_name: str
    patch: str
    started_at: str
    finished: bool
    winner_team_id: str
    team1_id: str
    team1_name: str
    team1_side: str
    team1_score: int
    team2_id: str
    team2_name: str
    team2_side: str
    team2_score: int
    session: int
    session_valid: bool


@dataclass(frozen=True)
class StlRosterMeta:
    """Per-game player roster assignment from meta/rosters.csv."""

    series_id: str
    game_id: str
    game_number: int
    team_id: str
    team_name: str
    side: str
    player_id: str
    player_name: str
    character_id: str
    character_name: str
    participation_status: str
    session: int


@dataclass(frozen=True)
class StlDatasetStatus:
    """Summary of the local official dataset directory without exposing raw payloads."""

    available: bool
    dataset_dir: str
    commit_sha: str | None
    series_count: int
    supplement_count: int
    valid_series_count: int
    invalid_only_series_count: int
    tournament_count: int
    team_count: int
    player_count: int
    character_count: int
    game_row_count: int
    roster_row_count: int
    compressed_bytes: int | None = None


def safe_subpath(root: Path, relative_path: str) -> Path:
    """Resolve a catalog-indexed relative path and reject traversal outside root."""
    if not relative_path or relative_path.startswith(("/", "\\")):
        raise StorageError("Dataset index contains an absolute or empty file path")
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise StorageError("Dataset index path escapes dataset root")
    resolved_root = root.expanduser().resolve()
    resolved_target = (resolved_root / candidate).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise StorageError("Dataset index path resolves outside dataset root")
    return resolved_target


def _parse_iso_utc(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise DataValidationError(f"Timestamp missing timezone: {value}")
    return dt


def _detect_git_commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except OSError:
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else None


def _read_csv_rows(path: Path, *, title_filter: str | None = "val") -> list[dict[str, str]]:
    if not path.is_file():
        raise DataValidationError(f"Required starter dataset CSV missing: {path.name}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if title_filter is None:
        return rows
    return [row for row in rows if row.get("title") == title_filter]


class StlCatalog:
    """In-memory index built strictly from val/series.csv and meta/*.csv."""

    def __init__(
        self,
        *,
        root: Path,
        commit_sha: str | None,
        series_entries: tuple[StlSeriesIndexEntry, ...],
        tournaments: tuple[StlTournamentMeta, ...],
        teams: tuple[StlTeamMeta, ...],
        players_count: int,
        characters: dict[str, str],
        games: tuple[StlGameMeta, ...],
        rosters: tuple[StlRosterMeta, ...],
    ) -> None:
        self.root = root
        self.commit_sha = commit_sha
        self.series_entries = series_entries
        self._series_by_id = {entry.series_id: entry for entry in series_entries}
        self.tournaments = tournaments
        self.teams = teams
        self._teams_by_id = {team.team_id: team for team in teams}
        self.players_count = players_count
        self.characters = characters
        self.games = games
        self.rosters = rosters

        self._games_by_series: dict[str, list[StlGameMeta]] = {}
        for game in games:
            self._games_by_series.setdefault(game.series_id, []).append(game)
        self._rosters_by_series: dict[str, list[StlRosterMeta]] = {}
        for roster in rosters:
            self._rosters_by_series.setdefault(roster.series_id, []).append(roster)

    @classmethod
    def from_directory(cls, dataset_dir: Path) -> StlCatalog:
        """Load the VALORANT catalog and metadata tables without opening any .zst file."""
        root = dataset_dir.expanduser().resolve()
        if not root.is_dir():
            raise DataValidationError(f"Official STL dataset directory not found: {root}")
        series_rows = _read_csv_rows(root / "val" / "series.csv", title_filter=None)
        entries: list[StlSeriesIndexEntry] = []
        for row in series_rows:
            file_rel = (row.get("file") or "").strip()
            supp_rel = (row.get("ability_supplement") or "").strip() or None
            feed_path = safe_subpath(root, file_rel)
            supp_path = safe_subpath(root, supp_rel) if supp_rel else None
            entries.append(
                StlSeriesIndexEntry(
                    series_id=str(row["series_id"]).strip(),
                    event=str(row.get("event") or "").strip(),
                    stage=str(row.get("stage") or "").strip(),
                    scheduled_start=_parse_iso_utc(str(row["scheduled_start"])),
                    teams=str(row.get("teams") or "").strip(),
                    file_rel=file_rel,
                    supplement_rel=supp_rel,
                    feed_path=feed_path,
                    supplement_path=supp_path,
                )
            )
        entries.sort(key=lambda item: (item.scheduled_start, item.series_id))

        tournaments = tuple(
            StlTournamentMeta(
                tournament_id=row["tournament_id"].strip(),
                tournament_name=row["tournament_name"].strip(),
                event=row["event"].strip(),
                event_tournament_id=row["event_tournament_id"].strip(),
                stage=row["stage"].strip(),
                series_count=int(row["series_count"]),
                first_scheduled=row["first_scheduled"].strip(),
                last_scheduled=row["last_scheduled"].strip(),
            )
            for row in _read_csv_rows(root / "meta" / "tournaments.csv")
        )
        teams = tuple(
            StlTeamMeta(
                team_id=row["team_id"].strip(),
                name=row["name"].strip(),
                other_names=tuple(
                    part.strip() for part in row.get("other_names", "").split(";") if part.strip()
                ),
                series_count=int(row["series_count"]),
                events=tuple(
                    part.strip() for part in row.get("events", "").split(";") if part.strip()
                ),
            )
            for row in _read_csv_rows(root / "meta" / "teams.csv")
        )
        players_rows = _read_csv_rows(root / "meta" / "players.csv")
        characters = {
            row["character_id"].strip(): row["name"].strip()
            for row in _read_csv_rows(root / "meta" / "characters.csv")
        }
        games = tuple(
            StlGameMeta(
                series_id=row["series_id"].strip(),
                game_id=row["game_id"].strip(),
                game_number=int(row["game_number"]),
                map_name=row["map"].strip(),
                patch=row["patch"].strip(),
                started_at=row["started_at"].strip(),
                finished=row["finished"].strip().lower() == "true",
                winner_team_id=row["winner_team_id"].strip(),
                team1_id=row["team1_id"].strip(),
                team1_name=row["team1_name"].strip(),
                team1_side=row["team1_side"].strip(),
                team1_score=int(row["team1_score"]),
                team2_id=row["team2_id"].strip(),
                team2_name=row["team2_name"].strip(),
                team2_side=row["team2_side"].strip(),
                team2_score=int(row["team2_score"]),
                session=int(row["session"]),
                session_valid=row["session_valid"].strip().lower() == "true",
            )
            for row in _read_csv_rows(root / "meta" / "games.csv")
        )
        rosters = tuple(
            StlRosterMeta(
                series_id=row["series_id"].strip(),
                game_id=row["game_id"].strip(),
                game_number=int(row["game_number"]),
                team_id=row["team_id"].strip(),
                team_name=row["team_name"].strip(),
                side=row["side"].strip(),
                player_id=row["player_id"].strip(),
                player_name=row["player_name"].strip(),
                character_id=row["character_id"].strip(),
                character_name=row["character_name"].strip(),
                participation_status=row["participation_status"].strip(),
                session=int(row["session"]),
            )
            for row in _read_csv_rows(root / "meta" / "rosters.csv")
        )
        return cls(
            root=root,
            commit_sha=_detect_git_commit(root),
            series_entries=tuple(entries),
            tournaments=tournaments,
            teams=teams,
            players_count=len(players_rows),
            characters=characters,
            games=games,
            rosters=rosters,
        )

    def series_has_valid_session(self, series_id: str) -> bool:
        """Return True iff meta/games.csv lists at least one finished, valid game session."""
        series_games = self._games_by_series.get(series_id, [])
        return any(game.session_valid and game.finished for game in series_games)

    def games_for_series(self, series_id: str) -> list[StlGameMeta]:
        return list(self._games_by_series.get(series_id, []))

    def rosters_for_series(self, series_id: str) -> list[StlRosterMeta]:
        return list(self._rosters_by_series.get(series_id, []))

    def get_series(self, series_id: str) -> StlSeriesIndexEntry:
        entry = self._series_by_id.get(series_id)
        if entry is None:
            raise DataValidationError(f"Series {series_id!r} was not found in val/series.csv")
        return entry

    def status(self, *, include_compressed_size: bool = False) -> StlDatasetStatus:
        valid_count = sum(
            1 for entry in self.series_entries if self.series_has_valid_session(entry.series_id)
        )
        compressed_bytes: int | None = None
        if include_compressed_size:
            total = 0
            for folder in ("val", "val-ability-supplements", "meta"):
                target = self.root / folder
                if target.is_dir():
                    total += sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
            compressed_bytes = total
        return StlDatasetStatus(
            available=True,
            dataset_dir=str(self.root),
            commit_sha=self.commit_sha,
            series_count=len(self.series_entries),
            supplement_count=sum(
                1 for entry in self.series_entries if entry.supplement_path is not None
            ),
            valid_series_count=valid_count,
            invalid_only_series_count=len(self.series_entries) - valid_count,
            tournament_count=len(self.tournaments),
            team_count=len(self.teams),
            player_count=self.players_count,
            character_count=len(self.characters),
            game_row_count=len(self.games),
            roster_row_count=len(self.rosters),
            compressed_bytes=compressed_bytes,
        )

    def discover_series(
        self,
        *,
        series_ids: tuple[str, ...] = (),
        event: str | None = None,
        team: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
        map_name: str | None = None,
        require_supplement: bool = False,
        valid_only: bool = True,
        limit: int | None = None,
    ) -> list[StlSeriesIndexEntry]:
        """Filter val/series.csv using metadata tables before opening any .zst feed."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        id_filter = set(series_ids)
        event_q = event.strip().casefold() if event else None
        team_q = team.strip().casefold() if team else None
        map_q = map_name.strip().casefold() if map_name else None
        after_dt = _parse_iso_utc(start_after) if start_after else None
        before_dt = _parse_iso_utc(start_before) if start_before else None

        matching_team_ids: set[str] = set()
        if team_q:
            for team_meta in self.teams:
                names = (team_meta.name, *team_meta.other_names)
                if team_meta.team_id.casefold() == team_q or any(
                    team_q in name.casefold() for name in names
                ):
                    matching_team_ids.add(team_meta.team_id)

        results: list[StlSeriesIndexEntry] = []
        for entry in self.series_entries:
            if id_filter and entry.series_id not in id_filter:
                continue
            if valid_only and not self.series_has_valid_session(entry.series_id):
                continue
            if require_supplement and entry.supplement_path is None:
                continue
            if event_q and event_q not in entry.event.casefold():
                continue
            if after_dt and entry.scheduled_start < after_dt:
                continue
            if before_dt and entry.scheduled_start > before_dt:
                continue
            series_games = self._games_by_series.get(entry.series_id, [])
            if team_q:
                team_matched = team_q in entry.teams.casefold() or any(
                    game.team1_id in matching_team_ids or game.team2_id in matching_team_ids
                    for game in series_games
                )
                if not team_matched:
                    continue
            if map_q:
                if not any(game.map_name.casefold() == map_q for game in series_games):
                    continue
            results.append(entry)
            if limit is not None and len(results) >= limit:
                break
        return results
