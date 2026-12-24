"""Ability spatial supplement streaming, GRID event join, and quality diagnostics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.ingestion.stl_dataset.event_parser import ReconstructedSeries
from stratx.ingestion.stl_dataset.stream_reader import sha256_file, stream_jsonl_zst
from stratx.intelligence.specialized.models import (
    AbilityObservation,
    AbilityObservationKind,
    CoordinateObservation,
)

QualityFlag = Literal["ok", "gap_exceeded", "missing_after", "missing_before", "missing_both"]
PositionPrecision = Literal[
    "interpolated",
    "extrapolated",
    "nearest_frame_gap_exceeded",
    "single_frame_fallback",
    "unknown",
]

_VALID_QUALITIES = {"ok", "gap_exceeded", "missing_after", "missing_before", "missing_both"}


class StlCastTelemetry(BaseModel):
    """Joined cast-origin, aim, velocity, and quality metadata (never a landing position)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation_id: str
    series_id: str
    game_id: str
    round_id: str | None = None
    grid_event_id: str | None = None
    in_grid: bool
    cast_origin_source: Literal[
        "MATCHED_GRID_AND_SUPPLEMENT",
        "GRID_ONLY",
        "SUPPLEMENT_ONLY",
    ] = "MATCHED_GRID_AND_SUPPLEMENT"
    occurred_at: datetime
    player_id: str
    team_id: str | None = None
    agent_id: str | None = None
    ability_id: str
    slot: str
    charges_consumed: int = Field(ge=0)
    quality: QualityFlag
    precision: PositionPrecision
    low_rate_1hz: bool = False
    within_map_bounds: bool | None = None
    position: tuple[float, float, float] | None = None
    view_direction: tuple[float, float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    interpolation_weight: float | None = None


@dataclass
class StlSupplementResult:
    """Reconciled supplement join accounting and ability observations for one series."""

    series_id: str
    supplement_sha256: str | None
    total_records: int = 0
    in_grid_records: int = 0
    joined_grid_events: int = 0
    grid_only_casts: int = 0
    supplement_only_casts: int = 0
    excluded_rolled_back_casts: int = 0
    excluded_invalid_session_casts: int = 0
    excluded_unmatched_map_casts: int = 0
    unmatched_in_grid: int = 0
    mismatched_in_grid: int = 0
    duplicate_grid_links: int = 0
    low_rate_casts: int = 0
    out_of_bounds_casts: int = 0
    quality_counts: dict[str, int] = field(default_factory=dict)
    precision_counts: dict[str, int] = field(default_factory=dict)
    ability_observations: list[AbilityObservation] = field(default_factory=list)
    cast_telemetry: list[StlCastTelemetry] = field(default_factory=list)

    @property
    def total_unique_accepted_casts(self) -> int:
        """Invariant: matched GRID+supplement + GRID-only + supplement-only casts."""
        return self.joined_grid_events + self.grid_only_casts + self.supplement_only_casts

    @property
    def supplement_records_accounted(self) -> int:
        """Invariant check against total_records read from the supplement file."""
        return (
            self.joined_grid_events
            + self.supplement_only_casts
            + self.excluded_rolled_back_casts
            + self.excluded_invalid_session_casts
            + self.excluded_unmatched_map_casts
            + self.unmatched_in_grid
            + self.mismatched_in_grid
            + self.duplicate_grid_links
        )


def _parse_ts(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _vec3(obj: Any) -> tuple[float, float, float] | None:
    if not isinstance(obj, dict):
        return None
    x, y, z = obj.get("x"), obj.get("y"), obj.get("z")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and isinstance(z, (int, float)):
        return float(x), float(y), float(z)
    return None


def _select_cast_state(
    record: dict[str, Any],
    quality: QualityFlag,
) -> tuple[
    PositionPrecision,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    float | None,
]:
    interp = record.get("interpolated")
    before = record.get("frame_before")
    after = record.get("frame_after")

    if quality == "missing_both":
        return "unknown", None, None, None, None

    if quality == "gap_exceeded":
        candidates: list[tuple[int, dict[str, Any]]] = []
        for frame in (before, after):
            if isinstance(frame, dict) and isinstance(frame.get("offset_ms"), int):
                candidates.append((abs(int(frame["offset_ms"])), frame))
        if candidates:
            _, chosen = min(candidates, key=lambda pair: pair[0])
            return (
                "nearest_frame_gap_exceeded",
                _vec3(chosen.get("position")),
                _vec3(chosen.get("view")),
                _vec3(chosen.get("velocity")),
                None,
            )
        return "unknown", None, None, None, None

    if quality == "missing_after" and isinstance(interp, dict):
        weight = interp.get("weight")
        precision: PositionPrecision = "extrapolated" if weight is None else "single_frame_fallback"
        return (
            precision,
            _vec3(interp.get("position")),
            _vec3(interp.get("view")),
            _vec3(interp.get("velocity")),
            float(weight) if isinstance(weight, (int, float)) else None,
        )

    if quality == "missing_before" and isinstance(interp, dict):
        weight = interp.get("weight")
        return (
            "single_frame_fallback",
            _vec3(interp.get("position")),
            _vec3(interp.get("view")),
            _vec3(interp.get("velocity")),
            float(weight) if isinstance(weight, (int, float)) else None,
        )

    if isinstance(interp, dict):
        weight = interp.get("weight")
        return (
            "interpolated",
            _vec3(interp.get("position")),
            _vec3(interp.get("view")),
            _vec3(interp.get("velocity")),
            float(weight) if isinstance(weight, (int, float)) else None,
        )
    return "unknown", None, None, None, None


def _within_bounds(
    pos: tuple[float, float, float] | tuple[float, float] | None,
    bounds: dict[str, dict[str, float]] | None,
) -> bool | None:
    if pos is None or not isinstance(bounds, dict):
        return None
    min_b = bounds.get("min") or {}
    max_b = bounds.get("max") or {}
    if (
        isinstance(min_b.get("x"), (int, float))
        and isinstance(max_b.get("x"), (int, float))
        and isinstance(min_b.get("y"), (int, float))
        and isinstance(max_b.get("y"), (int, float))
    ):
        return float(min_b["x"]) <= pos[0] <= float(max_b["x"]) and float(min_b["y"]) <= pos[
            1
        ] <= float(max_b["y"])
    return None


def load_and_join_ability_supplement(
    supplement_path: Path | None,
    reconstructed: ReconstructedSeries,
) -> StlSupplementResult:
    """Stream the series ability supplement, join onto GRID events, and reconcile all casts."""
    matches_by_id = {match.id: match for match in reconstructed.matches}
    rounds_by_match: dict[str, list[Any]] = {}
    for rnd in reconstructed.rounds:
        rounds_by_match.setdefault(rnd.match_id, []).append(rnd)
    perf_map = {
        (perf.player_id, perf.match_id): (perf.agent_id, perf.team_id)
        for perf in reconstructed.performances
    }

    digest = (
        sha256_file(supplement_path)
        if supplement_path is not None and supplement_path.is_file()
        else None
    )
    result = StlSupplementResult(series_id=reconstructed.series_id, supplement_sha256=digest)

    rolled_back_games = set(reconstructed.rolled_back_games)
    invalid_games = set(reconstructed.invalid_session_games)
    quality_counts: Counter[str] = Counter()
    precision_counts: Counter[str] = Counter()
    seen_grid_ids: set[str] = set()

    if supplement_path is not None and supplement_path.is_file():
        for idx, record in enumerate(stream_jsonl_zst(supplement_path), start=1):
            result.total_records += 1
            rec_series = str(record.get("series_id") or "")
            if rec_series != reconstructed.series_id:
                raise DataValidationError(
                    f"Supplement series_id {rec_series!r} disagrees with "
                    f"{reconstructed.series_id!r}"
                )
            game_id = str(record.get("game_id") or "")
            player_id = str(record.get("player_id") or "")
            occurred_at = _parse_ts(str(record["occurred_at"]))
            in_grid = bool(record.get("in_grid"))
            grid_event_id = record.get("grid_event_id")
            quality_raw = str(record.get("quality") or "missing_both")
            if quality_raw not in _VALID_QUALITIES:
                raise DataValidationError(f"Unsupported supplement quality flag: {quality_raw!r}")
            quality: QualityFlag = quality_raw  # type: ignore[assignment]

            if in_grid:
                result.in_grid_records += 1

            # Exclude records belonging to rolled-back games, invalid sessions, or missing games.
            if game_id in rolled_back_games:
                result.excluded_rolled_back_casts += 1
                continue
            if game_id in invalid_games and game_id not in matches_by_id:
                result.excluded_invalid_session_casts += 1
                continue
            match_obj = matches_by_id.get(game_id)
            if match_obj is None:
                result.excluded_unmatched_map_casts += 1
                continue

            round_id: str | None = None
            team_id: str | None = None
            agent_id: str | None = None
            ability_id = str(record.get("ability") or record.get("slot") or "unknown").strip()

            if in_grid:
                if not isinstance(grid_event_id, str) or not grid_event_id:
                    result.unmatched_in_grid += 1
                    continue
                if grid_event_id in seen_grid_ids:
                    result.duplicate_grid_links += 1
                    continue
                grid_ev = reconstructed.ability_events.get(grid_event_id)
                if grid_ev is None:
                    result.unmatched_in_grid += 1
                    continue
                if (
                    grid_ev.series_id != rec_series
                    or grid_ev.game_id != game_id
                    or grid_ev.player_id != player_id
                    or grid_ev.occurred_at != occurred_at
                ):
                    result.mismatched_in_grid += 1
                    continue
                seen_grid_ids.add(grid_event_id)
                result.joined_grid_events += 1
                round_id = grid_ev.round_id
                team_id = grid_ev.team_id
                agent_id = grid_ev.agent_id
                if grid_ev.ability_id:
                    ability_id = grid_ev.ability_id
            else:
                result.supplement_only_casts += 1

            quality_counts[quality] += 1
            before = record.get("frame_before")
            after = record.get("frame_after")
            low_rate = (
                isinstance(before, dict)
                and isinstance(after, dict)
                and isinstance(before.get("offset_ms"), int)
                and isinstance(after.get("offset_ms"), int)
                and (int(after["offset_ms"]) - int(before["offset_ms"])) >= 800
            )
            if low_rate:
                result.low_rate_casts += 1

            precision, pos, view, vel, weight = _select_cast_state(record, quality)
            precision_counts[precision] += 1

            if round_id is None or round_id not in reconstructed.complete_round_ids:
                for cand_round in rounds_by_match.get(game_id, []):
                    if cand_round.started_at <= occurred_at <= cand_round.ended_at:
                        round_id = cand_round.id
                        break
            if (player_id, game_id) in perf_map:
                perf_agent, perf_team = perf_map[(player_id, game_id)]
                agent_id = agent_id or perf_agent
                team_id = team_id or perf_team

            within_bounds = _within_bounds(pos, reconstructed.map_bounds.get(match_obj.map_id))
            if within_bounds is False:
                result.out_of_bounds_casts += 1

            obs_id = (
                f"stl-ab-{grid_event_id}" if grid_event_id else f"stl-ab-supp-{rec_series}-{idx}"
            )
            source_kind: Literal["MATCHED_GRID_AND_SUPPLEMENT", "SUPPLEMENT_ONLY"] = (
                "MATCHED_GRID_AND_SUPPLEMENT" if in_grid else "SUPPLEMENT_ONLY"
            )
            result.cast_telemetry.append(
                StlCastTelemetry(
                    observation_id=obs_id,
                    series_id=rec_series,
                    game_id=game_id,
                    round_id=round_id,
                    grid_event_id=grid_event_id if isinstance(grid_event_id, str) else None,
                    in_grid=in_grid,
                    cast_origin_source=source_kind,
                    occurred_at=occurred_at,
                    player_id=player_id,
                    team_id=team_id,
                    agent_id=agent_id,
                    ability_id=ability_id,
                    slot=str(record.get("slot") or "UNKNOWN"),
                    charges_consumed=int(record.get("charges_consumed") or 0),
                    quality=quality,
                    precision=precision,
                    low_rate_1hz=low_rate,
                    within_map_bounds=within_bounds,
                    position=pos,
                    view_direction=view,
                    velocity=vel,
                    interpolation_weight=weight,
                )
            )

            if round_id is not None and round_id in reconstructed.complete_round_ids:
                coord = (
                    CoordinateObservation(
                        x=pos[0],
                        y=pos[1],
                        z=pos[2],
                        coordinate_system_id=f"grid-val-{match_obj.map_id}-cm",
                    )
                    if pos is not None
                    else None
                )
                result.ability_observations.append(
                    AbilityObservation(
                        id=obs_id,
                        source_label=SourceLabel.GRID_STL_OFFICIAL,
                        series_id=rec_series,
                        match_id=game_id,
                        round_id=round_id,
                        timestamp=occurred_at,
                        player_id=player_id,
                        team_id=team_id,
                        ability_id=ability_id,
                        agent_id=agent_id,
                        kind=AbilityObservationKind.ACTIVATION,
                        position=coord,
                    )
                )

    # Account for valid GRID player-used-ability events absent from the supplement.
    for event_id, grid_ev in reconstructed.ability_events.items():
        if event_id in seen_grid_ids or grid_ev.game_id not in matches_by_id:
            continue
        result.grid_only_casts += 1
        match_obj = matches_by_id[grid_ev.game_id]
        obs_id = f"stl-ab-{event_id}"
        grid_pos_3d = (
            (grid_ev.grid_position[0], grid_ev.grid_position[1], 0.0)
            if grid_ev.grid_position is not None
            else None
        )
        within_bounds = _within_bounds(grid_pos_3d, reconstructed.map_bounds.get(match_obj.map_id))
        if within_bounds is False:
            result.out_of_bounds_casts += 1
        team_id = grid_ev.team_id
        agent_id = grid_ev.agent_id
        if (grid_ev.player_id, grid_ev.game_id) in perf_map:
            perf_agent, perf_team = perf_map[(grid_ev.player_id, grid_ev.game_id)]
            agent_id = agent_id or perf_agent
            team_id = team_id or perf_team
        result.cast_telemetry.append(
            StlCastTelemetry(
                observation_id=obs_id,
                series_id=grid_ev.series_id,
                game_id=grid_ev.game_id,
                round_id=grid_ev.round_id,
                grid_event_id=event_id,
                in_grid=True,
                cast_origin_source="GRID_ONLY",
                occurred_at=grid_ev.occurred_at,
                player_id=grid_ev.player_id,
                team_id=team_id,
                agent_id=agent_id,
                ability_id=grid_ev.ability_id or "unknown",
                slot="GRID_ONLY",
                charges_consumed=1,
                quality="missing_both",
                precision="unknown",
                low_rate_1hz=False,
                within_map_bounds=within_bounds,
                position=grid_pos_3d,
                view_direction=None,
                velocity=None,
                interpolation_weight=None,
            )
        )
        if grid_ev.round_id is not None and grid_ev.round_id in reconstructed.complete_round_ids:
            coord = (
                CoordinateObservation(
                    x=grid_pos_3d[0],
                    y=grid_pos_3d[1],
                    z=0.0,
                    coordinate_system_id=f"grid-val-{match_obj.map_id}-cm",
                )
                if grid_pos_3d is not None
                else None
            )
            result.ability_observations.append(
                AbilityObservation(
                    id=obs_id,
                    source_label=SourceLabel.GRID_STL_OFFICIAL,
                    series_id=grid_ev.series_id,
                    match_id=grid_ev.game_id,
                    round_id=grid_ev.round_id,
                    timestamp=grid_ev.occurred_at,
                    player_id=grid_ev.player_id,
                    team_id=team_id,
                    ability_id=grid_ev.ability_id or "unknown",
                    agent_id=agent_id,
                    kind=AbilityObservationKind.ACTIVATION,
                    position=coord,
                )
            )

    result.quality_counts = dict(sorted(quality_counts.items()))
    result.precision_counts = dict(sorted(precision_counts.items()))
    return result
