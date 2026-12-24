"""Offline CLI for evidence-bounded tactical scouting across JSON snapshots and STL corpus."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.intelligence.engine import IntelligenceEngine
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import (
    build_corpus_scouting_report,
    detect_corpus_patterns,
    detect_corpus_weaknesses,
)
from stratx.intelligence.tactical.engine import TacticalEngine
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.tactical.reports import (
    render_corpus_markdown,
    render_corpus_metrics_csv,
    render_markdown,
    render_metrics_csv,
)
from stratx.storage.analytical import resolve_analytical_paths

_ALWAYS_UNSUPPORTED = {
    "sites": (
        "No verified A/B/C site identifiers or site boundaries exist in STL or internal feeds."
    ),
    "rotations": ("No continuous full-round movement trajectories exist in STL or internal feeds."),
}

_JSON_ONLY_UNSUPPORTED = {
    "heatmap": "Coordinates are unavailable in in-memory JSON snapshots; use `--source stl`.",
    "interactions": (
        "No verified ability activation/effect or Operator observation contract is available "
        "in the tactical dataset."
    ),
    "player": (
        "Detailed player STL scouting requires `--source stl` or `stratx intelligence player`."
    ),
    "post-plant": "Post-plant and phase breakdown requires `--source stl`.",
}

_METRIC_PREFIXES = {
    "map": ("map_win_rate:",),
    "sides": ("attack_", "defence_"),
    "openings": ("first_kill_", "round_recovery_after_first_death", "time_to_first_kill_"),
    "economy": ("average_recorded_credits_spent", "round_win_rate_with_recorded_economy"),
    "compositions": ("agent_selection_rate:", "observed_composition_game_win_rate:"),
}


def _add_common_filters(command: argparse.ArgumentParser) -> None:
    command.add_argument("--opponent-id")
    command.add_argument("--tournament-id")
    command.add_argument("--series-id")
    command.add_argument("--map-id")
    command.add_argument("--season", type=int)
    command.add_argument("--patch")
    command.add_argument("--starts-after", type=_datetime_argument)
    command.add_argument("--starts-before", type=_datetime_argument)
    command.add_argument("--last-series", type=int)
    command.add_argument("--side", choices=("ATTACK", "DEFENCE"))
    command.add_argument("--round-winner-team-id")
    command.add_argument(
        "--round-type",
        choices=("ALL", "PISTOL", "REGULATION", "OVERTIME"),
        default="ALL",
    )
    command.add_argument("--economy-spend-min", type=int)
    command.add_argument("--economy-spend-max", type=int)
    command.add_argument(
        "--economy-category",
        choices=("PISTOL", "ECO", "FORCE_HALF", "FULL_BUY"),
    )
    command.add_argument("--agent-id", action="append", default=[])
    command.add_argument(
        "--quality-mode",
        choices=("ELIGIBLE", "PASS_ONLY"),
        default="ELIGIBLE",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run source-labelled tactical analysis over JSON snapshots or STL Parquet/DuckDB."
        )
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in (
        ("team", "summarize team performance and supported tactical metrics"),
        ("player", "summarize player tactical stats using historical roster attribution"),
        ("map", "show map participation and historical game rates; not map picks"),
        ("sides", "show explicit attack and defence round rates"),
        ("sites", "check site analysis availability (blocked without site labels)"),
        ("openings", "analyze recorded opening kills, deaths, and trade windows"),
        ("economy", "summarize freeze-time loadout/money and derived buy-tier outcomes"),
        ("compositions", "summarize observed agent selections and complete lineups"),
        ("post-plant", "summarize spike plants, post-plant conversions, and round phases"),
        ("rotations", "check rotation analysis availability (blocked without paths)"),
        ("heatmap", "compute coordinate-space spatial density grid (`--source stl`)"),
        ("round", "reconstruct available events for one historical round"),
        ("patterns", "detect recurring tendencies vs verified baselines"),
        ("weaknesses", "run FDR-screened vulnerability assessment"),
        ("compare", "compare two teams with identical base filters"),
        ("report", "generate a deterministic scouting report"),
        ("capabilities", "list capabilities supported by the selected source"),
        ("interactions", "check utility and Operator interaction availability"),
    ):
        command = commands.add_parser(action, help=description)
        command.add_argument(
            "--source",
            choices=("auto", "stl", "json"),
            default="auto",
            help="select analytical source (`stl` DuckDB/Parquet, `json` DatasetStore, or `auto`)",
        )
        command.add_argument("--dataset-id")
        command.add_argument("--store-dir", type=Path)
        if action in {
            "team",
            "map",
            "sides",
            "sites",
            "openings",
            "economy",
            "compositions",
            "post-plant",
            "rotations",
            "heatmap",
            "patterns",
            "weaknesses",
            "report",
            "interactions",
        }:
            req_team = action != "heatmap"
            command.add_argument("--team-id", required=req_team)
        if action == "player":
            command.add_argument("--player-id", required=True)
            command.add_argument("--team-id")
        if action in {
            "map",
            "team",
            "player",
            "sides",
            "openings",
            "economy",
            "compositions",
            "post-plant",
            "heatmap",
            "patterns",
            "weaknesses",
            "compare",
            "report",
            "interactions",
        }:
            _add_common_filters(command)
        if action == "interactions":
            command.add_argument("--player-id")
            command.add_argument("--window-seconds", type=float, default=8.0)
        if action == "heatmap":
            command.add_argument(
                "--layer",
                choices=("cast_origin", "weapon_possession"),
                default="cast_origin",
            )
            command.add_argument("--grid-size", type=int, default=16)
            command.add_argument("--ability-id")
            command.add_argument("--weapon-id")
            command.add_argument("--exclude-1hz", action="store_true")
            command.add_argument("--player-id")
        if action == "round":
            command.add_argument("--series-id", required=True)
            command.add_argument("--game-id", required=True, help="internal match/game identifier")
            command.add_argument("--round-id", required=True)
        if action == "compare":
            command.add_argument("--team-a", required=True)
            command.add_argument("--team-b", required=True)
        if action == "report":
            command.add_argument("--observations-file", type=Path)
            command.add_argument("--weapon-metadata-file", type=Path)
            command.add_argument("--charts", action="store_true")
            command.add_argument(
                "--include-specialists",
                action="store_true",
                help="embed Phase 5 STL Utility & Operator sections inside scouting report",
            )
            command.add_argument(
                "--include-predictions",
                action="store_true",
                help="embed optional Phase 6 ML predictive intelligence section if available",
            )
        command.add_argument("--format", choices=("json", "markdown", "csv"), default="json")
    return parser


def _has_stl_corpus(settings: Settings) -> bool:
    paths = resolve_analytical_paths(settings)
    series_dir = paths.parquet_dir / "series"
    return series_dir.is_dir() and any(series_dir.rglob("*.parquet"))


def _use_stl_corpus(args: argparse.Namespace, settings: Settings) -> bool:
    source = str(getattr(args, "source", "auto"))
    if source == "json":
        return False
    if source == "stl":
        return True
    if (
        getattr(args, "dataset_id", None) is not None
        or getattr(args, "store_dir", None) is not None
    ):
        return False
    return _has_stl_corpus(settings)


def main(argv: Sequence[str] | None = None) -> int:
    """Run an offline scouting command; unavailable capabilities exit with code 3."""
    args = _parser().parse_args(list(argv) if argv is not None else sys.argv[1:])
    if args.action in _ALWAYS_UNSUPPORTED:
        print(
            json.dumps(
                {
                    "status": "UNAVAILABLE",
                    "capability": args.action,
                    "reason": _ALWAYS_UNSUPPORTED[args.action],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 3
    try:
        settings = load_settings()
        use_stl = _use_stl_corpus(args, settings)
        if not use_stl and args.action in _JSON_ONLY_UNSUPPORTED:
            print(
                json.dumps(
                    {
                        "status": "UNAVAILABLE",
                        "capability": args.action,
                        "reason": _JSON_ONLY_UNSUPPORTED[args.action],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 3
        output = _run_stl(args, settings) if use_stl else _run_json(args, settings)
        if isinstance(output, str):
            print(output, end="" if output.endswith("\n") else "\n")
        else:
            print(json.dumps(output, indent=2, sort_keys=True, default=str))
        return 0
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    except (StratXError, OSError, ValueError) as exc:
        print(f"Scouting command failed: {exc}", file=sys.stderr)
        return 1


def _run_stl(args: argparse.Namespace, settings: Settings) -> Any:
    engine = CorpusTacticalEngine(settings)
    try:
        if args.action == "capabilities":
            from stratx.preprocessing.cli import _VERIFIED_CAPABILITY_MATRIX

            snap = engine.repository.snapshot_info()
            return {
                "source_label": "GRID_STL_OFFICIAL",
                "dataset_commit_sha": snap.get("dataset_commit_sha"),
                "capabilities": dict(_VERIFIED_CAPABILITY_MATRIX),
                "blocked_actions": dict(_ALWAYS_UNSUPPORTED),
            }
        if args.action == "round":
            return engine.round_timeline(
                series_id=args.series_id,
                game_id=args.game_id,
                round_id=args.round_id,
            ).model_dump(mode="json")
        if args.action == "player":
            filters = _filters(args, team_id=getattr(args, "team_id", None))
            return engine.player_profile(args.player_id, filters=filters).model_dump(mode="json")
        if args.action == "compare":
            filters = _filters(args, team_id=None)
            return engine.compare_teams(args.team_a, args.team_b, filters=filters).model_dump(
                mode="json"
            )
        if args.action == "heatmap":
            filters = _filters(args, team_id=getattr(args, "team_id", None))
            return engine.spatial_density(
                filters,
                layer=args.layer,
                grid_size=args.grid_size,
                ability_id=args.ability_id,
                weapon_id=args.weapon_id,
                exclude_1hz=bool(args.exclude_1hz),
            ).model_dump(mode="json")
        if args.action == "economy":
            filters = _filters(args, team_id=args.team_id)
            return engine.economy_analysis(filters).model_dump(mode="json")
        if args.action == "post-plant":
            filters = _filters(args, team_id=args.team_id)
            return engine.post_plant_and_phase_analysis(filters).model_dump(mode="json")
        if args.action == "patterns":
            filters = _filters(args, team_id=args.team_id)
            items = detect_corpus_patterns(engine, filters)
            return {
                "source_label": "GRID_STL_OFFICIAL",
                "effective_filters": filters.model_dump(
                    mode="json", exclude_none=True, exclude_defaults=True
                ),
                "count": len(items),
                "patterns": [p.model_dump(mode="json") for p in items],
            }
        if args.action == "weaknesses":
            filters = _filters(args, team_id=args.team_id)
            items_w = detect_corpus_weaknesses(engine, filters)
            return {
                "source_label": "GRID_STL_OFFICIAL",
                "classification_methodology": (
                    "Baseline comparison with Cohen's h effect size & Benjamini-Hochberg FDR"
                ),
                "effective_filters": filters.model_dump(
                    mode="json", exclude_none=True, exclude_defaults=True
                ),
                "count": len(items_w),
                "weaknesses": [w.model_dump(mode="json") for w in items_w],
            }
        if args.action == "interactions":
            from stratx.intelligence.specialized.interactions import CorpusInteractionEngine

            filters = _filters(args, team_id=getattr(args, "team_id", None))
            return (
                CorpusInteractionEngine(settings)
                .analyze(
                    filters,
                    window_seconds=float(getattr(args, "window_seconds", 8.0)),
                )
                .model_dump(mode="json")
            )
        if args.action == "report":
            filters = _filters(args, team_id=args.team_id)
            report = build_corpus_scouting_report(
                engine,
                filters,
                include_charts=bool(getattr(args, "charts", False)),
                include_predictions=bool(getattr(args, "include_predictions", False)),
            )
            if bool(getattr(args, "include_specialists", False)):
                from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
                from stratx.intelligence.operator.reports import render_corpus_operator_markdown
                from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
                from stratx.intelligence.utility.reports import render_corpus_utility_markdown

                u_rep = CorpusUtilityEngine(settings).build_report(
                    filters, generate_charts=bool(getattr(args, "charts", False))
                )
                o_rep = CorpusOperatorEngine(settings).build_report(
                    filters, generate_charts=bool(getattr(args, "charts", False))
                )
                if args.format == "markdown":
                    return (
                        render_corpus_markdown(report)
                        + "\n"
                        + render_corpus_utility_markdown(u_rep)
                        + "\n"
                        + render_corpus_operator_markdown(o_rep)
                    )
                if args.format == "csv":
                    return render_corpus_metrics_csv(report.team_overview)
                payload = report.model_dump(mode="json")
                payload["specialized_components"] = {
                    "utility": u_rep.model_dump(mode="json"),
                    "operator": o_rep.model_dump(mode="json"),
                }
                return payload
            if args.format == "markdown":
                return render_corpus_markdown(report)
            if args.format == "csv":
                return render_corpus_metrics_csv(report.team_overview)
            return report.model_dump(mode="json")

        # team, map, sides, openings, compositions
        filters = _filters(args, team_id=args.team_id)
        overview = engine.team_profile(filters)
        if args.action == "map":
            return {
                "source_label": overview.source_label.value,
                "dataset_commit_sha": overview.dataset_commit_sha,
                "team_id": overview.team_id,
                "team_name": overview.team_name,
                "effective_filters": overview.effective_filters.model_dump(
                    mode="json", exclude_none=True, exclude_defaults=True
                ),
                "maps": [m.model_dump(mode="json") for m in overview.map_breakdown],
                "limitations": list(overview.limitations),
            }
        if args.action == "compositions":
            return {
                "source_label": overview.source_label.value,
                "dataset_commit_sha": overview.dataset_commit_sha,
                "team_id": overview.team_id,
                "team_name": overview.team_name,
                "compositions": [c.model_dump(mode="json") for c in overview.top_compositions],
            }
        if args.action == "sides":
            overview = overview.model_copy(
                update={
                    "metrics": tuple(
                        m
                        for m in overview.metrics
                        if m.name.startswith(
                            ("attack_", "defence_", "pistol_", "regulation_", "overtime_")
                        )
                    )
                }
            )
        elif args.action == "openings":
            overview = overview.model_copy(
                update={
                    "metrics": tuple(
                        m
                        for m in overview.metrics
                        if m.name.startswith(
                            ("opening_", "first_kill_", "round_recovery_", "traded_death_")
                        )
                    )
                }
            )
        if args.format == "csv":
            return render_corpus_metrics_csv(overview)
        if args.format == "markdown":
            rep = build_corpus_scouting_report(engine, filters, include_charts=False)
            return render_corpus_markdown(rep)
        return overview.model_dump(mode="json")
    finally:
        engine.close()


def _run_json(args: argparse.Namespace, settings: Settings) -> Any:
    if not args.dataset_id:
        raise ValueError("--dataset-id is required when querying the JSON DatasetStore")
    store = DatasetStore(args.store_dir or _default_store_root(settings))
    dataset = store.load_dataset(args.dataset_id)
    tactical = TacticalEngine()
    if args.action == "capabilities":
        return {
            "source_label": dataset.source_label.value,
            "dataset_id": args.dataset_id,
            "capabilities": [item.model_dump(mode="json") for item in tactical.capabilities()],
        }
    if args.action == "round":
        return tactical.round_timeline(
            dataset,
            series_id=args.series_id,
            match_id=args.game_id,
            round_id=args.round_id,
            dataset_id=args.dataset_id,
        ).model_dump(mode="json")
    if args.action == "compare":
        filters = _filters(args, team_id=None)
        return tactical.compare(
            dataset,
            args.team_a,
            args.team_b,
            filters=filters,
            dataset_id=args.dataset_id,
        ).model_dump(mode="json")
    if args.action in {"patterns", "weaknesses"}:
        patterns = IntelligenceEngine().patterns(dataset, args.team_id, dataset_id=args.dataset_id)
        return {
            "source_label": dataset.source_label.value,
            "dataset_id": args.dataset_id,
            "classification": "RULE_SCREEN_FINDINGS_NOT_CONFIRMED_WEAKNESSES",
            "items": [pattern.model_dump(mode="json") for pattern in patterns],
        }
    filters = _filters(args, team_id=args.team_id)
    profile = tactical.profile(dataset, args.team_id, filters=filters, dataset_id=args.dataset_id)
    if args.action in _METRIC_PREFIXES:
        prefixes = _METRIC_PREFIXES[args.action]
        profile = profile.model_copy(
            update={
                "metrics": tuple(
                    metric for metric in profile.metrics if metric.name.startswith(prefixes)
                )
            }
        )
    if args.action == "report":
        report = tactical.report(dataset, args.team_id, filters=filters, dataset_id=args.dataset_id)
        if args.weapon_metadata_file and not args.observations_file:
            raise ValueError("weapon metadata requires a specialist observations file")
        if args.observations_file:
            if filters != TacticalFilters(team_id=args.team_id) or args.format == "csv":
                raise ValueError(
                    "specialist report sections require an unfiltered team report in JSON "
                    "or Markdown"
                )
            from pydantic import ValidationError

            from stratx.intelligence.operator.engine import OperatorEngine
            from stratx.intelligence.specialized.models import (
                SpecialistObservations,
                WeaponMetadata,
            )
            from stratx.intelligence.specialized.reports import (
                render_operator_markdown,
                render_utility_markdown,
            )
            from stratx.intelligence.utility.engine import UtilityEngine

            try:
                observations = SpecialistObservations.model_validate_json(
                    args.observations_file.read_text(encoding="utf-8")
                )
            except ValidationError as exc:
                raise ValueError("invalid specialist observation file") from exc
            utility = UtilityEngine().report(
                dataset, observations, dataset_id=args.dataset_id, team_id=args.team_id
            )
            operator = None
            if args.weapon_metadata_file:
                try:
                    raw_metadata = json.loads(args.weapon_metadata_file.read_text(encoding="utf-8"))
                    if not isinstance(raw_metadata, list):
                        raise ValueError("weapon metadata must be a JSON list")
                    metadata = [WeaponMetadata.model_validate(item) for item in raw_metadata]
                except (ValidationError, json.JSONDecodeError) as exc:
                    raise ValueError("invalid specialist weapon metadata file") from exc
                operator = OperatorEngine().report(
                    dataset,
                    observations,
                    dataset_id=args.dataset_id,
                    team_id=args.team_id,
                    metadata=metadata,
                )
            if args.format == "markdown":
                text = render_markdown(report) + "\n" + render_utility_markdown(utility)
                return text + ("\n" + render_operator_markdown(operator) if operator else "")
            result = report.model_dump(mode="json")
            result["specialized_components"] = {
                "utility": utility.model_dump(mode="json"),
                "operator": operator.model_dump(mode="json") if operator else None,
            }
            return result
        if args.format == "markdown":
            return render_markdown(report)
        if args.format == "csv":
            return render_metrics_csv(report.profile)
        return report.model_dump(mode="json")
    if args.format == "csv":
        return render_metrics_csv(profile)
    if args.format == "markdown":
        report = tactical.report(dataset, args.team_id, filters=filters, dataset_id=args.dataset_id)
        return render_markdown(report)
    return profile.model_dump(mode="json")


def _filters(args: argparse.Namespace, *, team_id: str | None) -> TacticalFilters:
    return TacticalFilters(
        team_id=team_id,
        opponent_id=getattr(args, "opponent_id", None),
        player_id=getattr(args, "player_id", None),
        tournament_id=getattr(args, "tournament_id", None),
        series_id=getattr(args, "series_id", None) if args.action != "round" else None,
        map_id=getattr(args, "map_id", None),
        season=getattr(args, "season", None),
        patch=getattr(args, "patch", None),
        starts_after=getattr(args, "starts_after", None),
        starts_before=getattr(args, "starts_before", None),
        last_series=getattr(args, "last_series", None),
        side=getattr(args, "side", None),
        round_winner_team_id=getattr(args, "round_winner_team_id", None),
        round_type=getattr(args, "round_type", "ALL"),
        economy_spend_min=getattr(args, "economy_spend_min", None),
        economy_spend_max=getattr(args, "economy_spend_max", None),
        economy_category=getattr(args, "economy_category", None),
        agent_ids=tuple(getattr(args, "agent_id", ())),
        quality_mode=getattr(args, "quality_mode", "ELIGIBLE"),
    )


def _datetime_argument(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an ISO-8601 datetime") from exc
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("datetime must include a timezone, for example +00:00")
    return parsed


def _default_store_root(settings: Settings) -> Path:
    return settings.resolve_path("data/processed/analytics")
