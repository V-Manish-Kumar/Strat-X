"""Unified offline CLI for utility and Operator intelligence across STL Parquet and JSON."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, DataValidationError, StratXError
from stratx.domain.models import Side
from stratx.intelligence.operator.corpus_operator import CorpusOperatorEngine
from stratx.intelligence.operator.engine import OperatorEngine
from stratx.intelligence.operator.reports import (
    render_corpus_operator_csv,
    render_corpus_operator_markdown,
)
from stratx.intelligence.specialized.models import (
    AbilityCategory,
    AgentAbilityMetadata,
    SpecialistObservations,
    WeaponMetadata,
)
from stratx.intelligence.specialized.reports import (
    render_operator_markdown,
    render_utility_markdown,
)
from stratx.intelligence.tactical.models import TacticalFilters
from stratx.intelligence.utility.ability_registry import list_registered_abilities
from stratx.intelligence.utility.corpus_utility import CorpusUtilityEngine
from stratx.intelligence.utility.engine import UtilityEngine
from stratx.intelligence.utility.reports import (
    render_corpus_utility_csv,
    render_corpus_utility_markdown,
)
from stratx.storage.analytical import resolve_analytical_paths

_JSON_UNAVAILABLE: dict[str, dict[str, str]] = {
    "utility": {
        "heatmap": (
            "No verified map transform, orientation, bounds, or coordinates exist in JSON mode."
        ),
        "outcomes": (
            "Ability damage, assists, affected-player linkage, and causal outcomes are not "
            "established in JSON companion mode."
        ),
        "library": (
            "No verified map/site metadata or placement semantics exist in JSON companion mode."
        ),
        "coordination": (
            "Cross-agent temporal pairs can be counted via sequences, but verified coordination "
            "intent is unavailable."
        ),
        "capabilities": (
            "Capability verification runs against STL analytical storage (`--source stl`)."
        ),
    },
    "operator": {
        "heatmap": ("No verified map transform, bounds, or complete positions exist in JSON mode."),
        "transitions": (
            "No verified position cadence or map-region definitions exist in JSON companion mode."
        ),
        "economy": "JSON weapon observations are not linked to round economy or transfers.",
        "patterns": (
            "No verified map-region or full telemetry is available in JSON companion mode."
        ),
        "weaknesses": "A vulnerability assessment is not supported in JSON companion mode.",
        "capabilities": (
            "Capability verification runs against STL analytical storage (`--source stl`)."
        ),
    },
}


def _has_stl_corpus(settings: Settings) -> bool:
    paths = resolve_analytical_paths(settings)
    series_dir = paths.parquet_dir / "series"
    return series_dir.is_dir() and any(series_dir.rglob("*.parquet"))


def _use_stl(args: argparse.Namespace, settings: Settings) -> bool:
    src = str(getattr(args, "source", "auto"))
    if src == "json":
        return False
    if src == "stl":
        return True
    if (
        getattr(args, "observations_file", None) is not None
        or getattr(args, "dataset_id", None) is not None
    ):
        return False
    return _has_stl_corpus(settings)


def _is_explicit_json(arguments: Sequence[str], settings: Settings) -> bool:
    for idx, tok in enumerate(arguments):
        if tok == "--source" and idx + 1 < len(arguments):
            src = arguments[idx + 1]
            if src == "json":
                return True
            if src == "stl":
                return False
        elif tok.startswith("--source="):
            src = tok.split("=", 1)[1]
            if src == "json":
                return True
            if src == "stl":
                return False
    if any(
        tok in {"--observations-file", "--dataset-id"}
        or tok.startswith("--observations-file=")
        or tok.startswith("--dataset-id=")
        for tok in arguments
    ):
        return True
    return not _has_stl_corpus(settings)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one specialist subcommand (`utility` or `operator`) across STL or JSON sources."""
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if not arguments or arguments[0] not in {"utility", "operator"}:
        print("Expected `utility` or `operator` specialist family.", file=sys.stderr)
        return 2
    family, rest = arguments[0], arguments[1:]
    settings = load_settings()
    explicit_json = _is_explicit_json(rest, settings)
    parser = _parser(family, allow_stl_filters=not explicit_json)
    try:
        args = parser.parse_args(rest)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    use_stl = _use_stl(args, settings)
    if not use_stl and args.action in _JSON_UNAVAILABLE.get(family, {}):
        print(
            json.dumps(
                {
                    "status": "UNAVAILABLE",
                    "capability": f"{family}.{args.action}",
                    "reason": _JSON_UNAVAILABLE[family][args.action],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 3

    try:
        output = _run_stl(family, args, settings) if use_stl else _run_json(family, args, settings)
    except DataValidationError as exc:
        if use_stl:
            print(
                json.dumps(
                    {
                        "status": "UNAVAILABLE",
                        "capability": f"{family}.{args.action}",
                        "reason": str(exc),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 3
        print(f"Specialist analysis failed: {exc}", file=sys.stderr)
        return 1
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, StratXError, ValidationError, json.JSONDecodeError) as exc:
        print(f"Specialist analysis failed: {exc}", file=sys.stderr)
        return 1

    if isinstance(output, str):
        print(output, end="" if output.endswith("\n") else "\n")
    else:
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
    return 0


def _parser(family: str, *, allow_stl_filters: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"stratx {family}",
        description=(
            "Analyze utility or Operator intelligence across STL Parquet/DuckDB or JSON companions."
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)
    if family == "utility":
        action_descriptions = {
            "overview": "summarize observed utility activations, usage & timing",
            "player": "summarize player-level ability activations",
            "abilities": "summarize registered or observed ability identifiers",
            "timing": "summarize round-relative activation timing distributions",
            "placements": "summarize activation-origin coordinate coverage or library entries",
            "heatmap": "generate coordinate-bounded activation-origin heatmap (`--map-id`)",
            "sequences": "identify ordered ability activation pairs",
            "coordination": "identify multi-player temporal coordination candidates",
            "outcomes": "analyze direct ability damage & round-outcome associations",
            "library": "query recurring historical cast-origin reference library (`--map-id`)",
            "report": "generate 14-section deterministic utility report",
            "capabilities": "verify utility telemetry capabilities on active store",
        }
    else:
        action_descriptions = {
            "overview": "summarize team or corpus Operator observations",
            "profile": "profile one player's Operator observations & recurring criteria",
            "engagements": "summarize confirmed Operator damage, kills & round phases",
            "openings": "analyze earliest round kills & carrier first deaths with Operator",
            "heatmap": "generate freeze-time Operator possession heatmap (`--map-id`)",
            "positions": "summarize Operator freeze-time positioning observations",
            "transitions": "analyze consecutive-round freeze-end setup shifts & cadence status",
            "economy": "analyze economy-dependent Operator possession & retention",
            "patterns": "discover rule-based Operator behavioral patterns",
            "weaknesses": "run cluster-FDR Operator vulnerability screening",
            "compare": "compare two Operator players with comparable filters",
            "report": "generate 14-section deterministic Operator report",
            "capabilities": "verify Operator weapon telemetry capabilities on active store",
        }

    for action, description in action_descriptions.items():
        command = commands.add_parser(action, help=description)
        command.add_argument(
            "--source",
            choices=("auto", "stl", "json"),
            default="auto",
            help="select analytical source (`stl` DuckDB/Parquet, `json` companion, or `auto`)",
        )
        # Optional JSON companion arguments
        command.add_argument("--dataset-id")
        command.add_argument("--observations-file", type=Path)
        command.add_argument("--store-dir", type=Path)
        command.add_argument("--metadata-file", type=Path)
        # Shared filters (preserve strict JSON rejection on unsupported companion flags)
        command.add_argument("--team-id")
        if allow_stl_filters:
            command.add_argument("--opponent-id")
            command.add_argument("--map-id")
            command.add_argument("--side", choices=("ATTACK", "DEFENCE"))
            command.add_argument("--patch")
            command.add_argument("--starts-after", type=_dt_arg)
            command.add_argument("--starts-before", type=_dt_arg)
            command.add_argument("--last-series", type=int)
            command.add_argument(
                "--quality-mode", choices=("ELIGIBLE", "PASS_ONLY"), default="ELIGIBLE"
            )
            command.add_argument("--charts", action="store_true")
        command.add_argument("--format", choices=("json", "markdown", "csv"), default="json")

        if family == "utility":
            if not allow_stl_filters:
                if action not in {"sequences", "report"}:
                    command.add_argument("--player-id", required=action == "player")
                    command.add_argument("--ability-id", required=action == "abilities")
                command.add_argument("--map-id")
                command.add_argument("--side", choices=("ATTACK", "DEFENCE"))
            else:
                command.add_argument("--player-id")
                command.add_argument("--agent-id")
                command.add_argument("--ability-id")
                command.add_argument(
                    "--category",
                    choices=[c.value for c in AbilityCategory],
                )
                command.add_argument(
                    "--layer",
                    choices=("activation_origin", "landing", "effect"),
                    default="activation_origin",
                )
                command.add_argument("--grid-size", type=int, default=16)
                command.add_argument("--exclude-1hz", action="store_true")
            command.add_argument("--window-seconds", type=float, default=8.0)
        else:
            command.add_argument("--game-patch")
            command.add_argument("--operator-weapon-id")
            if action == "compare":
                command.add_argument("--player-a", required=True)
                command.add_argument("--player-b", required=True)
            else:
                command.add_argument(
                    "--player-id",
                    required=(not allow_stl_filters and action == "profile"),
                )
            if action == "positions" or allow_stl_filters:
                command.add_argument("--observation-kind")
            if allow_stl_filters:
                command.add_argument(
                    "--layer",
                    choices=("freeze_time_possession", "firing", "kill", "death_while_possessing"),
                    default="freeze_time_possession",
                )
                command.add_argument("--grid-size", type=int, default=16)
    return parser


def _stl_filters(args: argparse.Namespace) -> TacticalFilters:
    agent_id = getattr(args, "agent_id", None)
    return TacticalFilters(
        team_id=getattr(args, "team_id", None),
        opponent_id=getattr(args, "opponent_id", None),
        player_id=getattr(args, "player_id", None),
        map_id=getattr(args, "map_id", None),
        patch=getattr(args, "patch", None) or getattr(args, "game_patch", None),
        starts_after=getattr(args, "starts_after", None),
        starts_before=getattr(args, "starts_before", None),
        last_series=getattr(args, "last_series", None),
        side=Side(args.side) if getattr(args, "side", None) else None,
        agent_ids=(agent_id.casefold(),) if agent_id else (),
        quality_mode=getattr(args, "quality_mode", "ELIGIBLE"),
    )


def _run_stl(family: str, args: argparse.Namespace, settings: Settings) -> Any:
    flt = _stl_filters(args)
    if family == "utility":
        engine = CorpusUtilityEngine(settings)
        cat = AbilityCategory(args.category) if getattr(args, "category", None) else None
        ab_id = getattr(args, "ability_id", None)
        ag_id = getattr(args, "agent_id", None)
        if args.action == "capabilities":
            return engine.verify_capabilities().model_dump(mode="json")
        if args.action == "abilities":
            specs = list_registered_abilities(agent_id=ag_id)
            if ab_id:
                specs = tuple(s for s in specs if s.ability_id == ab_id.casefold())
            usage = engine.usage_and_timing(flt, ability_id=ab_id, category=cat)
            return {
                "source_label": usage.source_label.value,
                "dataset_commit_sha": usage.dataset_commit_sha,
                "registered_metadata_count": len(specs),
                "registered_abilities": [
                    {
                        "agent_id": s.agent_id,
                        "agent_name": s.agent_name,
                        "agent_role": s.agent_role,
                        "ability_id": s.ability_id,
                        "ability_name": s.ability_name,
                        "categories": [c.value for c in s.categories],
                        "observed_slots": list(s.observed_slots),
                        "slot_notes": s.slot_notes,
                    }
                    for s in specs
                ],
                "observed_usage": [a.model_dump(mode="json") for a in usage.abilities],
            }
        if args.action == "heatmap":
            return engine.heatmap(
                flt,
                layer=args.layer,
                ability_id=ab_id,
                category=cat,
                grid_size=args.grid_size,
                exclude_1hz=bool(args.exclude_1hz),
            ).model_dump(mode="json")
        if args.action in {"library", "placements"}:
            return engine.reference_library(
                flt,
                agent_id=ag_id,
                ability_id=ab_id,
            ).model_dump(mode="json")
        if args.action in {"sequences", "coordination"}:
            items = engine.sequences_and_coordination(
                flt,
                window_seconds=float(args.window_seconds),
                multi_player_only=args.action == "coordination",
            )
            return {
                "source_label": "GRID_STL_OFFICIAL",
                "window_seconds": args.window_seconds,
                "multi_player_only": args.action == "coordination",
                "count": len(items),
                "items": [i.model_dump(mode="json") for i in items],
            }
        if args.action == "outcomes":
            return engine.outcome_associations(flt).model_dump(mode="json")
        if args.action == "report":
            rep = engine.build_report(
                flt,
                ability_id=ab_id,
                window_seconds=float(args.window_seconds),
                generate_charts=bool(args.charts),
            )
            if args.format == "markdown":
                return render_corpus_utility_markdown(rep)
            if args.format == "csv":
                return render_corpus_utility_csv(rep)
            return rep.model_dump(mode="json")
        usage = engine.usage_and_timing(flt, ability_id=ab_id, category=cat)
        if args.action == "timing":
            return {
                "source_label": usage.source_label.value,
                "dataset_commit_sha": usage.dataset_commit_sha,
                "eligible_round_count": usage.eligible_round_count,
                "timing": usage.timing.model_dump(mode="json"),
            }
        return usage.model_dump(mode="json")

    op_engine = CorpusOperatorEngine(settings)
    if args.action == "capabilities":
        return op_engine.verify_capabilities().model_dump(mode="json")
    if args.action == "openings":
        return op_engine.opening_duels(flt).model_dump(mode="json")
    if args.action == "heatmap":
        return op_engine.heatmap(flt, layer=args.layer, grid_size=args.grid_size).model_dump(
            mode="json"
        )
    if args.action in {"positions", "transitions"}:
        return op_engine.repositioning(flt).model_dump(mode="json")
    if args.action == "economy":
        return op_engine.economy(flt).model_dump(mode="json")
    if args.action in {"patterns", "weaknesses"}:
        pats, vulns = op_engine.patterns_and_vulnerabilities(flt)
        return {
            "source_label": "GRID_STL_OFFICIAL",
            "patterns": [p.model_dump(mode="json") for p in pats],
            "vulnerabilities": [v.model_dump(mode="json") for v in vulns],
        }
    if args.action == "compare":
        return op_engine.compare_players(args.player_a, args.player_b, base_filters=flt).model_dump(
            mode="json"
        )
    if args.action == "report":
        op_rep = op_engine.build_report(flt, generate_charts=bool(args.charts))
        if args.format == "markdown":
            return render_corpus_operator_markdown(op_rep)
        if args.format == "csv":
            return render_corpus_operator_csv(op_rep)
        return op_rep.model_dump(mode="json")
    return op_engine.profile(flt).model_dump(mode="json")


def _run_json(family: str, args: argparse.Namespace, settings: Settings) -> Any:
    if not args.dataset_id or not args.observations_file:
        raise ValueError(
            "JSON mode requires --dataset-id and --observations-file (or use --source stl)."
        )
    store = DatasetStore(args.store_dir or _default_store_root(settings))
    dataset = store.load_dataset(args.dataset_id)
    observation_payload = json.loads(args.observations_file.read_text(encoding="utf-8"))
    observations = SpecialistObservations.model_validate(observation_payload)
    if family == "utility":
        utility_engine = UtilityEngine()
        metadata = _load_metadata(args.metadata_file, AgentAbilityMetadata)
        if args.action == "sequences":
            return {
                "source_label": dataset.source_label.value,
                "dataset_id": args.dataset_id,
                "window_seconds": args.window_seconds,
                "items": [
                    item.model_dump(mode="json")
                    for item in utility_engine.sequences(
                        dataset,
                        observations,
                        dataset_id=args.dataset_id,
                        team_id=args.team_id,
                        player_id=args.player_id,
                        ability_id=args.ability_id,
                        map_id=args.map_id,
                        side=Side(args.side) if args.side else None,
                        window_seconds=args.window_seconds,
                    )
                ],
                "limitations": [
                    "Sequences are temporal associations, not proof of intent or causation.",
                    "Only recorded activations are included; event-feed completeness is not "
                    "established.",
                ],
            }
        if args.action == "placements":
            return {
                "source_label": dataset.source_label.value,
                "dataset_id": args.dataset_id,
                "status": "OBSERVATION_SUMMARY_NOT_HEATMAP",
                "items": [
                    item.model_dump(mode="json")
                    for item in utility_engine.placement_observations(
                        dataset,
                        observations,
                        dataset_id=args.dataset_id,
                        team_id=args.team_id,
                        player_id=args.player_id,
                        ability_id=args.ability_id,
                        map_id=args.map_id,
                        side=Side(args.side) if args.side else None,
                    )
                ],
            }
        report = utility_engine.report(
            dataset,
            observations,
            dataset_id=args.dataset_id,
            team_id=args.team_id,
            player_id=getattr(args, "player_id", None),
            ability_id=getattr(args, "ability_id", None),
            map_id=args.map_id,
            side=Side(args.side) if args.side else None,
            metadata=metadata,
            sequence_window_seconds=getattr(args, "window_seconds", 8.0),
        )
        if args.action == "report" and args.format == "markdown":
            return render_utility_markdown(report)
        if args.action in {"timing", "player", "abilities", "overview"}:
            return report.summary.model_dump(mode="json")
        return report.model_dump(mode="json")

    operator_engine = OperatorEngine()
    metadata = _load_metadata(args.metadata_file, WeaponMetadata)
    if args.action == "compare":
        profile_a = operator_engine.profile(
            dataset,
            observations,
            dataset_id=args.dataset_id,
            metadata=metadata,
            operator_weapon_id=args.operator_weapon_id,
            player_id=args.player_a,
            team_id=args.team_id,
            game_patch=args.game_patch,
        )
        profile_b = operator_engine.profile(
            dataset,
            observations,
            dataset_id=args.dataset_id,
            metadata=metadata,
            operator_weapon_id=args.operator_weapon_id,
            player_id=args.player_b,
            team_id=args.team_id,
            game_patch=args.game_patch,
        )
        return {
            "source_label": dataset.source_label.value,
            "dataset_id": args.dataset_id,
            "comparable": False,
            "metadata_patch_matches": profile_a.game_patch == profile_b.game_patch,
            "player_a": profile_a.model_dump(mode="json"),
            "player_b": profile_b.model_dump(mode="json"),
            "limitations": [
                "Contextual comparability has not been established; profiles are descriptive "
                "observed-event counts and are not skill rankings.",
                "Different maps, roles, opponents, game patches, and observation coverage may "
                "differ.",
            ],
        }
    profile = operator_engine.profile(
        dataset,
        observations,
        dataset_id=args.dataset_id,
        metadata=metadata,
        operator_weapon_id=args.operator_weapon_id,
        player_id=args.player_id,
        team_id=args.team_id,
        game_patch=args.game_patch,
    )
    if args.action == "positions":
        from stratx.intelligence.specialized.models import WeaponObservationKind

        kind = WeaponObservationKind(args.observation_kind) if args.observation_kind else None
        return {
            "source_label": dataset.source_label.value,
            "dataset_id": args.dataset_id,
            "status": "OBSERVATION_SUMMARY_NOT_HEATMAP",
            "items": [
                item.model_dump(mode="json")
                for item in operator_engine.position_observations(
                    dataset,
                    observations,
                    dataset_id=args.dataset_id,
                    operator_weapon_id=profile.operator_weapon_id,
                    metadata=metadata,
                    player_id=args.player_id,
                    team_id=args.team_id,
                    observation_kind=kind,
                    game_patch=args.game_patch,
                )
            ],
        }
    operator_report = operator_engine.report(
        dataset,
        observations,
        dataset_id=args.dataset_id,
        metadata=metadata,
        operator_weapon_id=profile.operator_weapon_id,
        player_id=args.player_id,
        team_id=args.team_id,
        game_patch=args.game_patch,
    )
    if args.action == "report" and args.format == "markdown":
        return render_operator_markdown(operator_report)
    return operator_report.model_dump(mode="json")


def _load_metadata(path: Path | None, model_type: type[Any]) -> tuple[Any, ...]:
    if path is None:
        return ()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("items", payload.get("metadata"))
    if not isinstance(payload, list):
        raise ValueError("metadata file must contain a JSON list or an items/metadata list")
    return tuple(model_type.model_validate(item) for item in payload)


def _dt_arg(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an ISO-8601 datetime") from exc
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("datetime must include a timezone")
    return parsed


def _default_store_root(settings: Settings) -> Path:
    return settings.resolve_path("data/processed/analytics")
