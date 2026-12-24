"""Unified CLI for Phase 4 JSON intelligence and Phase 4.3 full-corpus intelligence."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, DataValidationError, StratXError
from stratx.domain.models import Side
from stratx.intelligence.engine import IntelligenceEngine
from stratx.intelligence.unified.contracts import (
    IntelligenceRequestContext,
    assert_supported_intelligence_capability,
)
from stratx.intelligence.unified.evaluation import benchmark_intelligence_workflows
from stratx.intelligence.unified.narratives import (
    render_unified_findings_csv,
    render_unified_markdown,
)
from stratx.intelligence.unified.service import UnifiedIntelligenceService


def _dt_arg(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _add_unified_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--source", choices=("auto", "stl", "json"), default="auto")
    cmd.add_argument("--dataset-id")
    cmd.add_argument("--store-dir", type=Path)
    cmd.add_argument("--cutoff", type=_dt_arg, help="Strict as-of ISO timestamp (UTC).")
    cmd.add_argument("--starts-after", type=_dt_arg)
    cmd.add_argument("--starts-before", type=_dt_arg)
    cmd.add_argument("--season", type=int)
    cmd.add_argument("--tournament-id")
    cmd.add_argument("--map-id", action="append", default=[])
    cmd.add_argument("--side", choices=("ATTACK", "DEFENCE"))
    cmd.add_argument("--player-id", action="append", default=[])
    cmd.add_argument("--last-series", type=int)
    cmd.add_argument("--quality-mode", choices=("ELIGIBLE", "PASS_ONLY"), default="ELIGIBLE")
    cmd.add_argument("--model", default="auto")
    cmd.add_argument("--best-of", type=int, default=3)
    cmd.add_argument("--capability", action="append", default=[])
    cmd.add_argument("--format", choices=("json", "markdown", "csv"), default="json")
    cmd.add_argument("--dry-run", action="store_true")
    cmd.add_argument("--json", action="store_true", dest="json_output")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run source-labelled STRAT-X unified tactical & predictive intelligence."
    )
    commands = parser.add_subparsers(dest="action", required=True)

    team = commands.add_parser("team", help="summarize team intelligence")
    team.add_argument("--team-id", required=True)
    team.add_argument("--opponent-id")
    _add_unified_flags(team)

    opp = commands.add_parser("opponent", help="generate comparative opponent scouting profile")
    opp.add_argument("--team-id", required=True)
    opp.add_argument("--opponent-id", required=True)
    _add_unified_flags(opp)

    prep = commands.add_parser("prepare", help="generate 14-section as-of match preparation brief")
    prep.add_argument("--team-id", required=True)
    prep.add_argument("--opponent-id", required=True)
    _add_unified_flags(prep)

    maps_cmd = commands.add_parser("maps", help="generate map preparation intelligence")
    maps_cmd.add_argument("--team-id", required=True)
    maps_cmd.add_argument("--opponent-id")
    _add_unified_flags(maps_cmd)

    players_cmd = commands.add_parser("players", help="generate opponent player threat profiles")
    players_cmd.add_argument("--team-id")
    players_cmd.add_argument("--opponent-id")
    _add_unified_flags(players_cmd)

    recs = commands.add_parser("recommendations", help="retrieve prioritized preparation actions")
    recs.add_argument("--team-id", required=True)
    recs.add_argument("--opponent-id")
    _add_unified_flags(recs)

    comp = commands.add_parser("compare", help="run bounded scenario comparison")
    comp.add_argument("--team-id", required=True)
    comp.add_argument("--opponent-id")
    comp.add_argument("--scenario-type", required=True)
    comp.add_argument("--opponent-ids", nargs="*", default=[])
    comp.add_argument("--map-ids", nargs="*", default=[])
    _add_unified_flags(comp)

    rep = commands.add_parser("report", help="generate 21-section unified coaching report")
    rep.add_argument("--team-id", required=True)
    rep.add_argument("--opponent-id")
    rep.add_argument("--save", action="store_true")
    _add_unified_flags(rep)

    ev = commands.add_parser("evidence", help="inspect structured evidence findings")
    ev.add_argument("--team-id", required=True)
    ev.add_argument("--opponent-id")
    ev.add_argument("--finding-id")
    ev.add_argument("--category")
    ev.add_argument("--limit", type=int, default=25)
    _add_unified_flags(ev)

    cap = commands.add_parser("capabilities", help="inspect unified intelligence capabilities")
    _add_unified_flags(cap)

    bench = commands.add_parser("benchmark", help="benchmark unified intelligence latency & memory")
    bench.add_argument("--team-id", required=True)
    bench.add_argument("--opponent-id")
    _add_unified_flags(bench)

    # Legacy Phase 4 snapshot commands preserved intact
    player_legacy = commands.add_parser("player", help="summarize one player (legacy JSON)")
    player_legacy.add_argument("--dataset-id", required=True)
    player_legacy.add_argument("--player-id", required=True)
    player_legacy.add_argument("--store-dir", type=Path)
    player_legacy.add_argument("--json", action="store_true", dest="json_output")

    map_legacy = commands.add_parser("map", help="summarize historical map results (legacy JSON)")
    map_legacy.add_argument("--dataset-id", required=True)
    map_legacy.add_argument("--store-dir", type=Path)
    map_legacy.add_argument("--json", action="store_true", dest="json_output")

    mm_legacy = commands.add_parser(
        "map-matchup", help="compare two teams' map rates (legacy JSON)"
    )
    mm_legacy.add_argument("--dataset-id", required=True)
    mm_legacy.add_argument("--team-a-id", required=True)
    mm_legacy.add_argument("--team-b-id", required=True)
    mm_legacy.add_argument("--store-dir", type=Path)
    mm_legacy.add_argument("--json", action="store_true", dest="json_output")

    pats_legacy = commands.add_parser("patterns", help="detect rule patterns (legacy JSON)")
    pats_legacy.add_argument("--dataset-id", required=True)
    pats_legacy.add_argument("--team-id", required=True)
    pats_legacy.add_argument("--store-dir", type=Path)
    pats_legacy.add_argument("--json", action="store_true", dest="json_output")

    scout_legacy = commands.add_parser("scouting", help="generate legacy JSON scouting report")
    scout_legacy.add_argument("--dataset-id", required=True)
    scout_legacy.add_argument("--team-id", required=True)
    scout_legacy.add_argument("--store-dir", type=Path)
    scout_legacy.add_argument("--json", action="store_true", dest="json_output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run source-labelled unified intelligence workflows offline."""
    args = _parser().parse_args(list(argv) if argv is not None else sys.argv[1:])
    try:
        settings = load_settings()
        text_out, code = _dispatch(args, settings)
        if text_out:
            print(text_out)
        return code
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    except DataValidationError as exc:
        msg = str(exc)
        if "unsupported" in msg.lower() or "blocked" in msg.lower():
            print(json.dumps({"status": "UNSUPPORTED", "reason": msg}, indent=2))
            return 3
        print(f"Intelligence validation failed: {msg}", file=sys.stderr)
        return 1
    except (StratXError, OSError, ValueError) as exc:
        print(f"Intelligence command failed: {exc}", file=sys.stderr)
        return 1


def _build_ctx(args: argparse.Namespace) -> IntelligenceRequestContext:
    for cap in getattr(args, "capability", []):
        assert_supported_intelligence_capability(cap)
    return IntelligenceRequestContext(
        own_team_id=getattr(args, "team_id", None),
        opponent_team_id=getattr(args, "opponent_id", None),
        prediction_timestamp=getattr(args, "cutoff", None),
        source=getattr(args, "source", "auto"),
        dataset_id=getattr(args, "dataset_id", None),
        tournament_id=getattr(args, "tournament_id", None),
        season=getattr(args, "season", None),
        map_ids=tuple(getattr(args, "map_id", [])),
        side=Side(args.side) if getattr(args, "side", None) else None,
        player_ids=tuple(getattr(args, "player_id", [])),
        starts_after=getattr(args, "starts_after", None),
        starts_before=getattr(args, "starts_before", None),
        last_series=getattr(args, "last_series", None),
        quality_mode=getattr(args, "quality_mode", "ELIGIBLE"),
        requested_capabilities=tuple(getattr(args, "capability", [])),
        model_selection=getattr(args, "model", "auto"),
        best_of=getattr(args, "best_of", 3),
    )


def _dispatch(args: argparse.Namespace, settings: Settings) -> tuple[str, int]:
    action = args.action
    if action in {"player", "map", "map-matchup", "patterns", "scouting"} or (
        action in {"team", "recommendations"}
        and getattr(args, "dataset_id", None) is not None
        and getattr(args, "source", "auto") != "stl"
        and getattr(args, "opponent_id", None) is None
        and getattr(args, "cutoff", None) is None
        and getattr(args, "format", "json") == "json"
    ):
        res = _run_legacy(args, settings)
        return (json.dumps(res, indent=2, sort_keys=True), 0)

    ctx = _build_ctx(args)
    if getattr(args, "dry_run", False):
        return (
            json.dumps(
                {
                    "dry_run": True,
                    "action": action,
                    "context": ctx.model_dump(mode="json"),
                    "status": "VALIDATED",
                },
                indent=2,
            ),
            0,
        )

    store = (
        DatasetStore(args.store_dir)
        if getattr(args, "store_dir", None) is not None
        else DatasetStore(settings.resolve_path("data/processed/analytics"))
    )
    svc = UnifiedIntelligenceService(settings, dataset_store=store)
    try:
        fmt = "json" if getattr(args, "json_output", False) else getattr(args, "format", "json")
        if action == "capabilities":
            out = svc.capabilities().model_dump(mode="json")
            return (json.dumps(out, indent=2), 0)
        if action == "team":
            prof = svc.team_intelligence(ctx)
            return (json.dumps(prof.model_dump(mode="json"), indent=2), 0)
        if action == "opponent":
            opp = svc.opponent_scouting(ctx)
            return (json.dumps(opp.model_dump(mode="json"), indent=2), 0)
        if action == "prepare":
            brief = svc.match_preparation(ctx)
            return (json.dumps(brief.model_dump(mode="json"), indent=2), 0)
        if action == "maps":
            maps = svc.map_preparation(ctx)
            return (json.dumps([m.model_dump(mode="json") for m in maps], indent=2), 0)
        if action == "players":
            pl = svc.player_threats(ctx)
            return (json.dumps([p.model_dump(mode="json") for p in pl], indent=2), 0)
        if action == "recommendations":
            recs = svc.recommendations(ctx)
            return (json.dumps([r.model_dump(mode="json") for r in recs], indent=2), 0)
        if action == "compare":
            cmp = svc.scenario_comparison(
                ctx,
                scenario_type=args.scenario_type,
                opponent_ids=tuple(args.opponent_ids),
                map_ids=tuple(args.map_ids),
            )
            return (json.dumps(cmp.model_dump(mode="json"), indent=2), 0)
        if action == "evidence":
            ev = svc.inspect_evidence(
                ctx,
                finding_id=args.finding_id,
                category=args.category,
                limit=args.limit,
            )
            return (json.dumps(ev, indent=2), 0)
        if action == "benchmark":
            bm = benchmark_intelligence_workflows(svc, ctx)
            return (json.dumps(bm.model_dump(mode="json"), indent=2), 0)
        if action == "report":
            rep = svc.unified_report(
                ctx, save_local=bool(args.save), include_saved_paths=bool(args.save)
            )
            if fmt == "markdown":
                return (render_unified_markdown(rep), 0)
            if fmt == "csv":
                return (render_unified_findings_csv(rep), 0)
            return (json.dumps(rep.model_dump(mode="json"), indent=2), 0)
        raise DataValidationError(f"Unknown action: {action}")
    finally:
        svc.close()


def _run_legacy(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    store = DatasetStore(args.store_dir or settings.resolve_path("data/processed/analytics"))
    dataset = store.load_dataset(args.dataset_id)
    engine = IntelligenceEngine()
    if args.action == "team":
        output: Any = engine.team(dataset, args.team_id, dataset_id=args.dataset_id)
    elif args.action == "player":
        output = engine.player(dataset, args.player_id, dataset_id=args.dataset_id)
    elif args.action == "map":
        output = engine.maps(dataset, dataset_id=args.dataset_id)
    elif args.action == "map-matchup":
        output = engine.map_matchups(
            dataset, args.team_a_id, args.team_b_id, dataset_id=args.dataset_id
        )
    elif args.action == "patterns":
        output = engine.patterns(dataset, args.team_id, dataset_id=args.dataset_id)
    elif args.action == "scouting":
        output = engine.scouting_report(dataset, args.team_id, dataset_id=args.dataset_id)
    else:
        output = engine.recommendations(dataset, args.team_id, dataset_id=args.dataset_id)
    return (
        output.model_dump(mode="json")
        if hasattr(output, "model_dump")
        else {
            "source_label": dataset.source_label.value,
            "dataset_id": args.dataset_id,
            "items": [item.model_dump(mode="json") for item in output],
        }
    )
