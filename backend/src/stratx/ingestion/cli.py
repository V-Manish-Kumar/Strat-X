"""GRID collection and local raw-data verification commands."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.ingestion.collectors.discovery import teams_for_tournament
from stratx.ingestion.grid.client import GridClient
from stratx.ingestion.pipeline import HistoricalCollectionPipeline
from stratx.ingestion.storage.manifest import CollectionManifest
from stratx.ingestion.storage.raw_storage import safe_component, sha256_file
from stratx.ingestion.validation.response_validator import inspect_file_shape


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover and collect permitted GRID historical data."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="verify Central Data and Series State access")
    verify.add_argument("--json", action="store_true", dest="json_output")

    titles = commands.add_parser("titles", help="list GRID game titles")
    titles.add_argument("--json", action="store_true", dest="json_output")

    tournaments = commands.add_parser(
        "tournaments", help="list tournaments for VALORANT or a title id"
    )
    tournaments.add_argument("--title-id")
    tournaments.add_argument("--search", help="filter tournament names containing text")
    tournaments.add_argument("--limit", type=int, default=50)
    tournaments.add_argument("--json", action="store_true", dest="json_output")

    series = commands.add_parser("series", help="list series for a tournament or team")
    series.add_argument("--tournament-id")
    series.add_argument("--team-id")
    series.add_argument("--start-after", help="ISO-8601 lower bound for startTimeScheduled")
    series.add_argument("--start-before", help="ISO-8601 upper bound for startTimeScheduled")
    series.add_argument("--limit", type=int)
    series.add_argument("--json", action="store_true", dest="json_output")

    teams = commands.add_parser(
        "teams", help="list teams observed in a bounded tournament series sample"
    )
    teams.add_argument("--tournament-id", required=True)
    teams.add_argument("--limit", type=int)
    teams.add_argument("--json", action="store_true", dest="json_output")

    collect = commands.add_parser(
        "collect", help="collect one series or a bounded tournament or team sample"
    )
    selection = collect.add_mutually_exclusive_group(required=True)
    selection.add_argument("--series-id")
    selection.add_argument("--tournament-id")
    selection.add_argument("--team-id")
    collect.add_argument("--start-after", help="ISO-8601 lower bound for startTimeScheduled")
    collect.add_argument("--start-before", help="ISO-8601 upper bound for startTimeScheduled")
    collect.add_argument("--limit", type=int)
    collect.add_argument(
        "--dry-run",
        action="store_true",
        help="perform metadata/file-list reads but do not write data or download files",
    )
    collect.add_argument("--json", action="store_true", dest="json_output")

    for name, description in (
        ("inventory", "summarize the local collection manifest"),
        ("validate", "validate local manifest file existence and SHA-256 integrity"),
    ):
        commands.add_parser(name, help=description)

    inspect = commands.add_parser(
        "inspect", help="inspect local file structure without showing values"
    )
    inspect.add_argument("--series-id", required=True)
    inspect.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a GRID API operation or a local manifest check with safe output."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    if args.command in {"inventory", "validate"}:
        return _local_manifest_command(settings, args.command)
    if args.command == "inspect":
        return _inspect(settings, args.series_id, args.json_output)

    try:
        with GridClient(settings) as client:
            if args.command == "verify":
                return _verify(client, args.json_output)
            if args.command == "titles":
                values = [vars(item) for item in client.central_data.titles()]
            elif args.command == "tournaments":
                if args.limit < 1 or args.limit > 500:
                    raise ValueError("tournament limit must be between 1 and 500")
                title_id = (
                    args.title_id
                    or client.central_data.find_title(settings.grid_default_game_title).id
                )
                values = [
                    vars(item)
                    for item in client.central_data.tournaments(
                        title_id,
                        name_contains=args.search,
                        page_size=min(50, args.limit),
                        limit=args.limit,
                    )
                ]
            elif args.command == "series":
                if not args.tournament_id and not args.team_id:
                    raise ValueError("Provide at least one of --tournament-id or --team-id")
                limit = (
                    args.limit if args.limit is not None else settings.grid_default_collection_limit
                )
                _validate_limit(limit, settings)
                if args.tournament_id:
                    discovered = client.central_data.series_for_tournament(
                        args.tournament_id,
                        page_size=settings.grid_page_size,
                        limit=limit,
                        team_id=args.team_id,
                        start_after=args.start_after,
                        start_before=args.start_before,
                    )
                else:
                    title_id = client.central_data.find_title(settings.grid_default_game_title).id
                    discovered = client.central_data.series_for_team(
                        args.team_id,
                        title_id=title_id,
                        page_size=settings.grid_page_size,
                        limit=limit,
                        start_after=args.start_after,
                        start_before=args.start_before,
                    )
                values = [{"id": item.id, **item.raw} for item in discovered]
            elif args.command == "teams":
                limit = (
                    args.limit if args.limit is not None else settings.grid_default_collection_limit
                )
                _validate_limit(limit, settings)
                values = teams_for_tournament(
                    client.central_data,
                    args.tournament_id,
                    page_size=settings.grid_page_size,
                    series_limit=limit,
                )
            else:
                pipeline = HistoricalCollectionPipeline(settings, client)
                summary = pipeline.collect(
                    series_id=args.series_id,
                    tournament_id=args.tournament_id,
                    team_id=args.team_id,
                    start_after=args.start_after,
                    start_before=args.start_before,
                    limit=args.limit,
                    dry_run=args.dry_run,
                )
                _print(summary.as_dict(), json_output=args.json_output)
                return 0 if summary.series_failed == 0 else 4
        _print(values, json_output=args.json_output)
        return 0
    except KeyboardInterrupt:
        print("GRID operation cancelled", file=sys.stderr)
        return 130
    except StratXError as exc:
        status = getattr(exc, "status_code", None)
        code = 4 if status in {401, 403} else 1
        print(f"GRID operation failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return code
    except (ValueError, OSError) as exc:
        print(f"GRID command rejected: {exc}", file=sys.stderr)
        return 2


def _verify(client: GridClient, json_output: bool) -> int:
    report: dict[str, Any] = {}
    central_ok = False
    series_state_ok = False
    try:
        titles = client.central_data.titles()
        central_types = client.central_data.introspect_type_names()
        report["central_data"] = {
            "status": "verified",
            "available_title_count": len(titles),
            "schema_type_count": len(central_types),
        }
        central_ok = True
    except StratXError as exc:
        report["central_data"] = {
            "status": "blocked",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    try:
        state_types = client.series_state.introspect_type_names()
        report["series_state"] = {"status": "verified", "schema_type_count": len(state_types)}
        series_state_ok = True
    except StratXError as exc:
        report["series_state"] = {
            "status": "blocked",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    report["file_download"] = {
        "status": "not_probed",
        "note": "Requires an authorized series id; Open Access does not include File Download.",
    }
    _print(report, json_output=json_output)
    return 0 if central_ok and series_state_ok else 4


def _local_manifest_command(settings: Settings, command: str) -> int:
    path = settings.resolve_path(settings.grid_raw_data_dir) / "manifests" / "collection.sqlite"
    if not path.is_file():
        print("No local GRID collection manifest exists.")
        return 0 if command == "inventory" else 1
    with CollectionManifest(path) as manifest:
        if command == "inventory":
            _print(manifest.file_inventory(), json_output=True)
            return 0
        errors: list[dict[str, str]] = []
        for record in manifest.file_records():
            local_path = Path(str(record["local_path"])) if record["local_path"] else None
            if record["download_status"] == "downloaded" and (
                local_path is None
                or not local_path.is_file()
                or not record["sha256"]
                or sha256_file(local_path) != record["sha256"]
            ):
                errors.append(
                    {
                        "series_id": str(record["series_id"]),
                        "file_id": str(record["provider_file_id"]),
                    }
                )
        _print(
            {"checked_records": len(manifest.file_records()), "integrity_errors": errors},
            json_output=True,
        )
        return 1 if errors or manifest.incomplete_files() else 0


def _inspect(settings: Settings, series_id: str, json_output: bool) -> int:
    base = settings.resolve_path(settings.grid_raw_data_dir)
    title = settings.grid_default_game_title.casefold()
    try:
        files_dir = base / title / "series" / safe_component(series_id) / "files"
    except StratXError as exc:
        print(f"Invalid series id: {exc}", file=sys.stderr)
        return 2
    if not files_dir.is_dir():
        print("No local files found for this series.", file=sys.stderr)
        return 1
    files: list[dict[str, Any]] = []
    for path in sorted(files_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            files.append(
                inspect_file_shape(
                    path,
                    max_extract_bytes=settings.grid_max_extract_bytes,
                    max_archive_entries=settings.grid_max_archive_entries,
                    max_json_bytes=settings.grid_max_json_validation_bytes,
                )
            )
    result = {
        "series_id": series_id,
        "inspected_files": files,
        "tactical_capabilities": {
            capability: "not yet verified; structural keys alone do not establish this capability"
            for capability in (
                "round identifiers",
                "player positions or continuous movement",
                "agent selections",
                "ability activation or effect locations",
                "weapon usage and Operator usage",
                "kill and damage events",
                "spike plant/defuse events",
                "economy and equipment purchases",
                "round and game outcomes",
            )
        },
    }
    _print(result, json_output=json_output)
    return 0


def _validate_limit(limit: int, settings: Settings) -> None:
    if not 1 <= limit <= settings.grid_max_collection_limit:
        raise ValueError(f"limit must be between 1 and {settings.grid_max_collection_limit}")


def _print(value: Any, *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(value, indent=2, sort_keys=True, default=str))
        return
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                print(
                    " ".join(
                        f"{key}={item[key]}" for key in item if key in {"id", "name", "status"}
                    )
                )
            else:
                print(item)
        return
    print(json.dumps(value, indent=2, sort_keys=True, default=str))
