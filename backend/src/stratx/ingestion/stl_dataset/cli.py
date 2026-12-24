"""CLI commands for the official Cloud9 Sky's The Limit 2026 GRID starter dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.ingestion.stl_dataset.ability_supplement import load_and_join_ability_supplement
from stratx.ingestion.stl_dataset.catalog import StlCatalog
from stratx.ingestion.stl_dataset.event_parser import parse_series_feed
from stratx.ingestion.stl_dataset.pipeline import StlIngestionPipeline
from stratx.ingestion.stl_dataset.stream_reader import validate_zst_stream
from stratx.processing import CorpusProcessor, CorpusRunOptions, load_run_checkpoint
from stratx.processing.manifest import ProcessingManifestStore
from stratx.storage.analytical import AnalyticalQueryService, resolve_analytical_paths

_CAPABILITIES: tuple[dict[str, str], ...] = (
    {
        "capability": "series_tournament_team_player_character_game_roster_metadata",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": (
            "val/series.csv and meta/{tournaments,teams,players,characters,games,rosters}.csv"
        ),
    },
    {
        "capability": "round_outcomes_sides_and_pistol_rounds",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": (
            "game-started-round, game-ended-round, team-won-round (winType), seriesState teams"
        ),
    },
    {
        "capability": "kill_damage_and_spike_events",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": (
            "player-killed-player, player-damaged-player, "
            "player-completed-{plant,defuse,explode}Bomb"
        ),
    },
    {
        "capability": "confirmed_operator_kills_and_damage",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": (
            "actor.stateDelta.round.weaponKills and actor.stateDelta.game.damageDealtSources"
        ),
    },
    {
        "capability": "freeze_time_weapon_possession_and_economy",
        "status": "PARTIALLY_AVAILABLE",
        "evidence": "round-ended-freezetime player.inventory.items and team money/loadoutValue",
    },
    {
        "capability": "ability_activation_cast_origin_and_aim",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": (
            "val-ability-supplements/{seriesId}.jsonl.zst (3D position/view/velocity, "
            "quality flags); 1 Hz in VCT Americas 2025"
        ),
    },
    {
        "capability": "continuous_full_round_movement_telemetry",
        "status": "CONFIRMED_UNAVAILABLE",
        "evidence": "Only event-time 2D positions and 200ms/1000ms cast-window frames exist",
    },
    {
        "capability": "confirmed_utility_landing_or_effect_positions",
        "status": "CONFIRMED_UNAVAILABLE",
        "evidence": (
            "val-ability-supplements/README.md explicitly states landing locations are not recorded"
        ),
    },
    {
        "capability": "real_data_pre_match_ml_evaluation",
        "status": "CONFIRMED_AVAILABLE",
        "evidence": "Chronological series-grouped evaluation permitted for hackathon project scope",
    },
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratx stl",
        description="Inspect and ingest the local Cloud9 STL 2026 GRID starter dataset.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("verify", "verify official local dataset directory and metadata tables"),
        ("capabilities", "report verified vs unavailable real-data capabilities"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--json", action="store_true", dest="json_output")

    inv = commands.add_parser("inventory", help="summarize official dataset and ingested stores")
    inv.add_argument("--size", action="store_true", help="compute compressed corpus byte size")
    inv.add_argument("--store-dir", type=Path)
    inv.add_argument("--json", action="store_true", dest="json_output")

    for name, help_text in (
        ("tournaments", "list VALORANT tournaments from meta/tournaments.csv"),
        ("teams", "list VALORANT teams from meta/teams.csv"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--search")
        sub.add_argument("--limit", type=int, default=50)
        sub.add_argument("--json", action="store_true", dest="json_output")

    series = commands.add_parser("series", help="discover VALORANT series in val/series.csv")
    series.add_argument("--event")
    series.add_argument("--team")
    series.add_argument("--start-after")
    series.add_argument("--start-before")
    series.add_argument("--map", dest="map_name")
    series.add_argument("--require-supplement", action="store_true")
    series.add_argument("--include-invalid", action="store_true")
    series.add_argument("--limit", type=int, default=20)
    series.add_argument("--json", action="store_true", dest="json_output")

    for name, help_text in (
        ("inspect", "stream-inspect one series without printing raw records"),
        ("validate", "stream-validate .zst integrity and checksums for one series"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--series-id", required=True)
        sub.add_argument("--json", action="store_true", dest="json_output")

    ingest = commands.add_parser("ingest", help="ingest bounded official series into local store")
    ingest.add_argument("--series-id", action="append", dest="series_ids", default=[])
    ingest.add_argument("--event")
    ingest.add_argument("--team")
    ingest.add_argument("--start-after")
    ingest.add_argument("--start-before")
    ingest.add_argument("--map", dest="map_name")
    ingest.add_argument("--require-supplement", action="store_true")
    ingest.add_argument("--limit", type=int)
    ingest.add_argument("--store-dir", type=Path)
    ingest.add_argument("--dry-run", action="store_true")
    ingest.add_argument("--json", action="store_true", dest="json_output")

    bench = commands.add_parser("benchmark", help="measure streaming speed and peak Python memory")
    bench.add_argument("--series-id")
    bench.add_argument("--limit", type=int, default=1)
    bench.add_argument("--json", action="store_true", dest="json_output")

    proc = commands.add_parser(
        "process",
        help="process official STL series into partitioned Parquet and DuckDB storage",
    )
    proc.add_argument("--series-id", action="append", dest="series_ids", default=[])
    proc.add_argument("--limit", type=int)
    proc.add_argument("--all-eligible", action="store_true")
    proc.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume by skipping already completed compatible series",
    )
    proc.add_argument("--retry-failed", action="store_true")
    proc.add_argument("--force", action="store_true")
    proc.add_argument("--workers", type=int)
    proc.add_argument("--batch-size", type=int)
    proc.add_argument("--stage-label", default="cli")
    proc.add_argument("--dry-run", action="store_true")
    proc.add_argument("--no-tracemalloc", action="store_true")
    proc.add_argument("--json", action="store_true", dest="json_output")

    proc_status = commands.add_parser(
        "processing-status",
        help="report SQLite manifest and latest checkpoint progress",
    )
    proc_status.add_argument("--json", action="store_true", dest="json_output")

    q_rep = commands.add_parser(
        "quality-report",
        help="query corpus-wide or per-series data quality diagnostics",
    )
    q_rep.add_argument("--series-id")
    q_rep.add_argument("--json", action="store_true", dest="json_output")

    reconcile = commands.add_parser(
        "reconcile",
        help="reconcile catalog inventory, SQLite manifest, and DuckDB/Parquet tables",
    )
    reconcile.add_argument("--json", action="store_true", dest="json_output")

    storage = commands.add_parser(
        "storage-info",
        help="inspect analytical Parquet storage sizes, table counts, and DuckDB benchmarks",
    )
    storage.add_argument("--benchmark", action="store_true")
    storage.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute an offline official STL dataset command."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2

    if args.command == "capabilities":
        _emit({"capabilities": _CAPABILITIES}, json_output=args.json_output)
        return 0

    dataset_dir = settings.resolve_path(settings.stl_data_dir)
    try:
        if args.command == "verify":
            catalog = StlCatalog.from_directory(dataset_dir)
            status = catalog.status(include_compressed_size=False)
            _emit(asdict(status), json_output=args.json_output)
            return 0

        if args.command == "inventory":
            catalog = StlCatalog.from_directory(dataset_dir)
            status = catalog.status(include_compressed_size=args.size)
            store_path = (
                args.store_dir.expanduser().resolve()
                if args.store_dir is not None
                else settings.resolve_path(settings.stl_processed_dir)
            )
            store = DatasetStore(store_path)
            _emit(
                {
                    "starter_dataset": asdict(status),
                    "ingested_datasets": store.list_datasets(),
                },
                json_output=args.json_output,
            )
            return 0

        if args.command == "tournaments":
            if args.limit < 1 or args.limit > 500:
                raise ValueError("limit must be between 1 and 500")
            catalog = StlCatalog.from_directory(dataset_dir)
            q = args.search.strip().casefold() if args.search else None
            rows = [
                asdict(t)
                for t in catalog.tournaments
                if q is None or q in t.tournament_name.casefold() or q in t.event.casefold()
            ][: args.limit]
            _emit(rows, json_output=args.json_output)
            return 0

        if args.command == "teams":
            if args.limit < 1 or args.limit > 500:
                raise ValueError("limit must be between 1 and 500")
            catalog = StlCatalog.from_directory(dataset_dir)
            q = args.search.strip().casefold() if args.search else None
            rows = [
                asdict(t)
                for t in catalog.teams
                if q is None
                or q in t.name.casefold()
                or any(q in alt.casefold() for alt in t.other_names)
            ][: args.limit]
            _emit(rows, json_output=args.json_output)
            return 0

        if args.command == "series":
            if args.limit < 1 or args.limit > 500:
                raise ValueError("limit must be between 1 and 500")
            catalog = StlCatalog.from_directory(dataset_dir)
            selected = catalog.discover_series(
                event=args.event,
                team=args.team,
                start_after=args.start_after,
                start_before=args.start_before,
                map_name=args.map_name,
                require_supplement=args.require_supplement,
                valid_only=not args.include_invalid,
                limit=args.limit,
            )
            _emit(
                [
                    {
                        "series_id": item.series_id,
                        "event": item.event,
                        "stage": item.stage,
                        "scheduled_start": item.scheduled_start.isoformat(),
                        "teams": item.teams,
                        "has_supplement": item.supplement_path is not None,
                        "has_valid_session": catalog.series_has_valid_session(item.series_id),
                    }
                    for item in selected
                ],
                json_output=args.json_output,
            )
            return 0

        if args.command == "validate":
            catalog = StlCatalog.from_directory(dataset_dir)
            entry = catalog.get_series(args.series_id)
            feed_count, feed_sha = validate_zst_stream(entry.feed_path)
            supp_count: int | None = None
            supp_sha: str | None = None
            if entry.supplement_path is not None:
                supp_count, supp_sha = validate_zst_stream(entry.supplement_path)
            _emit(
                {
                    "series_id": entry.series_id,
                    "valid_stream": True,
                    "feed_envelopes": feed_count,
                    "feed_sha256": feed_sha,
                    "supplement_records": supp_count,
                    "supplement_sha256": supp_sha,
                },
                json_output=args.json_output,
            )
            return 0

        if args.command == "inspect":
            catalog = StlCatalog.from_directory(dataset_dir)
            entry = catalog.get_series(args.series_id)
            rec = parse_series_feed(entry, catalog=catalog, exclude_invalid_sessions=False)
            supp = load_and_join_ability_supplement(entry.supplement_path, rec)
            _emit(
                {
                    "series_id": rec.series_id,
                    "feed_sha256": rec.feed_sha256,
                    "envelopes_processed": rec.envelopes_processed,
                    "events_processed": rec.events_processed,
                    "sessions_seen": rec.sessions_seen,
                    "valid_sessions": rec.valid_sessions,
                    "invalid_sessions": rec.invalid_sessions,
                    "duplicate_events": rec.duplicate_events,
                    "reversal_events": rec.reversal_events,
                    "rolled_back_games": list(rec.rolled_back_games),
                    "unsupported_event_counts": rec.unsupported_event_counts,
                    "matches_reconstructed": len(rec.matches),
                    "rounds_reconstructed": len(rec.rounds),
                    "combat_events": len(rec.combat_events),
                    "weapon_observations": len(rec.weapon_observations),
                    "supplement_total": supp.total_records,
                    "supplement_records_accounted": supp.supplement_records_accounted,
                    "supplement_joined_grid": supp.joined_grid_events,
                    "supplement_grid_only": supp.grid_only_casts,
                    "supplement_only_casts": supp.supplement_only_casts,
                    "supplement_excluded_rolled_back": supp.excluded_rolled_back_casts,
                    "supplement_excluded_invalid_session": supp.excluded_invalid_session_casts,
                    "supplement_excluded_unmatched_map": supp.excluded_unmatched_map_casts,
                    "total_unique_accepted_casts": supp.total_unique_accepted_casts,
                    "supplement_quality_counts": supp.quality_counts,
                    "supplement_precision_counts": supp.precision_counts,
                    "low_rate_casts": supp.low_rate_casts,
                    "anomalies": rec.anomalies,
                },
                json_output=args.json_output,
            )
            return 0

        if args.command == "ingest":
            pipeline = StlIngestionPipeline(settings, store_dir=args.store_dir)
            report = pipeline.ingest(
                series_ids=tuple(args.series_ids),
                event=args.event,
                team=args.team,
                start_after=args.start_after,
                start_before=args.start_before,
                map_name=args.map_name,
                require_supplement=args.require_supplement,
                limit=args.limit,
                dry_run=args.dry_run,
            )
            payload = report if isinstance(report, dict) else report.as_dict()
            _emit(payload, json_output=args.json_output)
            return 0

        if args.command == "benchmark":
            if args.limit < 1 or args.limit > 25:
                raise ValueError("benchmark limit must be between 1 and 25")
            catalog = StlCatalog.from_directory(dataset_dir)
            entries = catalog.discover_series(
                series_ids=(args.series_id,) if args.series_id else (),
                require_supplement=True,
                valid_only=True,
                limit=args.limit,
            )
            if not entries:
                raise ValueError("no matching valid series found for benchmark")
            tracemalloc.start()
            t0 = time.perf_counter()
            envelopes = 0
            events = 0
            casts = 0
            for entry in entries:
                rec = parse_series_feed(entry, catalog=catalog)
                supp = load_and_join_ability_supplement(entry.supplement_path, rec)
                envelopes += rec.envelopes_processed
                events += rec.events_processed
                casts += supp.total_records
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            _emit(
                {
                    "series_benchmarked": len(entries),
                    "envelopes_processed": envelopes,
                    "events_processed": events,
                    "ability_casts_processed": casts,
                    "elapsed_seconds": round(elapsed, 4),
                    "events_per_second": round(events / elapsed, 1) if elapsed > 0 else None,
                    "peak_python_memory_mb": round(peak_bytes / (1024 * 1024), 2),
                },
                json_output=args.json_output,
            )
            return 0

        if args.command == "process":
            if not args.series_ids and not args.all_eligible and args.limit is None:
                raise ValueError(
                    "specify --series-id, --limit N, or --all-eligible when calling process"
                )
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be at least 1")
            processor = CorpusProcessor(settings)
            options = CorpusRunOptions(
                series_ids=tuple(args.series_ids),
                limit=args.limit,
                all_eligible=args.all_eligible,
                resume=args.resume,
                retry_failed=args.retry_failed,
                force=args.force,
                workers=(
                    args.workers if args.workers is not None else settings.stl_processing_workers
                ),
                batch_size=(
                    args.batch_size
                    if args.batch_size is not None
                    else settings.stl_processing_batch_size
                ),
                dry_run=args.dry_run,
                track_memory=not args.no_tracemalloc,
                stage_label=args.stage_label,
            )

            def _progress(done: int, total: int, last_sid: str) -> None:
                if not args.json_output:
                    print(
                        f"[progress] {done}/{total} series committed (last={last_sid})",
                        file=sys.stderr,
                    )

            run_report = processor.run(options, progress_callback=_progress)
            _emit(run_report.as_dict(), json_output=args.json_output)
            return 130 if run_report.interrupted else (1 if run_report.failed_count > 0 else 0)

        if args.command == "processing-status":
            paths = resolve_analytical_paths(settings)
            manifest = ProcessingManifestStore(paths.manifest_db_path)
            checkpoint = load_run_checkpoint(paths.checkpoints_dir)
            _emit(
                {
                    "manifest": manifest.status_summary(),
                    "latest_checkpoint": checkpoint.as_dict() if checkpoint is not None else None,
                },
                json_output=args.json_output,
            )
            return 0

        if args.command == "quality-report":
            paths = resolve_analytical_paths(settings)
            queries = AnalyticalQueryService(
                paths,
                memory_limit_mb=settings.stl_analytics_memory_limit_mb,
                threads=settings.stl_processing_workers,
            )
            queries.ensure_views()
            _emit(
                queries.quality_summary(series_id=args.series_id),
                json_output=args.json_output,
            )
            return 0

        if args.command == "reconcile":
            processor = CorpusProcessor(settings)
            reconciled = processor.reconcile()
            _emit(reconciled.as_dict(), json_output=args.json_output)
            return 0 if reconciled.reconciled else 1

        if args.command == "storage-info":
            paths = resolve_analytical_paths(settings)
            queries = AnalyticalQueryService(
                paths,
                memory_limit_mb=settings.stl_analytics_memory_limit_mb,
                threads=settings.stl_processing_workers,
            )
            queries.ensure_views()
            storage_payload: dict[str, Any] = queries.corpus_summary()
            if args.benchmark:
                storage_payload["query_benchmarks"] = queries.export_query_benchmark()
            _emit(storage_payload, json_output=args.json_output)
            return 0
    except KeyboardInterrupt:
        print("STL dataset operation cancelled", file=sys.stderr)
        return 130
    except StratXError as exc:
        print(f"STL dataset unavailable or invalid ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"STL command rejected: {exc}", file=sys.stderr)
        return 2
    return 0


def _emit(payload: Any, *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
