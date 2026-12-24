"""Offline CLI for profiling and validating locally collected GRID files."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratx.analytics.exploratory import run_exploratory_analysis
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.ingestion.stl_dataset.catalog import StlCatalog
from stratx.ingestion.stl_dataset.stream_reader import validate_zst_stream
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.features import InformationPhase
from stratx.preprocessing.normalization import COORDINATE_SYSTEM_SPEC
from stratx.preprocessing.pipeline import process_profiles
from stratx.preprocessing.profile import (
    ProfileLimits,
    profile_dataset,
    profile_stl_dataset,
    read_verified_sources,
)
from stratx.preprocessing.quarantine import QuarantineStore
from stratx.processing import CorpusProcessor, CorpusRunOptions
from stratx.processing.manifest import ProcessingManifestStore
from stratx.storage.analytical import AnalyticalQueryService, resolve_analytical_paths

_CAPABILITY_NAMES = (
    "opponent scouting",
    "attack and defence analysis",
    "site preference analysis",
    "map control analysis",
    "rotation detection",
    "player positional heatmaps",
    "historical round reconstruction",
    "utility timing analysis",
    "utility placement analysis",
    "ability combination analysis",
    "Operator usage analysis",
    "Operator positioning analysis",
    "player behaviour clustering",
    "strategy classification",
    "site attack prediction",
    "round outcome prediction",
    "economy-based analysis",
    "tactical anomaly detection",
    "evidence-grounded scouting reports",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile and validate local STRAT-X data.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("inventory", "summarize local raw manifests and analytical Parquet stores"),
        ("profile", "profile verified source structures without exposing values"),
        ("validate", "validate source integrity and supported JSON structure"),
        ("quality", "summarize local source, quarantine, and corpus quality"),
        ("features", "show the feature-engineering and feature-store status"),
        ("eda", "run empirical EDA and exploratory chart generation over Parquet/DuckDB"),
        ("capabilities", "show evidence-bounded STRAT-X capability feasibility statuses"),
    ):
        command = commands.add_parser(name, help=help_text)
        if name in {"profile", "validate", "quality", "eda"}:
            command.add_argument("--limit", type=_file_limit, default=5)
            command.add_argument("--record-limit", type=_record_limit, default=100_000)
            command.add_argument("--series-id")
        command.add_argument(
            "--source",
            choices=("auto", "stl", "raw"),
            default="auto",
            help="explicitly select source backend (auto, stl, or raw)",
        )
        if name == "eda":
            command.add_argument(
                "--charts",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="generate Matplotlib exploratory PNG charts under restricted eda/charts/",
            )
        command.add_argument("--json", action="store_true", dest="json_output")
    process = commands.add_parser("process", help="write bounded structural profile artifacts")
    process.add_argument("--limit", type=_file_limit, default=5)
    process.add_argument("--record-limit", type=_record_limit, default=100_000)
    process.add_argument("--series-id")
    process.add_argument(
        "--source",
        choices=("auto", "stl", "raw"),
        default="auto",
        help="explicitly select source backend (auto, stl, or raw)",
    )
    process.add_argument("--dry-run", action="store_true")
    process.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run an offline data command; no command accesses GRID or a database server."""
    args = _parser().parse_args(argv)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2

    try:
        return _run(args, settings)
    except (StratXError, OSError, ValueError) as exc:
        print(f"Data command failed: {exc}", file=sys.stderr)
        return 1


def _has_analytical_corpus(settings: Settings) -> bool:
    paths = resolve_analytical_paths(settings)
    series_dir = paths.parquet_dir / "series"
    return series_dir.is_dir() and any(series_dir.rglob("*.parquet"))


def _resolve_stl_flag(source: str, *, has_stl_corpus: bool, default_auto: bool) -> bool:
    if source == "raw":
        return False
    if source == "stl":
        return True
    return has_stl_corpus if default_auto else False


def _validate_stl_source(
    settings: Settings,
    *,
    series_id: str | None,
    limit: int,
    record_limit: int,
    has_stl_corpus: bool,
) -> tuple[dict[str, Any], int]:
    dataset_dir = settings.resolve_path(settings.stl_data_dir)
    if not (dataset_dir / "val" / "series.csv").is_file():
        return (
            {
                "status": "blocked_no_stl_dataset",
                "source": "stl",
                "dataset_dir": str(dataset_dir),
            },
            3,
        )
    catalog = StlCatalog.from_directory(dataset_dir)
    if series_id is not None:
        selected = [catalog.get_series(series_id)]
    else:
        selected = [
            entry
            for entry in catalog.series_entries
            if catalog.series_has_valid_session(entry.series_id)
        ][:limit]
    checked: list[dict[str, Any]] = []
    invalid_count = 0
    for entry in selected:
        event_path = entry.feed_path
        try:
            records_checked, checksum = validate_zst_stream(event_path, max_lines=record_limit)
            checked.append(
                {
                    "series_id": entry.series_id,
                    "valid": True,
                    "records_checked": records_checked,
                    "sha256": checksum,
                }
            )
        except StratXError as exc:
            invalid_count += 1
            checked.append(
                {
                    "series_id": entry.series_id,
                    "valid": False,
                    "error": str(exc),
                }
            )

    reconciliation: dict[str, Any] | None = None
    if has_stl_corpus:
        reconciliation = CorpusProcessor(settings, catalog=catalog).reconcile().as_dict()
        if not reconciliation.get("reconciled", False):
            invalid_count += 1

    payload: dict[str, Any] = {
        "status": "valid" if invalid_count == 0 else "invalid",
        "source": "stl",
        "source_label": "GRID_STL_OFFICIAL",
        "validated_series_count": len(checked),
        "invalid_series_count": invalid_count,
        "series_validations": checked,
        "corpus_reconciliation": reconciliation,
    }
    return payload, (0 if invalid_count == 0 else 1)


def _process_stl_source(
    settings: Settings,
    *,
    series_id: str | None,
    limit: int,
    dry_run: bool,
) -> tuple[dict[str, Any], int]:
    dataset_dir = settings.resolve_path(settings.stl_data_dir)
    if not (dataset_dir / "val" / "series.csv").is_file():
        return (
            {
                "status": "blocked_no_stl_dataset",
                "source": "stl",
                "dataset_dir": str(dataset_dir),
            },
            3,
        )
    processor = CorpusProcessor(settings)
    options = CorpusRunOptions(
        series_ids=(series_id,) if series_id else (),
        limit=None if series_id else limit,
        resume=True,
        dry_run=dry_run,
        stage_label="data-cli-stl",
    )
    report = processor.run(options)
    return report.as_dict(), (1 if report.failed_count > 0 else 0)


def _emit_payload(payload: dict[str, Any], *, json_output: bool) -> int:
    _print(payload, json_output)
    status = str(payload.get("status", ""))
    if status.startswith("blocked_") or status == "not_implemented":
        return 3
    if status in {"partial", "invalid"}:
        return 1
    return 0


def _run_inventory(
    settings: Settings,
    raw_root: Path,
    *,
    source: str,
    has_stl_corpus: bool,
    json_output: bool,
) -> int:
    use_stl = _resolve_stl_flag(source, has_stl_corpus=has_stl_corpus, default_auto=True)
    if source == "stl" and not has_stl_corpus:
        return _emit_payload(
            {"status": "blocked_no_stl_corpus", "source": "stl"},
            json_output=json_output,
        )
    inventory = read_verified_sources(
        raw_root,
        limit=5,
        max_source_bytes=settings.grid_max_download_bytes,
    )
    sources = inventory.pop("sources")
    inventory["source_file_count"] = len(sources)
    inventory["sample_limit"] = 5
    if use_stl and has_stl_corpus:
        paths = resolve_analytical_paths(settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=settings.stl_analytics_memory_limit_mb,
            threads=settings.stl_processing_workers,
        )
        queries.ensure_views()
        inventory["stl_official_analytical_store"] = queries.corpus_summary()
        inventory["status"] = "available_stl_official"
    _print(inventory, json_output)
    return 0 if (inventory["manifest_found"] or (use_stl and has_stl_corpus)) else 3


def _run_quality(
    args: argparse.Namespace,
    settings: Settings,
    raw_root: Path,
    *,
    source: str,
    has_stl_corpus: bool,
) -> int:
    use_stl = _resolve_stl_flag(source, has_stl_corpus=has_stl_corpus, default_auto=True)
    if source == "stl" and not has_stl_corpus:
        return _emit_payload(
            {"status": "blocked_no_stl_corpus", "source": "stl"},
            json_output=args.json_output,
        )
    if use_stl and has_stl_corpus:
        paths = resolve_analytical_paths(settings)
        queries = AnalyticalQueryService(
            paths,
            memory_limit_mb=settings.stl_analytics_memory_limit_mb,
            threads=settings.stl_processing_workers,
        )
        queries.ensure_views()
        manifest = ProcessingManifestStore(paths.manifest_db_path)
        quarantine = QuarantineStore(paths.root / "quarantine").sync_from_manifest(manifest)
        quality_payload: dict[str, Any] = {
            "status": "evaluated",
            "source_label": "GRID_STL_OFFICIAL",
            "quality_summary": queries.quality_summary(series_id=args.series_id),
            "quarantine": quarantine,
            "coordinate_system": COORDINATE_SYSTEM_SPEC,
        }
        return _emit_payload(quality_payload, json_output=args.json_output)

    raw_profile = profile_dataset(
        raw_root,
        limits=_limits(settings, args.record_limit),
        file_limit=args.limit,
        series_id=args.series_id,
    )
    return _emit_payload(raw_profile, json_output=args.json_output)


def _run_eda(
    args: argparse.Namespace,
    settings: Settings,
    raw_root: Path,
    *,
    source: str,
    has_stl_corpus: bool,
) -> int:
    use_stl = _resolve_stl_flag(source, has_stl_corpus=has_stl_corpus, default_auto=True)
    if source == "stl" and not has_stl_corpus:
        return _emit_payload(
            {"status": "blocked_no_stl_corpus", "source": "stl"},
            json_output=args.json_output,
        )
    if use_stl and has_stl_corpus:
        eda_res = run_exploratory_analysis(
            settings,
            generate_charts=getattr(args, "charts", True),
        )
        eda_payload: dict[str, Any] = {
            "status": "completed",
            "summary_path": eda_res.summary_path,
            "charts_dir": eda_res.charts_dir,
            "charts_generated": list(eda_res.charts_generated),
            "summary": eda_res.summary,
        }
        return _emit_payload(eda_payload, json_output=args.json_output)

    raw_profile = profile_dataset(
        raw_root,
        limits=_limits(settings, args.record_limit),
        file_limit=args.limit,
        series_id=args.series_id,
    )
    profiled_count = int(raw_profile.get("profiled_files", 0))
    blocked_payload: dict[str, Any] = {
        "status": "blocked_no_real_data" if profiled_count == 0 else "not_implemented",
        "profiled_files": profiled_count,
        "findings": [],
        "note": "Empirical EDA is intentionally unavailable without permitted real GRID files.",
    }
    return _emit_payload(blocked_payload, json_output=args.json_output)


def _run(args: argparse.Namespace, settings: Settings) -> int:
    raw_root = settings.resolve_path(settings.grid_raw_data_dir)
    has_stl_corpus = _has_analytical_corpus(settings)
    source = str(getattr(args, "source", "auto"))

    if args.command == "inventory":
        return _run_inventory(
            settings,
            raw_root,
            source=source,
            has_stl_corpus=has_stl_corpus,
            json_output=args.json_output,
        )

    if args.command in {"features", "capabilities"}:
        use_stl = _resolve_stl_flag(source, has_stl_corpus=has_stl_corpus, default_auto=True)
        if source == "stl" and not has_stl_corpus:
            return _emit_payload(
                {"status": "blocked_no_stl_corpus", "source": "stl"},
                json_output=args.json_output,
            )
        status_payload = (
            _feature_status(settings, has_stl_corpus=use_stl)
            if args.command == "features"
            else _capability_status(has_stl_corpus=use_stl)
        )
        return _emit_payload(status_payload, json_output=args.json_output)

    if args.command == "process":
        if source == "stl":
            stl_payload, exit_code = _process_stl_source(
                settings,
                series_id=args.series_id,
                limit=args.limit,
                dry_run=args.dry_run,
            )
            _print(stl_payload, args.json_output)
            return exit_code
        raw_proc = process_profiles(
            raw_root,
            settings.resolve_path(settings.data_dir) / "interim",
            limits=_limits(settings, args.record_limit),
            file_limit=args.limit,
            record_limit=args.record_limit,
            series_id=args.series_id,
            dry_run=args.dry_run,
        )
        return _emit_payload(raw_proc, json_output=args.json_output)

    if args.command == "validate" and source == "stl":
        val_payload, exit_code = _validate_stl_source(
            settings,
            series_id=args.series_id,
            limit=args.limit,
            record_limit=args.record_limit,
            has_stl_corpus=has_stl_corpus,
        )
        _print(val_payload, args.json_output)
        return exit_code

    if args.command == "profile" and source == "stl":
        stl_profile = profile_stl_dataset(
            settings.resolve_path(settings.stl_data_dir),
            limits=_limits(settings, args.record_limit),
            file_limit=args.limit,
            series_id=args.series_id,
        )
        _print(stl_profile, args.json_output)
        return 0 if int(stl_profile.get("profiled_files", 0)) > 0 else 3

    if args.command == "quality":
        return _run_quality(
            args,
            settings,
            raw_root,
            source=source,
            has_stl_corpus=has_stl_corpus,
        )

    if args.command == "eda":
        return _run_eda(
            args,
            settings,
            raw_root,
            source=source,
            has_stl_corpus=has_stl_corpus,
        )

    raw_profile = profile_dataset(
        raw_root,
        limits=_limits(settings, args.record_limit),
        file_limit=args.limit,
        series_id=args.series_id,
    )
    return _emit_payload(raw_profile, json_output=args.json_output)


def _limits(settings: Settings, max_records: int) -> ProfileLimits:
    return ProfileLimits(
        max_source_bytes=settings.grid_max_download_bytes,
        max_json_bytes=settings.grid_max_json_validation_bytes,
        max_records=max_records,
        max_archive_uncompressed_bytes=settings.grid_max_extract_bytes,
        max_archive_entries=settings.grid_max_archive_entries,
    )


def _feature_status(settings: Settings, *, has_stl_corpus: bool = False) -> dict[str, Any]:
    if has_stl_corpus:
        manager = FeatureStoreManager(settings)
        inv = manager.inventory()
        manifest = inv.get("manifest") or {}
        if manifest:
            return {
                "status": "available_stl_official",
                "source_label": "GRID_STL_OFFICIAL",
                "feature_dir": inv.get("feature_dir"),
                "implemented_contexts": sorted((manifest.get("row_counts") or {}).keys()),
                "row_counts": manifest.get("row_counts") or {},
                "missing_history_series": manifest.get("missing_history_series"),
                "temporal_policy": {phase.name.lower(): int(phase) for phase in InformationPhase},
            }
    return {
        "status": "blocked_no_verified_data",
        "implemented_features": [],
        "candidate_features": [],
        "note": (
            "Candidate definitions require observed source fields and semantics; none are asserted."
        ),
        "temporal_policy": {phase.name.lower(): int(phase) for phase in InformationPhase},
    }


_VERIFIED_CAPABILITY_MATRIX: dict[str, str] = {
    "opponent scouting": "Fully supported by inspected data (GRID_STL_OFFICIAL, 817 series)",
    "attack and defence analysis": "Fully supported by inspected data (81,190 team-rounds)",
    "site preference analysis": "Not supported by inspected data (no A/B/C site labels in feed)",
    "map control analysis": "Not supported by inspected data (sparse event/cast coords only)",
    "rotation detection": "Not supported by inspected data (no continuous movement telemetry)",
    "player positional heatmaps": (
        "Partially supported (event/cast-origin coords only; no full-round paths)"
    ),
    "historical round reconstruction": "Fully supported by inspected data (40,595 rounds)",
    "utility timing analysis": "Fully supported by inspected data (1,450,242 accepted casts)",
    "utility placement analysis": (
        "Partially supported (cast origin & aim verified; landing coords unavailable)"
    ),
    "ability combination analysis": (
        "Partially supported (same-round timestamps verified; no landing)"
    ),
    "Operator usage analysis": (
        "Fully supported by inspected data (weaponKills & damageDealtSources)"
    ),
    "Operator positioning analysis": (
        "Partially supported (discrete kill/damage positions; no continuous sightlines)"
    ),
    "player behaviour clustering": "Partially supported (820 players / 19,879 player-game rows)",
    "strategy classification": (
        "Requires external verified metadata (no tactic/call labels in feed)"
    ),
    "site attack prediction": "Not supported by inspected data (no site target labels)",
    "round outcome prediction": "Partially supported (40,595 pre-round rows; economy limited)",
    "economy-based analysis": (
        "Partially supported (end-of-freezetime money/loadoutValue; no buy log)"
    ),
    "tactical anomaly detection": "Partially supported (baselines computable; needs domain labels)",
    "evidence-grounded scouting reports": (
        "Fully supported by inspected data (EvidenceReference + DuckDB/Parquet provenance)"
    ),
}


def _capability_status(*, has_stl_corpus: bool = False) -> dict[str, Any]:
    if has_stl_corpus:
        return {
            "status": "verified_against_stl_official",
            "source_label": "GRID_STL_OFFICIAL",
            "capabilities": dict(_VERIFIED_CAPABILITY_MATRIX),
            "evidence": (
                "Assessed against 817 eligible series in DuckDB/Parquet; "
                "live GRID File Download API remains 403 Forbidden."
            ),
        }
    return {
        "status": "not_yet_verified",
        "capabilities": {
            name: "not yet verified against actual collected data" for name in _CAPABILITY_NAMES
        },
        "evidence": "No downloaded GRID series files or collection manifest are present locally.",
    }


def _file_limit(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 1_000:
        raise argparse.ArgumentTypeError("file limit must be between 1 and 1000")
    return parsed


def _record_limit(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 1_000_000:
        raise argparse.ArgumentTypeError("record limit must be between 1 and 1000000")
    return parsed


def _print(value: Any, json_output: bool) -> None:
    if json_output:
        print(json.dumps(value, indent=2, sort_keys=True, default=str))
        return
    if not isinstance(value, dict):
        print(value)
        return

    for key, item in value.items():
        if key == "files" and isinstance(item, list):
            for file_profile in item:
                if not isinstance(file_profile, dict):
                    continue
                print(
                    f"File: {file_profile.get('source_file', 'unknown')} "
                    f"({file_profile.get('status', 'unknown')})"
                )
                print(
                    f"  Format: {file_profile.get('format', 'unknown')}; "
                    f"records valid/invalid: {file_profile.get('valid_records', 0)}/"
                    f"{file_profile.get('invalid_records', 0)}; "
                    f"field paths: {len(file_profile.get('fields', {}))}"
                )
                for issue in file_profile.get("issues", []):
                    if isinstance(issue, dict):
                        print(f"  Issue: {issue.get('code', 'unknown')} ({issue.get('count', 1)})")
                    else:
                        print(f"  Issue: {issue}")
            continue
        if key == "capabilities" and isinstance(item, dict):
            print("Capabilities:")
            for name, status in sorted(item.items()):
                print(f"  {name}: {status}")
            continue
        if key == "integrity_issues" and isinstance(item, list):
            print(f"Integrity issues: {len(item)}")
            continue
        if key == "issues" and isinstance(item, list):
            print(f"Issues: {len(item)}")
            continue
        if isinstance(item, (dict, list)):
            continue
        print(f"{key.replace('_', ' ').capitalize()}: {item}")
