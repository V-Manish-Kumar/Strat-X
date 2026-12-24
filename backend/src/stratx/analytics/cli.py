"""Offline CLI for synthetic fixtures, normalized datasets, analytics, and features."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratx.analytics.engine import AnalyticsEngine
from stratx.analytics.storage import DatasetStore, StoredReference
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.domain.models import Dataset, SourceLabel
from stratx.ml.corpus_baseline import run_baseline_sanity_check
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.features import build_pre_match_features
from stratx.preprocessing.temporal_validation import (
    build_chronological_splits,
    load_chronological_splits,
    run_leakage_audit,
)
from stratx.providers.base import LocalFixtureProvider
from stratx.providers.synthetic import SyntheticDataProvider


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and analyze source-labelled local STRAT-X datasets."
    )
    commands = parser.add_subparsers(dest="area", required=True)

    synthetic = commands.add_parser("synthetic", help="create clearly labelled synthetic data")
    synthetic_commands = synthetic.add_subparsers(dest="action", required=True)
    generate = synthetic_commands.add_parser("generate", help="generate a deterministic dataset")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--series", type=_positive_int, default=6)
    generate.add_argument("--teams", type=_positive_int, default=4)
    generate.add_argument("--maps", type=_positive_int, default=3)
    _add_output_options(generate)

    dataset = commands.add_parser("dataset", help="validate, normalize, or inventory datasets")
    dataset_commands = dataset.add_subparsers(dest="action", required=True)
    normalize = dataset_commands.add_parser(
        "normalize", help="validate and persist a labelled canonical JSON fixture"
    )
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument(
        "--source", choices=("local-fixture", "synthetic"), default="local-fixture"
    )
    _add_output_options(normalize)
    validate = dataset_commands.add_parser("validate", help="validate a stored content version")
    validate.add_argument("--dataset-id", required=True)
    _add_output_options(validate)
    inventory = dataset_commands.add_parser("inventory", help="list stored dataset versions")
    _add_output_options(inventory)

    analytics = commands.add_parser("analytics", help="compute descriptive summaries")
    analytics_commands = analytics.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("compute", "compute all team and player summaries"),
        ("team", "inspect one team's performance"),
        ("player", "inspect one player's performance"),
        ("compare", "compare explicit teams in the same source dataset"),
        ("result", "retrieve a stored, integrity-checked analytics result"),
    ):
        command = analytics_commands.add_parser(action, help=help_text)
        if action != "result":
            command.add_argument("--dataset-id", required=True)
        else:
            command.add_argument("--dataset-id", required=True)
            command.add_argument("--kind", required=True)
            command.add_argument("--artifact-id", required=True)
        if action == "team":
            command.add_argument("--team-id", required=True)
        elif action == "player":
            command.add_argument("--player-id", required=True)
        elif action == "compare":
            command.add_argument("--team-ids", nargs="+", required=True)
        _add_output_options(command)

    features = commands.add_parser("features", help="build, validate, or export feature datasets")
    feature_commands = features.add_subparsers(dest="action", required=True)
    export = feature_commands.add_parser("export", help="persist pre-match historical features")
    export.add_argument("--dataset-id", required=True)
    export.add_argument("--recent-series", type=_positive_int, default=3)
    _add_output_options(export)

    f_build = feature_commands.add_parser(
        "build", help="build point-in-time historical feature store from analytical Parquet"
    )
    f_build.add_argument("--source", choices=("grid-stl",), default="grid-stl")
    _add_output_options(f_build)

    f_validate = feature_commands.add_parser(
        "validate", help="validate feature store schemas and split integrity"
    )
    _add_output_options(f_validate)

    f_inv = feature_commands.add_parser(
        "inventory", help="inspect restricted feature store sizes and manifests"
    )
    _add_output_options(f_inv)

    f_split = feature_commands.add_parser(
        "split", help="create series-grouped chronological train/validation/test splits"
    )
    f_split.add_argument("--train-fraction", type=float, default=0.70)
    f_split.add_argument("--val-fraction", type=float, default=0.15)
    _add_output_options(f_split)

    f_leak = feature_commands.add_parser(
        "leakage-check", help="run automated temporal and schema leakage prevention checks"
    )
    _add_output_options(f_leak)

    f_sanity = feature_commands.add_parser(
        "sanity-check",
        help="run Phase 2.2 baseline ML sanity check on train & validation only",
    )
    _add_output_options(f_sanity)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run local analytics commands; this CLI never contacts GRID or a database server."""
    args = _parser().parse_args(argv)
    try:
        settings = load_settings()
        return _run(args, settings)
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    except (StratXError, OSError, ValueError) as exc:
        print(f"Analytics command failed: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, settings: Settings) -> int:
    store = DatasetStore(args.store_dir or _default_store_root(settings))
    result: dict[str, Any]
    if args.area == "synthetic":
        dataset = SyntheticDataProvider(
            seed=args.seed,
            series_count=args.series,
            team_count=args.teams,
            map_count=args.maps,
        ).load_dataset()
        reference = store.save_dataset(dataset)
        _print(
            {
                "dataset_id": reference.artifact_id,
                "path": str(reference.path),
                "source_label": reference.source_label.value,
                "notice": "SYNTHETIC fixture only; not GRID data or professional performance.",
                "seed": args.seed,
                "counts": _counts(dataset),
            },
            args.json_output,
        )
        return 0

    if args.area == "dataset":
        if args.action == "normalize":
            source_label = (
                SourceLabel.SYNTHETIC if args.source == "synthetic" else SourceLabel.LOCAL_FIXTURE
            )
            dataset = LocalFixtureProvider(args.input, source_label=source_label).load_dataset()
            reference = store.save_dataset(dataset)
            result = {
                "dataset_id": reference.artifact_id,
                "path": str(reference.path),
                "source_label": reference.source_label.value,
                "notice": "Labelled fixture validated; no GRID field mapping was applied.",
                "counts": _counts(dataset),
            }
        elif args.action == "validate":
            dataset = store.load_dataset(args.dataset_id)
            result = {
                "dataset_id": args.dataset_id,
                "source_label": dataset.source_label.value,
                "valid": True,
                "counts": _counts(dataset),
            }
        else:
            result = {"datasets": store.list_datasets()}
        _print(result, args.json_output)
        return 0

    if args.area == "analytics":
        if args.action == "result":
            result = store.load_artifact(args.dataset_id, args.kind, args.artifact_id)
        else:
            dataset = store.load_dataset(args.dataset_id)
            engine = AnalyticsEngine()
            if args.action == "compute":
                report = engine.analyze_dataset(dataset)
                payload = report.model_dump(mode="json")
                reference = _save_result(store, args.dataset_id, "analytics", payload, dataset)
                result = _stored_payload(reference, payload)
            elif args.action == "team":
                team_summary = engine.summarize_team(dataset, args.team_id)
                payload = {
                    "source_label": dataset.source_label.value,
                    **team_summary.model_dump(mode="json"),
                }
                reference = _save_result(store, args.dataset_id, "team_summary", payload, dataset)
                result = _stored_payload(reference, payload)
            elif args.action == "player":
                player_summary = engine.summarize_player(dataset, args.player_id)
                payload = {
                    "source_label": dataset.source_label.value,
                    **player_summary.model_dump(mode="json"),
                }
                reference = _save_result(store, args.dataset_id, "player_summary", payload, dataset)
                result = _stored_payload(reference, payload)
            else:
                summaries = engine.compare_teams(dataset, tuple(args.team_ids))
                payload = {
                    "source_label": dataset.source_label.value,
                    "teams": [summary.model_dump(mode="json") for summary in summaries],
                }
                reference = _save_result(
                    store, args.dataset_id, "team_comparison", payload, dataset
                )
                result = _stored_payload(reference, payload)
        _print(result, args.json_output)
        return 0

    if args.area == "features" and args.action == "build":
        manager = FeatureStoreManager(settings)
        build_report = manager.build()
        _print(build_report.as_dict(), args.json_output)
        return 0
    if args.area == "features" and args.action == "inventory":
        manager = FeatureStoreManager(settings)
        _print(manager.inventory(), args.json_output)
        return 0
    if args.area == "features" and args.action == "split":
        manager = FeatureStoreManager(settings)
        split_manifest = build_chronological_splits(
            manager,
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
        )
        _print(split_manifest.as_dict(), args.json_output)
        return 0
    if args.area == "features" and args.action in {"validate", "leakage-check"}:
        manager = FeatureStoreManager(settings)
        audit = run_leakage_audit(manager)
        inv = manager.inventory()
        split_data = load_chronological_splits(manager.paths.features_dir)
        _print(
            {
                "audit": audit.as_dict(),
                "inventory": inv,
                "split": split_data.as_dict() if split_data is not None else None,
            },
            args.json_output,
        )
        return 0 if audit.passed else 1
    if args.area == "features" and args.action == "sanity-check":
        manager = FeatureStoreManager(settings)
        sanity = run_baseline_sanity_check(manager)
        _print(sanity.as_dict(), args.json_output)
        return 0

    dataset = store.load_dataset(args.dataset_id)
    feature_dataset = build_pre_match_features(
        dataset,
        recent_series_count=args.recent_series,
    )
    payload = feature_dataset.model_dump(mode="json")
    reference = _save_result(store, args.dataset_id, "features", payload, dataset)
    _print(_stored_payload(reference, payload), args.json_output)
    return 0


def _save_result(
    store: DatasetStore,
    dataset_id: str,
    kind: str,
    payload: dict[str, Any],
    dataset: Dataset,
) -> StoredReference:
    return store.save_artifact(
        dataset_id,
        kind=kind,
        payload=payload,
        source_label=dataset.source_label,
    )


def _stored_payload(reference: StoredReference, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_id": reference.artifact_id,
        "path": str(reference.path),
        "source_label": reference.source_label.value,
        "payload": payload,
    }


def _default_store_root(settings: Settings) -> Path:
    return settings.resolve_path(settings.data_dir) / "processed" / "analytics"


def _counts(dataset: Dataset) -> dict[str, int]:
    return {
        "tournaments": len(dataset.tournaments),
        "teams": len(dataset.teams),
        "players": len(dataset.players),
        "agents": len(dataset.agents),
        "maps": len(dataset.maps),
        "series": len(dataset.series),
        "matches": len(dataset.matches),
        "rounds": len(dataset.rounds),
        "combat_events": len(dataset.combat_events),
        "economy_events": len(dataset.economy_events),
        "player_performances": len(dataset.player_performances),
    }


def _print(result: dict[str, Any], json_output: bool) -> None:
    """Print source-labelled results as readable text or machine-readable JSON."""
    if json_output:
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True))
        return
    source_label = result.get("source_label", "multiple or listed below")
    print(f"Source label: {source_label}")
    notice = result.get("notice")
    if notice:
        print(f"Notice: {notice}")
    for key, value in result.items():
        if key in {"source_label", "notice"}:
            continue
        if isinstance(value, (dict, list)):
            print(f"{key}:\n{json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True)}")
        else:
            print(f"{key}: {value}")


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--store-dir", type=Path)
    parser.add_argument("--json", action="store_true", dest="json_output")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least one")
    return parsed
