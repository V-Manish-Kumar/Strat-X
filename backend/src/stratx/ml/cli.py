"""Offline command-line workflows for synthetic ML, Phase 4.2, and Phase 6 ML."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, DataValidationError, StratXError
from stratx.ml.clustering import run_entity_clustering
from stratx.ml.config import resolve_task_spec
from stratx.ml.corpus_contexts import PredictionTask, load_context_splits
from stratx.ml.corpus_explain import evaluate_quality_and_subgroups, run_series_feature_ablation
from stratx.ml.corpus_models import optimize_with_optuna, train_and_evaluate_candidate
from stratx.ml.corpus_reports import generate_phase6_diagnostic_charts
from stratx.ml.corpus_service import TASK_CANDIDATES, CorpusMLService
from stratx.ml.corpus_spatial_ml import (
    compute_operator_player_tendencies,
    detect_tactical_anomalies,
    run_spatial_cast_clustering,
)
from stratx.ml.dataset import build_matchup_examples
from stratx.ml.datasets import build_ml_dataset, validate_ml_datasets
from stratx.ml.inference import predict_standardized
from stratx.ml.model_cards import generate_model_card_markdown
from stratx.ml.monitoring import evaluate_model_drift_and_health
from stratx.ml.prediction import predict_matchup
from stratx.ml.promotion import evaluate_promotion_eligibility
from stratx.ml.readiness import assess_corpus_ml_readiness
from stratx.ml.registry import ModelRegistry
from stratx.ml.specialized_models import (
    run_enhanced_anomaly_detection,
    run_walk_forward_backtest,
    train_operator_tendency_models,
    train_utility_pattern_models,
)
from stratx.ml.training import ModelTrainer, _chronological_partitions
from stratx.storage.analytical.connection import resolve_analytical_paths

_TRAIN_TASK_ALIASES: dict[str, str] = {
    "series": "series",
    "series-outcome": "series",
    "match-outcome": "series",
    "map": "map",
    "map-outcome": "map",
    "round": "round",
    "round-outcome": "round",
    "economy": "economy",
    "freeze-end": "economy",
    "freeze-end-outcome": "economy",
    "utility-pattern": "utility-pattern",
    "utility": "utility-pattern",
    "operator-tendency": "operator-tendency",
    "operator": "operator-tendency",
    "anomaly-detection": "anomaly-detection",
    "anomaly": "anomaly-detection",
    "site-prediction": "site-prediction",
    "strategy-classification": "strategy-classification",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train, evaluate, and inspect STRAT-X ML models.")
    commands = parser.add_subparsers(dest="action", required=True)

    readiness = commands.add_parser(
        "readiness", help="assess corpus and local dataset readiness for ML tasks"
    )
    readiness.add_argument("--source", choices=("auto", "stl", "json"), default="auto")
    readiness.add_argument("--store-dir", type=Path)
    readiness.add_argument("--json", action="store_true", dest="json_output")

    datasets_cmd = commands.add_parser("datasets", help="build and validate ML datasets")
    datasets_sub = datasets_cmd.add_subparsers(dest="datasets_action", required=True)
    ds_build = datasets_sub.add_parser("build", help="build versioned ML dataset Parquet+manifest")
    ds_build.add_argument("--task", required=True)
    ds_build.add_argument("--datasets-dir", type=Path)
    ds_build.add_argument("--min-player-rounds", type=int, default=120)
    ds_build.add_argument("--min-team-series", type=int, default=5)
    ds_build.add_argument("--json", action="store_true", dest="json_output")
    ds_val = datasets_sub.add_parser("validate", help="validate built ML datasets & checksums")
    ds_val.add_argument("--datasets-dir", type=Path)
    ds_val.add_argument("--json", action="store_true", dest="json_output")

    inv = commands.add_parser(
        "inventory", help="inspect Phase 4.2/6 feature store & model inventory"
    )
    inv.add_argument("--registry-dir", type=Path)
    inv.add_argument("--json", action="store_true", dest="json_output")

    vfeat = commands.add_parser(
        "validate-features", help="run 14-check temporal & schema leakage audit"
    )
    vfeat.add_argument("--json", action="store_true", dest="json_output")

    train = commands.add_parser(
        "train", help="train synthetic snapshot model (--dataset-id) or STL model (--task)"
    )
    train.add_argument("--dataset-id")
    train.add_argument("--task", choices=tuple(sorted(_TRAIN_TASK_ALIASES)))
    train.add_argument("--algorithm", default="xgboost")
    train.add_argument(
        "--calibration", choices=("uncalibrated", "sigmoid", "isotonic"), default="sigmoid"
    )
    train.add_argument("--trials", type=int, default=0)
    train.add_argument("--threads", type=int)
    train.add_argument("--store-dir", type=Path)
    train.add_argument("--registry-dir", type=Path)
    train.add_argument("--datasets-dir", type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--test-fraction", type=float, default=0.25)
    train.add_argument("--validation-fraction", type=float, default=0.2)
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--json", action="store_true", dest="json_output")

    cluster = commands.add_parser(
        "cluster", help="run behavioral clustering for player, team, or exploratory strategy"
    )
    cluster.add_argument(
        "--entity", choices=("player", "team", "strategy-exploratory"), required=True
    )
    cluster.add_argument("--n-clusters", type=int)
    cluster.add_argument("--min-player-rounds", type=int, default=120)
    cluster.add_argument("--min-team-series", type=int, default=5)
    cluster.add_argument("--datasets-dir", type=Path)
    cluster.add_argument("--charts", action="store_true")
    cluster.add_argument("--seed", type=int, default=42)
    cluster.add_argument("--json", action="store_true", dest="json_output")

    tune = commands.add_parser(
        "tune", help="run Optuna expanding-window CV tuning strictly on train split"
    )
    tune.add_argument("--task", choices=("series", "map", "round", "economy"), required=True)
    tune.add_argument("--algorithm", default="xgboost")
    tune.add_argument("--trials", type=int, default=15)
    tune.add_argument("--seed", type=int, default=42)
    tune.add_argument("--json", action="store_true", dest="json_output")

    compare = commands.add_parser(
        "compare", help="compare baselines and supervised candidates on validation split"
    )
    compare.add_argument(
        "--task",
        choices=("series", "map", "round", "economy", "round-outcome"),
        required=True,
    )
    compare.add_argument("--trials", type=int, default=0)
    compare.add_argument(
        "--calibration", choices=("uncalibrated", "sigmoid", "isotonic"), default="sigmoid"
    )
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--no-register", action="store_true")
    compare.add_argument("--registry-dir", type=Path)
    compare.add_argument("--json", action="store_true", dest="json_output")

    calibrate = commands.add_parser(
        "calibrate", help="compare uncalibrated, sigmoid, and isotonic calibration on validation"
    )
    calibrate.add_argument("--task", choices=("series", "map", "round", "economy"))
    calibrate.add_argument("--model-id")
    calibrate.add_argument("--algorithm", default="xgboost")
    calibrate.add_argument("--registry-dir", type=Path)
    calibrate.add_argument("--seed", type=int, default=42)
    calibrate.add_argument("--json", action="store_true", dest="json_output")

    explain = commands.add_parser(
        "explain", help="generate global SHAP/permutation or single-target explanation"
    )
    explain.add_argument("--model-id", "--model", dest="model_id", required=True)
    explain.add_argument("--target-id", "--observation", dest="target_id")
    explain.add_argument("--registry-dir", type=Path)
    explain.add_argument("--json", action="store_true", dest="json_output")

    benchmark = commands.add_parser(
        "benchmark",
        help="benchmark model loading, cold/warm latency, and batch throughput",
    )
    benchmark.add_argument("--model-id", "--model", dest="model_id", required=True)
    benchmark.add_argument("--registry-dir", type=Path)
    benchmark.add_argument("--json", action="store_true", dest="json_output")

    spatial_cl = commands.add_parser(
        "spatial-cluster", help="cluster in-bounds non-1Hz ability cast origins per map & side"
    )
    spatial_cl.add_argument("--map-id", required=True)
    spatial_cl.add_argument("--side", choices=("ATTACK", "DEFENCE"))
    spatial_cl.add_argument("--team-id")
    spatial_cl.add_argument("--agent-id")
    spatial_cl.add_argument("--max-points", type=int, default=8000)
    spatial_cl.add_argument("--seed", type=int, default=42)
    spatial_cl.add_argument("--json", action="store_true", dest="json_output")

    anomaly = commands.add_parser(
        "anomaly-check", help="screen validation team-games via train-fitted IsolationForest"
    )
    anomaly.add_argument("--seed", type=int, default=42)
    anomaly.add_argument("--enhanced", action="store_true")
    anomaly.add_argument("--charts", action="store_true")
    anomaly.add_argument("--json", action="store_true", dest="json_output")

    op_tend = commands.add_parser(
        "operator-tendencies", help="summarize confirmed Operator kills/damage vs possessions"
    )
    op_tend.add_argument("--limit", type=int, default=15)
    op_tend.add_argument("--json", action="store_true", dest="json_output")

    eval_final = commands.add_parser(
        "evaluate-final",
        help="execute single controlled independent test evaluation across frozen models",
    )
    eval_final.add_argument("--series-model")
    eval_final.add_argument("--map-model")
    eval_final.add_argument("--round-model")
    eval_final.add_argument("--economy-model")
    eval_final.add_argument("--protocol-id", default="phase4_2_frozen_eval_v1")
    eval_final.add_argument("--confirm", action="store_true")
    eval_final.add_argument("--registry-dir", type=Path)
    eval_final.add_argument("--json", action="store_true", dest="json_output")

    evaluate = commands.add_parser(
        "evaluate", help="retrieve registered synthetic or STL corpus evaluation metrics"
    )
    evaluate.add_argument("--model-id", "--model", dest="model_id", required=True)
    evaluate.add_argument("--registry-dir", type=Path)
    evaluate.add_argument("--json", action="store_true", dest="json_output")

    models = commands.add_parser("models", help="list, inspect, or promote registered models")
    models_commands = models.add_subparsers(dest="models_action", required=True)
    listing = models_commands.add_parser("list", help="list registered model cards")
    listing.add_argument("--source", choices=("auto", "stl", "json"), default="auto")
    listing.add_argument("--registry-dir", type=Path)
    listing.add_argument("--json", action="store_true", dest="json_output")

    inspect_m = models_commands.add_parser("inspect", help="inspect full STL model card")
    inspect_m.add_argument("--model-id", "--model", dest="model_id", required=True)
    inspect_m.add_argument("--registry-dir", type=Path)
    inspect_m.add_argument("--json", action="store_true", dest="json_output")

    promote_m = models_commands.add_parser(
        "promote", help="evaluate and apply model promotion gate"
    )
    promote_m.add_argument("--model-id", "--model", dest="model_id", required=True)
    promote_m.add_argument("--apply", action="store_true")
    promote_m.add_argument("--registry-dir", type=Path)
    promote_m.add_argument("--json", action="store_true", dest="json_output")

    reg_cmd = commands.add_parser("registry", help="list registered corpus model cards")
    reg_cmd.add_argument("--registry-dir", type=Path)
    reg_cmd.add_argument("--json", action="store_true", dest="json_output")

    backtest = commands.add_parser(
        "backtest", help="run chronological walk-forward backtest on dev split"
    )
    backtest.add_argument("--model-id", "--model", dest="model_id", required=True)
    backtest.add_argument("--folds", type=int, default=4)
    backtest.add_argument("--mode", choices=("expanding", "rolling"), default="expanding")
    backtest.add_argument("--charts", action="store_true")
    backtest.add_argument("--registry-dir", type=Path)
    backtest.add_argument("--json", action="store_true", dest="json_output")

    drift = commands.add_parser("drift", help="assess offline data drift and model health")
    drift.add_argument("--model-id", "--model", dest="model_id", required=True)
    drift.add_argument("--partition", choices=("validation", "test"), default="validation")
    drift.add_argument("--charts", action="store_true")
    drift.add_argument("--registry-dir", type=Path)
    drift.add_argument("--json", action="store_true", dest="json_output")

    report = commands.add_parser("report", help="generate Markdown model card and optional charts")
    report.add_argument("--model-id", "--model", dest="model_id", required=True)
    report.add_argument("--output-dir", type=Path)
    report.add_argument("--registry-dir", type=Path)
    report.add_argument("--json", action="store_true", dest="json_output")

    predict = commands.add_parser(
        "predict", help="predict from JSON snapshot, STL store, or JSON input feature file"
    )
    predict.add_argument("--source", choices=("auto", "stl", "json"), default="auto")
    predict.add_argument("--dataset-id")
    predict.add_argument("--series-id")
    predict.add_argument("--target-id")
    predict.add_argument("--input", type=Path, dest="input_file")
    predict.add_argument("--task")
    predict.add_argument("--model-id", "--model", dest="model_id")
    predict.add_argument("--standardized", action="store_true")
    predict.add_argument("--require-approved", action="store_true")
    predict.add_argument("--store-dir", type=Path)
    predict.add_argument("--registry-dir", type=Path)
    predict.add_argument("--datasets-dir", type=Path)
    predict.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run an offline ML command without GRID access or external tracking uploads."""
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments and arguments[0] == "ml":
        arguments = arguments[1:]
    args = _parser().parse_args(arguments)
    try:
        settings = load_settings()
        result = _run(args, settings)
        _print(result, getattr(args, "json_output", False))
        if isinstance(result, dict) and result.get("status") == "UNSUPPORTED":
            return 3
        return 0
    except ConfigurationError as exc:
        print(f"Configuration invalid: {exc}", file=sys.stderr)
        return 2
    except (StratXError, OSError, ValueError) as exc:
        print(f"ML command failed: {exc}", file=sys.stderr)
        return 1


def _has_stl_corpus(settings: Settings) -> bool:
    paths = resolve_analytical_paths(settings)
    return paths.duckdb_path.is_file() and (paths.parquet_dir / "series").is_dir()


def _run(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    if args.action == "readiness":
        if args.source == "json" or args.store_dir is not None:
            store = DatasetStore(
                args.store_dir or settings.resolve_path("data/processed/analytics")
            )
            return _dataset_readiness(store)
        if args.source == "stl" or _has_stl_corpus(settings):
            return assess_corpus_ml_readiness(settings, json_store_dir=args.store_dir)
        store = DatasetStore(settings.resolve_path("data/processed/analytics"))
        return _dataset_readiness(store)

    if args.action == "datasets":
        if args.datasets_action == "build":
            man = build_ml_dataset(
                settings,
                task=args.task,
                datasets_dir=args.datasets_dir,
                min_player_rounds=args.min_player_rounds,
                min_team_series=args.min_team_series,
            )
            return man.model_dump(mode="json")
        return validate_ml_datasets(settings, datasets_dir=args.datasets_dir)

    if args.action == "inventory":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return {
            "capabilities": svc.capabilities(),
            "features": svc.manager.inventory(),
            "registered_models": [c.model_dump(mode="json") for c in svc.registry.list_cards()],
            "independent_test_runs": svc.registry.load_independent_test_history(),
        }

    if args.action == "validate-features":
        svc = CorpusMLService(settings)
        return svc.validate_features_and_splits()

    if args.action == "registry":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return {
            "registry_dir": str(svc.registry.root),
            "models": [c.model_dump(mode="json") for c in svc.registry.list_cards()],
        }

    if args.action == "cluster":
        res = run_entity_clustering(
            settings,
            entity=args.entity,
            datasets_dir=args.datasets_dir,
            n_clusters=args.n_clusters,
            seed=args.seed,
            min_player_rounds=args.min_player_rounds,
            min_team_series=args.min_team_series,
        )
        if bool(getattr(args, "charts", False)) and res.get("status") == "COMPLETED":
            charts_dir = resolve_analytical_paths(settings).root / "ml_reports" / "charts"
            res["chart_paths"] = list(
                generate_phase6_diagnostic_charts(charts_dir=charts_dir, cluster_result=res)
            )
        return res

    if args.action == "tune":
        svc = CorpusMLService(settings)
        splits = load_context_splits(svc.manager, args.task, include_test=False)
        best_params, cv_loss, trials = optimize_with_optuna(
            splits,
            family=args.algorithm,
            n_trials=args.trials,
            random_seed=args.seed,
            n_jobs=settings.stl_processing_workers,
        )
        return {
            "task": args.task,
            "algorithm": args.algorithm,
            "trials": trials,
            "cv_best_log_loss": cv_loss,
            "best_params": best_params,
            "test_touched": False,
        }

    if args.action == "compare":
        norm_c = _TRAIN_TASK_ALIASES[args.task]
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return svc.compare_candidates(
            task=norm_c,  # type: ignore[arg-type]
            tune_trials=args.trials,
            calibration=args.calibration,
            seed=args.seed,
            register_selected=not args.no_register,
        )

    if args.action == "calibrate":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        if args.model_id:
            card, _ = svc.registry.load_bundle(args.model_id)
            return {
                "model_id": card.model_id,
                "task": card.prediction_task,
                "calibration_configuration": card.calibration_configuration,
                "validation_ece_10bin": card.validation_metrics.get("ece_10bin"),
            }
        if not args.task:
            raise ValueError("Provide either --task or --model-id for calibration.")
        splits = load_context_splits(svc.manager, args.task, include_test=False)
        _, metrics = train_and_evaluate_candidate(
            splits,
            family=args.algorithm,
            calibration="sigmoid",
            random_seed=args.seed,
            n_jobs=settings.stl_processing_workers,
        )
        return {
            "task": args.task,
            "algorithm": args.algorithm,
            "evaluated_split": "VALIDATION",
            "calibration_curve": [c.as_dict() for c in metrics.calibration_curve],
        }

    if args.action == "explain":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return svc.explain_model_or_target(model_id=args.model_id, target_id=args.target_id)

    if args.action == "benchmark":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return svc.benchmark_model(model_id=args.model_id)

    if args.action == "spatial-cluster":
        svc = CorpusMLService(settings)
        return run_spatial_cast_clustering(
            svc.paths,
            map_id=args.map_id,
            side=args.side,
            team_id=args.team_id,
            agent_id=args.agent_id,
            max_points=args.max_points,
            seed=args.seed,
        )

    if args.action == "anomaly-check":
        if bool(getattr(args, "enhanced", False)):
            res_a = run_enhanced_anomaly_detection(settings, seed=args.seed)
            if bool(getattr(args, "charts", False)) and res_a.get("status") == "COMPLETED":
                charts_dir = resolve_analytical_paths(settings).root / "ml_reports" / "charts"
                res_a["chart_paths"] = list(
                    generate_phase6_diagnostic_charts(charts_dir=charts_dir, anomaly_result=res_a)
                )
            return res_a
        svc = CorpusMLService(settings)
        return detect_tactical_anomalies(svc.paths, seed=args.seed)

    if args.action == "operator-tendencies":
        svc = CorpusMLService(settings)
        return compute_operator_player_tendencies(svc.paths, limit=args.limit)

    if args.action == "evaluate-final":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        selected: dict[PredictionTask, str] = {}
        if args.series_model:
            selected["series"] = args.series_model
        if args.map_model:
            selected["map"] = args.map_model
        if args.round_model:
            selected["round"] = args.round_model
        if args.economy_model:
            selected["economy"] = args.economy_model
        if not selected:
            raise ValueError("Specify at least one --{series,map,round,economy}-model ID.")
        return svc.evaluate_final_independent_test(
            selected_models_by_task=selected,
            confirm=bool(args.confirm),
            protocol_id=args.protocol_id,
        )

    if args.action == "backtest":
        bt = run_walk_forward_backtest(
            settings,
            model_id=args.model_id,
            n_folds=args.folds,
            mode=args.mode,
            registry_dir=args.registry_dir,
        )
        if bool(getattr(args, "charts", False)):
            charts_dir = resolve_analytical_paths(settings).root / "ml_reports" / "charts"
            bt["chart_paths"] = list(
                generate_phase6_diagnostic_charts(charts_dir=charts_dir, backtest_result=bt)
            )
        return bt

    if args.action == "drift":
        dr = evaluate_model_drift_and_health(
            settings,
            model_id=args.model_id,
            evaluation_partition=args.partition,
            registry_dir=args.registry_dir,
        ).model_dump(mode="json")
        if bool(getattr(args, "charts", False)):
            charts_dir = resolve_analytical_paths(settings).root / "ml_reports" / "charts"
            dr["chart_paths"] = list(
                generate_phase6_diagnostic_charts(charts_dir=charts_dir, drift_result=dr)
            )
        return dr

    if args.action == "report":
        card_path = generate_model_card_markdown(
            settings,
            model_id=args.model_id,
            output_dir=args.output_dir,
            registry_dir=args.registry_dir,
        )
        return {"model_id": args.model_id, "model_card_path": str(card_path)}

    if args.action == "train" and args.task is not None:
        canonical = _TRAIN_TASK_ALIASES[args.task]
        if canonical in {"site-prediction", "strategy-classification"}:
            spec = resolve_task_spec(canonical)
            return {
                "status": "UNSUPPORTED",
                "task": canonical,
                "readiness": spec.readiness_classification,
                "reason": "; ".join(spec.known_limitations),
                "suggestion": (
                    "For exploratory round grouping without fake supervised labels, run: "
                    "`stratx ml cluster --entity strategy-exploratory`."
                ),
            }
        if canonical == "utility-pattern":
            return train_utility_pattern_models(
                settings,
                datasets_dir=args.datasets_dir,
                registry_dir=args.registry_dir,
                seed=args.seed,
            )
        if canonical == "operator-tendency":
            return train_operator_tendency_models(
                settings,
                datasets_dir=args.datasets_dir,
                registry_dir=args.registry_dir,
                seed=args.seed,
            )
        if canonical == "anomaly-detection":
            return run_enhanced_anomaly_detection(
                settings,
                datasets_dir=args.datasets_dir,
                seed=args.seed,
            )
        task_typed: PredictionTask = canonical  # type: ignore[assignment]
        if args.dry_run:
            return {
                "dry_run": True,
                "task": task_typed,
                "algorithm": args.algorithm,
                "calibration": args.calibration,
                "trials": args.trials,
                "available_candidates": list(TASK_CANDIDATES[task_typed]),
            }
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        train_params: dict[str, Any] | None = None
        if args.trials > 0:
            splits = load_context_splits(svc.manager, task_typed, include_test=False)
            train_params, _, _ = optimize_with_optuna(
                splits,
                family=args.algorithm,
                n_trials=args.trials,
                random_seed=args.seed,
                n_jobs=args.threads or settings.stl_processing_workers,
            )
        t_card, t_bundle, t_metrics = svc.train_and_register(
            task=task_typed,
            family=args.algorithm,
            params=train_params,
            calibration=args.calibration,
            seed=args.seed,
        )
        splits = load_context_splits(svc.manager, task_typed, include_test=False)
        subgroups = evaluate_quality_and_subgroups(svc.paths, splits, t_bundle)
        ablation = (
            run_series_feature_ablation(
                splits,
                family=args.algorithm,
                params=train_params,
                calibration=args.calibration,
                random_seed=args.seed,
            )
            if task_typed == "series"
            else []
        )
        return {
            "model_card": t_card.model_dump(mode="json"),
            "validation_metrics": t_metrics,
            "subgroup_analysis": subgroups,
            "feature_ablation": ablation,
        }

    # `models` subcommands
    if args.action == "models":
        if args.models_action == "inspect":
            svc = CorpusMLService(settings, registry_dir=args.registry_dir)
            return svc.registry.load_card(args.model_id).model_dump(mode="json")
        if args.models_action == "promote":
            return evaluate_promotion_eligibility(
                settings,
                model_id=args.model_id,
                registry_dir=args.registry_dir,
                apply=bool(args.apply),
            ).model_dump(mode="json")
        if args.source == "stl" or (
            args.source == "auto" and args.registry_dir is None and _has_stl_corpus(settings)
        ):
            svc = CorpusMLService(settings, registry_dir=args.registry_dir)
            stl_cards = svc.registry.list_cards()
            if stl_cards or args.source == "stl":
                return {
                    "registry_dir": str(svc.registry.root),
                    "models": [
                        {
                            "model_id": c.model_id,
                            "model_version": c.model_version,
                            "model_family": c.model_family,
                            "prediction_task": c.prediction_task,
                            "lifecycle_state": c.lifecycle_state,
                            "source_label": c.source_label,
                            "trained_at": c.trained_at.isoformat(),
                            "validation_log_loss": c.validation_metrics.get("log_loss"),
                        }
                        for c in stl_cards
                    ],
                }
        registry = ModelRegistry(args.registry_dir or settings.resolve_path("models/registry/v2"))
        return {
            "models": [
                {
                    "model_id": item.model_id,
                    "model_version": item.model_version,
                    "lifecycle_stage": item.lifecycle_stage,
                    "model_kind": item.model_kind,
                    "source_label": item.source_label.value,
                    "training_dataset_id": item.training_dataset_id,
                    "trained_at": item.trained_at.isoformat(),
                    "model_data_cutoff": item.model_data_cutoff.isoformat(),
                    "evaluation": item.evaluation.model_dump(mode="json"),
                }
                for item in registry.list_models()
            ]
        }

    # `evaluate`: check STL registry first, else synthetic JSON registry
    if args.action == "evaluate":
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        try:
            stl_card = svc.registry.load_card(args.model_id)
            return {
                "model_id": stl_card.model_id,
                "model_family": stl_card.model_family,
                "prediction_task": stl_card.prediction_task,
                "lifecycle_state": stl_card.lifecycle_state,
                "validation_metrics": stl_card.validation_metrics,
                "calibration_configuration": stl_card.calibration_configuration,
            }
        except DataValidationError:
            pass
        registry = ModelRegistry(args.registry_dir or settings.resolve_path("models/registry/v2"))
        syn_card = registry.load(args.model_id)
        return {
            "model_id": syn_card.model_id,
            "lifecycle_stage": syn_card.lifecycle_stage,
            "model_kind": syn_card.model_kind,
            "source_label": syn_card.source_label.value,
            "training_dataset_id": syn_card.training_dataset_id,
            "model_data_cutoff": syn_card.model_data_cutoff.isoformat(),
            "evaluation": syn_card.evaluation.model_dump(mode="json"),
            "validation_evaluation": (
                syn_card.validation_evaluation.model_dump(mode="json")
                if syn_card.validation_evaluation is not None
                else None
            ),
            "candidate_evaluations": [
                candidate.model_dump(mode="json") for candidate in syn_card.candidate_evaluations
            ],
            "selection_training_series_ids": list(syn_card.selection_training_series_ids),
            "validation_series_ids": list(syn_card.validation_series_ids),
            "training_series_ids": list(syn_card.training_series_ids),
            "evaluation_series_ids": list(syn_card.evaluation_series_ids),
            "note": _evaluation_note(syn_card.model_version),
        }

    # Existing synthetic JSON snapshot training
    registry = ModelRegistry(args.registry_dir or settings.resolve_path("models/registry/v2"))
    if args.action == "train":
        if not args.dataset_id:
            raise ValueError("Provide either --dataset-id (synthetic) or --task (STL corpus).")
        store = DatasetStore(args.store_dir or settings.resolve_path("data/processed/analytics"))
        dataset = store.load_dataset(args.dataset_id)
        syn_card, report = ModelTrainer(
            random_seed=args.seed,
            test_fraction=args.test_fraction,
            validation_fraction=args.validation_fraction,
        ).train(dataset, dataset_id=args.dataset_id)
        path = registry.save(syn_card)
        return {
            "model": {
                "model_id": syn_card.model_id,
                "model_version": syn_card.model_version,
                "lifecycle_stage": syn_card.lifecycle_stage,
                "model_kind": syn_card.model_kind,
                "source_label": syn_card.source_label.value,
                "training_dataset_id": syn_card.training_dataset_id,
                "feature_names": list(syn_card.feature_names),
                "selection_training_series_ids": list(syn_card.selection_training_series_ids),
                "validation_series_ids": list(syn_card.validation_series_ids),
                "training_series_ids": list(syn_card.training_series_ids),
                "evaluation_series_ids": list(syn_card.evaluation_series_ids),
                "model_data_cutoff": syn_card.model_data_cutoff.isoformat(),
                "evaluation": syn_card.evaluation.model_dump(mode="json"),
                "validation_evaluation": (
                    syn_card.validation_evaluation.model_dump(mode="json")
                    if syn_card.validation_evaluation is not None
                    else None
                ),
                "artifact_sha256": syn_card.artifact_sha256,
                "limitations": list(syn_card.limitations),
            },
            "training_report": report.model_dump(mode="json"),
            "registry_path": str(path),
        }

    # Predict routing: Standardized / Input File / STL corpus / JSON snapshot
    if args.input_file is not None or args.standardized or args.task is not None:
        payload: dict[str, Any] | None = None
        if args.input_file is not None:
            raw_p = json.loads(args.input_file.read_text(encoding="utf-8"))
            if not isinstance(raw_p, dict):
                raise ValueError("--input file must contain a JSON object of feature values.")
            payload = raw_p
        return predict_standardized(
            settings,
            model_id=args.model_id,
            task=args.task,
            target_id=args.target_id,
            feature_payload=payload,
            require_approved=bool(args.require_approved),
            registry_dir=args.registry_dir,
            datasets_dir=args.datasets_dir,
        ).model_dump(mode="json")

    use_stl = args.source == "stl" or (
        args.source == "auto" and args.dataset_id is None and args.target_id is not None
    )
    if use_stl:
        if not args.model_id:
            raise ValueError("--model-id is required.")
        if not args.target_id:
            raise ValueError("--target-id is required for STL corpus predictions.")
        svc = CorpusMLService(settings, registry_dir=args.registry_dir)
        return svc.predict_from_store(model_id=args.model_id, target_id=args.target_id)

    if not args.model_id or not args.dataset_id or not args.series_id:
        raise ValueError(
            "--model-id, --dataset-id, and --series-id are required for JSON snapshot predictions."
        )
    store = DatasetStore(args.store_dir or settings.resolve_path("data/processed/analytics"))
    dataset = store.load_dataset(args.dataset_id)
    syn_card = registry.load(args.model_id)
    prediction = predict_matchup(
        syn_card,
        dataset,
        inference_dataset_id=args.dataset_id,
        series_id=args.series_id,
    )
    return prediction.model_dump(mode="json")


def _evaluation_note(model_version: str) -> str:
    if model_version == "3":
        return (
            "Candidate metrics are validation-period results; evaluation is the later "
            "final-test result. No test data was reloaded."
        )
    return (
        "Legacy model: evaluation and candidate metrics use the same selection holdout; "
        "there is no independent final test. No test data was reloaded."
    )


def _dataset_readiness(store: DatasetStore) -> dict[str, Any]:
    """Report local model-data sufficiency without implying source completeness."""
    datasets: list[dict[str, Any]] = []
    try:
        inventory = store.list_datasets()
        candidate_ids = [str(item["dataset_id"]) for item in inventory]
    except (StratXError, ValueError):
        ds_root = store.root / "datasets"
        candidate_ids = (
            [d.name for d in sorted(ds_root.iterdir()) if d.is_dir()] if ds_root.is_dir() else []
        )
    for dataset_id in candidate_ids:
        try:
            dataset = store.load_dataset(dataset_id)
        except (StratXError, ValueError) as exc:
            datasets.append(
                {
                    "dataset_id": dataset_id,
                    "source_label": "UNKNOWN",
                    "status": "INVALID_OR_LEGACY_DATASET",
                    "blockers": [str(exc)],
                    "model_lifecycle": "BLOCKED",
                }
            )
            continue
        examples = build_matchup_examples(dataset)
        labels = [row.team_a_won for row in examples if row.team_a_won in (0, 1)]
        blockers: list[str] = []
        if dataset.source_label.value == "GRID_VERIFIED":
            blockers.append("GRID model training/evaluation is disabled pending verified rights.")
        if len(examples) < 8:
            blockers.append("At least eight completed, timestamped series are required.")
        if len(set(labels)) < 2:
            blockers.append("The local dataset does not contain both outcome classes.")
        if not blockers:
            try:
                _chronological_partitions(
                    examples,
                    validation_fraction=0.2,
                    test_fraction=0.2,
                )
            except (StratXError, ValueError) as exc:
                blockers.append(str(exc))
        datasets.append(
            {
                "dataset_id": dataset_id,
                "source_label": dataset.source_label.value,
                "series_count": len(dataset.series),
                "game_count": len(dataset.matches),
                "round_count": len(dataset.rounds),
                "team_count": len(dataset.teams),
                "player_count": len(dataset.players),
                "map_count": len(dataset.maps),
                "eligible_matchup_count": len(examples),
                "eligible_series_fraction": (
                    len(examples) / len(dataset.series) if dataset.series else None
                ),
                "target_date_coverage": {
                    "first_series_start": min(row.target_cutoff for row in examples).isoformat()
                    if examples
                    else None,
                    "last_series_start": max(row.target_cutoff for row in examples).isoformat()
                    if examples
                    else None,
                },
                "outcome_class_counts": {
                    "team_a_won": labels.count(1),
                    "team_a_lost": labels.count(0),
                },
                "feature_missing_counts": {
                    feature: sum(row.feature_values.get(feature) is None for row in examples)
                    for feature in (examples[0].feature_values if examples else ())
                },
                "status": "READY_FOR_OFFLINE_EXPERIMENT" if not blockers else "BLOCKED",
                "blockers": blockers,
                "model_lifecycle": "EXPERIMENTAL_ONLY",
                "limitation": (
                    "Readiness describes this stored dataset only; it does not establish GRID "
                    "coverage, permissions, source validity, or predictive performance."
                ),
            }
        )
    match_readiness = (
        "BLOCKED_NO_LOCAL_DATASET"
        if not datasets
        else "EXPERIMENTAL_ONLY"
        if any(item["status"] == "READY_FOR_OFFLINE_EXPERIMENT" for item in datasets)
        else "BLOCKED"
    )
    return {
        "status": "NO_LOCAL_DATASETS" if not datasets else "ASSESSED",
        "dataset_count": len(datasets),
        "datasets": datasets,
        "task_readiness": {
            "match_outcome": match_readiness,
            "round_outcome": "REQUIRES_VERIFIED_PRE_ROUND_FEATURE_AND_LABEL_CONTRACT",
            "site_or_plant_site": "REQUIRES_VERIFIED_SITE_LABELS_AND_COVERAGE",
            "strategy_classification": "REQUIRES_VERIFIED_STRATEGY_LABELS",
            "player_or_team_clustering": "REQUIRES_VALIDATED_BEHAVIOURAL_FEATURES_AND_COVERAGE",
            "utility_patterns": "REQUIRES_VERIFIED_ABILITY_EVENT_MAPPINGS_AND_PERMISSIONS",
            "operator_tendencies": "REQUIRES_VERIFIED_WEAPON_STATE_AND_ENGAGEMENT_DATA",
            "tactical_anomaly_detection": "REQUIRES_VALIDATED_BASELINES_AND_SUFFICIENT_HISTORY",
        },
        "message": (
            "No locally stored datasets were found. Generate an explicitly SYNTHETIC dataset "
            "or load a permitted, validated local fixture before offline experiments."
            if not datasets
            else "Local readiness only; synthetic or fixture results do not establish "
            "real-world validity."
        ),
    }


def _print(result: dict[str, Any], json_output: bool) -> None:
    if json_output:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
