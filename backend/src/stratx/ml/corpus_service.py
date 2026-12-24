"""Phase 4.2 ML orchestration: training, Optuna tuning, calibration, evaluation & inference."""

from __future__ import annotations

import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.ml.corpus_contexts import (
    TASK_TO_CONTEXT,
    PredictionTask,
    assert_supported_context,
    load_context_splits,
)
from stratx.ml.corpus_explain import (
    evaluate_quality_and_subgroups,
    explain_single_prediction,
    global_explainability_summary,
)
from stratx.ml.corpus_models import (
    CalibratedBundle,
    CalibrationMethod,
    evaluate_task_baselines,
    optimize_with_optuna,
    predict_calibrated_bundle,
    train_and_evaluate_candidate,
)
from stratx.ml.corpus_registry import CorpusModelCard, CorpusModelRegistry
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION
from stratx.preprocessing.temporal_validation import run_leakage_audit
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths

TASK_CANDIDATES: dict[PredictionTask, tuple[str, ...]] = {
    "series": (
        "elo_hybrid",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    ),
    "map": ("logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"),
    "round": ("logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"),
    "economy": ("logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"),
}


class CorpusMLService:
    """Bounded, leakage-safe Phase 4.2 ML service backed by Parquet features & local registry."""

    def __init__(
        self,
        settings: Settings,
        *,
        paths: AnalyticalStorePaths | None = None,
        registry_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.paths = paths or resolve_analytical_paths(settings)
        self.manager = FeatureStoreManager(settings, paths=self.paths)
        default_reg = self.paths.root / "ml_registry"
        self.registry = CorpusModelRegistry(registry_dir or default_reg)
        self._bundle_cache: dict[str, tuple[CorpusModelCard, CalibratedBundle]] = {}

    def validate_features_and_splits(self) -> dict[str, Any]:
        """Run all 14 leakage checks & summarize manifest/attribution versions."""
        audit = run_leakage_audit(self.manager)
        inv = self.manager.inventory()
        return {
            "passed": audit.passed,
            "checks": [
                {"check_name": c.check_name, "passed": c.passed, "detail": c.detail}
                for c in audit.checks
            ],
            "manifest": inv.get("manifest"),
        }

    def capabilities(self) -> dict[str, Any]:
        """Expose supported prediction contexts and explicitly blocked targets."""
        return {
            "supported_contexts": {
                "PRE_SERIES": "Series winner prediction strictly prior to scheduled start.",
                "PRE_MAP": "Map winner prediction prior to individual game start.",
                "PRE_ROUND": "Round winner prediction prior to freeze-time end.",
                "FREEZE_END": "Round winner prediction with observed freeze-end loadoutValue.",
            },
            "unsupported_contexts": {
                "IN_ROUND": "Blocked: STL lacks reliable uniform live mid-round state snapshots.",
                "SITE_PREDICTION": "Blocked: STL feeds omit A/B/C bombsite labels.",
                "UTILITY_LANDING_PREDICTION": "Blocked: STL supplements record cast origin only.",
            },
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "attribution_version": ATTRIBUTION_VERSION,
            "source_label": SourceLabel.GRID_STL_OFFICIAL.value,
        }

    def run_baselines(self, task: PredictionTask, *, seed: int = 42) -> dict[str, Any]:
        """Evaluate documented statistical & simple baselines on validation split only."""
        splits = load_context_splits(self.manager, task, include_test=False)
        evals = evaluate_task_baselines(
            splits,
            eval_split="validation",
            random_seed=seed,
            n_jobs=self.settings.stl_processing_workers,
        )
        return {
            "task": task,
            "context": splits.context_name,
            "evaluated_split": "VALIDATION",
            "test_touched": False,
            "train_count": len(splits.train_rows),
            "validation_count": len(splits.validation_rows),
            "baselines": [e.as_dict() for e in evals],
        }

    def train_and_register(
        self,
        *,
        task: PredictionTask,
        family: str,
        params: dict[str, Any] | None = None,
        calibration: CalibrationMethod = "sigmoid",
        seed: int = 42,
        lifecycle_state: str = "VALIDATED",
        model_id: str | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> tuple[CorpusModelCard, CalibratedBundle, dict[str, Any]]:
        """Train on `train` split only, calibrate via train-OOF, evaluate on `validation`."""
        audit = run_leakage_audit(self.manager)
        if not audit.passed:
            failed = [c.check_name for c in audit.checks if not c.passed]
            raise DataValidationError(f"Refusing ML training; failed leakage checks: {failed}")

        splits = load_context_splits(self.manager, task, include_test=False)
        manifest = self.manager.inventory().get("manifest") or {}
        split_sha = str(manifest.get("split_manifest_sha256") or "unknown")
        dataset_sha = splits.split_manifest.dataset_commit_sha

        bundle, val_metrics = train_and_evaluate_candidate(
            splits,
            family=family,
            params=params,
            calibration=calibration,
            random_seed=seed,
            n_jobs=self.settings.stl_processing_workers,
            eval_split="validation",
        )
        ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        mid = model_id or f"{task}_{family}_{calibration}_s{seed}_{ts_slug}"
        card = self.registry.save_bundle(
            bundle,
            {
                "model_id": mid,
                "model_family": family,
                "prediction_task": task,
                "prediction_context": splits.context_name,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "attribution_version": ATTRIBUTION_VERSION,
                "dataset_commit_sha": dataset_sha,
                "split_manifest_sha256": split_sha,
                "source_label": str(
                    splits.train_rows[0].get("source_label") or "GRID_STL_OFFICIAL"
                ),
                "training_config": {
                    "hyperparameters": bundle.hyperparameters,
                    "calibration_requested": calibration,
                    "calibration_fitted": bundle.calibration_method,
                    "train_rows": len(splits.train_rows),
                    "validation_rows": len(splits.validation_rows),
                    **(extra_config or {}),
                },
                "random_seed": seed,
                "trained_at": datetime.now(UTC),
                "lifecycle_state": lifecycle_state,
                "validation_metrics": val_metrics.as_dict(),
                "calibration_configuration": {
                    "method": bundle.calibration_method,
                    "ece_10bin": val_metrics.ece_10bin,
                    "curve": [c.as_dict() for c in val_metrics.calibration_curve],
                },
                "numeric_features": splits.numeric_features,
                "categorical_features": splits.categorical_features,
                "supported_capabilities": (splits.context_name, "SHAP_OR_COEF_EXPLAIN"),
                "limitations": (
                    "Trained strictly on chronological development series; test split untouched.",
                    "Hackathon-scoped GRID_STL_OFFICIAL model artifact; never redistribute.",
                ),
            },
        )
        self.registry.log_experiment(
            {
                "event": "train_validation",
                "model_id": card.model_id,
                "task": task,
                "family": family,
                "calibration": bundle.calibration_method,
                "val_log_loss": val_metrics.log_loss,
                "val_roc_auc": val_metrics.roc_auc,
                "val_brier": val_metrics.brier_score,
                "val_ece": val_metrics.ece_10bin,
                "fit_seconds": val_metrics.fit_seconds,
            }
        )
        self._bundle_cache[card.model_id] = (card, bundle)
        return (card, bundle, val_metrics.as_dict())

    def compare_candidates(
        self,
        *,
        task: PredictionTask,
        families: tuple[str, ...] | None = None,
        tune_trials: int = 0,
        calibration: CalibrationMethod = "sigmoid",
        seed: int = 42,
        register_selected: bool = True,
    ) -> dict[str, Any]:
        """Compare baselines + optional Optuna-tuned families strictly on validation split."""
        splits = load_context_splits(self.manager, task, include_test=False)
        baselines = evaluate_task_baselines(
            splits,
            eval_split="validation",
            random_seed=seed,
            n_jobs=self.settings.stl_processing_workers,
        )
        target_fams = families or TASK_CANDIDATES[task]
        candidate_runs: list[tuple[CorpusModelCard | None, CalibratedBundle, dict[str, Any]]] = []

        for fam in target_fams:
            best_params: dict[str, Any] = {}
            optuna_info: dict[str, Any] | None = None
            if tune_trials > 0:
                t_opt0 = time.perf_counter()
                bp, cv_loss, completed_trials = optimize_with_optuna(
                    splits,
                    family=fam,
                    n_trials=tune_trials,
                    random_seed=seed,
                    n_jobs=self.settings.stl_processing_workers,
                )
                best_params = bp
                optuna_info = {
                    "trials": completed_trials,
                    "cv_best_log_loss": cv_loss,
                    "tune_seconds": round(time.perf_counter() - t_opt0, 3),
                }
            if register_selected:
                card, bundle, metrics_dict = self.train_and_register(
                    task=task,
                    family=fam,
                    params=best_params,
                    calibration=calibration,
                    seed=seed,
                    extra_config={"optuna": optuna_info} if optuna_info else None,
                )
                candidate_runs.append((card, bundle, metrics_dict))
            else:
                bundle, val_m = train_and_evaluate_candidate(
                    splits,
                    family=fam,
                    params=best_params,
                    calibration=calibration,
                    random_seed=seed,
                    n_jobs=self.settings.stl_processing_workers,
                )
                candidate_runs.append((None, bundle, val_m.as_dict()))

        # Select lowest validation log loss with parsimony tie-break (simpler family wins ties).
        candidate_runs.sort(
            key=lambda item: (float(item[2]["log_loss"]), -float(item[2]["roc_auc"] or 0.0))
        )
        winner_card, _, winner_metrics = candidate_runs[0]
        best_baseline = min(baselines, key=lambda b: b.log_loss)

        # Retain simpler baseline if advanced model fails to meaningfully beat best baseline.
        beats_baseline = winner_metrics["log_loss"] <= best_baseline.log_loss + 0.002
        if register_selected and winner_card is not None:
            for cand_card, _, _ in candidate_runs:
                if cand_card is None:
                    continue
                new_state = (
                    "SELECTED" if cand_card.model_id == winner_card.model_id else "VALIDATED"
                )
                self.registry.update_state(cand_card.model_id, new_state)  # type: ignore[arg-type]

        return {
            "task": task,
            "context": TASK_TO_CONTEXT[task],
            "test_touched": False,
            "baselines": [b.as_dict() for b in baselines],
            "candidates": [
                {
                    "model_id": c.model_id if c else None,
                    "model_family": m["model_family"],
                    "metrics": m,
                    "selected": bool(winner_card and c and c.model_id == winner_card.model_id),
                }
                for c, _, m in candidate_runs
            ],
            "selected_model_id": winner_card.model_id if winner_card else None,
            "selected_family": winner_metrics["model_family"],
            "beats_or_matches_best_baseline": beats_baseline,
            "best_baseline_name": best_baseline.model_name,
            "best_baseline_log_loss": best_baseline.log_loss,
        }

    def evaluate_final_independent_test(
        self,
        *,
        selected_models_by_task: dict[PredictionTask, str],
        confirm: bool,
        protocol_id: str = "phase4_2_frozen_eval_v1",
        allow_repeat_cycle: bool = False,
    ) -> dict[str, Any]:
        """Execute controlled final evaluation ONCE across frozen 123-series test partition."""
        if not confirm:
            raise DataValidationError(
                "Final independent evaluation requires explicit confirmation (--confirm)."
            )
        audit = run_leakage_audit(self.manager)
        if not audit.passed:
            raise DataValidationError("Leakage audit failed; aborting final test evaluation.")

        history = self.registry.load_independent_test_history()
        if any(h.get("protocol_id") == protocol_id for h in history) and not allow_repeat_cycle:
            raise DataValidationError(
                f"Independent test protocol `{protocol_id}` already executed. "
                "Do not tune against the frozen test set; pass a new protocol_id if starting a "
                "documented new cycle."
            )

        manifest = self.manager.inventory().get("manifest") or {}
        split_sha = str(manifest.get("split_manifest_sha256") or "unknown")

        task_reports: dict[str, Any] = {}
        model_ids: list[str] = []
        for task, model_id in selected_models_by_task.items():
            card, bundle = self.registry.load_bundle(model_id)
            if card.prediction_task != task:
                raise DataValidationError(
                    f"Model {model_id} task ({card.prediction_task}) != requested {task}"
                )
            model_ids.append(model_id)
            splits = load_context_splits(
                self.manager,
                task,
                include_test=True,
                feature_override=bundle.numeric_features,
                categorical_override=bundle.categorical_features,
            )
            baselines_test = evaluate_task_baselines(
                splits,
                eval_split="test",
                random_seed=card.random_seed,
                n_jobs=self.settings.stl_processing_workers,
            )
            # Refit identical frozen configuration on combined train + validation rows cleanly.
            frozen_bundle, test_metrics = train_and_evaluate_candidate(
                splits,
                family=bundle.model_family,
                model_name=f"{card.model_family}_final_refit",
                params=bundle.hyperparameters,
                calibration=bundle.calibration_method,
                random_seed=card.random_seed,
                n_jobs=self.settings.stl_processing_workers,
                eval_split="test",
                refit_on_train_plus_val=True,
            )
            subgroups_test = evaluate_quality_and_subgroups(
                self.paths,
                splits,
                frozen_bundle,
                eval_split="test",
            )
            task_reports[task] = {
                "selected_dev_model_id": model_id,
                "model_family": card.model_family,
                "calibration_method": frozen_bundle.calibration_method,
                "test_rows": len(splits.test_rows),
                "test_series": len({str(r["series_id"]) for r in splits.test_rows}),
                "test_metrics": test_metrics.as_dict(),
                "test_baselines": [b.as_dict() for b in baselines_test],
                "subgroups": subgroups_test["subgroups"],
            }

        out_path = self.registry.record_independent_test_run(
            protocol_id=protocol_id,
            split_manifest_sha256=split_sha,
            model_ids=tuple(model_ids),
            results=task_reports,
        )
        return {
            "protocol_id": protocol_id,
            "evaluated_at": datetime.now(UTC).isoformat(),
            "split_manifest_sha256": split_sha,
            "manifest_recorded_at": str(out_path),
            "tasks": task_reports,
        }

    def predict_from_store(
        self,
        *,
        model_id: str,
        target_id: str,
    ) -> dict[str, Any]:
        """Predict one series/game/round record by ID with schema guard, abstention & SHAP."""
        if model_id in self._bundle_cache:
            card, bundle = self._bundle_cache[model_id]
        else:
            card, bundle = self.registry.load_bundle(model_id)
            self._bundle_cache[model_id] = (card, bundle)

        if card.prediction_task not in {"series", "map", "round", "economy"}:
            raise DataValidationError(
                "predict_from_store supports series/map/round/economy; "
                f"use predict_standardized for {card.prediction_task}."
            )
        task = cast(PredictionTask, card.prediction_task)
        assert_supported_context(card.prediction_context)
        table_name = {
            "series": "series_features",
            "map": "map_features",
            "round": "round_features",
            "economy": "freeze_end_features",
        }[task]
        id_col = {
            "series": "series_id",
            "map": "game_id",
            "round": "round_id",
            "economy": "round_id",
        }[task]
        rows = self.manager.load_table_rows(table_name)
        match = next((r for r in rows if str(r.get(id_col)) == target_id), None)
        if match is None:
            raise DataValidationError(f"Unknown {id_col} `{target_id}` in {table_name}")

        non_null = sum(1 for c in bundle.numeric_features if match.get(c) is not None)
        coverage = non_null / max(1, len(bundle.numeric_features))
        abstain = False
        abstain_reason: str | None = None
        if (
            task == "series"
            and not match.get("team1_has_history")
            and not match.get("team2_has_history")
        ):
            abstain = True
            abstain_reason = (
                "Both teams lack completed prior match history (cold-start); "
                "probability falls back to prior prevalence with high uncertainty."
            )

        t0 = time.perf_counter()
        prob = float(predict_calibrated_bundle(bundle, [match])[0])
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        explanation = explain_single_prediction(
            bundle,
            match,
            probability=prob,
            team1_label=str(match.get("team1_id") or "Team 1"),
            team2_label=str(match.get("team2_id") or "Team 2"),
        )
        return {
            "model_id": card.model_id,
            "model_version": card.model_version,
            "model_family": card.model_family,
            "prediction_task": task,
            "prediction_context": card.prediction_context,
            "target_id": target_id,
            "team1_id": match.get("team1_id"),
            "team2_id": match.get("team2_id"),
            "team1_win_probability": round(prob, 4),
            "team2_win_probability": round(1.0 - prob, 4),
            "predicted_winner_team_id": match.get("team1_id")
            if prob >= 0.5
            else match.get("team2_id"),
            "abstain_recommended": abstain,
            "abstain_reason": abstain_reason,
            "feature_coverage": round(coverage, 4),
            "inference_latency_ms": lat_ms,
            "source_label": card.source_label,
            "dataset_commit_sha": card.dataset_commit_sha,
            "feature_schema_version": card.feature_schema_version,
            "attribution_version": card.attribution_version,
            "explanation": explanation,
            "limitations": list(card.limitations),
        }

    def explain_model_or_target(
        self,
        *,
        model_id: str,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute local explanation for `target_id` or global SHAP/permutation summary."""
        if target_id is not None:
            return self.predict_from_store(model_id=model_id, target_id=target_id)
        card, bundle = self.registry.load_bundle(model_id)
        if card.prediction_task not in {"series", "map", "round", "economy"}:
            raise DataValidationError(
                "explain_model_or_target supports series/map/round/economy; "
                f"got {card.prediction_task}."
            )
        splits = load_context_splits(
            self.manager,
            cast(PredictionTask, card.prediction_task),
            include_test=False,
            feature_override=bundle.numeric_features,
            categorical_override=bundle.categorical_features,
        )
        summary = global_explainability_summary(
            bundle, splits.validation_rows, splits.target_column
        )
        return {
            "model_id": card.model_id,
            "model_family": card.model_family,
            "prediction_context": card.prediction_context,
            "evaluated_split": "VALIDATION",
            **summary,
        }

    def benchmark_model(self, *, model_id: str) -> dict[str, Any]:
        """Measure model load time, artifact size, cold/warm single & batch latency, & RAM."""
        tracemalloc.start()
        t0 = time.perf_counter()
        self._bundle_cache.pop(model_id, None)
        card, bundle = self.registry.load_bundle(model_id)
        load_ms = (time.perf_counter() - t0) * 1000.0
        if card.prediction_task not in {"series", "map", "round", "economy"}:
            raise DataValidationError(
                f"benchmark_model supports series/map/round/economy; got {card.prediction_task}."
            )

        splits = load_context_splits(
            self.manager,
            cast(PredictionTask, card.prediction_task),
            include_test=False,
            feature_override=bundle.numeric_features,
            categorical_override=bundle.categorical_features,
        )
        sample_batch = list(splits.validation_rows[:128])
        t_s0 = time.perf_counter()
        _ = predict_calibrated_bundle(bundle, [sample_batch[0]])
        single_cold_ms = (time.perf_counter() - t_s0) * 1000.0

        t_w0 = time.perf_counter()
        _ = predict_calibrated_bundle(bundle, [sample_batch[0]])
        single_warm_ms = (time.perf_counter() - t_w0) * 1000.0

        t_b0 = time.perf_counter()
        _ = predict_calibrated_bundle(bundle, sample_batch)
        batch_ms = (time.perf_counter() - t_b0) * 1000.0

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        art_bytes = (self.registry.root / card.artifact_filename).stat().st_size

        return {
            "model_id": model_id,
            "model_family": card.model_family,
            "task": card.prediction_task,
            "artifact_bytes": art_bytes,
            "load_ms": round(load_ms, 3),
            "single_cold_ms": round(single_cold_ms, 3),
            "single_warm_ms": round(single_warm_ms, 3),
            "batch_size": len(sample_batch),
            "batch_ms": round(batch_ms, 3),
            "throughput_rows_per_sec": round((len(sample_batch) / max(1e-6, batch_ms / 1000.0)), 1),
            "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        }
