"""Tasks 15-17 & 20-23: Utility pattern, Operator tendency, anomaly & walk-forward evaluation."""

from __future__ import annotations

import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyRegressor  # type: ignore[import-untyped]
from sklearn.ensemble import (  # type: ignore[import-untyped]
    HistGradientBoostingRegressor,
    IsolationForest,
)
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import (  # type: ignore[import-untyped]
    PoissonRegressor,
    Ridge,
)
from sklearn.metrics import (  # type: ignore[import-untyped]
    mean_absolute_error,
    mean_poisson_deviance,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.neighbors import LocalOutlierFactor  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.ml.corpus_contexts import (
    PredictionTask,
    encode_design_matrix,
    load_context_splits,
)
from stratx.ml.corpus_models import (
    CalibratedBundle,
    CalibrationMethod,
    apply_calibration,
    build_estimator,
    compute_ece_and_bins,
    evaluate_probabilities,
    fit_oof_calibrator,
    predict_calibrated_bundle,
)
from stratx.ml.corpus_registry import CorpusModelCard, CorpusModelRegistry
from stratx.ml.datasets import (
    build_ml_dataset,
    load_ml_dataset,
    walk_forward_series_splits,
)
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION
from stratx.preprocessing.temporal_validation import load_chronological_splits
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths

UTILITY_NUMERIC_FEATURES: tuple[str, ...] = (
    "round_number",
    "is_pistol",
    "is_overtime",
    "hist_utility_rounds",
    "hist_casts_per_round",
    "hist_early_cast_20s_rate",
    "hist_map_casts_per_round",
    "prev_round_cast_count",
    "prev_round_early_cast_20s",
)
UTILITY_CATEGORICAL_FEATURES: tuple[str, ...] = ("map_id", "side")

OPERATOR_PRE_ROUND_NUMERIC: tuple[str, ...] = (
    "round_number",
    "is_pistol",
    "is_overtime",
    "hist_op_rounds",
    "hist_op_possession_rate",
    "hist_op_kill_rate",
    "hist_map_op_possession_rate",
    "prev_round_op_possession",
    "prev_round_loadout_value",
)
OPERATOR_FREEZE_END_NUMERIC: tuple[str, ...] = (
    *OPERATOR_PRE_ROUND_NUMERIC,
    "team_loadout_value",
)
OPERATOR_CATEGORICAL_FEATURES: tuple[str, ...] = ("map_id", "side")


def _partition_dev_rows(
    rows: list[dict[str, Any]],
    *,
    paths: AnalyticalStorePaths,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Partition dataset rows strictly by split_manifest train & validation (test untouched)."""
    split_manifest = load_chronological_splits(paths.features_dir)
    if split_manifest is None:
        raise DataValidationError(
            "split_manifest.json is required; run `stratx features split` first."
        )
    train_ids = set(split_manifest.train_series_ids)
    val_ids = set(split_manifest.validation_series_ids)
    tr = [r for r in rows if str(r["series_id"]) in train_ids]
    va = [r for r in rows if str(r["series_id"]) in val_ids]
    if not tr or not va:
        raise DataValidationError("Empty train or validation partition for dataset.")
    return (tr, va, split_manifest.dataset_commit_sha)


def _train_specialized_binary(
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    target_col: str,
    task_name: str,
    context_name: str,
    baseline_col: str,
    baseline_label: str,
    families: tuple[str, ...],
    calibration: CalibrationMethod,
    seed: int,
    n_jobs: int,
    registry: CorpusModelRegistry | None,
    dataset_sha: str,
    split_sha: str,
    limitations: tuple[str, ...],
) -> dict[str, Any]:
    """Train & compare binary models strictly on train/val without touching frozen test."""
    y_tr = np.array([int(r[target_col]) for r in train_rows], dtype=int)
    y_va = np.array([int(r[target_col]) for r in val_rows], dtype=int)
    va_sids = [str(r["series_id"]) for r in val_rows]
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
        raise DataValidationError(
            f"Target `{target_col}` lacks both classes in train or validation split."
        )

    prior = float(np.mean(y_tr))
    probs_maj = np.full(len(y_va), prior, dtype=float)
    probs_hist = np.array(
        [
            prior
            if r.get(baseline_col) is None
            else float(np.clip(float(r[baseline_col]), 0.01, 0.99))
            for r in val_rows
        ],
        dtype=float,
    )
    baselines = [
        evaluate_probabilities("majority_prior_baseline", "baseline", y_va, probs_maj, va_sids),
        evaluate_probabilities(baseline_label, "baseline", y_va, probs_hist, va_sids),
    ]

    x_tr, enc_names, cats_map = encode_design_matrix(
        train_rows,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    x_va, _, _ = encode_design_matrix(
        val_rows,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        categories_map=cats_map,
    )

    cand_results: list[tuple[CorpusModelCard | None, CalibratedBundle, dict[str, Any]]] = []
    for fam in families:
        t0 = time.perf_counter()
        est, hp = build_estimator(fam, random_seed=seed, n_jobs=n_jobs)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            est.fit(x_tr, y_tr)
        fit_secs = time.perf_counter() - t0
        cal_obj, eff_cal = fit_oof_calibrator(
            est, x_tr, y_tr, train_rows, method=calibration, seed=seed
        )
        t_inf0 = time.perf_counter()
        raw_va = np.clip(np.asarray(est.predict_proba(x_va), dtype=float)[:, 1], 1e-6, 1.0 - 1e-6)
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(x_va)) * 1000.0
        cal_va = apply_calibration(raw_va, cal_obj, eff_cal)
        ece, bins = compute_ece_and_bins(y_va, cal_va)

        bundle = CalibratedBundle(
            model_name=fam,
            model_family=fam,
            task=task_name,  # type: ignore[arg-type]
            estimator=est,
            calibrator=cal_obj,
            calibration_method=eff_cal,
            encoded_feature_names=enc_names,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            categories_map=cats_map,
            hyperparameters=hp,
            train_positive_rate=round(prior, 6),
        )
        metrics = evaluate_probabilities(
            fam,
            fam,
            y_va,
            cal_va,
            va_sids,
            calibration_method=eff_cal,
            fit_seconds=fit_secs,
            inference_ms_per_1k=inf_ms,
        )
        card: CorpusModelCard | None = None
        if registry is not None:
            ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
            mid = f"{task_name}_{fam}_{eff_cal}_s{seed}_{ts_slug}"
            card = registry.save_bundle(
                bundle,
                {
                    "model_id": mid,
                    "model_family": fam,
                    "prediction_task": task_name,
                    "prediction_context": context_name,
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "attribution_version": ATTRIBUTION_VERSION,
                    "dataset_commit_sha": dataset_sha,
                    "split_manifest_sha256": split_sha,
                    "source_label": str(train_rows[0].get("source_label") or "GRID_STL_OFFICIAL"),
                    "training_config": {
                        "hyperparameters": hp,
                        "calibration_fitted": eff_cal,
                        "train_rows": len(train_rows),
                        "validation_rows": len(val_rows),
                        "target_column": target_col,
                    },
                    "random_seed": seed,
                    "trained_at": datetime.now(UTC),
                    "lifecycle_state": "CANDIDATE",
                    "validation_metrics": metrics.as_dict(),
                    "calibration_configuration": {
                        "method": eff_cal,
                        "ece_10bin": ece,
                        "bins": list(bins),
                    },
                    "numeric_features": numeric_features,
                    "categorical_features": categorical_features,
                    "supported_capabilities": (context_name,),
                    "limitations": limitations,
                },
            )
            registry.log_experiment(
                {
                    "event": f"train_{task_name}",
                    "model_id": mid,
                    "task": task_name,
                    "family": fam,
                    "val_log_loss": metrics.log_loss,
                    "val_roc_auc": metrics.roc_auc,
                    "val_pr_auc": metrics.pr_auc,
                    "val_ece": metrics.ece_10bin,
                }
            )
        cand_results.append((card, bundle, metrics.as_dict()))

    cand_results.sort(key=lambda item: float(item[2]["log_loss"]))
    winner_card, _, winner_m = cand_results[0]
    best_base = min(baselines, key=lambda b: b.log_loss)
    beats_base = float(winner_m["log_loss"]) < best_base.log_loss
    if registry is not None and winner_card is not None:
        new_st = "VALIDATED" if beats_base else "CANDIDATE"
        registry.update_state(winner_card.model_id, new_st)  # type: ignore[arg-type]

    return {
        "task": task_name,
        "context": context_name,
        "target": target_col,
        "test_touched": False,
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "positive_rate_train": round(prior, 4),
        "positive_rate_val": round(float(np.mean(y_va)), 4),
        "baselines": [b.as_dict() for b in baselines],
        "candidates": [
            {
                "model_id": c.model_id if c else None,
                "model_family": m["model_family"],
                "metrics": m,
                "selected": bool(winner_card and c and c.model_id == winner_card.model_id),
            }
            for c, _, m in cand_results
        ],
        "selected_model_id": winner_card.model_id if winner_card else None,
        "selected_family": winner_m["model_family"],
        "beats_best_baseline": beats_base,
        "best_baseline_name": best_base.model_name,
        "best_baseline_log_loss": best_base.log_loss,
        "limitations": list(limitations),
    }


def train_utility_pattern_models(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
    registry_dir: Path | None = None,
    seed: int = 42,
    register_models: bool = True,
    rebuild_dataset: bool = True,
) -> dict[str, Any]:
    """Train & evaluate round-level utility early-activation classifier & cast-count regressors."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    if rebuild_dataset:
        manifest = build_ml_dataset(
            settings, task="utility-pattern", paths=resolved_paths, datasets_dir=datasets_dir
        )
    manifest, rows = load_ml_dataset(
        settings, task="utility-pattern", paths=resolved_paths, datasets_dir=datasets_dir
    )
    train_rows, val_rows, dataset_sha = _partition_dev_rows(rows, paths=resolved_paths)
    split_sha = manifest.dataset_checksum
    registry = (
        CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
        if register_models
        else None
    )

    # 1. Binary early-phase utility activation classifier (<20s)
    clf_res = _train_specialized_binary(
        train_rows=train_rows,
        val_rows=val_rows,
        numeric_features=UTILITY_NUMERIC_FEATURES,
        categorical_features=UTILITY_CATEGORICAL_FEATURES,
        target_col="target_early_cast_20s",
        task_name="utility_pattern",
        context_name="PRE_ROUND",
        baseline_col="hist_early_cast_20s_rate",
        baseline_label="historical_team_early_cast_baseline",
        families=("logistic_regression", "random_forest", "lightgbm"),
        calibration="sigmoid",
        seed=seed,
        n_jobs=settings.stl_processing_workers,
        registry=registry,
        dataset_sha=dataset_sha,
        split_sha=split_sha,
        limitations=(
            "Predicts binary <=20s activation probability only; landing coordinates unsupported.",
            "Non-activation rounds are not imputed as zero-second timestamps.",
            "Evaluated on chronological validation split; frozen test untouched.",
        ),
    )

    # 2. Expected cast count regression (DummyRegressor vs historical CPR vs Poisson/Ridge/HGBR)
    x_tr, _, cats_map = encode_design_matrix(
        train_rows,
        numeric_features=UTILITY_NUMERIC_FEATURES,
        categorical_features=UTILITY_CATEGORICAL_FEATURES,
    )
    x_va, _, _ = encode_design_matrix(
        val_rows,
        numeric_features=UTILITY_NUMERIC_FEATURES,
        categorical_features=UTILITY_CATEGORICAL_FEATURES,
        categories_map=cats_map,
    )
    y_tr_cnt = np.array([float(r["target_cast_count"]) for r in train_rows], dtype=float)
    y_va_cnt = np.array([float(r["target_cast_count"]) for r in val_rows], dtype=float)

    mean_tr = float(np.mean(y_tr_cnt))
    hist_preds = np.array(
        [
            mean_tr
            if r.get("hist_casts_per_round") is None
            else max(0.0, float(r["hist_casts_per_round"]))
            for r in val_rows
        ],
        dtype=float,
    )
    reg_evals: list[dict[str, Any]] = [
        _score_regression("historical_team_cpr_baseline", y_va_cnt, hist_preds)
    ]

    reg_candidates: list[tuple[str, Any]] = [
        ("mean_baseline", DummyRegressor(strategy="mean")),
        (
            "ridge_regressor",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=10.0)),
                ]
            ),
        ),
        (
            "poisson_regressor",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("sc", StandardScaler()),
                    ("reg", PoissonRegressor(alpha=1.0, max_iter=500)),
                ]
            ),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingRegressor(max_depth=4, max_iter=120, random_state=seed),
        ),
    ]
    for name, est in reg_candidates:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            est.fit(x_tr, y_tr_cnt)
        preds = np.clip(np.asarray(est.predict(x_va), dtype=float), 0.0, 50.0)
        ev = _score_regression(name, y_va_cnt, preds)
        ev["fit_seconds"] = round(time.perf_counter() - t0, 4)
        reg_evals.append(ev)

    return {
        "task": "utility_pattern",
        "dataset_version": manifest.dataset_version,
        "early_activation_classification": clf_res,
        "cast_count_regression": {
            "target": "target_cast_count",
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "models": reg_evals,
        },
        "limitations": [
            "Cast activation counts and early-phase (<20s) indicators only.",
            "Confirmed projectile landing coordinates remain unavailable (0 rows).",
        ],
    }


def _score_regression(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    non_neg_pred = np.maximum(1e-4, y_pred)
    try:
        p_dev = round(float(mean_poisson_deviance(y_true, non_neg_pred)), 4)
    except Exception:
        p_dev = None
    return {
        "model_name": name,
        "sample_count": len(y_true),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "medae": round(float(median_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "poisson_deviance": p_dev,
    }


def train_operator_tendency_models(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
    registry_dir: Path | None = None,
    seed: int = 42,
    register_models: bool = True,
    rebuild_dataset: bool = True,
) -> dict[str, Any]:
    """Train separated Operator POSSESSION (PRE_ROUND) & KILL (FREEZE_END) models."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    if rebuild_dataset:
        manifest = build_ml_dataset(
            settings, task="operator-tendency", paths=resolved_paths, datasets_dir=datasets_dir
        )
    manifest, rows = load_ml_dataset(
        settings, task="operator-tendency", paths=resolved_paths, datasets_dir=datasets_dir
    )
    train_rows, val_rows, dataset_sha = _partition_dev_rows(rows, paths=resolved_paths)
    split_sha = manifest.dataset_checksum
    registry = (
        CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
        if register_models
        else None
    )

    poss_res = _train_specialized_binary(
        train_rows=train_rows,
        val_rows=val_rows,
        numeric_features=OPERATOR_PRE_ROUND_NUMERIC,
        categorical_features=OPERATOR_CATEGORICAL_FEATURES,
        target_col="target_op_possession",
        task_name="operator_possession",
        context_name="PRE_ROUND",
        baseline_col="hist_op_possession_rate",
        baseline_label="historical_team_op_possession_baseline",
        families=("logistic_regression", "random_forest", "lightgbm"),
        calibration="sigmoid",
        seed=seed,
        n_jobs=settings.stl_processing_workers,
        registry=registry,
        dataset_sha=dataset_sha,
        split_sha=split_sha,
        limitations=(
            "Models freeze-time Operator POSSESSION only (never PURCHASE/EQUIP/FIRE).",
            "Evaluated strictly on validation split; frozen test untouched.",
        ),
    )

    kill_res = _train_specialized_binary(
        train_rows=train_rows,
        val_rows=val_rows,
        numeric_features=OPERATOR_FREEZE_END_NUMERIC,
        categorical_features=OPERATOR_CATEGORICAL_FEATURES,
        target_col="target_op_kill",
        task_name="operator_kill",
        context_name="FREEZE_END",
        baseline_col="hist_op_kill_rate",
        baseline_label="historical_team_op_kill_baseline",
        families=("logistic_regression", "random_forest", "lightgbm"),
        calibration="sigmoid",
        seed=seed,
        n_jobs=settings.stl_processing_workers,
        registry=registry,
        dataset_sha=dataset_sha,
        split_sha=split_sha,
        limitations=(
            "Models confirmed Operator KILL rounds only; 0 kill coordinates exist in STL.",
            "Unknown-weapon kills remain strictly excluded from Operator labels.",
        ),
    )

    return {
        "task": "operator_tendency",
        "dataset_version": manifest.dataset_version,
        "operator_possession_pre_round": poss_res,
        "operator_kill_freeze_end": kill_res,
    }


def run_enhanced_anomaly_detection(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
    contamination: float = 0.05,
    seed: int = 42,
    top_k: int = 12,
    rebuild_dataset: bool = True,
) -> dict[str, Any]:
    """Compare IsolationForest, LOF (novelty), and MAD/IQR baselines fitted on train only."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    if rebuild_dataset:
        manifest = build_ml_dataset(
            settings, task="tactical-anomaly", paths=resolved_paths, datasets_dir=datasets_dir
        )
    manifest, rows = load_ml_dataset(
        settings, task="tactical-anomaly", paths=resolved_paths, datasets_dir=datasets_dir
    )
    train_rows = [r for r in rows if r.get("partition") == "train"]
    val_rows = [r for r in rows if r.get("partition") == "validation"]
    if len(train_rows) < 20 or not val_rows:
        return {"status": "INSUFFICIENT_DATA", "anomalies": []}

    feat_cols = (
        "avg_loadout",
        "casts_per_round",
        "op_kills",
        "op_possessions",
        "round_win_rate",
        "mean_round_duration_s",
        "spike_detonation_rate",
    )
    x_tr = np.array([[float(r[c]) for c in feat_cols] for r in train_rows], dtype=float)
    x_va = np.array([[float(r[c]) for c in feat_cols] for r in val_rows], dtype=float)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)

    iso = IsolationForest(
        n_estimators=150, contamination=contamination, random_state=seed, n_jobs=1
    )
    iso.fit(x_tr_s)
    iso_scores = iso.decision_function(x_va_s)
    iso_preds = iso.predict(x_va_s)

    lof = LocalOutlierFactor(
        n_neighbors=min(20, len(train_rows) - 1), contamination=contamination, novelty=True
    )
    lof.fit(x_tr_s)
    lof_preds = lof.predict(x_va_s)

    medians = np.median(x_tr, axis=0)
    mads = np.maximum(1e-6, np.median(np.abs(x_tr - medians), axis=0))
    q25 = np.percentile(x_tr, 25, axis=0)
    q75 = np.percentile(x_tr, 75, axis=0)
    iqrs = np.maximum(1e-6, q75 - q25)

    flagged: list[dict[str, Any]] = []
    for idx in np.argsort(iso_scores):
        r = val_rows[idx]
        vals = x_va[idx]
        robust_z = (vals - medians) / (1.4826 * mads)
        iqr_flag = bool(np.any((vals < q25 - 2.0 * iqrs) | (vals > q75 + 2.0 * iqrs)))
        raw_feats: list[dict[str, Any]] = [
            {
                "feature": feat_cols[j],
                "observed": round(float(vals[j]), 3),
                "train_median": round(float(medians[j]), 3),
                "robust_z": round(float(robust_z[j]), 3),
            }
            for j in range(len(feat_cols))
        ]
        top_feats = sorted(
            raw_feats,
            key=lambda d: abs(float(d["robust_z"])),
            reverse=True,
        )[:3]
        if iso_preds[idx] == -1 or len(flagged) < top_k:
            flagged.append(
                {
                    "observation_id": r["observation_id"],
                    "series_id": r["series_id"],
                    "game_id": r["game_id"],
                    "map_id": r["map_id"],
                    "team_id": r["team_id"],
                    "team_name": r["team_name"],
                    "isolation_score": round(float(iso_scores[idx]), 4),
                    "is_isolation_outlier": bool(iso_preds[idx] == -1),
                    "is_lof_outlier": bool(lof_preds[idx] == -1),
                    "is_iqr_extreme": iqr_flag,
                    "top_feature_deviations": top_feats,
                    "evidence_reference": r["evidence_references"],
                }
            )
        if len(flagged) >= top_k:
            break

    iso_flags = iso_preds == -1
    lof_flags = lof_preds == -1
    agreement = float(np.mean(iso_flags == lof_flags))
    return {
        "status": "COMPLETED",
        "dataset_version": manifest.dataset_version,
        "reference_partition": "TRAIN_ONLY",
        "evaluated_partition": "VALIDATION",
        "train_team_games": len(train_rows),
        "validation_team_games": len(val_rows),
        "isolation_forest_flag_count": int(np.sum(iso_flags)),
        "isolation_forest_flag_rate": round(float(np.mean(iso_flags)), 4),
        "lof_flag_count": int(np.sum(lof_flags)),
        "detector_agreement_rate": round(agreement, 4),
        "historical_baseline_medians": {
            feat_cols[j]: round(float(medians[j]), 3) for j in range(len(feat_cols))
        },
        "anomalies": flagged,
        "limitations": [
            "Anomaly scores are NOT calibrated probabilities and supervised P/R is unavailable.",
            "Statistical deviations do not prove deliberate tactical changes or misconduct.",
        ],
    }


def run_walk_forward_backtest(
    settings: Settings,
    *,
    model_id: str,
    n_folds: int = 4,
    mode: str = "expanding",
    paths: AnalyticalStorePaths | None = None,
    registry_dir: Path | None = None,
) -> dict[str, Any]:
    """Run expanding/rolling walk-forward backtest & unseen-entity generalization on dev split."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    manager = FeatureStoreManager(settings, paths=resolved_paths)
    registry = CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
    card, bundle = registry.load_bundle(model_id)

    if card.prediction_task not in {"series", "map", "round", "economy"}:
        raise DataValidationError(
            "Walk-forward backtesting currently supports series/map/round/economy; "
            f"got {card.prediction_task}."
        )

    task: PredictionTask = card.prediction_task  # type: ignore[assignment]
    splits = load_context_splits(
        manager,
        task,
        include_test=False,  # Strictly never touch frozen test set during backtesting!
        feature_override=bundle.numeric_features,
        categorical_override=bundle.categorical_features,
    )
    dev_rows = list(splits.train_rows + splits.validation_rows)
    dev_rows.sort(key=lambda r: (r["target_starts_at"], str(r["series_id"])))

    folds = walk_forward_series_splits(dev_rows, n_folds=n_folds, mode=mode)
    fold_reports: list[dict[str, Any]] = []
    all_eval_rows: list[dict[str, Any]] = []
    all_eval_probs: list[float] = []
    seen_teams_per_row: list[bool] = []

    for tr_rows, ev_rows, meta in folds:
        x_tr, enc_names, cats_map = encode_design_matrix(
            tr_rows,
            numeric_features=bundle.numeric_features,
            categorical_features=bundle.categorical_features,
        )
        y_tr = np.array([int(r[splits.target_column]) for r in tr_rows], dtype=int)
        x_ev, _, _ = encode_design_matrix(
            ev_rows,
            numeric_features=bundle.numeric_features,
            categorical_features=bundle.categorical_features,
            categories_map=cats_map,
        )
        y_ev = np.array([int(r[splits.target_column]) for r in ev_rows], dtype=int)
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_ev)) < 2:
            continue

        est, _ = build_estimator(
            bundle.model_family,
            random_seed=card.random_seed,
            n_jobs=settings.stl_processing_workers,
            params=bundle.hyperparameters,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            est.fit(x_tr, y_tr)
        probs = np.clip(np.asarray(est.predict_proba(x_ev), dtype=float)[:, 1], 1e-6, 1.0 - 1e-6)
        ev_sids = [str(r["series_id"]) for r in ev_rows]
        m = evaluate_probabilities(
            f"{card.model_family}_fold_{meta['fold']}",
            bundle.model_family,
            y_ev,
            probs,
            ev_sids,
        )
        fold_reports.append({**meta, "metrics": m.as_dict()})

        tr_teams = {str(r["team1_id"]) for r in tr_rows if r.get("team1_id")} | {
            str(r["team2_id"]) for r in tr_rows if r.get("team2_id")
        }
        for r_item, p_val in zip(ev_rows, probs, strict=True):
            all_eval_rows.append(r_item)
            all_eval_probs.append(float(p_val))
            both_seen = (
                str(r_item.get("team1_id")) in tr_teams and str(r_item.get("team2_id")) in tr_teams
            )
            seen_teams_per_row.append(both_seen)

    if not fold_reports:
        raise DataValidationError("No valid walk-forward folds contained both target classes.")

    # Generalization slice: seen teams vs unseen team(s) + map/tournament slices
    generalization: dict[str, Any] = {}
    y_all = np.array([int(r[splits.target_column]) for r in all_eval_rows], dtype=int)
    p_all = np.array(all_eval_probs, dtype=float)
    s_all = [str(r["series_id"]) for r in all_eval_rows]
    seen_mask = np.array(seen_teams_per_row, dtype=bool)
    for label, mask in (
        ("both_teams_seen_in_train_fold", seen_mask),
        ("at_least_one_unseen_team", ~seen_mask),
    ):
        idx = np.where(mask)[0]
        if len(idx) >= 5 and len(np.unique(y_all[idx])) >= 2:
            gm = evaluate_probabilities(
                label, bundle.model_family, y_all[idx], p_all[idx], [s_all[i] for i in idx]
            )
            generalization[label] = {
                "rows": gm.sample_count,
                "series": gm.series_count,
                "accuracy": gm.accuracy,
                "roc_auc": gm.roc_auc,
                "log_loss": gm.log_loss,
            }
        else:
            generalization[label] = {"rows": int(len(idx)), "status": "INSUFFICIENT_SAMPLE"}

    # Check frozen bundle performance on validation split by map/tournament as well
    val_probs = predict_calibrated_bundle(bundle, list(splits.validation_rows))
    val_y = np.array([int(r[splits.target_column]) for r in splits.validation_rows], dtype=int)
    val_sids = [str(r["series_id"]) for r in splits.validation_rows]
    overall_val = evaluate_probabilities(
        card.model_id,
        card.model_family,
        val_y,
        val_probs,
        val_sids,
        calibration_method=bundle.calibration_method,
    )

    mean_fold_ll = round(float(np.mean([f["metrics"]["log_loss"] for f in fold_reports])), 4)
    mean_fold_acc = round(float(np.mean([f["metrics"]["accuracy"] for f in fold_reports])), 4)
    return {
        "model_id": model_id,
        "task": card.prediction_task,
        "model_family": card.model_family,
        "backtest_mode": mode,
        "frozen_test_touched": False,
        "dev_series_count": len({str(r["series_id"]) for r in dev_rows}),
        "folds": fold_reports,
        "mean_fold_log_loss": mean_fold_ll,
        "mean_fold_accuracy": mean_fold_acc,
        "team_generalization_slices": generalization,
        "current_validation_snapshot": {
            "accuracy": overall_val.accuracy,
            "roc_auc": overall_val.roc_auc,
            "log_loss": overall_val.log_loss,
            "ece_10bin": overall_val.ece_10bin,
        },
        "limitations": [
            "Walk-forward executed strictly within development series (train + validation).",
            "Frozen 123-series Phase 4.2 test partition remains untouched.",
        ],
    }
