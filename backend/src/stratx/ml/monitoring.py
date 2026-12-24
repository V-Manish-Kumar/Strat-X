"""Task 29: Offline data drift, categorical shift, and model health monitoring."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.ml.config import DEFAULT_ML_CONFIG
from stratx.ml.contracts import DriftReport, FeatureDriftMetric
from stratx.ml.corpus_contexts import PredictionTask, load_context_splits
from stratx.ml.corpus_models import evaluate_probabilities, predict_calibrated_bundle
from stratx.ml.corpus_registry import CorpusModelRegistry
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths


def compute_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, *, n_bins: int = 10) -> float | None:
    """Compute Population Stability Index across reference quantile edges."""
    if len(ref_vals) < 20 or len(cur_vals) < 20:
        return None
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)
    ref_pct = np.maximum(1e-4, ref_counts / max(1, len(ref_vals)))
    cur_pct = np.maximum(1e-4, cur_counts / max(1, len(cur_vals)))
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def evaluate_model_drift_and_health(
    settings: Settings,
    *,
    model_id: str,
    paths: AnalyticalStorePaths | None = None,
    registry_dir: Path | None = None,
    evaluation_partition: str = "validation",
    psi_warn: float = DEFAULT_ML_CONFIG.psi_warn_threshold,
    psi_critical: float = DEFAULT_ML_CONFIG.psi_critical_threshold,
) -> DriftReport:
    """Assess feature, categorical, prediction, and performance shifts without auto-retraining."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    registry = CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
    manager = FeatureStoreManager(settings, paths=resolved_paths)
    card, bundle = registry.load_bundle(model_id)

    if card.prediction_task not in {"series", "map", "round", "economy"}:
        raise DataValidationError(
            f"Drift monitoring supports series/map/round/economy; got {card.prediction_task}."
        )
    task: PredictionTask = card.prediction_task  # type: ignore[assignment]
    # Keep frozen test untouched unless explicitly requested; default uses validation
    include_test = evaluation_partition == "test"
    splits = load_context_splits(
        manager,
        task,
        include_test=include_test,
        feature_override=bundle.numeric_features,
        categorical_override=bundle.categorical_features,
    )
    ref_rows = list(splits.train_rows)
    cur_rows = list(splits.test_rows if include_test else splits.validation_rows)
    if not ref_rows or not cur_rows:
        raise DataValidationError("Empty reference or evaluation partition for drift assessment.")

    feature_drifts: list[FeatureDriftMetric] = []
    warn_cnt = 0
    crit_cnt = 0
    for col in bundle.numeric_features[:30]:
        ref_arr = np.array([float(r[col]) for r in ref_rows if r.get(col) is not None], dtype=float)
        cur_arr = np.array([float(r[col]) for r in cur_rows if r.get(col) is not None], dtype=float)
        ref_nn = len(ref_arr) / len(ref_rows)
        cur_nn = len(cur_arr) / len(cur_rows)
        miss_delta = round(abs(cur_nn - ref_nn), 4)
        psi_val = compute_psi(ref_arr, cur_arr)
        ks_stat: float | None = None
        ks_p: float | None = None
        if len(ref_arr) >= 15 and len(cur_arr) >= 15:
            res = ks_2samp(ref_arr, cur_arr)
            ks_stat = round(float(res.statistic), 4)
            ks_p = round(float(res.pvalue), 6)

        level: Any = "OK"
        if psi_val is None and ks_stat is None:
            level = "INSUFFICIENT_SAMPLE"
        elif (psi_val is not None and psi_val >= psi_critical) or miss_delta >= 0.20:
            level = "CRITICAL"
            crit_cnt += 1
        elif (psi_val is not None and psi_val >= psi_warn) or miss_delta >= 0.10:
            level = "WARNING"
            warn_cnt += 1

        feature_drifts.append(
            FeatureDriftMetric(
                feature_name=col,
                reference_non_null_rate=round(ref_nn, 4),
                current_non_null_rate=round(cur_nn, 4),
                missingness_delta=miss_delta,
                psi=psi_val,
                ks_statistic=ks_stat,
                ks_pvalue=ks_p,
                drift_level=level,
            )
        )

    # Categorical unseen values & share shifts (map_id, buy_category, etc.)
    unseen_cats: dict[str, tuple[str, ...]] = {}
    cat_shifts: dict[str, dict[str, Any]] = {}
    for col in bundle.categorical_features:
        known = set(bundle.categories_map.get(col, ()))
        cur_vals = [str(r[col]) for r in cur_rows if r.get(col) is not None]
        ref_vals = [str(r[col]) for r in ref_rows if r.get(col) is not None]
        unseen = sorted({v for v in cur_vals if v not in known})
        if unseen:
            unseen_cats[col] = tuple(unseen)
        top_cur = {
            k: round(cur_vals.count(k) / max(1, len(cur_vals)), 4)
            for k in sorted(set(cur_vals))[:8]
        }
        top_ref = {
            k: round(ref_vals.count(k) / max(1, len(ref_vals)), 4)
            for k in sorted(set(ref_vals))[:8]
        }
        cat_shifts[col] = {"reference_shares": top_ref, "current_shares": top_cur}

    # Prediction distribution shift
    ref_probs = predict_calibrated_bundle(bundle, ref_rows)
    cur_probs = predict_calibrated_bundle(bundle, cur_rows)
    pred_psi = compute_psi(ref_probs, cur_probs)
    pred_shift = {
        "reference_mean_prob": round(float(np.mean(ref_probs)), 4),
        "current_mean_prob": round(float(np.mean(cur_probs)), 4),
        "prediction_psi": pred_psi,
    }

    # Performance comparison (separate from data drift!)
    has_labels = all(r.get(splits.target_column) is not None for r in cur_rows)
    perf_status: Any = "NOT_EVALUATED_NO_LABELS"
    perf_comp: dict[str, Any] = {}
    if has_labels:
        y_cur = np.array([int(r[splits.target_column]) for r in cur_rows], dtype=int)
        sids = [str(r["series_id"]) for r in cur_rows]
        cur_m = evaluate_probabilities(
            card.model_id,
            card.model_family,
            y_cur,
            cur_probs,
            sids,
            calibration_method=bundle.calibration_method,
        )
        val_ll = float((card.validation_metrics or {}).get("log_loss", cur_m.log_loss))
        ll_delta = round(cur_m.log_loss - val_ll, 4)
        perf_status = "DEGRADATION_DETECTED" if ll_delta > 0.05 else "WITHIN_TOLERANCE"
        perf_comp = {
            "baseline_val_log_loss": val_ll,
            "current_log_loss": cur_m.log_loss,
            "log_loss_delta": ll_delta,
            "current_accuracy": cur_m.accuracy,
            "current_roc_auc": cur_m.roc_auc,
            "current_ece_10bin": cur_m.ece_10bin,
        }

    if crit_cnt >= 3 or (pred_psi is not None and pred_psi >= psi_critical):
        drift_status: Any = "CRITICAL_DRIFT"
    elif warn_cnt >= 2 or crit_cnt >= 1 or bool(unseen_cats):
        drift_status = "DRIFT_WARNING"
    else:
        drift_status = "HEALTHY"

    recs: list[str] = []
    if drift_status != "HEALTHY":
        recs.append(
            f"Human review recommended: {crit_cnt} critical & {warn_cnt} warning feature shifts."
        )
    if unseen_cats:
        recs.append(
            f"Unseen categories encountered: {dict(unseen_cats)}; verify map/patch updates."
        )
    if perf_status == "DEGRADATION_DETECTED":
        recs.append(
            "Confirmed log-loss degradation exceeds +0.05; evaluate recalibration or retraining."
        )
    if not recs:
        recs.append("No critical drift or performance degradation observed; retain current model.")

    return DriftReport(
        model_id=model_id,
        prediction_task=card.prediction_task,
        reference_partition="TRAIN",
        evaluation_partition=evaluation_partition.upper(),
        reference_count=len(ref_rows),
        current_count=len(cur_rows),
        data_drift_status=drift_status,
        performance_degradation_status=perf_status,
        feature_drifts=tuple(feature_drifts),
        unseen_categorical_values=unseen_cats,
        categorical_shifts=cat_shifts,
        prediction_distribution_shift=pred_shift,
        performance_comparison=perf_comp,
        human_review_required=(drift_status != "HEALTHY" or perf_status == "DEGRADATION_DETECTED"),
        recommendations=tuple(recs),
        auto_retrain_triggered=False,
        generated_at=datetime.now(UTC),
    )
