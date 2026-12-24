"""Full-corpus ML model training, Optuna optimization, probability calibration, and evaluation."""

from __future__ import annotations

import logging
import math
import random
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone  # type: ignore[import-untyped]
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from stratx.core.exceptions import DataValidationError
from stratx.ml.corpus_contexts import (
    ContextDatasetSplits,
    PredictionTask,
    encode_design_matrix,
    expanding_window_series_folds,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("lightgbm").setLevel(logging.ERROR)

CalibrationMethod = Literal["uncalibrated", "sigmoid", "isotonic"]


@dataclass(frozen=True)
class CalibratedBundle:
    """Trained estimator + train-OOF probability calibrator + feature schema metadata."""

    model_name: str
    model_family: str
    task: PredictionTask
    estimator: Any
    calibrator: Any | None
    calibration_method: CalibrationMethod
    encoded_feature_names: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    categories_map: dict[str, tuple[str, ...]]
    hyperparameters: dict[str, Any]
    train_positive_rate: float


@dataclass(frozen=True)
class CalibrationMetricsSummary:
    """Calibration metrics and 10-bin reliability diagram statistics."""

    method: CalibrationMethod
    ece_10bin: float
    brier_score: float
    log_loss: float
    bins: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FullEvaluationMetrics:
    """Comprehensive binary probabilistic classification metrics with series-cluster CIs."""

    model_name: str
    model_family: str
    calibration_method: CalibrationMethod
    sample_count: int
    series_count: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    log_loss: float
    brier_score: float
    ece_10bin: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    reliability_bins: tuple[dict[str, Any], ...]
    accuracy_ci_95: tuple[float, float] | None
    log_loss_ci_95: tuple[float, float] | None
    fit_seconds: float = 0.0
    inference_ms_per_1k: float = 0.0
    abstained_count: int = 0
    calibration_curve: tuple[CalibrationMetricsSummary, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "calibration_curve": [c.as_dict() for c in self.calibration_curve],
        }


def compute_ece_and_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, tuple[dict[str, Any], ...]]:
    """Compute equal-width 10-bin Expected Calibration Error and reliability coordinates."""
    clipped = np.clip(probs.astype(float), 1e-6, 1.0 - 1e-6)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = len(y_true)
    if total == 0:
        return (0.0, ())
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (clipped >= lo) & (clipped <= hi if idx == n_bins - 1 else clipped < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mp = float(np.mean(clipped[mask]))
        of = float(np.mean(y_true[mask]))
        ece += (cnt / total) * abs(mp - of)
        bins.append(
            {
                "lower": round(lo, 2),
                "upper": round(hi, 2),
                "count": cnt,
                "mean_prob": round(mp, 4),
                "observed_rate": round(of, 4),
            }
        )
    return (round(float(ece), 5), tuple(bins))


def _clustered_metric_cis(
    y_true: np.ndarray,
    probs: np.ndarray,
    series_ids: tuple[str, ...] | list[str],
    *,
    n_resamples: int = 200,
    seed: int = 42,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Deterministic series-clustered bootstrap 95% CIs for accuracy and log loss."""
    by_series: dict[str, list[int]] = {}
    for idx, sid in enumerate(series_ids):
        by_series.setdefault(str(sid), []).append(idx)
    keys = sorted(by_series)
    if len(keys) < 5:
        return (None, None)
    rng = random.Random(seed)
    acc_samples: list[float] = []
    ll_samples: list[float] = []
    clipped = np.clip(probs.astype(float), 1e-6, 1.0 - 1e-6)
    for _ in range(n_resamples):
        picked = [rng.choice(keys) for _ in range(len(keys))]
        idx_arr = np.array([i for k in picked for i in by_series[k]], dtype=int)
        yt = y_true[idx_arr]
        pr = clipped[idx_arr]
        acc_samples.append(float(np.mean((pr >= 0.5).astype(int) == yt)))
        ll_samples.append(float(-np.mean(yt * np.log(pr) + (1.0 - yt) * np.log(1.0 - pr))))
    acc_samples.sort()
    ll_samples.sort()
    lo_i = max(0, int(0.025 * len(acc_samples)))
    hi_i = min(len(acc_samples) - 1, int(0.975 * len(acc_samples)))
    return (
        (round(acc_samples[lo_i], 4), round(acc_samples[hi_i], 4)),
        (round(ll_samples[lo_i], 4), round(ll_samples[hi_i], 4)),
    )


def evaluate_probabilities(
    model_name: str,
    model_family: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    series_ids: tuple[str, ...] | list[str],
    *,
    calibration_method: CalibrationMethod = "uncalibrated",
    fit_seconds: float = 0.0,
    inference_ms_per_1k: float = 0.0,
    calibration_curve: tuple[CalibrationMetricsSummary, ...] = (),
    abstained_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> FullEvaluationMetrics:
    """Compute complete classification + calibration + clustered CI evaluation metrics."""
    clipped = np.clip(probs.astype(float), 1e-6, 1.0 - 1e-6)
    preds = (clipped >= 0.5).astype(int)
    unique_cls = len(np.unique(y_true))
    roc = round(float(roc_auc_score(y_true, clipped)), 4) if unique_cls >= 2 else None
    pr_auc = round(float(average_precision_score(y_true, clipped)), 4) if unique_cls >= 2 else None
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    ece, bins = compute_ece_and_bins(y_true, clipped)
    acc_ci, ll_ci = _clustered_metric_cis(y_true, clipped, series_ids)
    return FullEvaluationMetrics(
        model_name=model_name,
        model_family=model_family,
        calibration_method=calibration_method,
        sample_count=int(len(y_true)),
        series_count=len(set(series_ids)),
        accuracy=round(float(accuracy_score(y_true, preds)), 4),
        balanced_accuracy=round(float(balanced_accuracy_score(y_true, preds)), 4),
        precision=round(float(precision_score(y_true, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, preds, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, preds, zero_division=0)), 4),
        roc_auc=roc,
        pr_auc=pr_auc,
        log_loss=round(float(log_loss(y_true, clipped, labels=[0, 1])), 4),
        brier_score=round(float(brier_score_loss(y_true, clipped)), 4),
        ece_10bin=ece,
        confusion_matrix=((int(cm[0][0]), int(cm[0][1])), (int(cm[1][0]), int(cm[1][1]))),
        reliability_bins=bins,
        accuracy_ci_95=acc_ci,
        log_loss_ci_95=ll_ci,
        fit_seconds=round(fit_seconds, 4),
        inference_ms_per_1k=round(inference_ms_per_1k, 4),
        abstained_count=abstained_count,
        calibration_curve=calibration_curve,
        extra=extra or {},
    )


def build_estimator(
    family: str,
    *,
    random_seed: int = 42,
    n_jobs: int = 2,
    params: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construct bounded CPU-safe pipeline/estimator for the requested model family."""
    p = dict(params or {})
    if family == "logistic_regression":
        c_val = float(p.get("C", 1.0))
        hp = {"C": c_val, "max_iter": 1500}
        est: Any = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(C=c_val, max_iter=1500, random_state=random_seed),
                ),
            ]
        )
        return (est, hp)

    if family == "random_forest":
        hp = {
            "n_estimators": int(p.get("n_estimators", 200)),
            "max_depth": int(p.get("max_depth", 6)),
            "min_samples_leaf": int(p.get("min_samples_leaf", 8)),
        }
        est = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=hp["n_estimators"],
                        max_depth=hp["max_depth"],
                        min_samples_leaf=hp["min_samples_leaf"],
                        random_state=random_seed,
                        n_jobs=max(1, min(n_jobs, 2)),
                    ),
                ),
            ]
        )
        return (est, hp)

    if family == "xgboost":
        hp = {
            "n_estimators": int(p.get("n_estimators", 180)),
            "max_depth": int(p.get("max_depth", 4)),
            "learning_rate": float(p.get("learning_rate", 0.05)),
            "subsample": float(p.get("subsample", 0.85)),
            "colsample_bytree": float(p.get("colsample_bytree", 0.85)),
            "min_child_weight": float(p.get("min_child_weight", 3.0)),
            "reg_lambda": float(p.get("reg_lambda", 2.0)),
        }
        est = XGBClassifier(
            **hp,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=max(1, min(n_jobs, 2)),
            tree_method="hist",
        )
        return (est, hp)

    if family == "lightgbm":
        n_est = int(p.get("n_estimators", 180))
        n_leaves = int(p.get("num_leaves", 23))
        m_depth = int(p.get("max_depth", 5))
        lr = float(p.get("learning_rate", 0.05))
        min_child = int(p.get("min_child_samples", 15))
        subsamp = float(p.get("subsample", 0.85))
        col_samp = float(p.get("colsample_bytree", 0.85))
        reg_l = float(p.get("reg_lambda", 2.0))
        hp = {
            "n_estimators": n_est,
            "num_leaves": n_leaves,
            "max_depth": m_depth,
            "learning_rate": lr,
            "min_child_samples": min_child,
            "subsample": subsamp,
            "colsample_bytree": col_samp,
            "reg_lambda": reg_l,
        }
        est = LGBMClassifier(
            n_estimators=n_est,
            num_leaves=n_leaves,
            max_depth=m_depth,
            learning_rate=lr,
            min_child_samples=min_child,
            subsample=subsamp,
            colsample_bytree=col_samp,
            reg_lambda=reg_l,
            random_state=random_seed,
            n_jobs=max(1, min(n_jobs, 2)),
            verbosity=-1,
        )
        return (est, hp)

    if family == "catboost":
        hp = {
            "iterations": int(p.get("iterations", 240)),
            "depth": int(p.get("depth", 5)),
            "learning_rate": float(p.get("learning_rate", 0.05)),
            "l2_leaf_reg": float(p.get("l2_leaf_reg", 5.0)),
        }
        est = CatBoostClassifier(
            **hp,
            random_seed=random_seed,
            thread_count=max(1, min(n_jobs, 2)),
            verbose=False,
            allow_writing_files=False,
        )
        return (est, hp)

    if family == "elo_hybrid":
        c_val = float(p.get("C", 0.25))
        hp = {"C": c_val, "max_iter": 1500}
        est = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(C=c_val, max_iter=1500, random_state=random_seed),
                ),
            ]
        )
        return (est, hp)

    raise ValueError(f"Unknown supervised model family: {family}")


def _raw_predict_proba(estimator: Any, x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        probs = np.asarray(estimator.predict_proba(x), dtype=float)[:, 1]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_oof_calibrator(
    raw_estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    method: CalibrationMethod,
    seed: int = 42,
) -> tuple[Any | None, CalibrationMethod]:
    """Fit sigmoid/isotonic calibration strictly from expanding-window train OOF probabilities."""
    if method == "uncalibrated":
        return (None, "uncalibrated")
    folds = expanding_window_series_folds(train_rows, n_splits=4)
    oof_probs: list[float] = []
    oof_targets: list[int] = []
    for tr_idx, va_idx in folds:
        yt_fold = y_train[tr_idx]
        if len(np.unique(yt_fold)) < 2:
            continue
        est_fold = clone(raw_estimator)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            est_fold.fit(x_train[tr_idx], yt_fold)
        preds = _raw_predict_proba(est_fold, x_train[va_idx])
        oof_probs.extend(float(v) for v in preds)
        oof_targets.extend(int(v) for v in y_train[va_idx])

    if len(oof_probs) < 30 or len(set(oof_targets)) < 2:
        return (None, "uncalibrated")

    oof_p = np.array(oof_probs, dtype=float)
    oof_y = np.array(oof_targets, dtype=int)
    if method == "sigmoid":
        clipped = np.clip(oof_p, 1e-5, 1.0 - 1e-5)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        cal = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        cal.fit(logits, oof_y)
        return (cal, "sigmoid")

    # Guard isotonic against tiny sample sizes (< 200 OOF samples) by falling back to sigmoid.
    if len(oof_probs) < 200:
        clipped = np.clip(oof_p, 1e-5, 1.0 - 1e-5)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        cal_fb = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        cal_fb.fit(logits, oof_y)
        return (cal_fb, "sigmoid")

    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    iso.fit(oof_p, oof_y)
    return (iso, "isotonic")


def apply_calibration(
    raw_probs: np.ndarray, calibrator: Any | None, method: CalibrationMethod
) -> np.ndarray:
    """Transform raw probabilities using a fitted train-OOF calibrator."""
    clipped: np.ndarray = np.asarray(
        np.clip(raw_probs.astype(float), 1e-6, 1.0 - 1e-6), dtype=float
    )
    if calibrator is None or method == "uncalibrated":
        return clipped
    if method == "sigmoid":
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return np.asarray(
            np.clip(calibrator.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6),
            dtype=float,
        )
    return np.asarray(
        np.clip(np.asarray(calibrator.predict(clipped), dtype=float), 1e-6, 1.0 - 1e-6),
        dtype=float,
    )


def predict_calibrated_bundle(bundle: CalibratedBundle, rows: list[dict[str, Any]]) -> np.ndarray:
    """Predict calibrated probabilities for feature rows with exact schema alignment."""
    x_mat, _, _ = encode_design_matrix(
        rows,
        numeric_features=bundle.numeric_features,
        categorical_features=bundle.categorical_features,
        categories_map=bundle.categories_map,
    )
    raw = _raw_predict_proba(bundle.estimator, x_mat)
    return apply_calibration(raw, bundle.calibrator, bundle.calibration_method)


def train_and_evaluate_candidate(
    splits: ContextDatasetSplits,
    *,
    family: str,
    model_name: str | None = None,
    params: dict[str, Any] | None = None,
    calibration: CalibrationMethod = "sigmoid",
    random_seed: int = 42,
    n_jobs: int = 2,
    eval_split: Literal["validation", "test"] = "validation",
    refit_on_train_plus_val: bool = False,
) -> tuple[CalibratedBundle, FullEvaluationMetrics]:
    """Train one candidate cleanly with strict partition boundaries and calibration curve."""
    t0 = time.perf_counter()
    fit_rows = (
        splits.train_rows + splits.validation_rows
        if (eval_split == "test" and refit_on_train_plus_val)
        else splits.train_rows
    )
    target_rows = splits.test_rows if eval_split == "test" else splits.validation_rows
    if not target_rows:
        raise DataValidationError(f"Requested {eval_split} split is empty for task {splits.task}")

    x_fit, enc_names, cats_map = encode_design_matrix(
        fit_rows,
        numeric_features=splits.numeric_features,
        categorical_features=splits.categorical_features,
    )
    y_fit = np.array([int(r[splits.target_column]) for r in fit_rows], dtype=int)

    x_eval, _, _ = encode_design_matrix(
        target_rows,
        numeric_features=splits.numeric_features,
        categorical_features=splits.categorical_features,
        categories_map=cats_map,
    )
    y_eval = np.array([int(r[splits.target_column]) for r in target_rows], dtype=int)
    eval_sids = [str(r["series_id"]) for r in target_rows]

    est, hp = build_estimator(family, random_seed=random_seed, n_jobs=n_jobs, params=params)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        est.fit(x_fit, y_fit)
    fit_secs = time.perf_counter() - t0

    cal_curve: list[CalibrationMetricsSummary] = []
    t_inf0 = time.perf_counter()
    raw_eval = _raw_predict_proba(est, x_eval)
    inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(x_eval)) * 1000.0

    # Measure all calibration options (uncalibrated, sigmoid, isotonic) using fit-OOF only.
    chosen_cal: Any | None = None
    chosen_method: CalibrationMethod = "uncalibrated"
    chosen_probs = raw_eval
    cand_methods: tuple[CalibrationMethod, ...] = ("uncalibrated", "sigmoid", "isotonic")
    for cand_method in cand_methods:
        cal_obj, eff_method = fit_oof_calibrator(
            est,
            x_fit,
            y_fit,
            fit_rows,
            method=cand_method,
            seed=random_seed,
        )
        if cand_method == eff_method or cand_method == "uncalibrated":
            c_probs = apply_calibration(raw_eval, cal_obj, eff_method)
            c_ece, c_bins = compute_ece_and_bins(y_eval, c_probs)
            cal_curve.append(
                CalibrationMetricsSummary(
                    method=eff_method,
                    ece_10bin=c_ece,
                    brier_score=round(float(brier_score_loss(y_eval, c_probs)), 4),
                    log_loss=round(float(log_loss(y_eval, c_probs, labels=[0, 1])), 4),
                    bins=c_bins,
                )
            )
        if cand_method == calibration:
            chosen_cal, chosen_method = cal_obj, eff_method
            chosen_probs = apply_calibration(raw_eval, chosen_cal, chosen_method)

    bundle = CalibratedBundle(
        model_name=model_name or family,
        model_family=family,
        task=splits.task,
        estimator=est,
        calibrator=chosen_cal,
        calibration_method=chosen_method,
        encoded_feature_names=enc_names,
        numeric_features=splits.numeric_features,
        categorical_features=splits.categorical_features,
        categories_map=cats_map,
        hyperparameters=hp,
        train_positive_rate=round(float(np.mean(y_fit)), 6),
    )
    metrics = evaluate_probabilities(
        bundle.model_name,
        family,
        y_eval,
        chosen_probs,
        eval_sids,
        calibration_method=chosen_method,
        fit_seconds=fit_secs,
        inference_ms_per_1k=inf_ms,
        calibration_curve=tuple(cal_curve),
    )
    return (bundle, metrics)


def evaluate_task_baselines(
    splits: ContextDatasetSplits,
    *,
    eval_split: Literal["validation", "test"] = "validation",
    random_seed: int = 42,
    n_jobs: int = 2,
) -> tuple[FullEvaluationMetrics, ...]:
    """Evaluate documented task-specific statistical and simple ML baselines."""
    target_rows = splits.test_rows if eval_split == "test" else splits.validation_rows
    train_rows = (
        splits.train_rows + splits.validation_rows if eval_split == "test" else splits.train_rows
    )
    y_tr = np.array([int(r[splits.target_column]) for r in train_rows], dtype=int)
    y_ev = np.array([int(r[splits.target_column]) for r in target_rows], dtype=int)
    ev_sids = [str(r["series_id"]) for r in target_rows]
    prior_prob = float(np.mean(y_tr))
    probs_majority = np.full(len(y_ev), prior_prob, dtype=float)

    results: list[FullEvaluationMetrics] = [
        evaluate_probabilities("majority_prior_baseline", "baseline", y_ev, probs_majority, ev_sids)
    ]

    if splits.task == "series":
        probs_hist_wr = np.array(
            [
                prior_prob
                if r.get("diff_hist_series_win_rate") is None
                else float(np.clip(0.5 + 0.5 * float(r["diff_hist_series_win_rate"]), 0.05, 0.95))
                for r in target_rows
            ],
            dtype=float,
        )
        probs_elo = np.array(
            [float(r.get("elo_expected_team1_win") or prior_prob) for r in target_rows],
            dtype=float,
        )
        results.append(
            evaluate_probabilities(
                "historical_win_rate_heuristic", "baseline", y_ev, probs_hist_wr, ev_sids
            )
        )
        results.append(
            evaluate_probabilities(
                "chronological_elo_baseline", "baseline", y_ev, probs_elo, ev_sids
            )
        )
    elif splits.task == "map":
        probs_overall = np.array(
            [
                1.0
                / (
                    1.0
                    + 10.0
                    ** (
                        (
                            float(r.get("team2_elo_before") or 1500.0)
                            - float(r.get("team1_elo_before") or 1500.0)
                        )
                        / 400.0
                    )
                )
                for r in target_rows
            ],
            dtype=float,
        )
        probs_map_wr = np.array(
            [
                prior_prob
                if r.get("team1_map_win_rate") is None or r.get("team2_map_win_rate") is None
                else float(
                    np.clip(
                        0.5
                        + 0.5 * (float(r["team1_map_win_rate"]) - float(r["team2_map_win_rate"])),
                        0.05,
                        0.95,
                    )
                )
                for r in target_rows
            ],
            dtype=float,
        )
        results.append(
            evaluate_probabilities("overall_elo_baseline", "baseline", y_ev, probs_overall, ev_sids)
        )
        results.append(
            evaluate_probabilities(
                "historical_map_win_rate_baseline", "baseline", y_ev, probs_map_wr, ev_sids
            )
        )
    elif splits.task in {"round", "economy"}:
        atk_wr = float(
            np.mean([r[splits.target_column] for r in train_rows if r["team1_side"] == "ATTACK"])
        )
        def_wr = float(
            np.mean([r[splits.target_column] for r in train_rows if r["team1_side"] == "DEFENCE"])
        )
        probs_side = np.array(
            [atk_wr if r["team1_side"] == "ATTACK" else def_wr for r in target_rows],
            dtype=float,
        )
        probs_score_side = np.array(
            [
                float(
                    np.clip(
                        (atk_wr if r["team1_side"] == "ATTACK" else def_wr)
                        + 0.015 * float(r.get("score_diff_before") or 0),
                        0.05,
                        0.95,
                    )
                )
                for r in target_rows
            ],
            dtype=float,
        )
        results.append(
            evaluate_probabilities("side_win_rate_baseline", "baseline", y_ev, probs_side, ev_sids)
        )
        results.append(
            evaluate_probabilities(
                "score_and_side_baseline", "baseline", y_ev, probs_score_side, ev_sids
            )
        )
        if splits.task == "economy":
            probs_econ = np.array(
                [
                    prior_prob
                    if r.get("loadout_diff") is None
                    else float(1.0 / (1.0 + math.exp(-float(r["loadout_diff"]) / 8000.0)))
                    for r in target_rows
                ],
                dtype=float,
            )
            results.append(
                evaluate_probabilities(
                    "freeze_end_loadout_baseline", "baseline", y_ev, probs_econ, ev_sids
                )
            )

    _, lr_eval = train_and_evaluate_candidate(
        splits,
        family="logistic_regression",
        model_name="baseline_logistic_regression",
        calibration="uncalibrated",
        random_seed=random_seed,
        n_jobs=n_jobs,
        eval_split=eval_split,
        refit_on_train_plus_val=(eval_split == "test"),
    )
    results.append(lr_eval)
    return tuple(results)


def optimize_with_optuna(
    splits: ContextDatasetSplits,
    *,
    family: str,
    n_trials: int = 20,
    random_seed: int = 42,
    n_jobs: int = 2,
) -> tuple[dict[str, Any], float, int]:
    """Tune hyperparameters strictly on train expanding-window CV folds (never val or test)."""
    x_train, _, _ = encode_design_matrix(
        splits.train_rows,
        numeric_features=splits.numeric_features,
        categorical_features=splits.categorical_features,
    )
    y_train = np.array([int(r[splits.target_column]) for r in splits.train_rows], dtype=int)
    folds = expanding_window_series_folds(splits.train_rows, n_splits=4)

    def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
        if family in {"logistic_regression", "elo_hybrid"}:
            return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
        if family == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=40),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 20),
            }
        if family == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=40),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            }
        if family == "lightgbm":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=40),
                "num_leaves": trial.suggest_int("num_leaves", 7, 45),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            }
        if family == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 100, 340, step=40),
                "depth": trial.suggest_int("depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
            }
        raise ValueError(f"Unsupported Optuna family: {family}")

    def _objective(trial: optuna.Trial) -> float:
        cand_params = _suggest_params(trial)
        fold_losses: list[float] = []
        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            yt = y_train[tr_idx]
            yv = y_train[va_idx]
            if len(np.unique(yt)) < 2 or len(np.unique(yv)) < 2:
                continue
            est, _ = build_estimator(
                family, random_seed=random_seed, n_jobs=n_jobs, params=cand_params
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                est.fit(x_train[tr_idx], yt)
            preds = _raw_predict_proba(est, x_train[va_idx])
            loss = float(log_loss(yv, preds, labels=[0, 1]))
            fold_losses.append(loss)
            trial.report(float(np.mean(fold_losses)), step=f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_losses)) if fold_losses else 1.0

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(_objective, n_trials=max(1, n_trials), n_jobs=1)
    return (dict(study.best_params), round(float(study.best_value), 5), len(study.trials))
