"""Train/validation-only baseline ML sanity check over the STL Parquet feature store."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from stratx.core.exceptions import DataValidationError
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.temporal_validation import load_chronological_splits

BASELINE_FEATURE_COLUMNS: tuple[str, ...] = (
    "best_of",
    "team1_prior_series",
    "team2_prior_series",
    "team1_elo_before",
    "team2_elo_before",
    "diff_elo_before",
    "elo_expected_team1_win",
    "team1_hist_series_win_rate",
    "team2_hist_series_win_rate",
    "diff_hist_series_win_rate",
    "team1_last5_win_rate",
    "team2_last5_win_rate",
    "team1_hist_map_win_rate",
    "team2_hist_map_win_rate",
    "team1_hist_round_win_rate",
    "team2_hist_round_win_rate",
    "diff_hist_round_win_rate",
    "team1_hist_atk_win_rate",
    "team2_hist_atk_win_rate",
    "team1_hist_def_win_rate",
    "team2_hist_def_win_rate",
    "team1_hist_round_diff_per_game",
    "team2_hist_round_diff_per_game",
    "team1_opp_strength_elo",
    "team2_opp_strength_elo",
    "team1_player_kd_avg",
    "team2_player_kd_avg",
    "team1_player_dpr_avg",
    "team2_player_dpr_avg",
)


@dataclass(frozen=True)
class BaselineModelEvaluation:
    """Validation metrics for one baseline model (never using frozen test split)."""

    model_name: str
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    brier_score: float
    log_loss: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorpusSanityCheckReport:
    """Summary of Phase 2.2 baseline sanity evaluation on train & validation only."""

    dataset_commit_sha: str
    train_count: int
    validation_count: int
    frozen_test_count: int
    test_touched: bool
    train_positive_rate: float
    validation_positive_rate: float
    train_missing_history_rate: float
    validation_missing_history_rate: float
    evaluations: tuple[BaselineModelEvaluation, ...]
    note: str

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "evaluations": [item.as_dict() for item in self.evaluations],
        }


def _score_predictions(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> BaselineModelEvaluation:
    clipped = np.clip(probs.astype(float), 1e-6, 1.0 - 1e-6)
    preds = (clipped >= 0.5).astype(int)
    unique_classes = len(np.unique(y_true))
    auc: float | None = None
    if unique_classes >= 2:
        auc = round(float(roc_auc_score(y_true, clipped)), 4)
    return BaselineModelEvaluation(
        model_name=model_name,
        accuracy=round(float(accuracy_score(y_true, preds)), 4),
        balanced_accuracy=round(float(balanced_accuracy_score(y_true, preds)), 4),
        precision=round(float(precision_score(y_true, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, preds, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, preds, zero_division=0)), 4),
        roc_auc=auc,
        brier_score=round(float(brier_score_loss(y_true, clipped)), 4),
        log_loss=round(float(log_loss(y_true, clipped, labels=[0, 1])), 4),
    )


def _matrix_from_rows(rows: list[dict[str, Any]]) -> np.ndarray:
    matrix = np.full((len(rows), len(BASELINE_FEATURE_COLUMNS)), np.nan, dtype=float)
    for r_idx, row in enumerate(rows):
        for c_idx, col in enumerate(BASELINE_FEATURE_COLUMNS):
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                matrix[r_idx, c_idx] = float(val)
    return matrix


def run_baseline_sanity_check(
    manager: FeatureStoreManager,
    *,
    random_seed: int = 42,
) -> CorpusSanityCheckReport:
    """Evaluate baseline models strictly on chronological train & validation splits."""
    rows = manager.load_series_features()
    split_manifest = load_chronological_splits(manager.paths.features_dir)
    if not rows or split_manifest is None:
        raise DataValidationError(
            "Both series_features and split_manifest.json are required before sanity evaluation"
        )
    train_ids = set(split_manifest.train_series_ids)
    val_ids = set(split_manifest.validation_series_ids)
    test_ids = set(split_manifest.test_series_ids)
    if (train_ids & test_ids) or (val_ids & test_ids):
        raise DataValidationError("Split contamination detected against frozen test series")

    train_rows = [r for r in rows if str(r["series_id"]) in train_ids]
    val_rows = [r for r in rows if str(r["series_id"]) in val_ids]
    if not train_rows or not val_rows:
        raise DataValidationError("Train and validation partitions must both be non-empty")

    x_train = _matrix_from_rows(train_rows)
    y_train = np.array([int(r["target_team1_win"]) for r in train_rows], dtype=int)
    x_val = _matrix_from_rows(val_rows)
    y_val = np.array([int(r["target_team1_win"]) for r in val_rows], dtype=int)

    # 1. Constant prior baseline
    train_pos_rate = float(np.mean(y_train))
    probs_constant = np.full(len(y_val), train_pos_rate, dtype=float)

    # 2. Prior win-rate difference heuristic
    probs_hist_wr = np.array(
        [
            0.5
            if r.get("diff_hist_series_win_rate") is None
            else float(np.clip(0.5 + 0.5 * float(r["diff_hist_series_win_rate"]), 0.05, 0.95))
            for r in val_rows
        ],
        dtype=float,
    )

    # 3. Chronological Elo expected probability
    probs_elo = np.array(
        [float(r.get("elo_expected_team1_win") or 0.5) for r in val_rows],
        dtype=float,
    )

    # 4. Logistic Regression pipeline
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_seed)),
        ]
    )
    lr_pipe.fit(x_train, y_train)
    probs_lr = lr_pipe.predict_proba(x_val)[:, 1]

    # 5. Random Forest pipeline
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=5,
                    random_state=random_seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    rf_pipe.fit(x_train, y_train)
    probs_rf = rf_pipe.predict_proba(x_val)[:, 1]

    evals = (
        _score_predictions("constant_prior_baseline", y_val, probs_constant),
        _score_predictions("historical_win_rate_heuristic", y_val, probs_hist_wr),
        _score_predictions("chronological_elo_baseline", y_val, probs_elo),
        _score_predictions("logistic_regression", y_val, probs_lr),
        _score_predictions("random_forest", y_val, probs_rf),
    )

    train_missing = sum(
        1 for r in train_rows if not r["team1_has_history"] or not r["team2_has_history"]
    )
    val_missing = sum(
        1 for r in val_rows if not r["team1_has_history"] or not r["team2_has_history"]
    )

    return CorpusSanityCheckReport(
        dataset_commit_sha=split_manifest.dataset_commit_sha,
        train_count=len(train_rows),
        validation_count=len(val_rows),
        frozen_test_count=len(test_ids),
        test_touched=False,
        train_positive_rate=round(train_pos_rate, 4),
        validation_positive_rate=round(float(np.mean(y_val)), 4),
        train_missing_history_rate=round(train_missing / len(train_rows), 4),
        validation_missing_history_rate=round(val_missing / len(val_rows), 4),
        evaluations=evals,
        note=(
            "Phase 2.2 baseline sanity check executed strictly on train and validation splits; "
            "the independent chronological test set remains untouched for Phase 4.1."
        ),
    )
