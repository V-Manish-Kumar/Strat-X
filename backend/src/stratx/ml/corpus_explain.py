"""Explainable AI, feature ablations, and quality/subgroup audits."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import shap  # type: ignore[import-untyped]
from sklearn.inspection import permutation_importance  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from stratx.ml.corpus_contexts import (
    SERIES_FEATURE_GROUPS,
    ContextDatasetSplits,
    encode_design_matrix,
)
from stratx.ml.corpus_models import (
    CalibratedBundle,
    CalibrationMethod,
    evaluate_probabilities,
    predict_calibrated_bundle,
    train_and_evaluate_candidate,
)
from stratx.storage.analytical.connection import AnalyticalStorePaths, open_duckdb_connection

_HUMAN_LABELS: dict[str, str] = {
    "diff_elo_before": "pre-match Elo advantage",
    "elo_expected_team1_win": "Elo expected win probability",
    "team1_elo_before": "Team 1 pre-match Elo",
    "team2_elo_before": "Team 2 pre-match Elo",
    "diff_hist_series_win_rate": "historical series win-rate differential",
    "diff_hist_round_win_rate": "historical round win-rate differential",
    "team1_last5_win_rate": "Team 1 recent 5-series form",
    "team2_last5_win_rate": "Team 2 recent 5-series form",
    "team1_player_kd_avg": "Team 1 prior roster average K/D",
    "team2_player_kd_avg": "Team 2 prior roster average K/D",
    "loadout_diff": "freeze-time team loadout differential",
    "team1_loadout_value": "Team 1 freeze-time loadout value",
    "team2_loadout_value": "Team 2 freeze-time loadout value",
    "score_diff_before": "current map round score lead",
    "team1_hist_side_win_rate": "Team 1 historical side win rate",
    "team1_map_win_rate": "Team 1 historical map win rate",
    "team2_map_win_rate": "Team 2 historical map win rate",
    "prev_maps_in_series_t1_wins": "Team 1 prior maps won in series",
}


def _friendly_feature(name: str) -> str:
    return _HUMAN_LABELS.get(name, name.replace("_", " "))


def _compute_local_attributions(
    bundle: CalibratedBundle,
    x_rows: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Compute bounded local feature contributions via TreeSHAP or linear log-odds."""
    est = bundle.estimator
    names = bundle.encoded_feature_names
    n_enc = len(names)
    if isinstance(est, Pipeline):
        clf = est.named_steps["clf"]
        imputed = est.named_steps["imputer"].transform(x_rows)
        if "scaler" in est.named_steps:
            scaled = est.named_steps["scaler"].transform(imputed)
            coefs = np.asarray(clf.coef_[0], dtype=float)
            contrib = scaled * coefs
            # Collapse median-missing indicator tail columns onto primary features cleanly.
            return (contrib[:, :n_enc], "linear_standardized_log_odds")
        # RandomForest inside Pipeline: compute TreeSHAP on imputed matrix.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            explainer = shap.TreeExplainer(clf)
            raw_shap = explainer.shap_values(imputed)
        arr = _extract_positive_class_shap(raw_shap, expected_rows=len(x_rows))
        return (arr[:, :n_enc], "tree_shap")

    if bundle.model_family in {"xgboost", "lightgbm", "catboost"}:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            explainer = shap.TreeExplainer(est)
            raw_shap = explainer.shap_values(x_rows)
        arr = _extract_positive_class_shap(raw_shap, expected_rows=len(x_rows))
        return (arr[:, :n_enc], "tree_shap")

    return (np.zeros((len(x_rows), n_enc), dtype=float), "none")


def _extract_positive_class_shap(raw_shap: Any, *, expected_rows: int) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    if arr.shape[0] != expected_rows:
        arr = arr[:expected_rows]
    return arr


def explain_single_prediction(
    bundle: CalibratedBundle,
    row: dict[str, Any],
    *,
    probability: float,
    team1_label: str = "Team 1",
    team2_label: str = "Team 2",
    top_k: int = 5,
) -> dict[str, Any]:
    """Generate coach-readable evidence-bounded explanation for one matchup/round prediction."""
    x_mat, enc_names, _ = encode_design_matrix(
        [row],
        numeric_features=bundle.numeric_features,
        categorical_features=bundle.categorical_features,
        categories_map=bundle.categories_map,
    )
    contrib_mat, method = _compute_local_attributions(bundle, x_mat)
    vec = contrib_mat[0]
    items: list[dict[str, Any]] = []
    for idx, fname in enumerate(enc_names):
        val = x_mat[0, idx]
        items.append(
            {
                "feature": fname,
                "label": _friendly_feature(fname),
                "value": None if np.isnan(val) else round(float(val), 4),
                "contribution": round(float(vec[idx]), 6),
                "direction": "SUPPORTS_TEAM1" if vec[idx] >= 0 else "SUPPORTS_TEAM2",
            }
        )

    supporting = sorted(
        (it for it in items if it["contribution"] > 0),
        key=lambda d: abs(float(d["contribution"])),
        reverse=True,
    )[:top_k]
    opposing = sorted(
        (it for it in items if it["contribution"] < 0),
        key=lambda d: abs(float(d["contribution"])),
        reverse=True,
    )[:top_k]

    favored = team1_label if probability >= 0.5 else team2_label
    top_reasons = supporting if probability >= 0.5 else opposing
    reason_text = ", ".join(_friendly_feature(r["feature"]) for r in top_reasons[:3])
    summary = (
        f"{favored} has a higher estimated win probability ({probability:.1%} vs "
        f"{1.0 - probability:.1%}) primarily associated with {reason_text or 'prior baseline'}."
    )
    return {
        "attribution_method": method,
        "predicted_winner": favored,
        "team1_probability": round(probability, 4),
        "team2_probability": round(1.0 - probability, 4),
        "summary": summary,
        "supporting_team1_factors": supporting,
        "supporting_team2_factors": opposing,
        "missing_features": [c for c in bundle.numeric_features if row.get(c) is None],
        "disclaimer": (
            "Feature contributions quantify statistical model associations only and do not "
            "establish causal tactical effects."
        ),
    }


def global_explainability_summary(
    bundle: CalibratedBundle,
    eval_rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    target_column: str,
    *,
    max_shap_rows: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bounded SHAP/coefficient global importance + permutation importance."""
    sample = list(eval_rows[:max_shap_rows])
    x_ev, enc_names, _ = encode_design_matrix(
        sample,
        numeric_features=bundle.numeric_features,
        categorical_features=bundle.categorical_features,
        categories_map=bundle.categories_map,
    )
    y_ev = np.array([int(r[target_column]) for r in sample], dtype=int)

    contrib_mat, method = _compute_local_attributions(bundle, x_ev)
    mean_abs = np.mean(np.abs(contrib_mat), axis=0)
    shap_importance = {
        enc_names[i]: round(float(mean_abs[i]), 6) for i in np.argsort(mean_abs)[::-1][:20]
    }

    perm_importance: dict[str, float] = {}
    if len(sample) >= 20 and len(np.unique(y_ev)) >= 2:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            perm = permutation_importance(
                bundle.estimator,
                x_ev,
                y_ev,
                scoring="neg_log_loss",
                n_repeats=5,
                random_state=seed,
                n_jobs=1,
            )
        means = perm.importances_mean
        perm_importance = {
            enc_names[i]: round(float(means[i]), 6) for i in np.argsort(means)[::-1][:20]
        }

    group_importance: dict[str, float] = {}
    if bundle.task == "series":
        for gname, gcols in SERIES_FEATURE_GROUPS.items():
            idxs = [i for i, n in enumerate(enc_names) if n in gcols]
            group_importance[gname] = round(float(np.sum(mean_abs[idxs])), 6) if idxs else 0.0

    return {
        "attribution_method": method,
        "rows_sampled": len(sample),
        "global_shap_or_coef_importance": shap_importance,
        "permutation_importance_neg_log_loss": perm_importance,
        "feature_group_importance": group_importance,
    }


def run_series_feature_ablation(
    splits: ContextDatasetSplits,
    *,
    family: str = "xgboost",
    params: dict[str, Any] | None = None,
    calibration: CalibrationMethod = "sigmoid",
    random_seed: int = 42,
    n_jobs: int = 2,
) -> list[dict[str, Any]]:
    """Measure leave-one-group-out validation log loss / ROC-AUC / calibration deltas."""
    _, full_metrics = train_and_evaluate_candidate(
        splits,
        family=family,
        params=params,
        calibration=calibration,
        random_seed=random_seed,
        n_jobs=n_jobs,
    )
    results: list[dict[str, Any]] = [
        {
            "ablation": "FULL_FEATURE_SET",
            "dropped_group": None,
            "feature_count": len(splits.numeric_features),
            "log_loss": full_metrics.log_loss,
            "delta_log_loss": 0.0,
            "roc_auc": full_metrics.roc_auc,
            "delta_roc_auc": 0.0,
            "ece_10bin": full_metrics.ece_10bin,
            "inference_ms_per_1k": full_metrics.inference_ms_per_1k,
        }
    ]
    for gname, gcols in SERIES_FEATURE_GROUPS.items():
        kept = tuple(c for c in splits.numeric_features if c not in gcols)
        if not kept:
            continue
        sub_splits = ContextDatasetSplits(
            task=splits.task,
            context_name=splits.context_name,
            target_column=splits.target_column,
            numeric_features=kept,
            categorical_features=splits.categorical_features,
            split_manifest=splits.split_manifest,
            train_rows=splits.train_rows,
            validation_rows=splits.validation_rows,
            test_rows=splits.test_rows,
        )
        _, sub_m = train_and_evaluate_candidate(
            sub_splits,
            family=family,
            params=params,
            calibration=calibration,
            random_seed=random_seed,
            n_jobs=n_jobs,
        )
        auc_delta = (
            round(float((sub_m.roc_auc or 0.0) - (full_metrics.roc_auc or 0.0)), 4)
            if full_metrics.roc_auc is not None and sub_m.roc_auc is not None
            else None
        )
        results.append(
            {
                "ablation": f"DROP_{gname.upper()}",
                "dropped_group": gname,
                "feature_count": len(kept),
                "log_loss": sub_m.log_loss,
                "delta_log_loss": round(float(sub_m.log_loss - full_metrics.log_loss), 4),
                "roc_auc": sub_m.roc_auc,
                "delta_roc_auc": auc_delta,
                "ece_10bin": sub_m.ece_10bin,
                "inference_ms_per_1k": sub_m.inference_ms_per_1k,
            }
        )
    return results


def evaluate_quality_and_subgroups(
    paths: AnalyticalStorePaths,
    splits: ContextDatasetSplits,
    bundle: CalibratedBundle,
    *,
    eval_split: str = "validation",
    family_for_retrain: str | None = None,
    params: dict[str, Any] | None = None,
    random_seed: int = 42,
    n_jobs: int = 2,
) -> dict[str, Any]:
    """Stratify model performance by quality warnings, cold-start status, season, and subgroups."""
    target_rows = list(splits.test_rows if eval_split == "test" else splits.validation_rows)
    probs = predict_calibrated_bundle(bundle, target_rows)
    y_true = np.array([int(r[splits.target_column]) for r in target_rows], dtype=int)
    sids = [str(r["series_id"]) for r in target_rows]

    with open_duckdb_connection(paths, read_only=True) as conn:
        q_rows = conn.execute(
            """
            SELECT series_id, overall_status, low_rate_fraction,
                   out_of_bounds_count, unknown_weapon_kills
            FROM quality_reports
            """
        ).fetchall()
    q_by_series = {
        str(r[0]): {
            "status": str(r[1]),
            "low_rate_fraction": float(r[2] or 0.0),
            "oob": int(r[3] or 0),
            "unknown_kills": int(r[4] or 0),
        }
        for r in q_rows
    }

    def _subgroup_eval(label: str, idxs: list[int]) -> dict[str, Any]:
        if len(idxs) < 5 or len({int(y_true[i]) for i in idxs}) < 2:
            return {
                "subgroup": label,
                "sample_count": len(idxs),
                "status": "INSUFFICIENT_SAMPLE",
                "accuracy": round(
                    float(np.mean([(probs[i] >= 0.5) == bool(y_true[i]) for i in idxs])), 4
                )
                if idxs
                else None,
                "log_loss": None,
                "roc_auc": None,
            }
        sub_m = evaluate_probabilities(
            label,
            bundle.model_family,
            y_true[idxs],
            probs[idxs],
            [sids[i] for i in idxs],
            calibration_method=bundle.calibration_method,
        )
        return {
            "subgroup": label,
            "sample_count": sub_m.sample_count,
            "series_count": sub_m.series_count,
            "status": "SMALL_SAMPLE" if sub_m.sample_count < 20 else "EVALUATED",
            "accuracy": sub_m.accuracy,
            "roc_auc": sub_m.roc_auc,
            "log_loss": sub_m.log_loss,
            "brier_score": sub_m.brier_score,
        }

    subgroups: list[dict[str, Any]] = []
    pass_idxs = [
        i for i, sid in enumerate(sids) if q_by_series.get(sid, {}).get("status") == "PASS"
    ]
    warn_idxs = [
        i for i, sid in enumerate(sids) if q_by_series.get(sid, {}).get("status") == "WARNING"
    ]
    subgroups.append(_subgroup_eval("quality_PASS", pass_idxs))
    subgroups.append(_subgroup_eval("quality_WARNING", warn_idxs))

    if splits.task == "series":
        known_idxs = [
            i
            for i, r in enumerate(target_rows)
            if bool(r.get("team1_has_history")) and bool(r.get("team2_has_history"))
        ]
        cold_idxs = [
            i
            for i, r in enumerate(target_rows)
            if not r.get("team1_has_history") or not r.get("team2_has_history")
        ]
        subgroups.append(_subgroup_eval("known_teams_both", known_idxs))
        subgroups.append(_subgroup_eval("cold_start_missing_history", cold_idxs))

        stable_idxs = [
            i
            for i, r in enumerate(target_rows)
            if (r.get("team1_hist_roster_stability") or 0.0) >= 0.8
            and (r.get("team2_hist_roster_stability") or 0.0) >= 0.8
        ]
        roster_chg_idxs = [i for i in range(len(target_rows)) if i not in set(stable_idxs)]
        subgroups.append(_subgroup_eval("roster_stable", stable_idxs))
        subgroups.append(_subgroup_eval("roster_changed_or_unknown", roster_chg_idxs))

    for season_val in sorted(
        {int(r["season"]) for r in target_rows if r.get("season") is not None}
    ):
        s_idxs = [i for i, r in enumerate(target_rows) if r.get("season") == season_val]
        subgroups.append(_subgroup_eval(f"season_{season_val}", s_idxs))

    if splits.task in {"map", "round", "economy"}:
        for mid in sorted({str(r["map_id"]) for r in target_rows if r.get("map_id")})[:10]:
            m_idxs = [i for i, r in enumerate(target_rows) if str(r.get("map_id")) == mid]
            subgroups.append(_subgroup_eval(f"map_{mid}", m_idxs))

    if splits.task == "economy":
        for tier in ("PISTOL", "ECO", "FORCE_HALF", "FULL_BUY"):
            t_idxs = [i for i, r in enumerate(target_rows) if r.get("team1_buy_category") == tier]
            subgroups.append(_subgroup_eval(f"t1_buy_{tier}", t_idxs))

    # Test PASS-only training sensitivity strictly when requested on development split.
    pass_only_comparison: dict[str, Any] | None = None
    if family_for_retrain is not None and eval_split == "validation":
        pass_train = tuple(
            r
            for r in splits.train_rows
            if q_by_series.get(str(r["series_id"]), {}).get("status") == "PASS"
        )
        if len(pass_train) >= 30:
            pass_splits = ContextDatasetSplits(
                task=splits.task,
                context_name=splits.context_name,
                target_column=splits.target_column,
                numeric_features=splits.numeric_features,
                categorical_features=splits.categorical_features,
                split_manifest=splits.split_manifest,
                train_rows=pass_train,
                validation_rows=splits.validation_rows,
                test_rows=(),
            )
            _, pass_train_m = train_and_evaluate_candidate(
                pass_splits,
                family=family_for_retrain,
                params=params,
                calibration=bundle.calibration_method,
                random_seed=random_seed,
                n_jobs=n_jobs,
            )
            pass_only_comparison = {
                "pass_only_train_rows": len(pass_train),
                "all_eligible_train_rows": len(splits.train_rows),
                "pass_only_val_log_loss": pass_train_m.log_loss,
                "pass_only_val_roc_auc": pass_train_m.roc_auc,
            }

    return {
        "eval_split": eval_split,
        "subgroups": subgroups,
        "pass_only_training_comparison": pass_only_comparison,
    }
