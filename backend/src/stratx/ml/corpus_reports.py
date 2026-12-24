"""Reproducible Matplotlib ML evaluation, calibration, SHAP, ablation, and spatial charts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve  # type: ignore[import-untyped]


def _save_fig(fig: Figure, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.png")
    fig.tight_layout()
    fig.savefig(tmp, dpi=140)
    plt.close(fig)
    os.replace(tmp, target)
    return str(target)


def generate_ml_evaluation_charts(
    *,
    charts_dir: Path,
    task: str,
    split_label: str,
    model_results: list[dict[str, Any]],
    curve_series: list[tuple[str, np.ndarray, np.ndarray]],
    best_confusion: tuple[tuple[int, int], tuple[int, int]] | None,
    calibration_curve: list[dict[str, Any]],
    shap_importance: dict[str, float],
    ablation_rows: list[dict[str, Any]],
    subgroup_rows: list[dict[str, Any]],
    spatial_cluster_result: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Render reproducible restricted evaluation charts tagged cleanly by split partition."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # 1. Model comparison (Log loss + ROC-AUC)
    if model_results:
        names = [str(r["model_name"]) for r in model_results]
        losses = [float(r["log_loss"]) for r in model_results]
        aucs = [float(r["roc_auc"] or 0.5) for r in model_results]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        y_pos = np.arange(len(names))
        axes[0].barh(y_pos, losses, color="#2563eb")
        axes[0].set_yticks(y_pos, names)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Log Loss (lower is better)")
        axes[0].set_title(f"{task.upper()} [{split_label}] Log Loss")

        axes[1].barh(y_pos, aucs, color="#059669")
        axes[1].set_yticks(y_pos, [])
        axes[1].invert_yaxis()
        axes[1].set_xlim(0.4, 1.0)
        axes[1].axvline(0.5, linestyle="--", color="#6b7280", linewidth=1)
        axes[1].set_xlabel("ROC-AUC (higher is better)")
        axes[1].set_title(f"{task.upper()} [{split_label}] ROC-AUC")
        paths.append(_save_fig(fig, charts_dir / f"01_{task}_{split_label.lower()}_comparison.png"))

    # 2. ROC & Precision-Recall Curves
    if curve_series:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for label, yt, yp in curve_series:
            if len(np.unique(yt)) < 2:
                continue
            fpr, tpr, _ = roc_curve(yt, yp)
            prec, rec, _ = precision_recall_curve(yt, yp)
            axes[0].plot(fpr, tpr, label=label)
            axes[1].plot(rec, prec, label=label)
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="#9ca3af")
        axes[0].set_title(f"{task.upper()} [{split_label}] ROC Curves")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(fontsize=8)

        axes[1].set_title(f"{task.upper()} [{split_label}] Precision-Recall Curves")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(fontsize=8)
        paths.append(_save_fig(fig, charts_dir / f"02_{task}_{split_label.lower()}_roc_pr.png"))

    # 3. Confusion Matrix & Reliability Calibration Diagram
    if best_confusion is not None or calibration_curve:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        if best_confusion is not None:
            cm_arr = np.array(best_confusion, dtype=int)
            axes[0].imshow(cm_arr, cmap="Blues")
            axes[0].set_xticks([0, 1], ["Pred Loss (0)", "Pred Win (1)"])
            axes[0].set_yticks([0, 1], ["True Loss (0)", "True Win (1)"])
            for r_i in range(2):
                for c_i in range(2):
                    axes[0].text(c_i, r_i, str(cm_arr[r_i, c_i]), ha="center", va="center")
            axes[0].set_title(f"{task.upper()} [{split_label}] Confusion Matrix")
        if calibration_curve:
            axes[1].plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Perfect")
            for c_entry in calibration_curve:
                bins = c_entry.get("bins") or []
                if not bins:
                    continue
                xs = [b["mean_prob"] for b in bins]
                ys = [b["observed_rate"] for b in bins]
                axes[1].plot(
                    xs,
                    ys,
                    marker="o",
                    label=f"{c_entry['method']} (ECE={c_entry['ece_10bin']:.3f})",
                )
            axes[1].set_xlabel("Mean Predicted Probability")
            axes[1].set_ylabel("Observed Win Frequency")
            axes[1].set_title(f"{task.upper()} [{split_label}] Calibration Curve")
            axes[1].legend(fontsize=8)
        paths.append(
            _save_fig(fig, charts_dir / f"03_{task}_{split_label.lower()}_calibration_cm.png")
        )

    # 4. SHAP / Feature Importance & Ablation Delta Log Loss
    if shap_importance or ablation_rows:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        if shap_importance:
            top_items = list(shap_importance.items())[:12]
            fnames = [k for k, _ in top_items]
            fvals = [float(v) for _, v in top_items]
            yp = np.arange(len(fnames))
            axes[0].barh(yp, fvals, color="#7c3aed")
            axes[0].set_yticks(yp, fnames, fontsize=8)
            axes[0].invert_yaxis()
            axes[0].set_xlabel("Mean |Attribution|")
            axes[0].set_title(f"{task.upper()} [{split_label}] Top Feature Attributions")
        if ablation_rows:
            abl = [r for r in ablation_rows if r["dropped_group"] is not None]
            if abl:
                anames = [str(r["dropped_group"]) for r in abl]
                deltas = [float(r["delta_log_loss"]) for r in abl]
                yp = np.arange(len(anames))
                cols = ["#dc2626" if d > 0 else "#16a34a" for d in deltas]
                axes[1].barh(yp, deltas, color=cols)
                axes[1].axvline(0.0, color="#374151", linewidth=1)
                axes[1].set_yticks(yp, anames, fontsize=8)
                axes[1].invert_yaxis()
                axes[1].set_xlabel("Delta Log Loss when Dropped (+ = Group Helps)")
                axes[1].set_title(f"{task.upper()} [{split_label}] Feature Group Ablation")
        paths.append(
            _save_fig(fig, charts_dir / f"04_{task}_{split_label.lower()}_explain_ablation.png")
        )

    # 5. Subgroup & Quality Sensitivity + Runtime Latency
    if subgroup_rows or model_results:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        valid_sub = [r for r in subgroup_rows if r.get("log_loss") is not None][:10]
        if valid_sub:
            snames = [str(r["subgroup"]) for r in valid_sub]
            svals = [float(r["log_loss"]) for r in valid_sub]
            yp = np.arange(len(snames))
            axes[0].barh(yp, svals, color="#ea580c")
            axes[0].set_yticks(yp, snames, fontsize=8)
            axes[0].invert_yaxis()
            axes[0].set_xlabel("Log Loss")
            axes[0].set_title(f"{task.upper()} [{split_label}] Subgroup & Quality Sensitivity")
        timed = [r for r in model_results if float(r.get("fit_seconds") or 0.0) > 0]
        if timed:
            tnames = [str(r["model_name"]) for r in timed]
            fits = [float(r["fit_seconds"]) for r in timed]
            yp = np.arange(len(tnames))
            axes[1].barh(yp, fits, color="#0284c7")
            axes[1].set_yticks(yp, tnames, fontsize=8)
            axes[1].invert_yaxis()
            axes[1].set_xlabel("Training Time (s)")
            axes[1].set_title(f"{task.upper()} Model Training Runtime")
        paths.append(
            _save_fig(fig, charts_dir / f"05_{task}_{split_label.lower()}_subgroups_runtime.png")
        )

    # 6. Spatial Cast-Origin Clusters
    if spatial_cluster_result and spatial_cluster_result.get("top_clusters"):
        clusters = spatial_cluster_result["top_clusters"]
        fig, ax = plt.subplots(figsize=(6.8, 5.8))
        xs = [c["centroid_x_cm"] for c in clusters]
        ys = [c["centroid_y_cm"] for c in clusters]
        sizes = [max(40, min(600, c["support_points"] * 2)) for c in clusters]
        ax.scatter(xs, ys, s=sizes, alpha=0.75, c="#2563eb", edgecolors="#1e3a8a")
        for c in clusters[:8]:
            ax.annotate(
                f"C{c['cluster_id']} (n={c['support_points']})",
                (c["centroid_x_cm"], c["centroid_y_cm"]),
                fontsize=8,
            )
        ax.set_xlabel("GRID X (cm)")
        ax.set_ylabel("GRID Y (cm)")
        map_lbl = spatial_cluster_result.get("map_id", "")
        ax.set_title(f"Cast-Origin HDBSCAN Clusters ({map_lbl}, NOT landings)")
        paths.append(_save_fig(fig, charts_dir / "06_spatial_cast_origin_clusters.png"))

    return tuple(paths)


def generate_phase6_diagnostic_charts(
    *,
    charts_dir: Path,
    cluster_result: dict[str, Any] | None = None,
    anomaly_result: dict[str, Any] | None = None,
    backtest_result: dict[str, Any] | None = None,
    drift_result: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Render reproducible Phase 6 clustering, anomaly, backtest, and drift PNG charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    if cluster_result and cluster_result.get("cluster_profiles"):
        profs = cluster_result["cluster_profiles"]
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        names = [f"C{p['cluster_id']}: {p['descriptive_name'][:28]}" for p in profs]
        sizes = [int(p["size"]) for p in profs]
        yp = np.arange(len(names))
        ax.barh(yp, sizes, color="#4f46e5")
        ax.set_yticks(yp, names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Entity Count")
        ent = str(cluster_result.get("entity", "entity")).upper()
        n_obs = cluster_result.get("observation_count", 0)
        ds_ver = cluster_result.get("dataset_version", "N/A")
        ax.set_title(f"{ent} Behavioral Clusters (n={n_obs}, ds={ds_ver}) | Dev Split Only")
        paths.append(
            _save_fig(fig, charts_dir / f"07_{cluster_result.get('entity', 'entity')}_clusters.png")
        )

    if anomaly_result and anomaly_result.get("anomalies"):
        anoms = anomaly_result["anomalies"]
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        labels = [f"{a['team_name']} ({a['map_id']})" for a in anoms]
        scores = [float(a["isolation_score"]) for a in anoms]
        colors = ["#dc2626" if a["is_isolation_outlier"] else "#64748b" for a in anoms]
        yp = np.arange(len(labels))
        ax.barh(yp, scores, color=colors)
        ax.axvline(0.0, linestyle="--", color="#1f2937", linewidth=1)
        ax.set_yticks(yp, labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("IsolationForest Decision Score (< 0 = Outlier)")
        n_anom_val = anomaly_result.get("validation_team_games", 0)
        ax.set_title(f"Tactical Anomaly Scores [VAL vs TRAIN Baseline, n={n_anom_val}]")
        paths.append(_save_fig(fig, charts_dir / "08_tactical_anomaly_scores.png"))

    if backtest_result and backtest_result.get("folds"):
        folds = backtest_result["folds"]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        xs = [int(f["fold"]) for f in folds]
        lls = [float(f["metrics"]["log_loss"]) for f in folds]
        aucs = [float(f["metrics"]["roc_auc"] or 0.5) for f in folds]
        ax.plot(xs, lls, marker="o", label="Fold Log Loss", color="#2563eb")
        ax.plot(xs, aucs, marker="s", label="Fold ROC-AUC", color="#059669")
        ax.set_xticks(xs)
        ax.set_xlabel("Chronological Walk-Forward Fold")
        ax.set_ylabel("Metric Value")
        ax.set_title(
            f"Walk-Forward Backtest: {backtest_result.get('model_id')} "
            f"(Dev Series={backtest_result.get('dev_series_count')}, Frozen Test Untouched)"
        )
        ax.legend(fontsize=8)
        paths.append(
            _save_fig(fig, charts_dir / f"09_backtest_{backtest_result.get('task', 'model')}.png")
        )

    if drift_result and drift_result.get("feature_drifts"):
        drifts = [d for d in drift_result["feature_drifts"] if d.get("psi") is not None]
        drifts.sort(key=lambda d: float(d["psi"]), reverse=True)
        top_d = drifts[:12]
        if top_d:
            fig, ax = plt.subplots(figsize=(9.5, 4.5))
            fnames = [str(d["feature_name"]) for d in top_d]
            psis = [float(d["psi"]) for d in top_d]
            yp = np.arange(len(fnames))
            ax.barh(yp, psis, color="#d97706")
            ax.axvline(0.15, linestyle="--", color="#f59e0b", label="Warn (0.15)")
            ax.axvline(0.25, linestyle="--", color="#dc2626", label="Critical (0.25)")
            ax.set_yticks(yp, fnames, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Population Stability Index (PSI)")
            ax.set_title(
                f"Feature Drift PSI [{drift_result.get('reference_partition')} -> "
                f"{drift_result.get('evaluation_partition')}] ({drift_result.get('model_id')})"
            )
            ax.legend(fontsize=8)
            paths.append(
                _save_fig(
                    fig, charts_dir / f"10_drift_{drift_result.get('prediction_task', 'model')}.png"
                )
            )

    return tuple(paths)
