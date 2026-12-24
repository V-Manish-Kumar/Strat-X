"""Task 30: Factual Markdown Model Card generator from verified registry metadata."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from stratx.core.config import Settings
from stratx.ml.config import resolve_task_spec
from stratx.ml.corpus_registry import CorpusModelRegistry
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths


def generate_model_card_markdown(
    settings: Settings,
    *,
    model_id: str,
    output_dir: Path | None = None,
    paths: AnalyticalStorePaths | None = None,
    registry_dir: Path | None = None,
) -> Path:
    """Render an auditable Markdown model card from actual registered card & test ledger."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    registry = CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
    card = registry.load_card(model_id)
    spec = resolve_task_spec(card.prediction_task)

    test_history = registry.load_independent_test_history()
    test_entry: dict[str, Any] | None = None
    for item in test_history:
        tasks = item.get("results") or {}
        if card.prediction_task in tasks:
            cand = tasks[card.prediction_task]
            if cand.get("selected_dev_model_id") == model_id:
                test_entry = {
                    "protocol_id": item.get("protocol_id"),
                    "evaluated_at": item.get("evaluated_at"),
                    **cand,
                }

    val_m = card.validation_metrics or {}
    cal_cfg = card.calibration_configuration or {}
    train_cfg = card.training_config or {}

    lines = [
        f"# Model Card: `{card.model_id}`",
        "",
        "## 1. Identity & Governance",
        "",
        f"- **Model ID:** `{card.model_id}`",
        f"- **Model Family:** `{card.model_family}`",
        f"- **Model Version:** `{card.model_version}`",
        f"- **Prediction Task:** `{card.prediction_task}` (`{card.prediction_context}`)",
        f"- **Approval / Lifecycle Status:** `{card.lifecycle_state}`",
        f"- **Source Label:** `{card.source_label}`",
        f"- **Licensing Classification:** `{card.licensing_classification}`",
        f"- **Dataset Commit SHA:** `{card.dataset_commit_sha}`",
        f"- **Split Manifest SHA-256:** `{card.split_manifest_sha256}`",
        f"- **Feature Schema / Attribution:** `{card.feature_schema_version}` / "
        f"`{card.attribution_version}`",
        f"- **Artifact Checksum (SHA-256):** `{card.artifact_sha256}`",
        f"- **Trained At (UTC):** `{card.trained_at.isoformat()}`",
        f"- **Random Seed:** `{card.random_seed}`",
        "",
        "## 2. Model Purpose & Intended Use",
        "",
        f"- **Purpose:** {spec.prediction_objective}",
        "- **Intended Users:** Professional VALORANT coaches, tactical analysts, and "
        "offline match-preparation workflows.",
        f"- **Intended Use:** {spec.intended_coaching_use_case}",
        "- **Prohibited / Unsupported Use:** Live competitive match assistance, game-client "
        "injection, real-time opponent tracking, automated gameplay controls, or causal claims.",
        "",
        "## 3. Training Data, Target & Feature Definitions",
        "",
        f"- **Unit of Prediction:** {spec.unit_of_prediction}",
        f"- **Target Definition:** `{spec.target_variable}` ({spec.target_label_source})",
        f"- **Prediction Timestamp Boundary:** {spec.prediction_timestamp}",
        f"- **Training / Validation Rows:** `{train_cfg.get('train_rows', 'N/A')}` / "
        f"`{train_cfg.get('validation_rows', 'N/A')}`",
        f"- **Numeric Features ({len(card.numeric_features)}):** "
        f"`{', '.join(card.numeric_features[:12])}"
        f"{'...' if len(card.numeric_features) > 12 else ''}`",
        f"- **Categorical Features ({len(card.categorical_features)}):** "
        f"`{', '.join(card.categorical_features) or 'None'}`",
        f"- **Hyperparameters:** `{card.training_config.get('hyperparameters', {})}`",
        "",
        "## 4. Evaluation Methodology & Actual Results",
        "",
        f"- **Evaluation Methodology:** {spec.evaluation_methodology}",
        f"- **Reference Baseline:** {spec.baseline_model}",
        "",
        "### Validation Partition Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Sample Count | {val_m.get('sample_count', 'N/A')} |",
        f"| Series Count | {val_m.get('series_count', 'N/A')} |",
        f"| Accuracy | {val_m.get('accuracy', 'N/A')} |",
        f"| Balanced Accuracy | {val_m.get('balanced_accuracy', 'N/A')} |",
        f"| Precision / Recall / F1 | {val_m.get('precision', 'N/A')} / "
        f"{val_m.get('recall', 'N/A')} / {val_m.get('f1', 'N/A')} |",
        f"| ROC-AUC | {val_m.get('roc_auc', 'N/A')} |",
        f"| PR-AUC | {val_m.get('pr_auc', 'N/A')} |",
        f"| Log Loss | {val_m.get('log_loss', 'N/A')} |",
        f"| Brier Score | {val_m.get('brier_score', 'N/A')} |",
        f"| ECE (10-bin) | {val_m.get('ece_10bin', 'N/A')} |",
        f"| Fit Duration (s) | {val_m.get('fit_seconds', 'N/A')} |",
        "",
        "### Calibration Status",
        "",
        f"- **Method:** `{cal_cfg.get('method', 'uncalibrated')}`",
        f"- **Validation 10-Bin ECE:** `{cal_cfg.get('ece_10bin', 'N/A')}`",
        "",
    ]

    if test_entry is not None:
        tm = test_entry.get("test_metrics") or {}
        lines.extend(
            [
                "### Recorded Independent Test Evaluation (Single Controlled Pass)",
                "",
                f"- **Protocol ID:** `{test_entry.get('protocol_id')}` "
                f"(`{test_entry.get('evaluated_at')}`)",
                f"- **Test Rows / Series:** `{test_entry.get('test_rows')}` / "
                f"`{test_entry.get('test_series')}`",
                f"- **Accuracy:** `{tm.get('accuracy')}` (95% CI: `{tm.get('accuracy_ci_95')}`)",
                f"- **ROC-AUC / PR-AUC:** `{tm.get('roc_auc')}` / `{tm.get('pr_auc')}`",
                f"- **Log Loss:** `{tm.get('log_loss')}` (95% CI: `{tm.get('log_loss_ci_95')}`)",
                f"- **Brier Score / ECE:** `{tm.get('brier_score')}` / `{tm.get('ece_10bin')}`",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "### Independent Test Evaluation",
                "",
                "- **Status:** Frozen `123`-series test split untouched for this model.",
                "",
            ]
        )

    lines.extend(
        [
            "## 5. Generalization Limitations, Failure Modes & Data Governance",
            "",
        ]
    )
    for lim in card.limitations:
        lines.append(f"- {lim}")
    for lim in spec.known_limitations:
        if lim not in card.limitations:
            lines.append(f"- {lim}")
    lines.extend(
        [
            "- **Data Governance:** Derived from proprietary `GRID_STL_OFFICIAL` hackathon data "
            "(`stl-hackathon-2026-grid-starter`). Local evaluation only; no external "
            "redistribution or post-hackathon commercial deployment.",
            "",
        ]
    )

    target_dir = output_dir or settings.resolve_path("docs/MODEL_CARDS")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{card.model_id}.md"
    tmp = target_dir / f".{card.model_id}.md.tmp.{os.getpid()}"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path
