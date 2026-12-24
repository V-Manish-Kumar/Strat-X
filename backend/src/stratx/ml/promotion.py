"""Task 26: Transparent model promotion criteria and auditable approval gate."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError
from stratx.ml.config import PROMOTION_THRESHOLDS
from stratx.ml.contracts import PromotionDecision, PromotionStatus
from stratx.ml.corpus_contexts import PredictionTask, load_context_splits
from stratx.ml.corpus_models import evaluate_task_baselines
from stratx.ml.corpus_registry import CorpusModelRegistry
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.temporal_validation import run_leakage_audit
from stratx.storage.analytical.connection import AnalyticalStorePaths, resolve_analytical_paths


def evaluate_promotion_eligibility(
    settings: Settings,
    *,
    model_id: str,
    paths: AnalyticalStorePaths | None = None,
    registry_dir: Path | None = None,
    apply: bool = False,
) -> PromotionDecision:
    """Verify objective promotion gates before approving a model for inference."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    registry = CorpusModelRegistry(registry_dir or (resolved_paths.root / "ml_registry"))
    manager = FeatureStoreManager(settings, paths=resolved_paths)

    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    try:
        card, _ = registry.load_bundle(model_id, allow_incompatible=False)
        checks.append(
            {
                "check": "artifact_integrity_and_schema",
                "passed": True,
                "detail": card.artifact_sha256[:16],
            }
        )
    except DataValidationError as exc:
        return PromotionDecision(
            model_id=model_id,
            prediction_task="unknown",
            previous_status="UNKNOWN",
            new_status="REJECTED",
            approved=False,
            checks=(
                {"check": "artifact_integrity_and_schema", "passed": False, "detail": str(exc)},
            ),
            blocking_reasons=(str(exc),),
            evaluated_at=datetime.now(UTC),
        )

    prev_status = card.lifecycle_state
    thresh = PROMOTION_THRESHOLDS.get(card.prediction_task, PROMOTION_THRESHOLDS["series"])

    # 1. Legitimate non-synthetic source check
    non_syn = card.source_label != "SYNTHETIC"
    checks.append(
        {
            "check": "legitimate_non_synthetic_data",
            "passed": non_syn,
            "detail": f"source_label={card.source_label}",
        }
    )
    if thresh.requires_legitimate_non_synthetic_data and not non_syn:
        blockers.append("Models trained on SYNTHETIC fixtures cannot be promoted for inference.")

    # 2. Automated leakage audit
    audit = run_leakage_audit(manager)
    checks.append(
        {
            "check": "leakage_audit_14_checks",
            "passed": audit.passed,
            "detail": f"{sum(1 for c in audit.checks if c.passed)}/{len(audit.checks)} passed",
        }
    )
    if thresh.requires_leakage_audit_pass and not audit.passed:
        blockers.append("Automated temporal leakage audit did not pass 100%.")

    # 3. Minimum validation coverage
    val_m = card.validation_metrics or {}
    val_series = int(val_m.get("series_count") or 0)
    cov_ok = val_series >= thresh.min_validation_series
    checks.append(
        {
            "check": "validation_series_coverage",
            "passed": cov_ok,
            "detail": f"validation_series={val_series} >= {thresh.min_validation_series}",
        }
    )
    if not cov_ok:
        blockers.append(
            f"Validation coverage ({val_series}) below min ({thresh.min_validation_series})."
        )

    # 4. Baseline comparison check
    val_ll = float(val_m.get("log_loss", 99.0))
    baseline_ok = True
    baseline_detail = "No supervised baseline table for task"
    if card.prediction_task in {"series", "map", "round", "economy"}:
        task_typed: PredictionTask = card.prediction_task  # type: ignore[assignment]
        splits = load_context_splits(manager, task_typed, include_test=False)
        baselines = evaluate_task_baselines(
            splits, eval_split="validation", random_seed=card.random_seed, n_jobs=1
        )
        non_ml_baselines = [b for b in baselines if b.model_family == "baseline"]
        best_base = min(non_ml_baselines or list(baselines), key=lambda b: b.log_loss)
        baseline_ok = (
            val_ll <= best_base.log_loss + thresh.max_allowed_log_loss_margin_above_baseline
        )
        baseline_detail = (
            f"model_val_log_loss={val_ll:.4f} vs best_baseline({best_base.model_name})="
            f"{best_base.log_loss:.4f}"
        )
    checks.append(
        {"check": "beats_historical_baseline", "passed": baseline_ok, "detail": baseline_detail}
    )
    if thresh.requires_baseline_improvement and not baseline_ok:
        blockers.append(f"Model did not outperform historical baseline ({baseline_detail}).")

    # 5. Calibration check
    cal_ok = True
    ece_val = val_m.get("ece_10bin")
    if thresh.max_allowed_ece is not None:
        cal_ok = ece_val is not None and float(ece_val) <= thresh.max_allowed_ece
    checks.append(
        {
            "check": "calibration_ece_threshold",
            "passed": cal_ok,
            "detail": f"ece_10bin={ece_val} <= {thresh.max_allowed_ece}",
        }
    )
    if not cal_ok:
        blockers.append(f"Calibration ECE ({ece_val}) exceeds {thresh.max_allowed_ece}.")

    # 6. Documented limitations
    lims_ok = len(card.limitations) >= 1
    checks.append(
        {
            "check": "documented_limitations",
            "passed": lims_ok,
            "detail": f"limitations_count={len(card.limitations)}",
        }
    )
    if not lims_ok:
        blockers.append("Model card lacks documented limitations.")

    approved = len(blockers) == 0
    new_status: PromotionStatus = "APPROVED_FOR_INFERENCE" if (approved and apply) else prev_status
    if apply and not approved:
        new_status = "CANDIDATE" if prev_status in {"EXPERIMENTAL", "CANDIDATE"} else "REJECTED"

    if apply and new_status != prev_status:
        registry.update_state(model_id, new_status)
        registry.log_experiment(
            {
                "event": "promotion_gate",
                "model_id": model_id,
                "previous_status": prev_status,
                "new_status": new_status,
                "approved": approved,
                "blocking_reasons": blockers,
            }
        )

    return PromotionDecision(
        model_id=model_id,
        prediction_task=card.prediction_task,
        previous_status=prev_status,
        new_status=new_status,
        approved=approved,
        checks=tuple(checks),
        blocking_reasons=tuple(blockers),
        evaluated_at=datetime.now(UTC),
    )
