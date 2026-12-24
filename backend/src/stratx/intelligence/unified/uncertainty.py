"""Unified uncertainty classification, quality disclosure, and calibration bounds."""

from __future__ import annotations

from typing import Any

from stratx.intelligence.unified.contracts import (
    EvidenceSupportTier,
    UncertaintyOverview,
)

SUPPORT_TIER_RULES: dict[str, str] = {
    "STRONGLY_SUPPORTED": (
        "independent_series_count >= 5, sample_size >= 30 (or >= 8 maps/series), "
        "and non-warning majority or confirmed statistical support."
    ),
    "MODERATELY_SUPPORTED": (
        "independent_series_count >= 3 and sample_size >= 15 (or >= 4 maps/series)."
    ),
    "PRELIMINARY": (
        "independent_series_count >= 2 and sample_size >= 5; directional only, requires review."
    ),
    "INSUFFICIENT_EVIDENCE": (
        "sample_size > 0 but fewer than 2 independent series or below minimum sample threshold."
    ),
    "NOT_ASSESSABLE": ("Zero eligible observations or required telemetry absent."),
}


def classify_evidence_support(
    *,
    sample_size: int,
    independent_series_count: int,
    is_series_or_map_level: bool = False,
    warning_fraction: float | None = None,
) -> EvidenceSupportTier:
    """Assign documented support tier cleanly without fabricating confidence percentages."""
    if sample_size <= 0 or independent_series_count <= 0:
        return "NOT_ASSESSABLE"
    if is_series_or_map_level:
        if independent_series_count >= 8 and sample_size >= 8:
            tier: EvidenceSupportTier = "STRONGLY_SUPPORTED"
        elif independent_series_count >= 4 and sample_size >= 4:
            tier = "MODERATELY_SUPPORTED"
        elif independent_series_count >= 2 and sample_size >= 2:
            tier = "PRELIMINARY"
        else:
            return "INSUFFICIENT_EVIDENCE"
    else:
        if independent_series_count >= 5 and sample_size >= 30:
            tier = "STRONGLY_SUPPORTED"
        elif independent_series_count >= 3 and sample_size >= 15:
            tier = "MODERATELY_SUPPORTED"
        elif independent_series_count >= 2 and sample_size >= 5:
            tier = "PRELIMINARY"
        else:
            return "INSUFFICIENT_EVIDENCE"

    if warning_fraction is not None and warning_fraction >= 0.85 and tier == "STRONGLY_SUPPORTED":
        return "MODERATELY_SUPPORTED"
    return tier


def build_uncertainty_overview(
    *,
    quality_coverage: dict[str, Any],
    series_count: int,
    sample_size: int,
    model_card: dict[str, Any] | None = None,
    evidence_completeness: float | None = None,
) -> UncertaintyOverview:
    """Construct unified uncertainty disclosure keeping bounds clearly separated."""
    total_s = int(quality_coverage.get("total_series") or series_count or 0)
    warn_s = int(quality_coverage.get("warning_series") or 0)
    warn_frac = (warn_s / total_s) if total_s > 0 else None
    tier = classify_evidence_support(
        sample_size=sample_size,
        independent_series_count=series_count,
        is_series_or_map_level=False,
        warning_fraction=warn_frac,
    )

    cal_lims: list[str] = [
        "Phase 4.2 subgroup audit observed lower series accuracy on WARNING-quality "
        "series (66.67% vs 83.33% PASS) and changed/unknown rosters (67.50% vs 74.70% stable).",
        "Subgroup differences are descriptive limitations, not causal effects or rescaled weights.",
    ]
    if model_card is not None:
        val_m = model_card.get("validation_metrics") or {}
        ece = val_m.get("ece_10bin")
        brier = val_m.get("brier_score")
        cal_cfg = model_card.get("calibration_configuration") or {}
        cal_method = cal_cfg.get("method", "unknown")
        cal_lims.append(
            f"Active model `{model_card.get('model_id')}` uses `{cal_method}` train-OOF "
            f"calibration (validation ECE={ece}, Brier={brier}); probabilities reflect historical "
            "statistical associations and degrade under cold-start or roster shifts."
        )
    else:
        cal_lims.append(
            "No active Phase 4.2 corpus ML card loaded for this request; output relies on "
            "descriptive analytics and statistical intervals only."
        )

    return UncertaintyOverview(
        statistical_intervals_note=(
            "Round-level metrics report both Wilson 95% intervals and series-cluster bootstrap "
            "95% intervals; vulnerability screening uses Taylor-linearized series-cluster variance "
            "with Benjamini-Hochberg FDR to avoid anti-conservative independent-round p-values."
        ),
        model_probabilities_note=(
            "Model win probabilities (PRE_SERIES / PRE_MAP) are calibrated binary predictions from "
            "frozen Phase 4.2 models and are strictly distinct from descriptive win rates."
        ),
        calibration_limitations=tuple(cal_lims),
        evidence_completeness_fraction=evidence_completeness,
        sample_reliability_tier=tier,
        data_quality_summary=dict(quality_coverage),
        recommendation_priority_note=(
            "Recommendation priority scores (0-100) are transparent heuristic rankings over "
            "evidence strength, effect size, series count, recency, and quality—never calibrated "
            "win probabilities or statistical confidence percentages."
        ),
        support_tier_rules=dict(SUPPORT_TIER_RULES),
    )
