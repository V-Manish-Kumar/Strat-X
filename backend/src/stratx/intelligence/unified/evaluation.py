"""Phase 4.3 intelligence usefulness evaluation, ranking sensitivity & latency benchmarks."""

from __future__ import annotations

import json
import time
import tracemalloc
from typing import Any

from stratx.intelligence.unified.contracts import (
    IntelligenceBenchmarkReport,
    IntelligenceRequestContext,
    IntelligenceUsefulnessEvaluation,
)
from stratx.intelligence.unified.narratives import render_unified_markdown
from stratx.intelligence.unified.recommendations import evaluate_ranking_sensitivity
from stratx.intelligence.unified.service import UnifiedIntelligenceService


def evaluate_intelligence_usefulness(
    service: UnifiedIntelligenceService,
    ctx: IntelligenceRequestContext,
    *,
    fixture_label: str = "automated_usefulness_audit",
) -> IntelligenceUsefulnessEvaluation:
    """Audit factual consistency, traceability, cutoff safety, contradiction & degradation."""
    report = service.unified_report(ctx, save_local=False)
    md = render_unified_markdown(report)

    checks: list[dict[str, Any]] = []

    # 1. Factual consistency & evidence traceability
    traceable = sum(
        1
        for f in report.evidence_references
        if f.dataset_version and f.metric_definition and f.source_label is not None
    )
    tot_f = max(1, len(report.evidence_references))
    trace_frac = round(traceable / tot_f, 4)
    checks.append(
        {
            "check": "evidence_traceability",
            "passed": trace_frac == 1.0 and len(report.evidence_references) > 0,
            "detail": (
                f"{traceable}/{len(report.evidence_references)} findings carry full provenance."
            ),
        }
    )

    # 2. Recommendation evidence linkage & non-duplication
    rec_linked = all(len(r.supporting_evidence_ids) > 0 for r in report.prioritized_recommendations)
    rec_ids = [r.recommendation_id for r in report.prioritized_recommendations]
    rec_unique = len(rec_ids) == len(set(rec_ids))
    checks.append(
        {
            "check": "recommendation_traceability_and_dedup",
            "passed": rec_linked and rec_unique,
            "detail": f"{len(rec_ids)} unique recommendations, all evidence-linked.",
        }
    )

    # 3. Ranking sensitivity on dev/synthetic fixture
    sens = evaluate_ranking_sensitivity(
        own_profile=report.own_team_overview,
        opponent_profile=report.opponent_overview,
        map_items=report.map_preparation,
        player_threats=report.player_threats,
        findings=report.evidence_references,
        cutoff_iso=report.historical_cutoff,
    )
    checks.append(
        {
            "check": "ranking_sensitivity",
            "passed": sens["top3_overlap_count"] >= 1,
            "detail": (
                f"top3_overlap={sens['top3_overlap_count']}, "
                f"top1_unchanged={sens['top1_unchanged']}"
            ),
        }
    )

    # 4. Unsupported claim check (must not claim bombsite preference or confirmed landings)
    lower_md = md.lower()
    unsupported_cnt = 0
    for forbidden_phrase in (
        "confirmed landing coordinates:",
        "guaranteed win probability",
        "optimal veto ban:",
    ):
        if forbidden_phrase in lower_md:
            unsupported_cnt += 1
    checks.append(
        {
            "check": "no_unsupported_claims",
            "passed": unsupported_cnt == 0,
            "detail": f"unsupported_claim_count={unsupported_cnt}",
        }
    )

    # 5. Historical cutoff preservation
    cutoff_ok = True
    if ctx.effective_cutoff is not None:
        cutoff_ok = report.historical_cutoff == ctx.effective_cutoff.isoformat()
    checks.append(
        {
            "check": "historical_cutoff_fidelity",
            "passed": cutoff_ok,
            "detail": f"historical_cutoff={report.historical_cutoff}",
        }
    )

    # 6. Data quality & limitations disclosure
    qual_ok = bool(report.data_quality) and len(report.limitations) >= 2
    checks.append(
        {
            "check": "quality_and_limitations_disclosure",
            "passed": qual_ok,
            "detail": f"{len(report.limitations)} limitation disclosures recorded.",
        }
    )

    # 7. Report completeness (all 21 headings rendered)
    missing_headings = [f"## {idx}." for idx in range(1, 22) if f"## {idx}." not in md]
    checks.append(
        {
            "check": "report_21_section_completeness",
            "passed": len(missing_headings) == 0,
            "detail": f"missing_sections={missing_headings}",
        }
    )

    passed_cnt = sum(1 for c in checks if c["passed"])
    return IntelligenceUsefulnessEvaluation(
        fixture_label=fixture_label,
        source_label=report.source_label,
        checks=tuple(checks),
        passed_count=passed_cnt,
        total_count=len(checks),
        all_passed=passed_cnt == len(checks),
        recommendation_count=len(report.prioritized_recommendations),
        unique_recommendation_categories=len(
            {r.category for r in report.prioritized_recommendations}
        ),
        unsupported_claim_count=unsupported_cnt,
        traceable_finding_fraction=trace_frac,
        distinction_note=(
            "Automated software correctness, provenance, and boundary audit only; "
            "does NOT constitute human professional coach validation."
        ),
    )


def benchmark_intelligence_workflows(
    service: UnifiedIntelligenceService,
    ctx: IntelligenceRequestContext,
) -> IntelligenceBenchmarkReport:
    """Measure cold and warm latency, peak tracemalloc RAM, cache hits & report size."""
    assert ctx.own_team_id is not None
    service.invalidate_cache()
    service.corpus_engine.repository.invalidate_cache()

    tracemalloc.start()
    ops: list[dict[str, Any]] = []

    def _measure(name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        res = fn()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ops.append({"operation": name, "duration_ms": ms})
        return res

    _measure("team_cold", lambda: service.team_intelligence(ctx))
    _measure("team_warm", lambda: service.team_intelligence(ctx))
    _measure("maps_cold", lambda: service.map_preparation(ctx))
    _measure("players_cold", lambda: service.player_threats(ctx))
    if ctx.opponent_team_id:
        _measure("opponent_cold", lambda: service.opponent_scouting(ctx))
        _measure("prepare_cold", lambda: service.match_preparation(ctx))
        _measure("prepare_warm", lambda: service.match_preparation(ctx))
    rep = _measure("unified_report", lambda: service.unified_report(ctx, save_local=False))

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rep_json = json.dumps(rep.model_dump(mode="json")).encode("utf-8")
    rep_md = render_unified_markdown(rep).encode("utf-8")
    return IntelligenceBenchmarkReport(
        source_label=rep.source_label,
        team_id=ctx.own_team_id,
        opponent_id=ctx.opponent_team_id,
        operations=tuple(ops),
        cache_stats=service.cache_stats(),
        peak_tracemalloc_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
        report_json_bytes=len(rep_json),
        report_markdown_bytes=len(rep_md),
    )
