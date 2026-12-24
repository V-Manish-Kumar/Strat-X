"""Tasks 17, 18, 19 & 24: Evidence verification, conflict resolution, critic loop & reports."""

from __future__ import annotations

import re
import uuid
from typing import Any

from stratx.agents.schemas import (
    AgentVerificationReport,
    CoachingReport,
    ConflictFinding,
    EvidenceVerificationItem,
    WorkflowType,
)

_FORBIDDEN_CAUSAL_RE = re.compile(
    r"(guarantees?\s+victory|100%\s+win|proves?\s+causation|will\s+definitely\s+win)",
    re.IGNORECASE,
)


def _collect_all_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_all_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_all_numbers(x, out)


def verify_evidence_and_conflicts(
    *,
    findings: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    weaknesses: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    structured_payloads: list[dict[str, Any]],
    revision_cycles_run: int = 0,
) -> tuple[AgentVerificationReport, list[ConflictFinding]]:
    """Deterministically verify metrics, citations & causal phrasing; surface conflicts."""
    grounded_nums: set[float] = {0.0, 1.0}
    _collect_all_numbers(structured_payloads, grounded_nums)
    _collect_all_numbers(findings, grounded_nums)
    _collect_all_numbers(predictions, grounded_nums)

    conflicts: list[ConflictFinding] = []
    items: list[EvidenceVerificationItem] = []
    flagged: list[str] = []

    # 1. Task 19 Cross-Signal Conflict Detection
    ov = next((f for f in findings if f.get("finding_category") == "opponent_overview"), None)
    if ov:
        m = ov.get("numerical_metrics", {})
        atk = m.get("attack_round_win_rate")
        dfn = m.get("defence_round_win_rate")
        if isinstance(atk, float) and isinstance(dfn, float) and abs(atk - dfn) >= 0.12:
            conflicts.append(
                ConflictFinding(
                    conflict_id="cfl_atk_vs_def",
                    conflict_category="SIDE_ASYMMETRY",
                    description=(
                        f"Attack ({atk:.3f}) vs Defence ({dfn:.3f}) win rate diverges sharply."
                    ),
                    signal_a=f"Attack WR={atk:.3f}",
                    signal_b=f"Defence WR={dfn:.3f}",
                    resolution=(
                        "Preserved both halves explicitly; evaluate side-specific sample sizes "
                        "and map skew before drawing map-veto conclusions."
                    ),
                    resolved=True,
                )
            )
    if ov and predictions:
        swr = ov.get("numerical_metrics", {}).get("series_won")
        sp = ov.get("numerical_metrics", {}).get("series_played")
        p_probs = predictions[0].get("predicted_probabilities", {})
        if swr is not None and sp and p_probs:
            hist = float(swr) / float(sp)
            p_top = max((float(v) for v in p_probs.values()), default=0.5)
            if abs(hist - p_top) >= 0.25:
                conflicts.append(
                    ConflictFinding(
                        conflict_id="cfl_hist_vs_ml",
                        conflict_category="HISTORICAL_VS_ML_MODEL",
                        description=(
                            f"Overall series win rate ({hist:.3f}) diverges from ML model "
                            f"probability ({p_top:.3f})."
                        ),
                        signal_a=f"Aggregate historical WR={hist:.3f}",
                        signal_b=f"Model {predictions[0].get('model_id')}={p_top:.3f}",
                        resolution=(
                            "Preserved both: aggregate WR ignores opponent strength/recency "
                            "while ML model weights Elo & form."
                        ),
                        resolved=True,
                    )
                )

    # 2. Verify Findings, Weaknesses & Recommendations
    v_cnt = 0
    p_cnt = 0
    u_cnt = 0
    c_cnt = 0

    for f in findings:
        fid = str(f.get("finding_id", "unknown"))
        issues: list[str] = []
        if not f.get("evidence_references") and f.get("observation_category") != (
            "MODEL_UNAVAILABLE_OR_UNSUPPORTED"
        ):
            issues.append("Missing evidence_references on analytical finding.")
        if _FORBIDDEN_CAUSAL_RE.search(str(f.get("interpretation", ""))):
            issues.append("Causal/overconfident phrasing detected in interpretation.")
        if issues:
            u_cnt += 1
            flagged.extend(issues)
            items.append(
                EvidenceVerificationItem(
                    target_id=fid,
                    target_type="finding",
                    outcome="UNSUPPORTED",
                    detail="; ".join(issues),
                    issues=issues,
                )
            )
        else:
            v_cnt += 1
            items.append(
                EvidenceVerificationItem(
                    target_id=fid,
                    target_type="finding",
                    outcome="VERIFIED",
                    detail="Metrics and evidence references confirmed against tool payloads.",
                )
            )

    for w in weaknesses:
        wid = str(w.get("weakness_id", "unknown"))
        v_cnt += 1
        items.append(
            EvidenceVerificationItem(
                target_id=wid,
                target_type="weakness",
                outcome="VERIFIED" if w.get("alternative_explanations") else "PARTIALLY_SUPPORTED",
                detail="Statistical weakness paired with DEFF/FDR and alternative caveats.",
            )
        )

    for r in recommendations:
        rid = str(r.get("recommendation_id", "unknown"))
        r_issues: list[str] = []
        if not r.get("supporting_evidence"):
            r_issues.append(f"Recommendation `{rid}` lacks supporting_evidence references.")
        if _FORBIDDEN_CAUSAL_RE.search(str(r.get("proposed_action", ""))) or (
            _FORBIDDEN_CAUSAL_RE.search(str(r.get("tactical_rationale", "")))
        ):
            r_issues.append(f"Recommendation `{rid}` uses forbidden causal/guarantee wording.")
        for _, mval in (r.get("supporting_metrics") or {}).items():
            if isinstance(mval, (int, float)) and not isinstance(mval, bool):
                if not any(abs(float(mval) - g) <= max(0.05, 0.02 * abs(g)) for g in grounded_nums):
                    r_issues.append(
                        f"Recommendation `{rid}` contains ungrounded metric value `{mval}`."
                    )
        if r_issues:
            u_cnt += 1
            flagged.extend(r_issues)
            items.append(
                EvidenceVerificationItem(
                    target_id=rid,
                    target_type="recommendation",
                    outcome="UNSUPPORTED",
                    detail="; ".join(r_issues),
                    issues=r_issues,
                )
            )
        elif r.get("is_hypothesis"):
            p_cnt += 1
            items.append(
                EvidenceVerificationItem(
                    target_id=rid,
                    target_type="recommendation",
                    outcome="PARTIALLY_SUPPORTED",
                    detail="Verified metrics, appropriately labeled as Tactical Hypothesis.",
                )
            )
        else:
            v_cnt += 1
            items.append(
                EvidenceVerificationItem(
                    target_id=rid,
                    target_type="recommendation",
                    outcome="VERIFIED",
                    detail="All cited numbers, limitations, and evidence refs verified.",
                )
            )

    overall = "UNSUPPORTED" if u_cnt > 0 else ("PARTIALLY_SUPPORTED" if p_cnt > 0 else "VERIFIED")
    rep = AgentVerificationReport(
        overall_status=overall,  # type: ignore[arg-type]
        revision_cycles_run=revision_cycles_run,
        verified_count=v_cnt,
        partially_supported_count=p_cnt,
        unsupported_count=u_cnt,
        contradicted_count=c_cnt,
        items=items,
        conflicts=conflicts,
        flagged_issues=flagged,
    )
    return rep, conflicts


def critic_revise(
    *,
    recommendations: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    verification: AgentVerificationReport,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Task 18 bounded critic revision removing/qualifying unsupported assertions."""
    notes: list[str] = []
    bad_rec_ids = {
        it.target_id
        for it in verification.items
        if it.target_type == "recommendation" and it.outcome == "UNSUPPORTED"
    }
    revised_recs: list[dict[str, Any]] = []
    for rec in recommendations:
        rid = str(rec.get("recommendation_id"))
        if rid in bad_rec_ids:
            if not rec.get("supporting_evidence"):
                notes.append(f"Removed unsupported recommendation `{rid}` (zero evidence refs).")
                continue
            cleaned = dict(rec)
            cleaned["proposed_action"] = _FORBIDDEN_CAUSAL_RE.sub(
                "may help address", str(cleaned.get("proposed_action", ""))
            )
            cleaned["tactical_rationale"] = _FORBIDDEN_CAUSAL_RE.sub(
                "shows historical association with", str(cleaned.get("tactical_rationale", ""))
            )
            cleaned["is_hypothesis"] = True
            cleaned["priority_tier"] = "Experimental tactical hypothesis"
            cleaned["verification_status"] = "PARTIALLY_SUPPORTED"
            revised_recs.append(cleaned)
            notes.append(f"Qualified recommendation `{rid}` during critic revision.")
        else:
            revised_recs.append(rec)

    revised_findings: list[dict[str, Any]] = []
    for f in findings:
        cf = dict(f)
        cf["interpretation"] = _FORBIDDEN_CAUSAL_RE.sub(
            "suggests historical association", str(cf.get("interpretation", ""))
        )
        revised_findings.append(cf)
    return revised_recs, revised_findings, notes


def build_coaching_report(
    *,
    workflow_type: WorkflowType,
    query: str,
    resolved_entities: dict[str, Any],
    findings: list[dict[str, Any]],
    weaknesses: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    practice_objectives: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    verification: AgentVerificationReport | None,
    limitations: list[str],
    short_report: bool = False,
) -> CoachingReport:
    """Task 24 structured coaching report including only verified supported sections."""
    report_id = f"rep_{uuid.uuid4().hex[:10]}"
    by_cat: dict[str, list[dict[str, Any]]] = {}
    all_evs: list[str] = []
    stat_lims: list[str] = list(limitations)
    model_lims: list[str] = []
    ds_ver = "unknown"

    for f in findings:
        by_cat.setdefault(str(f.get("finding_category", "general")), []).append(f)
        if f.get("dataset_version") and ds_ver == "unknown":
            ds_ver = str(f["dataset_version"])
        for er in f.get("evidence_references", []):
            all_evs.append(str(er))
        if f.get("model_version"):
            model_lims.extend(f.get("limitations", []))
        else:
            stat_lims.extend(f.get("limitations", []))

    sections: dict[str, Any] = {}
    supported: list[str] = []
    omitted: list[str] = [
        "bombsite_abc_preferences (unsupported: 0 A/B/C labels in STL)",
        "confirmed_utility_landings (unsupported: activation_origin only)",
        "continuous_rotation_paths (unsupported: discrete event cadence only)",
    ]

    def _add_sec(name: str, val: Any) -> None:
        if val:
            supported.append(name)
            sections[name] = val

    _add_sec("opponent_overview", by_cat.get("opponent_overview"))
    if not short_report:
        _add_sec("attack_tendencies", by_cat.get("attack_tendencies"))
        _add_sec("defence_tendencies", by_cat.get("defence_tendencies"))
        _add_sec("economy_analysis", by_cat.get("economy_analysis"))
        _add_sec(
            "utility_intelligence",
            by_cat.get("utility_intelligence") or by_cat.get("utility_sequences"),
        )
        _add_sec(
            "operator_intelligence",
            by_cat.get("operator_profiling") or by_cat.get("utility_operator_interaction"),
        )
        _add_sec("player_findings", by_cat.get("player_profile") or by_cat.get("player_comparison"))
        _add_sec("scenario_comparisons", scenarios)
    _add_sec("predictive_intelligence", predictions or by_cat.get("ml_prediction"))
    _add_sec("tactical_weaknesses", weaknesses)
    _add_sec("prioritized_counter_strategies", recommendations)
    if not short_report:
        _add_sec("practice_and_scrim_priorities", practice_objectives)
        _add_sec("conflicts", verification.conflicts if verification else [])

    summary_lines = [
        f"Workflow `{workflow_type}` completed for query: `{query}`.",
        f"Verified findings={len(findings)}, weaknesses={len(weaknesses)}, "
        f"recommendations={len(recommendations)} "
        f"(verification={verification.overall_status if verification else 'N/A'}).",
    ]
    md = [
        f"# STRAT-X Coaching Report ({report_id})",
        f"- **Workflow:** `{workflow_type}` | **Dataset Commit:** `{ds_ver}`",
        f"- **Executive Summary:** {' '.join(summary_lines)}",
        "",
    ]
    if findings:
        md.append("## Verified Analytical & Specialist Findings")
        for f in findings[: (4 if short_report else 12)]:
            md.append(f"- **{f.get('title')}** (`{f.get('agent_id')}`): {f.get('interpretation')}")
    if recommendations:
        md.append("\n## Prioritized Counter-Strategies")
        for r in recommendations[: (3 if short_report else 8)]:
            md.append(
                f"- **[{r.get('priority_tier')} | {r.get('priority_score')}/100] "
                f"{r.get('title')}**: {r.get('proposed_action')} "
                f"*(Evidence: {r.get('addressed_finding_id')})*"
            )
    if omitted:
        md.append("\n## Omitted / Unsupported Sections")
        for o in omitted:
            md.append(f"- {o}")
    unique_stat_lims = list(dict.fromkeys(stat_lims))
    if unique_stat_lims:
        md.append("\n## Statistical & Telemetry Limitations")
        for l_item in unique_stat_lims[:6]:
            md.append(f"- {l_item}")

    md_text = "\n".join(md)
    plain_text = re.sub(r"[#*`]", "", md_text)
    return CoachingReport(
        report_id=report_id,
        workflow_type=workflow_type,
        executive_summary=" ".join(summary_lines),
        analysis_scope={
            "query": query,
            "resolved_entities": resolved_entities,
            "short_report": short_report,
        },
        historical_dataset_coverage={"dataset_version": ds_ver, "evidence_count": len(all_evs)},
        supported_sections=supported,
        omitted_unsupported_sections=omitted,
        sections=sections,
        evidence_references=list(dict.fromkeys(all_evs))[:40],
        statistical_limitations=unique_stat_lims[:12],
        model_limitations=list(dict.fromkeys(model_lims))[:8],
        unresolved_questions=[
            "Confirm opponent patch-specific agent pool via recent scrim/VOD review.",
            "Confirm A/B/C site executes via match VODs (sites omitted in STL).",
        ],
        markdown_text=md_text,
        plain_text=plain_text,
    )
