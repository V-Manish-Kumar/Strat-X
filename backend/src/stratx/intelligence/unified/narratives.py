"""Deterministic offline evidence-grounded natural-language summaries & report renderers."""

from __future__ import annotations

import csv
import io
from typing import Any

from stratx.intelligence.unified.contracts import (
    ContradictionFinding,
    MapPreparationItem,
    NarrativeSummarySet,
    OpponentScoutingProfile,
    PlayerThreatProfile,
    PredictiveOutlook,
    UnifiedRecommendation,
    UnifiedScoutingReport,
    UnifiedTeamProfile,
)


def build_narrative_summaries(
    *,
    own_profile: UnifiedTeamProfile,
    opponent_profile: UnifiedTeamProfile | None = None,
    opponent_scouting: OpponentScoutingProfile | None = None,
    series_prediction: PredictiveOutlook | None = None,
    map_items: tuple[MapPreparationItem, ...] = (),
    player_threats: tuple[PlayerThreatProfile, ...] = (),
    economy_summary: dict[str, Any] | None = None,
    recommendations: tuple[UnifiedRecommendation, ...] = (),
    contradictions: tuple[ContradictionFinding, ...] = (),
) -> NarrativeSummarySet:
    """Generate deterministic offline prose strictly grounded in computed findings."""
    s_rate = (
        f"{own_profile.series_won}/{own_profile.series_played} series "
        f"({own_profile.series_won / own_profile.series_played:.1%})"
        if own_profile.series_played > 0
        else "0 series"
    )
    team_summary = (
        f"{own_profile.team_name} ({own_profile.team_id}) has {s_rate}, "
        f"{own_profile.games_won}/{own_profile.games_played} games, and "
        f"{own_profile.rounds_won}/{own_profile.rounds_played} rounds under "
        f"{own_profile.source_label.value}."
    )

    if opponent_profile is not None:
        opp_rate = (
            f"{opponent_profile.series_won}/{opponent_profile.series_played} series "
            f"({opponent_profile.series_won / opponent_profile.series_played:.1%})"
            if opponent_profile.series_played > 0
            else "0 series"
        )
        h2h = (
            f"H2H: {opponent_scouting.head_to_head_own_wins}/"
            f"{opponent_scouting.head_to_head_series} series."
            if opponent_scouting is not None
            else ""
        )
        opp_summary = (
            f"Opponent {opponent_profile.team_name} ({opponent_profile.team_id}) holds "
            f"{opp_rate} and {opponent_profile.rounds_won}/{opponent_profile.rounds_played} "
            f"rounds. {h2h}".strip()
        )
    else:
        opp_summary = "No opponent specified; single-team descriptive scouting scope."

    if series_prediction is not None and series_prediction.available:
        p1 = series_prediction.team1_win_probability or 0.5
        pred_summary = (
            f"{series_prediction.context_name} {series_prediction.model_family} estimates "
            f"{p1:.1%} win probability for {series_prediction.team1_id} vs "
            f"{series_prediction.team2_id} (abstain={series_prediction.abstain_recommended})."
        )
    else:
        reason = (
            series_prediction.unavailable_reason
            if series_prediction is not None
            else "No predictive model requested."
        )
        pred_summary = f"Predictive outlook unavailable: {reason}"

    adv_maps = [m.map_id for m in map_items if m.classification == "POTENTIAL_ADVANTAGE"]
    dis_maps = [m.map_id for m in map_items if m.classification == "POTENTIAL_DISADVANTAGE"]
    map_summary = (
        f"Evaluated {len(map_items)} maps: potential advantages={adv_maps or ['none']}, "
        f"potential disadvantages={dis_maps or ['none']}."
    )

    if player_threats:
        top_p = player_threats[0]
        player_summary = (
            f"Top observed threat: {top_p.player_name} (K/D {top_p.kd_ratio or 0:.2f}, "
            f"opening duel {top_p.opening_duel_win_rate or 0:.1%}, "
            f"{top_p.operator_kills} Op kills across {top_p.games_played} games)."
        )
    else:
        player_summary = "No opponent player threat records met minimum scope."

    econ = economy_summary or {}
    econ_cov = econ.get("economy_coverage_fraction")
    econ_summary_txt = (
        f"Freeze-time economy observed across {econ.get('observed_economy_rounds', 0)}/"
        f"{econ.get('total_scoped_rounds', 0)} rounds "
        f"(coverage={econ_cov if econ_cov is not None else 'n/a'})."
    )

    if recommendations:
        top_r = recommendations[0]
        rec_summary = (
            f"Generated {len(recommendations)} deduplicated advisory recommendations; "
            f"top priority ({top_r.priority_breakdown.total_priority_score}/100): {top_r.title}."
        )
    else:
        rec_summary = "No preparation recommendations generated."

    qcov = own_profile.quality_coverage
    lim_summary = (
        f"Quality coverage: {qcov.get('pass_series', 0)} PASS / "
        f"{qcov.get('warning_series', 0)} WARNING series. "
        "Sites, trajectories, map vetoes, and confirmed utility landings remain unsupported."
    )

    exec_summary = (
        f"{team_summary} {opp_summary} {pred_summary} "
        f"Detected {len(contradictions)} conflicts and {len(recommendations)} priorities."
    )
    return NarrativeSummarySet(
        executive_summary=exec_summary,
        team_scouting_summary=team_summary,
        opponent_scouting_summary=opp_summary,
        match_preparation_summary=f"{pred_summary} {map_summary}",
        map_preparation_summary=map_summary,
        player_threat_summary=player_summary,
        economy_summary=econ_summary_txt,
        prediction_explanation_summary=pred_summary,
        recommendation_summary=rec_summary,
        data_limitation_summary=lim_summary,
    )


def render_unified_markdown(report: UnifiedScoutingReport) -> str:
    """Render all 21 required sections of the unified coaching report as Markdown."""
    lines = [
        f"# Unified Intelligence Report: {report.own_team_overview.team_name}",
        "",
        f"- Source: `{report.source_label.value}` | Dataset: `{report.dataset_version}`",
        (
            f"- Generated at: `{report.generated_at}` | "
            f"Historical cutoff: `{report.historical_cutoff or 'NONE (Retrospective)'}`"
        ),
        "",
        "## 1. Executive Summary",
        report.executive_summary,
        "",
        "## 2. Match Context",
        f"```json\n{report.match_context}\n```",
        "",
        "## 3. Own-Team Overview",
        report.narratives.team_scouting_summary,
        "",
        "## 4. Opponent Overview",
        report.narratives.opponent_scouting_summary,
        "",
        "## 5. Predictive Outlook",
        report.narratives.prediction_explanation_summary,
        "",
        "## 6. Prediction Explanations",
        (
            "- Attribution method: "
            f"`{report.prediction_explanations.get('attribution_method', 'unavailable')}`"
        ),
        "",
        "## 7. Map Preparation",
        "| Map | Classification | Own Win Rate | Opp Win Rate | PRE_MAP Prob | Support |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for m in report.map_preparation:
        own_r = f"{m.own_game_win_rate:.1%}" if m.own_game_win_rate is not None else "n/a"
        opp_r = f"{m.opponent_game_win_rate:.1%}" if m.opponent_game_win_rate is not None else "n/a"
        pr = (
            f"{m.pre_map_prediction.team1_win_probability:.1%}"
            if m.pre_map_prediction and m.pre_map_prediction.team1_win_probability is not None
            else "n/a"
        )
        lines.append(
            f"| `{m.map_id}` | {m.classification} | {own_r} | {opp_r} | {pr} | {m.support_tier} |"
        )

    lines.extend(["", "## 8. Player Threats"])
    for p in report.player_threats[:8]:
        lines.append(
            f"- **{p.player_name}** (`{p.player_id}`): K/D `{p.kd_ratio}`, "
            f"DPR `{p.damage_per_round}`, Opening `{p.opening_duel_win_rate}`, "
            f"Op kills `{p.operator_kills}` / poss `{p.operator_possessions}`"
        )

    lines.extend(
        [
            "",
            "## 9. Opening Duel Intelligence",
            f"{report.opening_duel_intelligence}",
            "",
            "## 10. Economy Intelligence",
            report.narratives.economy_summary,
            "",
            "## 11. Post-Plant Intelligence",
            f"{report.post_plant_intelligence}",
            "",
            "## 12. Agent Composition Intelligence",
            f"{report.agent_composition_intelligence}",
            "",
            "## 13. Utility Cast-Origin Summary",
            f"{report.utility_cast_origin_summary}",
            "",
            "## 14. Operator Summary",
            f"{report.operator_summary}",
            "",
            "## 15. Supported Vulnerabilities",
        ]
    )
    for w in report.supported_vulnerabilities[:10]:
        lines.append(
            f"- `{w.get('weakness_id')}` [{w.get('classification')}]: {w.get('rationale')}"
        )

    lines.extend(["", "## 16. Prioritized Recommendations"])
    for rec in report.prioritized_recommendations:
        ev_str = ", ".join(rec.supporting_evidence_ids[:4])
        lines.append(
            f"- **[{rec.priority_breakdown.total_priority_score}/100 | {rec.evidence_strength}] "
            f"{rec.title}**: {rec.suggested_action} *(Evidence: {ev_str})*"
        )

    lines.extend(["", "## 17. Conflicting Evidence"])
    if not report.conflicting_evidence:
        lines.append("- No major inter-component contradictions detected under current filters.")
    for c in report.conflicting_evidence:
        lines.append(f"- **{c.conflict_type}**: {c.summary} — {c.balanced_explanation}")

    lines.extend(
        [
            "",
            "## 18. Data Quality",
            f"{report.data_quality}",
            "",
            "## 19. Limitations",
        ]
    )
    for lim in report.limitations:
        lines.append(f"- {lim}")

    lines.extend(
        [
            "",
            "## 20. Methodology",
            f"{report.methodology}",
            "",
            "## 21. Evidence References",
            f"Recorded `{len(report.evidence_references)}` structured findings.",
            "",
        ]
    )
    return "\n".join(lines)


def render_unified_findings_csv(report: UnifiedScoutingReport) -> str:
    """Export structured unified findings to CSV preserving provenance and uncertainty."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        (
            "finding_id",
            "category",
            "evidence_type",
            "support_tier",
            "observed_value",
            "comparison_baseline",
            "sample_size",
            "independent_series_count",
            "effect_size",
            "historical_cutoff",
            "source_label",
            "dataset_version",
            "statement",
        )
    )
    for f in report.evidence_references:
        writer.writerow(
            (
                f.finding_id,
                f.category,
                f.evidence_type,
                f.support_tier,
                f.observed_value,
                f.comparison_baseline,
                f.sample_size,
                f.independent_series_count,
                f.effect_size,
                f.historical_cutoff or "",
                f.source_label.value,
                f.dataset_version,
                f.statement,
            )
        )
    return buf.getvalue()
