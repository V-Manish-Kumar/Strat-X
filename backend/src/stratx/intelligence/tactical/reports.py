"""Deterministic local renderers for tactical profiles and reports."""

from __future__ import annotations

import csv
import io

from stratx.intelligence.tactical.models import (
    CorpusScoutingReport,
    CorpusTeamOverview,
    TacticalProfile,
    TacticalScoutingReport,
)


def render_markdown(report: TacticalScoutingReport) -> str:
    """Render a stable human-readable report without generating interpretations."""
    profile = report.profile
    lines = [
        f"# Tactical scouting report: {profile.team_name}",
        "",
        f"- Source label: `{report.source_label.value}`",
        f"- Dataset version: `{report.dataset_id}`",
        f"- Completed series / games / rounds: {profile.completed_series_count} / "
        f"{profile.completed_game_count} / {profile.included_round_count}",
        "",
        "## Computed metrics",
        "",
        "| Metric | Value | Numerator / denominator | Sample | Reliability |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for metric in profile.metrics:
        value = "unavailable" if metric.value is None else f"{metric.value:.4f}"
        numerator = "unavailable" if metric.numerator is None else _number(metric.numerator)
        denominator = "unavailable" if metric.denominator is None else _number(metric.denominator)
        lines.append(
            f"| `{metric.name}` | {value} | {numerator} / {denominator} | "
            f"{metric.sample_count} | {metric.reliability} |"
        )
    lines.extend(("", "## Evidence and limitations", ""))
    for limitation in report.limitations:
        lines.append(f"- {limitation}")
    lines.extend(("", "## Unavailable capabilities", ""))
    for capability in profile.capabilities:
        if capability.status in {"BLOCKED_MISSING_DATA", "UNSUPPORTED_INTERNAL_CONTRACT"}:
            lines.append(
                f"- **{capability.capability}** - {capability.status}: {capability.limitation}"
            )
    if report.patterns:
        lines.extend(("", "## Existing rule-screen findings", ""))
        lines.append(
            "These threshold-based findings are screening prompts, not confirmed "
            "tactical weaknesses."
        )
        for pattern in report.patterns:
            lines.append(
                f"- `{pattern.get('pattern_id', 'unknown')}`: {pattern.get('description', '')}"
            )
    lines.append("")
    return "\n".join(lines)


def render_metrics_csv(profile: TacticalProfile) -> str:
    """Render metric rows for spreadsheet inspection, retaining provenance columns."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        (
            "metric",
            "value",
            "numerator",
            "denominator",
            "formula",
            "sample_count",
            "eligible_count",
            "observation_coverage",
            "wilson_95_lower",
            "wilson_95_upper",
            "reliability",
            "source_label",
            "dataset_id",
            "series_ids",
            "match_ids",
            "round_ids",
            "event_ids",
            "limitations",
        )
    )
    for metric in profile.metrics:
        interval = metric.wilson_95_interval
        writer.writerow(
            (
                metric.name,
                _optional(metric.value),
                _optional(metric.numerator),
                _optional(metric.denominator),
                metric.formula,
                metric.sample_count,
                metric.eligible_count,
                _optional(metric.observation_coverage),
                _optional(interval[0] if interval else None),
                _optional(interval[1] if interval else None),
                metric.reliability,
                profile.source_label.value,
                profile.dataset_id,
                ";".join(metric.evidence.series_ids),
                ";".join(metric.evidence.match_ids),
                ";".join(metric.evidence.round_ids),
                ";".join(metric.evidence.event_ids),
                "; ".join(metric.limitations),
            )
        )
    return output.getvalue()


def _number(value: float) -> str:
    return f"{value:g}"


def _optional(value: float | None) -> str:
    return "" if value is None else _number(value)


def render_corpus_markdown(report: CorpusScoutingReport) -> str:
    """Render deterministic full-corpus Markdown scouting report with citations & quality."""
    ov = report.team_overview
    flt_dump = ov.effective_filters.model_dump(
        mode="json", exclude_none=True, exclude_defaults=True
    )
    lines = [
        f"# Tactical Scouting Report: {ov.team_name} (`{ov.team_id}`)",
        "",
        f"- **Executive Summary:** {report.executive_summary}",
        f"- **Source Label:** `{report.source_label.value}` (`{report.dataset_commit_sha[:12]}`)",
        f"- **Effective Filters:** `{flt_dump}`",
        f"- **Quality Coverage:** `PASS={ov.quality_coverage.get('pass_series', 0)}`, "
        f"`WARNING={ov.quality_coverage.get('warning_series', 0)}`, "
        f"`PASS-only round win rate={ov.pass_only_round_win_rate}`",
        "",
        "## Core Metrics",
        "",
        "| Metric | Value | Num / Den | Series | Wilson 95% CI | Clustered 95% CI | "
        "Baseline | h | Reliability |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |",
    ]
    for m in ov.metrics:
        val_s = "N/A" if m.value is None else f"{m.value:.4f}"
        nd_s = f"{_optional(m.numerator)} / {_optional(m.denominator)}"
        w_s = (
            f"[{m.wilson_95_interval[0]:.3f}, {m.wilson_95_interval[1]:.3f}]"
            if m.wilson_95_interval
            else "N/A"
        )
        c_s = (
            f"[{m.clustered_bootstrap_95_interval[0]:.3f}, "
            f"{m.clustered_bootstrap_95_interval[1]:.3f}]"
            if m.clustered_bootstrap_95_interval
            else "N/A"
        )
        b_s = "N/A" if m.baseline_value is None else f"{m.baseline_value:.4f}"
        h_s = "N/A" if m.effect_size_h is None else f"{m.effect_size_h:+.3f}"
        lines.append(
            f"| `{m.name}` | {val_s} | {nd_s} | {m.independent_series_count} | "
            f"{w_s} | {c_s} | {b_s} | {h_s} | {m.reliability} |"
        )

    lines.extend(
        (
            "",
            "## Map Performance",
            "",
            "| Map | Games | Wins | Win % | ATK % | DEF % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for mp in ov.map_breakdown:
        lines.append(
            f"| `{mp.map_id}` | {mp.games_played} | {mp.games_won} | "
            f"{(mp.game_win_rate or 0):.3f} | "
            f"{'N/A' if mp.attack_win_rate is None else f'{mp.attack_win_rate:.3f}'} | "
            f"{'N/A' if mp.defence_win_rate is None else f'{mp.defence_win_rate:.3f}'} |"
        )

    ec = report.economy_analysis
    lines.extend(
        (
            "",
            f"## Economy Analysis ({ec.observed_economy_rounds}/{ec.total_scoped_rounds} observed)",
            "",
            "| Tier / Context | Rounds | Wins | Win % | Mean Loadout | Mean Remaining Money |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for item in (*ec.tiers, *ec.matchup_contexts):
        win_s = "N/A" if item.win_rate is None else f"{item.win_rate:.3f}"
        load_s = "N/A" if item.mean_loadout_value is None else f"{item.mean_loadout_value:.0f}"
        mon_s = "N/A" if item.mean_remaining_money is None else f"{item.mean_remaining_money:.0f}"
        lines.append(
            f"| `{item.category}` | {item.rounds_count} | {item.wins} | "
            f"{win_s} | {load_s} | {mon_s} |"
        )

    pp = report.post_plant_analysis
    lines.extend(
        (
            "",
            "## Post-Plant & Phase Timing",
            "",
            f"- Attack Plant Rate: `{pp.attack_planted_rounds}/{pp.attack_rounds}` "
            f"(`{pp.attack_plant_rate}`)",
            f"- Attack Post-Plant Win Rate: `{pp.attack_post_plant_wins}/"
            f"{pp.attack_planted_rounds}` (`{pp.attack_post_plant_win_rate}`)",
            f"- Defence Post-Plant Wins: `{pp.defence_post_plant_wins}/"
            f"{pp.defence_opponent_planted_rounds}` "
            f"(Defuses: `{pp.defence_post_plant_defuses}`, "
            f"Eliminations: `{pp.defence_post_plant_eliminations}`)",
            f"- Timing (TTP / PP Dur / TTFK): `{pp.mean_time_to_plant_seconds}s` / "
            f"`{pp.mean_post_plant_duration_seconds}s` / "
            f"`{pp.mean_time_to_first_kill_seconds}s`",
        )
    )

    if report.player_profiles:
        lines.extend(
            (
                "",
                "## Historically Attributed Roster",
                "",
                "| Player | Stints | Games | K | D | K/D | DPR | Op K / Poss | Casts/Rd |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            )
        )
        for p in report.player_profiles:
            lines.append(
                f"| `{p.player_name}` (`{p.player_id}`) | {len(p.historical_stints)} | "
                f"{p.games_played} | {p.kills} | {p.deaths} | {p.kd_ratio} | "
                f"{p.damage_per_round} | {p.operator_kills} / {p.operator_possessions} | "
                f"{p.casts_per_round} |"
            )

    if report.weaknesses:
        lines.extend(
            (
                "",
                "## FDR-Screened Weakness Assessment",
                "",
                "| Finding | Status | Team | Baseline | h | FDR q | Rationale |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- |",
            )
        )
        for w in report.weaknesses:
            lines.append(
                f"| `{w.metric_name}` | `{w.classification}` | "
                f"{'N/A' if w.observed_value is None else f'{w.observed_value:.3f}'} | "
                f"{'N/A' if w.baseline_value is None else f'{w.baseline_value:.3f}'} | "
                f"{'N/A' if w.effect_size_h is None else f'{w.effect_size_h:+.3f}'} | "
                f"{'N/A' if w.adjusted_p_value is None else f'{w.adjusted_p_value:.4f}'} | "
                f"{w.rationale} |"
            )

    if report.predictive_intelligence is not None:
        pi = report.predictive_intelligence
        lines.extend(("", "## Predictive Intelligence (Optional ML)", ""))
        if not pi.get("available"):
            lines.append(
                f"- **Status:** Unavailable (`{pi.get('reason', 'No approved model')}`). "
                "Deterministic tactical metrics above remain unaffected."
            )
        else:
            elo_b = pi.get("historical_baseline_elo_win_prob")
            probs_v = pi.get("predicted_probabilities", pi.get("predicted_win_probability"))
            lines.extend(
                (
                    f"- **Model:** `{pi.get('model_id')}` (`{pi.get('model_family')}`, "
                    f"version `{pi.get('model_version')}`, status `{pi.get('promotion_status')}`)",
                    f"- **Mode:** `{pi.get('mode')}`",
                    f"- **Historical Elo Baseline:** `{elo_b}`",
                    f"- **Predicted Probabilities:** `{probs_v}`",
                    f"- **Validation Performance:** `{pi.get('validation_performance')}`",
                    f"- **Limitations:** {pi.get('limitations')}",
                )
            )

    lines.extend(("", "## Unsupported Capabilities", ""))
    for cap in report.unavailable_capabilities:
        lines.append(f"- **{cap['capability']}** (`{cap['status']}`): {cap['reason']}")

    lines.extend(("", "## Limitations", ""))
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def render_corpus_metrics_csv(overview: CorpusTeamOverview | CorpusScoutingReport) -> str:
    """Render full-corpus metrics with clustered intervals and provenance to CSV."""
    target = overview.team_overview if isinstance(overview, CorpusScoutingReport) else overview
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        (
            "metric",
            "value",
            "numerator",
            "denominator",
            "sample_size",
            "independent_series_count",
            "wilson_95_lower",
            "wilson_95_upper",
            "clustered_95_lower",
            "clustered_95_upper",
            "baseline_value",
            "effect_size_h",
            "reliability",
            "source_label",
            "dataset_commit_sha",
            "evidence_series_ids",
        )
    )
    for m in target.metrics:
        w = m.wilson_95_interval
        c = m.clustered_bootstrap_95_interval
        writer.writerow(
            (
                m.name,
                _optional(m.value),
                _optional(m.numerator),
                _optional(m.denominator),
                m.sample_size,
                m.independent_series_count,
                _optional(w[0] if w else None),
                _optional(w[1] if w else None),
                _optional(c[0] if c else None),
                _optional(c[1] if c else None),
                _optional(m.baseline_value),
                _optional(m.effect_size_h),
                m.reliability,
                target.source_label.value,
                target.dataset_commit_sha,
                ";".join(m.evidence_series_ids),
            )
        )
    return output.getvalue()
