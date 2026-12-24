"""Deterministic text renderers for specialist reports."""

from __future__ import annotations

from stratx.intelligence.specialized.models import OperatorReport, UtilityReport


def render_utility_markdown(report: UtilityReport) -> str:
    summary = report.summary
    lines = [
        "# Utility observation report",
        "",
        f"- Source: `{summary.source_label.value}`",
        f"- Dataset: `{summary.dataset_id}`",
        f"- Activations observed: {summary.activation_count}",
        f"- Rounds with recorded activation: {summary.rounds_with_recorded_activation}",
        f"- Eligible rounds with declared complete feed: {summary.eligible_round_count}",
        f"- Activation coverage declaration: `{summary.coverage_status.value}`",
        "- Median seconds from internal round start: "
        f"{_value(summary.median_seconds_from_round_start)}",
        "",
        "## Temporal activation pairs",
        "",
    ]
    if report.sequences:
        lines.extend(
            (
                "| First | Next | Occurrences | Median gap (seconds) | Classification |",
                "| --- | --- | ---: | ---: | --- |",
            )
        )
        for finding in report.sequences:
            lines.append(
                f"| `{finding.first_ability_id}` | `{finding.second_ability_id}` | "
                f"{finding.occurrences} | {_value(finding.median_seconds_between)} | "
                f"{finding.classification} |"
            )
    else:
        lines.append("No ordered activation pairs were observed within the configured window.")
    lines.extend(("", "## Coordinate observation categories", ""))
    if report.placement_observations:
        for item in report.placement_observations:
            lines.append(
                f"- `{item.observation_kind}` in `{item.coordinate_system_id}`: "
                f"{item.observation_count} records ({item.distinct_positions} distinct coordinate "
                "tuples); not a map heatmap."
            )
    else:
        lines.append("No coordinate observations were supplied.")
    lines.extend(("", "## Limitations", ""))
    lines.extend(f"- {limitation}" for limitation in summary.limitations)
    lines.extend(f"- {limitation}" for limitation in report.unavailable_capabilities)
    lines.append("")
    return "\n".join(lines)


def render_operator_markdown(report: OperatorReport) -> str:
    profile = report.profile
    lines = [
        "# Operator observation profile",
        "",
        f"- Source: `{profile.source_label.value}`",
        f"- Dataset: `{profile.dataset_id}`",
        f"- Exact weapon identifier: `{profile.operator_weapon_id}`",
        f"- Metadata: {profile.weapon_metadata_source} ({profile.weapon_metadata_version}), "
        f"patch `{profile.game_patch or 'unspecified'}`",
        f"- Purchases / possession / equip observations: {profile.purchase_count} / "
        f"{profile.possession_count} / {profile.equip_count}",
        f"- Firing / damage / kill observations: {profile.firing_count} / "
        f"{profile.damage_event_count} / {profile.kill_count}",
        f"- Recorded Operator kills that match earliest recorded round kill: "
        f"{profile.opening_recorded_kill_count}",
        f"- Rounds with explicit possession / eligible complete-feed rounds: "
        f"{profile.rounds_with_confirmed_possession} / {profile.eligible_round_count}",
        "",
        "## Kill observations by map and side",
        "",
        f"- Map: {dict(profile.kills_by_map) or 'no recorded Operator kills'}",
        f"- Side: {dict(profile.kills_by_side) or 'no recorded Operator kills'}",
        "",
        "## Position observation categories",
        "",
    ]
    if report.position_observations:
        lines.extend(
            f"- `{item.observation_kind}` in `{item.coordinate_system_id}`: "
            f"{item.observation_count} records ({item.distinct_positions} distinct coordinate "
            "tuples); not a heatmap or movement path."
            for item in report.position_observations
        )
    else:
        lines.append("No weapon-linked coordinate observations were supplied.")
    lines.extend(("", "## Limitations", ""))
    lines.extend(f"- {limitation}" for limitation in profile.limitations)
    lines.extend(f"- {limitation}" for limitation in report.unavailable_capabilities)
    lines.append("")
    return "\n".join(lines)


def _value(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"
