"""Markdown, CSV, and local PNG chart renderers for Phase 5 Utility Intelligence."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from stratx.core.config import Settings
from stratx.intelligence.utility.models import CorpusUtilityReport


def render_corpus_utility_markdown(report: CorpusUtilityReport) -> str:
    """Render 14-section deterministic Phase 5 Utility Intelligence report."""
    lines = [
        "# STRAT-X Utility Intelligence Report",
        "",
        f"- Source: `{report.source_label.value}` | Dataset SHA: `{report.dataset_commit_sha}`",
        f"- Generated at: `{report.generated_at}`",
        "",
        "## 1. Dataset Coverage",
        (
            f"- Eligible Series: `{report.dataset_coverage['eligible_series']}` | "
            f"Games: `{report.dataset_coverage['eligible_games']}` | "
            f"Rounds: `{report.dataset_coverage['eligible_rounds']}`"
        ),
        (
            f"- Total Observed Casts: `{report.usage_profile.total_casts}` | "
            f"Casts/Round: `{report.usage_profile.casts_per_eligible_round}` | "
            f"1 Hz: `{report.usage_profile.low_rate_1hz_casts}` | "
            f"OOB: `{report.usage_profile.out_of_bounds_casts}`"
        ),
        "",
        "## 2. Agent & Ability Overview",
        "| Agent | Ability | Categories | Casts | Casts/Round | Median Offset (s) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for ab in report.agent_ability_overview[:15]:
        cats = ", ".join(ab.categories) if ab.categories else "UNKNOWN"
        lines.append(
            f"| {ab.agent_name} | `{ab.ability_id}` | {cats} | {ab.cast_count} | "
            f"{ab.casts_per_eligible_round or 'n/a'} | {ab.median_round_offset_s or 'n/a'} |"
        )

    lines.extend(
        [
            "",
            "## 3. Utility Usage Statistics",
            f"- Category Distribution: `{report.usage_profile.by_category}`",
            f"- Round Phase Split: `{report.usage_profile.by_round_phase}`",
            f"- Pre-First-Kill Casts: `{report.usage_profile.pre_first_kill_casts}` | "
            f"Pre-Plant: `{report.usage_profile.pre_plant_casts}` | "
            f"Post-Plant: `{report.usage_profile.post_plant_casts}`",
            f"- Chronological Trend: `{report.usage_profile.chronological_trend}`",
            "",
            "## 4. Utility Timing Distributions",
            (
                f"- Median: `{report.timing_analysis.median_seconds_from_round_start}s` "
                f"(IQR: `{report.timing_analysis.p25_seconds_from_round_start}s` .. "
                f"`{report.timing_analysis.p75_seconds_from_round_start}s`) | "
                f"Inter-Cast Median: `{report.timing_analysis.median_inter_cast_seconds}s`"
            ),
            "",
            "## 5. Utility Activation Locations",
        ]
    )
    if report.activation_heatmap is not None:
        hm = report.activation_heatmap
        lines.append(
            f"- Map `{hm.map_id}` (`{hm.grid_size}x{hm.grid_size}` cm grid, `layer={hm.layer}`): "
            f"`{hm.in_bounds_casts}` in-bounds casts (`{hm.out_of_bounds_excluded}` OOB excluded, "
            f"`{hm.low_rate_1hz_included}` 1 Hz)."
        )
    else:
        lines.append("- Supply `--map-id` to inspect coordinate-bounded activation-origin grids.")

    lines.extend(
        [
            "",
            "## 6. Landing & Effect Locations",
            f"- `{report.landing_effect_status}`",
            "",
            "## 7. Recurring Utility Sequences",
        ]
    )
    for sq in report.sequences[:10]:
        lines.append(
            f"- `{sq.first_ability_id} -> {sq.second_ability_id}` [{sq.classification}]: "
            f"`{sq.occurrences}` occurrences (`{sq.rounds_with_sequence}` rounds, "
            f"median gap `{sq.median_gap_seconds}s`)"
        )

    lines.extend(["", "## 8. Observed Coordination Candidates"])
    if report.coordination_candidates:
        for cd in report.coordination_candidates[:10]:
            lines.append(
                f"- `{cd.first_agent_id}:{cd.first_ability_id} -> "
                f"{cd.second_agent_id}:{cd.second_ability_id}`: `{cd.occurrences}`x across "
                f"`{cd.distinct_player_pairs}` player pairs "
                f"(win rate `{cd.round_win_rate_with_sequence}`)"
            )
    else:
        lines.append("- None meeting minimum occurrence threshold.")

    lines.extend(["", "## 9. Utility Outcome Associations"])
    for dm in report.outcome_analysis.direct_ability_damage[:8]:
        lines.append(
            f"- Direct `weapon_observations` `{dm.ability_weapon_id}`: "
            f"`{dm.confirmed_kills}` kills, `{dm.total_damage}` damage (`{dm.damage_events}` hits)"
        )
    for pa in report.outcome_analysis.pattern_associations[:8]:
        lines.append(
            f"- `{pa.pattern_label}`: win rate `{pa.round_win_rate_with}` vs "
            f"`{pa.round_win_rate_without}` (Cohen's h=`{pa.effect_size_h}`, "
            f"DEFF=`{pa.design_effect}`, FDR q=`{pa.adjusted_q_value}`)"
        )

    lines.extend(["", "## 10. Historical Activation Reference Library"])
    for rf in report.reference_library.entries[:10]:
        lines.append(
            f"- `{rf.reference_id}` (`{rf.map_id}` {rf.side} {rf.time_bucket_s}): "
            f"`{rf.agent_id}:{rf.ability_id}` origin={rf.mean_origin_cm} "
            f"({rf.observation_count} obs, {rf.distinct_series_count} series)"
        )

    lines.extend(["", "## 11. Opponent Utility Tendencies"])
    if report.opponent_tendencies is not None:
        ot = report.opponent_tendencies
        lines.append(
            f"- Team `{ot.team_name}` (`{ot.team_id}`): Entropy=`{ot.shannon_entropy_bits}` bits, "
            f"Normalized Diversity=`{ot.normalized_diversity}`"
        )
    else:
        lines.append("- Filter with `--team-id` to generate opponent utility baseline contrasts.")

    lines.extend(
        [
            "",
            "## 12. Supporting Evidence",
            f"- Scoped Series IDs ({len(report.evidence_series_ids)}): "
            f"`{', '.join(report.evidence_series_ids[:15])}`",
            "",
            "## 13. Statistical Limitations",
            *[f"- {lim}" for lim in report.statistical_limitations],
            "",
            "## 14. Unsupported Capabilities",
            *[
                f"- `{item['capability']}`: {item['reason']}"
                for item in report.unsupported_capabilities
            ],
        ]
    )
    if report.chart_paths:
        lines.extend(["", "## Local Visualizations", *[f"- `{p}`" for p in report.chart_paths]])
    return "\n".join(lines) + "\n"


def render_corpus_utility_csv(report: CorpusUtilityReport) -> str:
    """Export ability-level statistics cleanly as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "agent_id",
            "agent_name",
            "agent_role",
            "ability_id",
            "ability_name",
            "categories",
            "cast_count",
            "rounds_with_cast",
            "casts_per_eligible_round",
            "distinct_players",
            "median_round_offset_s",
            "low_rate_1hz_count",
        ]
    )
    for row in report.usage_profile.abilities:
        writer.writerow(
            [
                row.agent_id,
                row.agent_name,
                row.agent_role,
                row.ability_id,
                row.ability_name,
                "|".join(row.categories),
                row.cast_count,
                row.rounds_with_cast,
                row.casts_per_eligible_round,
                row.distinct_players,
                row.median_round_offset_s,
                row.low_rate_1hz_count,
            ]
        )
    return buf.getvalue()


def generate_utility_charts(settings: Settings, report: CorpusUtilityReport) -> list[str]:
    """Generate gitignored coordinate/statistical PNG visualizations for Utility Intelligence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = report.effective_filters.team_id or "global"
    out_dir = settings.resolve_path(f"data/restricted/grid_stl/utility_reports/{tag}/charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if report.usage_profile.abilities:
        top = report.usage_profile.abilities[:10]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [f"{a.agent_id}:{a.ability_id}" for a in top]
        vals = [a.cast_count for a in top]
        ax.barh(labels[::-1], vals[::-1], color="#1f77b4")
        ax.set_title("Top Observed Utility Activations (GRID_STL_OFFICIAL)")
        ax.set_xlabel("Observed Activations (Casts)")
        fig.tight_layout()
        p1 = out_dir / "utility_usage_top_abilities.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        saved.append(p1)

    bins = report.timing_analysis.histogram_10s_bins
    if bins and any(int(b["count"]) > 0 for b in bins):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(
            [str(b["bin_label"]) for b in bins], [int(b["count"]) for b in bins], color="#2ca02c"
        )
        ax.set_title("Utility Activation Timing Distribution (Seconds from Round Start)")
        ax.set_ylabel("Cast Count")
        plt.xticks(rotation=35, ha="right")
        fig.tight_layout()
        p2 = out_dir / "utility_timing_histogram.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        saved.append(p2)

    if report.activation_heatmap is not None and report.activation_heatmap.cells:
        hm = report.activation_heatmap
        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        xs = [c.center_cm_x for c in hm.cells]
        ys = [c.center_cm_y for c in hm.cells]
        cs = [c.cast_count for c in hm.cells]
        sc = ax.scatter(xs, ys, c=cs, s=[max(24, min(220, c * 4)) for c in cs], cmap="viridis")
        fig.colorbar(sc, ax=ax, label="Activation Origin Count")
        ax.set_title(f"{hm.map_id} Utility Activation-Origin Density (cm, NOT Landing)")
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")
        fig.tight_layout()
        p3 = out_dir / f"utility_activation_origin_{hm.map_id}.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        saved.append(p3)

    if report.outcome_analysis.direct_ability_damage:
        dmg = report.outcome_analysis.direct_ability_damage[:10]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(
            [d.ability_weapon_id for d in dmg][::-1],
            [d.total_damage for d in dmg][::-1],
            color="#d62728",
        )
        ax.set_title("Confirmed Direct Ability Damage (weapon_observations)")
        ax.set_xlabel("Total Confirmed Damage")
        fig.tight_layout()
        p4 = out_dir / "utility_direct_ability_damage.png"
        fig.savefig(p4, dpi=140)
        plt.close(fig)
        saved.append(p4)

    return [str(p) for p in saved]
