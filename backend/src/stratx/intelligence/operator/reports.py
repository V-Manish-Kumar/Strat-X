"""Markdown, CSV, and local PNG chart renderers for Phase 5 Operator Profiling."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from stratx.core.config import Settings
from stratx.intelligence.operator.models import CorpusOperatorReport


def render_corpus_operator_markdown(report: CorpusOperatorReport) -> str:
    """Render 14-section deterministic Phase 5 Operator Profiling report."""
    p = report.profile
    lines = [
        "# STRAT-X Operator Profiling Report",
        "",
        f"- Source: `{report.source_label.value}` | Dataset SHA: `{report.dataset_commit_sha}`",
        f"- Weapon: `{p.weapon_id}` | Metadata: `{p.metadata_source}` ({p.metadata_version})",
        "",
        "## 1. Player or Team Overview",
        (
            f"- Filters: team=`{report.overview.get('team_id')}`, "
            f"player=`{report.overview.get('player_id')}`, map=`{report.overview.get('map_id')}`"
        ),
        "",
        "## 2. Dataset Coverage",
        (
            f"- Eligible Series: `{p.eligible_series_count}` | Games: `{p.eligible_game_count}` | "
            f"Rounds: `{p.eligible_round_count}`"
        ),
        "",
        "## 3. Operator Usage Observations",
        (
            f"- Freeze-Time Possessions: `{p.possession_count}` "
            f"(`{p.rounds_with_confirmed_possession}` rounds, "
            f"win rate `{p.possession_round_win_rate}`) | Kills: `{p.kill_count}` | "
            f"Damage: `{p.damage_total}` (`{p.damage_event_count}` events) | 2k+ Rounds: "
            f"`{p.multi_kill_rounds_2plus}`"
        ),
        "",
        "## 4. Purchase and Possession Notes",
        f"- {report.purchase_and_possession_note}",
        "",
        "## 5. Operator Engagement Performance",
        f"- Phase Breakdown: `{p.kills_by_round_phase}` | Side Breakdown: `{p.kills_by_side}`",
        "| Player | Class | Poss Rounds | Kills | Damage | Opening Kills | Share of Kills |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pl in p.player_leaders[:12]:
        lines.append(
            f"| {pl.player_name} | {pl.user_classification} | {pl.possession_rounds} | "
            f"{pl.kills} | {pl.damage_total} | {pl.opening_kills} | "
            f"{pl.operator_share_of_kills or 'n/a'} |"
        )

    opn = report.openings
    lines.extend(
        [
            "",
            "## 6. Opening Engagement Analysis",
            (
                f"- Operator First Kills: `{opn.operator_first_kills}` "
                f"(share `{opn.share_of_opening_kills}`, conversion "
                f"`{opn.operator_fk_conversion_rate}`, "
                f"median `{opn.median_time_to_op_first_kill_s}s`)"
            ),
            (
                f"- Freeze-Time Operator Carrier First Deaths: "
                f"`{opn.operator_carrier_first_deaths}` "
                f"(recovery rate `{opn.operator_carrier_fd_recovery_rate}`)"
            ),
            "",
            "## 7. Positioning Distributions",
        ]
    )
    if report.positioning_heatmap is not None:
        hm = report.positioning_heatmap
        lines.append(
            f"- Map `{hm.map_id}` (`{hm.grid_size}x{hm.grid_size}` cm grid, `layer={hm.layer}`): "
            f"`{hm.in_bounds_observations}` in-bounds freeze-time possessions."
        )
    else:
        lines.append("- Supply `--map-id` to inspect freeze-time Operator possession grids.")

    rp = report.repositioning
    lines.extend(
        [
            "",
            "## 8. Repositioning Observations",
            f"- Within-Round Status: `{rp.within_round_repositioning_status}`",
            (
                f"- Consecutive-Round Setup Shifts: `{rp.setup_region_shift_count}/"
                f"{rp.consecutive_round_pairs_observed}` (rate `{rp.setup_shift_rate}`)"
            ),
            "",
            "## 9. Economy-Dependent Behaviour",
            (
                f"- Mean Loadout With Op: `{report.economy.mean_team_loadout_with_operator}` vs "
                f"Without Op: `{report.economy.mean_team_loadout_without_operator}` | "
                f"Win Retention: `{report.economy.retention_after_round_win_rate}`"
            ),
            "",
            "## 10. Historical Behavioural Patterns",
            *[
                f"- `{pt.pattern_id}`: {pt.observed_value} vs baseline {pt.baseline_value} "
                f"(h=`{pt.effect_size_h}`, DEFF=`{pt.design_effect}`)"
                for pt in report.patterns
            ],
            "",
            "## 11. Potential Vulnerabilities",
            *[
                f"- `{vl.vulnerability_id}` [{vl.classification}]: {vl.rationale}"
                for vl in report.vulnerabilities
            ],
            "",
            "## 12. Supporting Evidence",
            f"- Scoped Series ({len(report.evidence_series_ids)}): "
            f"`{', '.join(report.evidence_series_ids[:15])}`",
            "",
            "## 13. Statistical Limitations",
            *[f"- {lim}" for lim in report.statistical_limitations],
            "",
            "## 14. Unsupported Capabilities",
            *[f"- `{u['capability']}`: {u['reason']}" for u in report.unsupported_capabilities],
        ]
    )
    if report.chart_paths:
        lines.extend(["", "## Local Visualizations", *[f"- `{p_c}`" for p_c in report.chart_paths]])
    return "\n".join(lines) + "\n"


def render_corpus_operator_csv(report: CorpusOperatorReport) -> str:
    """Export player Operator metrics cleanly as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "player_id",
            "player_name",
            "classification",
            "series_played",
            "possession_rounds",
            "possession_rate",
            "kills",
            "damage_total",
            "opening_kills",
            "multi_kill_rounds_2plus",
            "round_win_rate_when_possessing",
            "operator_share_of_kills",
        ]
    )
    for row in report.profile.player_leaders:
        writer.writerow(
            [
                row.player_id,
                row.player_name,
                row.user_classification,
                row.series_played,
                row.possession_rounds,
                row.possession_rate,
                row.kills,
                row.damage_total,
                row.opening_kills,
                row.multi_kill_rounds_2plus,
                row.round_win_rate_when_possessing,
                row.operator_share_of_kills,
            ]
        )
    return buf.getvalue()


def generate_operator_charts(settings: Settings, report: CorpusOperatorReport) -> list[str]:
    """Generate gitignored local Matplotlib PNGs for Operator Intelligence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = report.effective_filters.player_id or report.effective_filters.team_id or "global"
    out_dir = settings.resolve_path(f"data/restricted/grid_stl/operator_reports/{tag}/charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if report.profile.player_leaders:
        top = report.profile.player_leaders[:10]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.barh([p.player_name for p in top][::-1], [p.kills for p in top][::-1], color="#1f77b4")
        ax.set_title("Confirmed Operator Eliminations by Player (GRID_STL_OFFICIAL)")
        ax.set_xlabel("Confirmed Operator Kills")
        fig.tight_layout()
        p1 = out_dir / "operator_player_kills.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        saved.append(p1)

    if report.economy.by_economy_tier:
        tiers = sorted(report.economy.by_economy_tier)
        rates = [
            float(report.economy.by_economy_tier[t].get("operator_possession_rate") or 0.0)
            for t in tiers
        ]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.bar(tiers, rates, color="#ff7f0e")
        ax.set_title("Operator Freeze-Time Possession Rate by Economy Tier")
        ax.set_ylabel("Possession Rate")
        fig.tight_layout()
        p2 = out_dir / "operator_economy_tiers.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        saved.append(p2)

    if report.positioning_heatmap is not None and report.positioning_heatmap.cells:
        hm = report.positioning_heatmap
        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        xs = [c.center_cm_x for c in hm.cells]
        ys = [c.center_cm_y for c in hm.cells]
        cs = [c.observation_count for c in hm.cells]
        sc = ax.scatter(xs, ys, c=cs, s=[max(28, min(240, c * 8)) for c in cs], cmap="plasma")
        fig.colorbar(sc, ax=ax, label="Freeze-Time Possessions")
        ax.set_title(f"{hm.map_id} Operator Freeze-Time Possession Density (cm)")
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")
        fig.tight_layout()
        p3 = out_dir / f"operator_freeze_possession_{hm.map_id}.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        saved.append(p3)

    return [str(p) for p in saved]
