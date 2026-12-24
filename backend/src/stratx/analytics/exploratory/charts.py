"""Reproducible Matplotlib exploratory charts with full labels, units, and disclaimers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _finalize(
    plt_mod: Any,
    fig: Any,
    ax: Any,
    *,
    title: str,
    subtitle: str,
    out_path: Path,
) -> str:
    ax.grid(axis="both", linestyle="--", alpha=0.3)
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)
    ax.set_title(subtitle, fontsize=8.5, color="#444444", pad=8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt_mod.close(fig)
    return str(out_path)


def generate_eda_charts(
    *,
    summary: dict[str, Any],
    duration_values: list[float],
    spatial_points: list[dict[str, Any]],
    charts_dir: Path,
) -> tuple[str, ...]:
    """Generate labeled PNG visualizations into gitignored restricted EDA output folder."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    mpl_dir = charts_dir.parent / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overview = summary["overview"]
    commit_short = str((summary.get("snapshot") or {}).get("dataset_commit_sha") or "unknown")[:8]
    provenance = f"GRID_STL_OFFICIAL ({commit_short})"
    paths: list[str] = []

    # 1. Top tournaments by series
    tournaments = list(reversed(summary["top_tournaments"]))
    if tournaments:
        fig, ax = plt.subplots(figsize=(9, 5))
        names = [str(r["tournament_name"])[:42] for r in tournaments]
        vals = [int(r["series_count"]) for r in tournaments]
        ax.barh(names, vals, color="#2563eb")
        ax.set_xlabel("Eligible Series Count")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Top VALORANT Tournaments by Series Count",
                subtitle=f"{provenance} | n={overview.get('eligible_series', 0)} eligible series",
                out_path=charts_dir / "01_tournaments_series_coverage.png",
            )
        )

    # 2. Coverage over time
    months = summary["series_by_month"]
    if months:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x_m = [str(r["year_month"]) for r in months]
        y_m = [int(r["series_count"]) for r in months]
        ax.bar(x_m, y_m, color="#0d9488")
        ax.set_ylabel("Series Count")
        ax.set_xlabel("Scheduled Month (UTC)")
        ax.tick_params(axis="x", rotation=45)
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Historical Series Coverage Over Time",
                subtitle=(
                    f"{provenance} | {overview.get('min_scheduled_start', '')[:10]} to "
                    f"{overview.get('max_scheduled_start', '')[:10]}"
                ),
                out_path=charts_dir / "02_series_coverage_over_time.png",
            )
        )

    # 3. Games by map
    maps = list(reversed(summary["games_by_map"]))
    if maps:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh(
            [str(r["map_id"]) for r in maps],
            [int(r["games_count"]) for r in maps],
            color="#7c3aed",
        )
        ax.set_xlabel("Completed Games Count")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Completed Games Distribution by Map",
                subtitle=(
                    f"{provenance} | n={overview.get('games', 0)} games across {len(maps)} maps"
                ),
                out_path=charts_dir / "03_games_by_map.png",
            )
        )

    # 4. Side win rates by map
    side_rows = summary["side_win_rates_by_map"]
    if side_rows:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        map_labels = [str(r["map_id"]) for r in side_rows]
        atk = [float(r["attack_win_rate"] or 0.0) * 100.0 for r in side_rows]
        dfn = [float(r["defense_win_rate"] or 0.0) * 100.0 for r in side_rows]
        idx = list(range(len(map_labels)))
        width = 0.38
        ax.bar([i - width / 2 for i in idx], atk, width=width, label="Attack %", color="#ef4444")
        ax.bar([i + width / 2 for i in idx], dfn, width=width, label="Defence %", color="#3b82f6")
        ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1)
        ax.set_xticks(idx)
        ax.set_xticklabels(map_labels, rotation=40)
        ax.set_ylabel("Round Win Rate (%)")
        ax.legend()
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Attack vs Defence Round Win Rate by Map",
                subtitle=(
                    f"{provenance} | n={overview.get('rounds', 0)} valid rounds (descriptive)"
                ),
                out_path=charts_dir / "04_map_side_win_rates.png",
            )
        )

    # 5. Round duration histogram
    if duration_values:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.hist(duration_values, bins=35, color="#0284c7", edgecolor="white")
        ax.set_xlabel("Round Duration (seconds)")
        ax.set_ylabel("Rounds Count")
        dur_stats = summary.get("round_duration_stats") or {}
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Round Duration Distribution (<= 240s)",
                subtitle=(
                    f"{provenance} | n={len(duration_values)} rounds, "
                    f"median={dur_stats.get('median_seconds')}s"
                ),
                out_path=charts_dir / "05_round_duration_histogram.png",
            )
        )

    # 6. Round end conditions
    end_rows = summary["round_end_conditions"]
    if end_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(
            [str(r["end_condition"]) for r in end_rows],
            [int(r["rounds_count"]) for r in end_rows],
            color="#f59e0b",
        )
        ax.set_ylabel("Rounds Count")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Round End Condition Frequency",
                subtitle=f"{provenance} | n={overview.get('rounds', 0)} rounds",
                out_path=charts_dir / "06_round_win_conditions.png",
            )
        )

    # 7. Top agent appearances
    agents = list(reversed(summary["agent_picks"]))
    if agents:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.barh(
            [str(r["agent_name"]) for r in agents],
            [int(r["appearances"]) for r in agents],
            color="#10b981",
        )
        ax.set_xlabel("Player-Game Appearances")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Top 20 Agent Selection Frequencies",
                subtitle=(
                    f"{provenance} | n={overview.get('player_performances', 0)} player-game rows"
                ),
                out_path=charts_dir / "07_agent_pick_rates.png",
            )
        )

    # 8. Combat events
    combat = summary["combat_event_distribution"]
    if combat:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(
            [str(r["event_type"]) for r in combat],
            [int(r["event_count"]) for r in combat],
            color="#e11d48",
        )
        ax.set_ylabel("Event Count")
        ax.tick_params(axis="x", rotation=25)
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Observed Combat Event Categories",
                subtitle=f"{provenance} | n={overview.get('combat_events', 0)} events",
                out_path=charts_dir / "08_combat_event_distribution.png",
            )
        )

    # 9. Weapon attribution (confirmed kills vs freeze-time possessions)
    weapons = list(reversed(summary["weapon_attribution_top15"]))
    if weapons:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        w_names = [str(r["weapon_id"]) for r in weapons]
        kills = [int(r["confirmed_kills"]) for r in weapons]
        ax.barh(w_names, kills, color="#6366f1")
        ax.set_xlabel("Confirmed Kill Observations (round.weaponKills)")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Top 15 Kill-Attributed Weapon Identifiers",
                subtitle=(
                    f"{provenance} | Confirmed usage separated from possession "
                    f"(includes unknown attribution)"
                ),
                out_path=charts_dir / "09_weapon_and_operator_attribution.png",
            )
        )

    # 10. Ability supplement quality breakdown
    qual_rows = summary["ability_quality_distribution"][:10]
    if qual_rows:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        labels = [f"{r['quality']} / {r['cast_origin_source']}" for r in reversed(qual_rows)]
        counts = [int(r["cast_count"]) for r in reversed(qual_rows)]
        ax.barh(labels, counts, color="#0ea5e9")
        ax.set_xlabel("Accepted Unique Ability Casts")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title="Ability Spatial Supplement Quality & Origin Source",
                subtitle=f"{provenance} | n={overview.get('ability_casts', 0)} accepted casts",
                out_path=charts_dir / "10_ability_quality_and_bounds.png",
            )
        )

    # 11. Spatial cast-origin scatter (no copyrighted map images; raw GRID cm coords)
    if spatial_points:
        fig, ax = plt.subplots(figsize=(7.5, 7))
        xs = [float(p["pos_x"]) for p in spatial_points]
        ys = [float(p["pos_y"]) for p in spatial_points]
        ax.scatter(xs, ys, s=3, alpha=0.25, color="#1d4ed8")
        ax.set_xlabel("GRID X Coordinate (cm)")
        ax.set_ylabel("GRID Y Coordinate (cm)")
        ax.set_aspect("equal", adjustable="datalim")
        map_name = summary.get("spatial_sample_map_id", "unknown")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"Sampled Ability Cast-Origin Coordinates ({map_name})",
                subtitle=(
                    f"{provenance} | n={len(spatial_points)} in-bounds casts | "
                    "Caster origin only (NOT landing positions, no map asset)"
                ),
                out_path=charts_dir / "11_spatial_cast_origin_coverage.png",
            )
        )

    return tuple(paths)
