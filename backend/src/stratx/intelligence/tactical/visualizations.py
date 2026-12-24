"""Reproducible local Matplotlib tactical scouting visualizations (gitignored output)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from stratx.intelligence.tactical.models import CorpusScoutingReport, CorpusSpatialDensity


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
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt_mod.close(fig)
    return str(out_path)


def generate_tactical_charts(
    report: CorpusScoutingReport,
    *,
    weapon_spatial: CorpusSpatialDensity | None = None,
    charts_dir: Path,
) -> tuple[str, ...]:
    """Generate labeled PNG visualizations into gitignored tactical_reports folder."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    mpl_dir = charts_dir.parent / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ov = report.team_overview
    commit_short = ov.dataset_commit_sha[:8]
    provenance = f"{ov.source_label.value} ({commit_short}) | {ov.team_name}"
    paths: list[str] = []

    # 1. Map win-rate comparison
    if ov.map_breakdown:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        maps = list(reversed(ov.map_breakdown))
        names = [f"{m.map_id} (n={m.games_played})" for m in maps]
        rates = [(m.game_win_rate or 0.0) * 100.0 for m in maps]
        ax.barh(names, rates, color="#2563eb")
        ax.axvline(50.0, color="#666666", linestyle=":", linewidth=1)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Map Win Rate (%)")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"Map Win Rates — {ov.team_name}",
                subtitle=(
                    f"{provenance} | n={ov.games_played} games across {ov.series_played} series"
                ),
                out_path=charts_dir / "01_map_win_rates.png",
            )
        )

    # 2. Core tactical rates (ATK/DEF/Pistol/FK/FD/Post-Plant)
    by_name = {m.name: m for m in ov.metrics}
    bar_items: list[tuple[str, float]] = []
    for key, label in (
        ("attack_round_win_rate", "Attack Win %"),
        ("defence_round_win_rate", "Defence Win %"),
        ("pistol_round_win_rate", "Pistol Win %"),
        ("opening_duel_win_rate", "Opening Duel %"),
        ("first_kill_round_conversion", "FK Conversion %"),
        ("round_recovery_after_first_death", "FD Recovery %"),
    ):
        metric = by_name.get(key)
        if metric is not None and metric.value is not None:
            bar_items.append((label, metric.value * 100.0))
    pp = report.post_plant_analysis
    if pp.attack_post_plant_win_rate is not None:
        bar_items.append(("ATK Post-Plant %", pp.attack_post_plant_win_rate * 100.0))
    if pp.defence_post_plant_win_rate is not None:
        bar_items.append(("DEF Post-Plant %", pp.defence_post_plant_win_rate * 100.0))
    if bar_items:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [b[0] for b in bar_items]
        vals = [b[1] for b in bar_items]
        ax.bar(labels, vals, color="#0d9488")
        ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Rate (%)")
        ax.tick_params(axis="x", rotation=25)
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"Core Side, Opening & Post-Plant Rates — {ov.team_name}",
                subtitle=f"{provenance} | n={ov.rounds_played} rounds",
                out_path=charts_dir / "02_side_opening_postplant_rates.png",
            )
        )

    # 3. Economy tier win rates
    econ = report.economy_analysis
    if econ.tiers:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        t_labels = [f"{t.category}\n(n={t.rounds_count})" for t in econ.tiers]
        t_vals = [(t.win_rate or 0.0) * 100.0 for t in econ.tiers]
        ax.bar(t_labels, t_vals, color="#f59e0b")
        ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Round Win Rate (%)")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"Derived Buy-Tier Outcomes (loadoutValue) — {ov.team_name}",
                subtitle=f"{provenance} | n={econ.observed_economy_rounds} observed econ rounds",
                out_path=charts_dir / "03_economy_tier_outcomes.png",
            )
        )

    # 4. Historically attributed roster K/D & opening duels
    if report.player_profiles:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        players = list(reversed(report.player_profiles))
        p_names = [f"{p.player_name} ({p.games_played}g)" for p in players]
        kds = [p.kd_ratio or 0.0 for p in players]
        ax.barh(p_names, kds, color="#6366f1")
        ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1)
        ax.set_xlabel("K/D Ratio")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"Roster K/D (Per-Match Attributed) — {ov.team_name}",
                subtitle=f"{provenance} | Top {len(players)} roster players",
                out_path=charts_dir / "04_player_kd_profiles.png",
            )
        )

    # 5. Spatial density heatmaps (cm coordinates, no map assets, cast-origin disclaimer)
    for sp, label, fname_prefix in (
        (
            report.spatial_summary,
            "Utility Cast-Origin Density (NOT Landings)",
            "05_cast_origin_heatmap",
        ),
        (
            weapon_spatial,
            "Freeze-Time Weapon Possession Density",
            "06_weapon_possession_heatmap",
        ),
    ):
        if sp is None or not sp.cells:
            continue
        fig, ax = plt.subplots(figsize=(6.8, 6.2))
        xs = [(c.x_min_cm + c.x_max_cm) / 2.0 for c in sp.cells]
        ys = [(c.y_min_cm + c.y_max_cm) / 2.0 for c in sp.cells]
        sizes = [25 + 320 * c.normalized_density for c in sp.cells]
        colors = [c.normalized_density for c in sp.cells]
        sc = ax.scatter(xs, ys, s=sizes, c=colors, cmap="YlOrRd", alpha=0.85)
        fig.colorbar(sc, ax=ax, label="Normalized Bin Density")
        ax.set_xlabel("GRID X Coordinate (cm)")
        ax.set_ylabel("GRID Y Coordinate (cm)")
        ax.set_aspect("equal", adjustable="datalim")
        paths.append(
            _finalize(
                plt,
                fig,
                ax,
                title=f"{label} — {sp.map_id} ({ov.team_name})",
                subtitle=(
                    f"{provenance} | in_bounds={sp.in_bounds_observations}, "
                    f"oob_excluded={sp.out_of_bounds_excluded} (No map image)"
                ),
                out_path=charts_dir / f"{fname_prefix}_{sp.map_id}.png",
            )
        )
    return tuple(paths)
