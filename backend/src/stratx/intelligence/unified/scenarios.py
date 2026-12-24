"""Bounded scenario comparisons rejecting unsupported counterfactuals and OOD inputs."""

from __future__ import annotations

from stratx.core.exceptions import DataValidationError
from stratx.domain.models import SourceLabel
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.unified.context_adapters import filters_from_context
from stratx.intelligence.unified.contracts import (
    IntelligenceRequestContext,
    ScenarioComparisonItem,
    ScenarioComparisonResult,
    ScenarioKind,
    assert_supported_intelligence_capability,
)
from stratx.intelligence.unified.uncertainty import classify_evidence_support

_SUPPORTED_SCENARIO_TYPES = {
    "opponents",
    "maps",
    "sides",
    "recent_vs_long_term",
    "economy_matchups",
    "compositions",
    "roster_stints",
}


def run_scenario_comparison(
    *,
    engine: CorpusTacticalEngine,
    ctx: IntelligenceRequestContext,
    scenario_type: str,
    opponent_ids: tuple[str, ...] = (),
    map_ids: tuple[str, ...] = (),
    source_label: SourceLabel = SourceLabel.GRID_STL_OFFICIAL,
    dataset_version: str = "unknown",
    map_predictions: dict[str, float] | None = None,
) -> ScenarioComparisonResult:
    """Compare supported historical or conditional scenarios cleanly without causal claims."""
    if not ctx.own_team_id:
        raise DataValidationError("own_team_id is required for scenario comparison.")
    norm_type = scenario_type.strip().lower()
    if norm_type in {"site_attack", "rotation_speed", "in_round_clutch", "utility_lineup_swap"}:
        assert_supported_intelligence_capability(norm_type.upper())
        raise DataValidationError(
            f"Unsupported counterfactual scenario `{norm_type}`: required telemetry is absent."
        )
    if norm_type not in _SUPPORTED_SCENARIO_TYPES:
        raise DataValidationError(
            f"Unknown scenario_type `{scenario_type}`. "
            f"Supported: {sorted(_SUPPORTED_SCENARIO_TYPES)}"
        )

    cutoff_iso = ctx.effective_cutoff.isoformat() if ctx.effective_cutoff else None
    base_flt = filters_from_context(ctx, team_id=ctx.own_team_id)
    overview = engine.team_profile(base_flt)
    items: list[ScenarioComparisonItem] = []
    kind: ScenarioKind = "HISTORICAL_COMPARISON"

    if norm_type == "opponents":
        targets = opponent_ids or tuple(o.opponent_team_id for o in overview.opponent_breakdown[:4])
        for oid in targets:
            sub = engine.team_profile(
                filters_from_context(ctx, team_id=ctx.own_team_id, opponent_id=oid)
            )
            m_map = {m.name: m for m in sub.metrics}
            items.append(
                ScenarioComparisonItem(
                    label=f"vs {oid}",
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=sub.series_played > 0,
                    metrics={
                        "series_played": sub.series_played,
                        "series_won": sub.series_won,
                        "series_win_rate": m_map["series_win_rate"].value,
                        "round_win_rate": m_map["round_win_rate"].value,
                    },
                    sample_size=sub.rounds_played,
                    independent_series_count=sub.series_played,
                    support_tier=classify_evidence_support(
                        sample_size=sub.series_played,
                        independent_series_count=sub.series_played,
                        is_series_or_map_level=True,
                    ),
                )
            )
    elif norm_type == "maps":
        targets = map_ids or tuple(m.map_id for m in overview.map_breakdown[:5])
        if not targets:
            raise DataValidationError("No observed maps available for map scenario comparison.")
        for mid in targets:
            sub = engine.team_profile(
                filters_from_context(ctx, team_id=ctx.own_team_id, map_id=mid)
            )
            m_map = {m.name: m for m in sub.metrics}
            pred_prob = (map_predictions or {}).get(mid)
            if pred_prob is not None:
                kind = "CONDITIONAL_PREDICTION"
            items.append(
                ScenarioComparisonItem(
                    label=mid,
                    scenario_kind="CONDITIONAL_PREDICTION"
                    if pred_prob is not None
                    else "HISTORICAL_COMPARISON",
                    supported=sub.games_played > 0,
                    metrics={
                        "games_played": sub.games_played,
                        "games_won": sub.games_won,
                        "game_win_rate": m_map["game_win_rate"].value,
                        "attack_round_win_rate": m_map["attack_round_win_rate"].value,
                        "defence_round_win_rate": m_map["defence_round_win_rate"].value,
                    },
                    predicted_probability=pred_prob,
                    sample_size=sub.games_played,
                    independent_series_count=sub.series_played,
                    support_tier=classify_evidence_support(
                        sample_size=sub.games_played,
                        independent_series_count=sub.series_played,
                        is_series_or_map_level=True,
                    ),
                )
            )
    elif norm_type == "sides":
        m_map = {m.name: m for m in overview.metrics}
        for s_name, metric_key in (
            ("ATTACK", "attack_round_win_rate"),
            ("DEFENCE", "defence_round_win_rate"),
        ):
            met = m_map[metric_key]
            items.append(
                ScenarioComparisonItem(
                    label=s_name,
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=met.sample_size > 0,
                    metrics={
                        "rounds": int(met.denominator or 0),
                        "wins": int(met.numerator or 0),
                        "win_rate": met.value,
                        "wilson_95": met.wilson_95_interval,
                        "clustered_95": met.clustered_bootstrap_95_interval,
                    },
                    sample_size=met.sample_size,
                    independent_series_count=met.independent_series_count,
                    support_tier=classify_evidence_support(
                        sample_size=met.sample_size,
                        independent_series_count=met.independent_series_count,
                    ),
                )
            )
    elif norm_type == "recent_vs_long_term":
        m_map = {m.name: m for m in overview.metrics}
        for label, key in (
            ("Recent 5 series", "recent_5_series_win_rate"),
            ("Recent 10 series", "recent_10_series_win_rate"),
            ("Full scoped history", "series_win_rate"),
        ):
            met = m_map[key]
            items.append(
                ScenarioComparisonItem(
                    label=label,
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=met.sample_size > 0,
                    metrics={"series_played": met.sample_size, "series_win_rate": met.value},
                    sample_size=met.sample_size,
                    independent_series_count=met.independent_series_count,
                    support_tier=classify_evidence_support(
                        sample_size=met.sample_size,
                        independent_series_count=met.independent_series_count,
                        is_series_or_map_level=True,
                    ),
                )
            )
    elif norm_type == "economy_matchups":
        econ = engine.economy_analysis(base_flt)
        for ctx_item in econ.matchup_contexts:
            items.append(
                ScenarioComparisonItem(
                    label=ctx_item.category,
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=ctx_item.rounds_count > 0,
                    metrics={
                        "rounds": ctx_item.rounds_count,
                        "wins": ctx_item.wins,
                        "win_rate": ctx_item.win_rate,
                        "mean_loadout_value": ctx_item.mean_loadout_value,
                    },
                    sample_size=ctx_item.rounds_count,
                    independent_series_count=overview.series_played,
                    support_tier=classify_evidence_support(
                        sample_size=ctx_item.rounds_count,
                        independent_series_count=overview.series_played,
                    ),
                )
            )
    elif norm_type == "compositions":
        for comp in overview.top_compositions[:5]:
            items.append(
                ScenarioComparisonItem(
                    label=comp.composition_key,
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=comp.games_played > 0,
                    metrics={
                        "games_played": comp.games_played,
                        "games_won": comp.games_won,
                        "game_win_rate": comp.game_win_rate,
                        "patches": list(comp.patches),
                    },
                    sample_size=comp.games_played,
                    independent_series_count=overview.series_played,
                    support_tier=classify_evidence_support(
                        sample_size=comp.games_played,
                        independent_series_count=overview.series_played,
                        is_series_or_map_level=True,
                    ),
                )
            )
    elif norm_type == "roster_stints":
        # Compare team outcomes across quality/roster slices.
        pass_prof = engine.team_profile(base_flt.model_copy(update={"quality_mode": "PASS_ONLY"}))
        for lbl, prof in (
            ("All eligible series", overview),
            ("PASS-only quality series", pass_prof),
        ):
            items.append(
                ScenarioComparisonItem(
                    label=lbl,
                    scenario_kind="HISTORICAL_COMPARISON",
                    supported=prof.series_played > 0,
                    metrics={
                        "series_played": prof.series_played,
                        "series_won": prof.series_won,
                        "games_played": prof.games_played,
                        "rounds_played": prof.rounds_played,
                    },
                    sample_size=prof.series_played,
                    independent_series_count=prof.series_played,
                    support_tier=classify_evidence_support(
                        sample_size=prof.series_played,
                        independent_series_count=prof.series_played,
                        is_series_or_map_level=True,
                    ),
                )
            )

    return ScenarioComparisonResult(
        scenario_type=norm_type,
        scenario_kind=kind,
        source_label=source_label,
        dataset_version=dataset_version,
        historical_cutoff=cutoff_iso,
        items=tuple(items),
        summary=(
            f"Completed bounded `{norm_type}` scenario comparison for `{overview.team_name}` "
            f"across {len(items)} scenarios ({kind})."
        ),
        limitations=(
            "Scenario contrasts summarize observed historical partitions or conditional model "
            "predictions; they do not represent causal counterfactual interventions.",
        ),
    )
