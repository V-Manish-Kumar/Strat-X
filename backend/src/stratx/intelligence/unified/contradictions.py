"""Contradiction detection surfacing conflicting analytical signals with neutral explanations."""

from __future__ import annotations

from stratx.intelligence.unified.contracts import (
    ContradictionFinding,
    MapPreparationItem,
    PredictiveOutlook,
    UnifiedTeamProfile,
)


def detect_contradictions(
    *,
    own_profile: UnifiedTeamProfile,
    opponent_profile: UnifiedTeamProfile | None = None,
    series_prediction: PredictiveOutlook | None = None,
    h2h_series: int = 0,
    h2h_own_wins: int = 0,
    map_items: tuple[MapPreparationItem, ...] = (),
    as_of_features: dict[str, object] | None = None,
) -> tuple[ContradictionFinding, ...]:
    """Identify explicit divergences without forcing false consensus across signals."""
    conflicts: list[ContradictionFinding] = []
    findings_by_id = {f.finding_id: f for f in own_profile.findings}

    # 1. Recent form vs long-term series performance
    swr = findings_by_id.get("series_win_rate")
    r5 = findings_by_id.get("recent_5_series_win_rate")
    if (
        swr is not None
        and r5 is not None
        and isinstance(swr.observed_value, float)
        and isinstance(r5.observed_value, float)
        and swr.sample_size >= 6
        and r5.sample_size >= 3
        and abs(r5.observed_value - swr.observed_value) >= 0.18
    ):
        direction = "outperforming" if r5.observed_value > swr.observed_value else "trailing"
        conflicts.append(
            ContradictionFinding(
                contradiction_id="conflict_recent_vs_long_term",
                conflict_type="RECENT_VS_LONG_TERM_FORM",
                summary=(
                    f"{own_profile.team_name} recent 5-series form ({r5.observed_value:.1%}) is "
                    f"{direction} long-term win rate ({swr.observed_value:.1%})."
                ),
                signal_a_label="Recent 5-series win rate",
                signal_a_value=f"{r5.observed_value:.1%} (n={r5.sample_size})",
                signal_b_label="Long-term series win rate",
                signal_b_value=f"{swr.observed_value:.1%} (n={swr.sample_size})",
                balanced_explanation=(
                    "Recent results capture current patch/roster adaptation, whereas long-term "
                    "rates stabilize variance across larger opponent pools."
                ),
                evidence_ids=r5.evidence_references[:10],
            )
        )

    # 2. Head-to-head results vs ML prediction
    if (
        opponent_profile is not None
        and series_prediction is not None
        and series_prediction.available
        and series_prediction.team1_win_probability is not None
        and h2h_series >= 2
    ):
        h2h_rate = h2h_own_wins / h2h_series
        p_own = series_prediction.team1_win_probability
        if (h2h_rate >= 0.65 and p_own < 0.45) or (h2h_rate <= 0.35 and p_own > 0.55):
            conflicts.append(
                ContradictionFinding(
                    contradiction_id="conflict_h2h_vs_model",
                    conflict_type="H2H_VS_MODEL_PREDICTION",
                    summary=(
                        f"Historical head-to-head rate ({h2h_own_wins}/{h2h_series} = "
                        f"{h2h_rate:.1%}) diverges from pre-series model probability "
                        f"({p_own:.1%})."
                    ),
                    signal_a_label="Historical head-to-head series rate",
                    signal_a_value=f"{h2h_own_wins}/{h2h_series} ({h2h_rate:.1%})",
                    signal_b_label=f"Pre-series {series_prediction.model_family} prediction",
                    signal_b_value=f"{p_own:.1%} for {own_profile.team_name}",
                    balanced_explanation=(
                        "Small-sample H2H matchups can reflect older patches or rosters, "
                        "while the ML model weights overall Elo, form, and round diffs."
                    ),
                )
            )

    # 3. Map performance vs overall team strength
    if swr is not None and isinstance(swr.observed_value, float):
        overall = swr.observed_value
        for m in map_items:
            if (
                m.own_games_played >= 4
                and m.own_game_win_rate is not None
                and abs(m.own_game_win_rate - overall) >= 0.25
            ):
                conflicts.append(
                    ContradictionFinding(
                        contradiction_id=f"conflict_map_vs_overall_{m.map_id}",
                        conflict_type="MAP_VS_OVERALL_STRENGTH",
                        summary=(
                            f"{own_profile.team_name} win rate on `{m.map_id}` "
                            f"({m.own_game_win_rate:.1%}, {m.own_games_played} games) diverges "
                            f"from overall series win rate ({overall:.1%})."
                        ),
                        signal_a_label=f"{m.map_id} map win rate",
                        signal_a_value=(
                            f"{m.own_game_win_rate:.1%} ({m.own_games_won}/{m.own_games_played})"
                        ),
                        signal_b_label="Overall series win rate",
                        signal_b_value=f"{overall:.1%}",
                        balanced_explanation=(
                            "Map specialization or opponent-pool differences on specific maps can "
                            "diverge meaningfully from aggregate team strength."
                        ),
                        evidence_ids=m.evidence_ids[:10],
                    )
                )
                break

    # 4. PASS-only subset vs all-eligible results
    for prof in (own_profile, opponent_profile):
        if prof is None:
            continue
        rw = next((f for f in prof.findings if f.finding_id == "round_win_rate"), None)
        if (
            prof.pass_only_round_win_rate is not None
            and rw is not None
            and isinstance(rw.observed_value, float)
            and abs(prof.pass_only_round_win_rate - rw.observed_value) >= 0.05
        ):
            conflicts.append(
                ContradictionFinding(
                    contradiction_id=f"conflict_quality_subset_{prof.team_id}",
                    conflict_type="QUALITY_SUBSET_DIVERGENCE",
                    summary=(
                        f"{prof.team_name} PASS-only round win rate "
                        f"({prof.pass_only_round_win_rate:.1%}) differs from all-eligible rate "
                        f"({rw.observed_value:.1%})."
                    ),
                    signal_a_label="PASS-only quality subset",
                    signal_a_value=f"{prof.pass_only_round_win_rate:.1%}",
                    signal_b_label="All-eligible corpus",
                    signal_b_value=f"{rw.observed_value:.1%}",
                    balanced_explanation=(
                        "WARNING-status series mostly reflect unknown weapons or 1Hz spatial "
                        "flags rather than invalid outcomes, yet sensitivity checks remain helpful."
                    ),
                )
            )

    # 5. Historical roster changes / transfer context
    if as_of_features is not None:
        for idx, prof in ((1, own_profile), (2, opponent_profile)):
            if prof is None:
                continue
            stab = as_of_features.get(f"team{idx}_hist_roster_stability")
            if isinstance(stab, (int, float)) and stab < 0.75:
                conflicts.append(
                    ContradictionFinding(
                        contradiction_id=f"conflict_roster_shift_{prof.team_id}",
                        conflict_type="ROSTER_CONTINUITY_SHIFT",
                        summary=(
                            f"{prof.team_name} prior roster stability is {float(stab):.2f}, "
                            "indicating recent lineup changes."
                        ),
                        signal_a_label="Historical team metrics",
                        signal_a_value=f"{prof.series_played} prior series",
                        signal_b_label="Prior lineup stability",
                        signal_b_value=f"Jaccard={float(stab):.2f}",
                        balanced_explanation=(
                            "Long-term team metrics include earlier lineups; Phase 4.2 audit also "
                            "observed lower model accuracy on changed/unknown rosters."
                        ),
                    )
                )

    # 6. Model explanation vs missing/cold-start evidence
    if series_prediction is not None and series_prediction.available:
        if len(series_prediction.missing_features) >= 15:
            conflicts.append(
                ContradictionFinding(
                    contradiction_id="conflict_model_vs_missing_features",
                    conflict_type="EXPLANATION_VS_FEATURE_COMPLETENESS",
                    summary=(
                        f"Model output ({series_prediction.team1_win_probability:.1%}) "
                        f"generated despite {len(series_prediction.missing_features)} "
                        "missing historical features."
                    ),
                    signal_a_label="Model output",
                    signal_a_value=f"{series_prediction.team1_win_probability:.1%}",
                    signal_b_label="Missing numeric features",
                    signal_b_value=f"{len(series_prediction.missing_features)} imputed",
                    balanced_explanation=(
                        "Training median imputation + missing indicators allow inference, "
                        "but fewer direct team observations reduce attribution certainty."
                    ),
                )
            )

    # 7. Small-sample extremes
    for prof in (own_profile, opponent_profile):
        if prof is None:
            continue
        for f in prof.findings:
            if (
                isinstance(f.observed_value, float)
                and f.sample_size > 0
                and f.sample_size < 10
                and (f.observed_value >= 0.85 or f.observed_value <= 0.15)
            ):
                conflicts.append(
                    ContradictionFinding(
                        contradiction_id=f"conflict_small_sample_{prof.team_id}_{f.finding_id}",
                        conflict_type="SMALL_SAMPLE_EXTREME",
                        summary=(
                            f"{prof.team_name} `{f.finding_id}` shows an extreme rate "
                            f"({f.observed_value:.1%}) from a small sample (n={f.sample_size})."
                        ),
                        signal_a_label=f"Observed {f.finding_id}",
                        signal_a_value=f"{f.observed_value:.1%} (n={f.sample_size})",
                        signal_b_label="Support tier",
                        signal_b_value=f.support_tier,
                        balanced_explanation=(
                            "Extreme proportions over small samples carry wide intervals and "
                            "should be treated as preliminary until more series accumulate."
                        ),
                        evidence_ids=f.evidence_references[:5],
                    )
                )
                break

    return tuple(conflicts)
