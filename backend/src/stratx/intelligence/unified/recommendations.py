"""Evidence-backed preparation recommendation engine, prioritization & deduplication."""

from __future__ import annotations

from typing import Any

from stratx.intelligence.unified.contracts import (
    EvidenceSupportTier,
    MapPreparationItem,
    PlayerThreatProfile,
    PriorityScoreBreakdown,
    RecommendationCategory,
    UnifiedFinding,
    UnifiedRecommendation,
    UnifiedTeamProfile,
)

DEFAULT_PRIORITY_WEIGHTS: dict[str, float] = {
    "evidence_strength": 0.20,
    "effect_magnitude": 0.16,
    "series_count": 0.12,
    "sample_reliability": 0.10,
    "recency": 0.08,
    "opponent_relevance": 0.12,
    "map_relevance": 0.08,
    "data_quality": 0.07,
    "practical_usefulness": 0.07,
}

_TIER_SCORES: dict[EvidenceSupportTier, float] = {
    "STRONGLY_SUPPORTED": 1.0,
    "MODERATELY_SUPPORTED": 0.75,
    "PRELIMINARY": 0.45,
    "INSUFFICIENT_EVIDENCE": 0.2,
    "NOT_ASSESSABLE": 0.05,
}


def compute_priority_breakdown(
    *,
    support_tier: EvidenceSupportTier,
    effect_magnitude: float,
    independent_series_count: int,
    sample_size: int,
    recency_factor: float,
    opponent_specific: bool,
    map_specific: bool,
    warning_fraction: float,
    practical_usefulness: float,
    weights: dict[str, float] | None = None,
) -> PriorityScoreBreakdown:
    """Compute transparent 0-100 heuristic priority score (never a calibrated probability)."""
    w = dict(weights or DEFAULT_PRIORITY_WEIGHTS)
    ev_s = _TIER_SCORES.get(support_tier, 0.2) * 100.0
    eff_s = min(1.0, max(0.0, abs(effect_magnitude) / 0.55)) * 100.0
    ser_s = min(1.0, max(0.0, independent_series_count / 10.0)) * 100.0
    samp_s = min(1.0, max(0.0, sample_size / 80.0)) * 100.0
    rec_s = min(1.0, max(0.0, recency_factor)) * 100.0
    opp_s = 100.0 if opponent_specific else 45.0
    map_s = 100.0 if map_specific else 45.0
    qual_s = max(20.0, (1.0 - min(1.0, max(0.0, warning_fraction)) * 0.65) * 100.0)
    prac_s = min(1.0, max(0.0, practical_usefulness)) * 100.0

    total = (
        w["evidence_strength"] * ev_s
        + w["effect_magnitude"] * eff_s
        + w["series_count"] * ser_s
        + w["sample_reliability"] * samp_s
        + w["recency"] * rec_s
        + w["opponent_relevance"] * opp_s
        + w["map_relevance"] * map_s
        + w["data_quality"] * qual_s
        + w["practical_usefulness"] * prac_s
    )
    return PriorityScoreBreakdown(
        total_priority_score=round(min(100.0, max(0.0, total)), 2),
        evidence_strength_score=round(ev_s, 2),
        effect_magnitude_score=round(eff_s, 2),
        series_count_score=round(ser_s, 2),
        sample_reliability_score=round(samp_s, 2),
        recency_score=round(rec_s, 2),
        opponent_relevance_score=round(opp_s, 2),
        map_relevance_score=round(map_s, 2),
        data_quality_score=round(qual_s, 2),
        practical_usefulness_score=round(prac_s, 2),
        weights_used=w,
        score_disclaimer=(
            "Transparent heuristic ranking score (0-100); NOT a statistical confidence level "
            "or calibrated win-probability gain."
        ),
    )


def deduplicate_recommendations(
    items: list[UnifiedRecommendation],
) -> tuple[UnifiedRecommendation, ...]:
    """Deduplicate overlapping recommendations by normalized topic key keeping highest rank."""
    ranked = sorted(
        items,
        key=lambda r: (-r.priority_breakdown.total_priority_score, r.recommendation_id),
    )
    seen_keys: set[tuple[str, str | None, str | None]] = set()
    kept: list[UnifiedRecommendation] = []
    for rec in ranked:
        key = (rec.category, rec.applicable_map_id, rec.applicable_side)
        if rec.category == "PLAYER_FOCUSED_PREPARATION":
            # Keep distinct player recommendations by recommendation_id suffix.
            key = (rec.category, rec.recommendation_id, None)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept.append(rec)
    return tuple(kept)


def generate_unified_recommendations(
    *,
    own_profile: UnifiedTeamProfile,
    opponent_profile: UnifiedTeamProfile | None = None,
    map_items: tuple[MapPreparationItem, ...] = (),
    player_threats: tuple[PlayerThreatProfile, ...] = (),
    findings: tuple[UnifiedFinding, ...] = (),
    cutoff_iso: str | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[UnifiedRecommendation, ...]:
    """Generate advisory, evidence-grounded preparation recommendations across 9 categories."""
    recs: list[UnifiedRecommendation] = []
    opp_id = opponent_profile.team_id if opponent_profile else None
    opp_name = opponent_profile.team_name if opponent_profile else own_profile.team_name

    # Compute warning fraction cleanly for quality scoring.
    qcov = (opponent_profile or own_profile).quality_coverage
    tot_s = max(1, int(qcov.get("total_series") or 1))
    warn_frac = float(qcov.get("warning_series") or 0) / tot_s

    # 1. Map preparation recommendations
    for m in map_items:
        if m.classification in {"POTENTIAL_ADVANTAGE", "POTENTIAL_DISADVANTAGE"}:
            eff = abs((m.own_game_win_rate or 0.5) - (m.opponent_game_win_rate or 0.5))
            action = (
                f"Prioritize match-plan review on `{m.map_id}` where historical rates show a "
                f"{m.classification.lower().replace('_', ' ')} ({m.rationale})."
            )
            recs.append(
                UnifiedRecommendation(
                    recommendation_id=f"rec_map_{m.map_id}",
                    category="MAP_PREPARATION",
                    title=f"Map preparation focus: {m.map_id}",
                    suggested_action=action,
                    supporting_evidence_ids=m.evidence_ids[:15] or (f"map:{m.map_id}",),
                    explanation_of_relevance=m.rationale,
                    applicable_opponent_id=opp_id,
                    applicable_map_id=m.map_id,
                    evidence_strength=m.support_tier,
                    priority_breakdown=compute_priority_breakdown(
                        support_tier=m.support_tier,
                        effect_magnitude=eff,
                        independent_series_count=max(m.own_games_played, m.opponent_games_played),
                        sample_size=m.own_games_played + m.opponent_games_played,
                        recency_factor=0.85,
                        opponent_specific=opponent_profile is not None,
                        map_specific=True,
                        warning_fraction=warn_frac,
                        practical_usefulness=0.90,
                        weights=weights,
                    ),
                    historical_cutoff=cutoff_iso,
                    limitations=(
                        "Historical map rates reflect participation, not confirmed vetoes.",
                        "Advisory prompt only; following it does not guarantee improved win rate.",
                    ),
                    non_applicability_conditions=(
                        "Does not apply if patch meta or starting five changed substantially.",
                    ),
                )
            )
        elif m.classification == "INSUFFICIENT_EVIDENCE" and len(recs) < 12:
            recs.append(
                UnifiedRecommendation(
                    recommendation_id=f"rec_scout_gap_{m.map_id}",
                    category="ADDITIONAL_SCOUTING_REQUIREMENTS",
                    title=f"Gather additional VOD review on {m.map_id}",
                    suggested_action=(
                        f"Schedule manual VOD scouting for `{opp_name}` on `{m.map_id}` due to "
                        f"limited historical coverage ({m.opponent_games_played} games)."
                    ),
                    supporting_evidence_ids=m.evidence_ids[:10] or (f"map:{m.map_id}",),
                    explanation_of_relevance=m.rationale,
                    applicable_opponent_id=opp_id,
                    applicable_map_id=m.map_id,
                    evidence_strength="INSUFFICIENT_EVIDENCE",
                    priority_breakdown=compute_priority_breakdown(
                        support_tier="PRELIMINARY",
                        effect_magnitude=0.20,
                        independent_series_count=max(1, m.opponent_games_played),
                        sample_size=max(1, m.own_games_played + m.opponent_games_played),
                        recency_factor=0.70,
                        opponent_specific=opponent_profile is not None,
                        map_specific=True,
                        warning_fraction=warn_frac,
                        practical_usefulness=0.65,
                        weights=weights,
                    ),
                    historical_cutoff=cutoff_iso,
                    limitations=("Sparse sample precludes statistical generalization.",),
                    non_applicability_conditions=("Superseded if map is outside current pool.",),
                )
            )

    # 2. Opening duel & vulnerability findings
    target_profile = opponent_profile or own_profile
    for w in target_profile.weaknesses:
        if w.get("classification") != "POTENTIAL_VULNERABILITY":
            continue
        m_name = str(w.get("metric_name") or "")
        cat: RecommendationCategory = "ADDITIONAL_SCOUTING_REQUIREMENTS"
        side_val: Any = None
        if "opening" in m_name or "first_kill" in m_name or "first_death" in m_name:
            cat = "OPENING_DUEL_PREPARATION"
        elif "economy" in m_name or "eco" in m_name or "full_buy" in m_name:
            cat = "ECONOMY_PREPARATION"
        elif "post_plant" in m_name:
            cat = "POST_PLANT_PREPARATION"
        elif "attack" in m_name:
            cat = "MAP_PREPARATION"
            side_val = "ATTACK"
        elif "defence" in m_name:
            cat = "MAP_PREPARATION"
            side_val = "DEFENCE"

        eff_h = abs(float(w.get("effect_size_h") or 0.25))
        s_cnt = int(w.get("independent_series_count") or 0)
        n_samp = int(w.get("sample_size") or 0)
        tier: EvidenceSupportTier = (
            "STRONGLY_SUPPORTED" if s_cnt >= 5 and n_samp >= 30 else "MODERATELY_SUPPORTED"
        )
        recs.append(
            UnifiedRecommendation(
                recommendation_id=f"rec_vuln_{w.get('weakness_id')}",
                category=cat,
                title=f"Review FDR-screened gap: {m_name}",
                suggested_action=(
                    f"Inspect VODs for {target_profile.team_name} on `{m_name}` "
                    f"({w.get('rationale')})."
                ),
                supporting_evidence_ids=tuple(str(x) for x in w.get("evidence_series_ids", ())[:15])
                or (f"weakness:{w.get('weakness_id')}",),
                explanation_of_relevance=str(w.get("rationale") or ""),
                applicable_opponent_id=opp_id,
                applicable_side=side_val,
                evidence_strength=tier,
                priority_breakdown=compute_priority_breakdown(
                    support_tier=tier,
                    effect_magnitude=eff_h,
                    independent_series_count=s_cnt,
                    sample_size=n_samp,
                    recency_factor=0.80,
                    opponent_specific=opponent_profile is not None,
                    map_specific=False,
                    warning_fraction=warn_frac,
                    practical_usefulness=0.85,
                    weights=weights,
                ),
                historical_cutoff=cutoff_iso,
                limitations=(
                    "Statistical deviation under clustered BH FDR does not establish causation.",
                ),
                non_applicability_conditions=(
                    "May reflect opponent strength or prior roster compositions.",
                ),
            )
        )

    # 3. Player threat & Operator awareness recommendations
    for pt in player_threats[:3]:
        if pt.operator_kills >= 5 or pt.operator_possessions >= 10:
            recs.append(
                UnifiedRecommendation(
                    recommendation_id=f"rec_op_{pt.player_id}",
                    category="OPERATOR_AWARENESS",
                    title=f"Operator awareness: {pt.player_name}",
                    suggested_action=(
                        f"Review anti-Operator utility protocols vs `{pt.player_name}` "
                        f"({pt.operator_kills} confirmed Operator kills, "
                        f"{pt.operator_damage:.0f} damage, {pt.operator_possessions} "
                        "freeze-end possessions)."
                    ),
                    supporting_evidence_ids=pt.evidence_ids[:15] or (f"player:{pt.player_id}",),
                    explanation_of_relevance=(
                        "Elevated confirmed Operator kills and freeze-time Operator possessions."
                    ),
                    applicable_opponent_id=opp_id,
                    evidence_strength=pt.support_tier,
                    priority_breakdown=compute_priority_breakdown(
                        support_tier=pt.support_tier,
                        effect_magnitude=min(
                            0.55, (pt.operator_kills / max(1, pt.rounds_played)) * 8.0
                        ),
                        independent_series_count=pt.series_played,
                        sample_size=pt.rounds_played,
                        recency_factor=0.85,
                        opponent_specific=True,
                        map_specific=False,
                        warning_fraction=warn_frac,
                        practical_usefulness=0.88,
                        weights=weights,
                    ),
                    historical_cutoff=cutoff_iso,
                    limitations=(
                        "Confirmed Operator kills/damage are separated from freeze-time "
                        "possessions; exact Operator firing coordinates are unavailable.",
                    ),
                    non_applicability_conditions=(
                        "Only relevant on rounds where opponent economy supports 4,700+ buys.",
                    ),
                )
            )
        if pt.opening_duel_win_rate is not None and (pt.opening_kills + pt.opening_deaths) >= 15:
            recs.append(
                UnifiedRecommendation(
                    recommendation_id=f"rec_player_{pt.player_id}",
                    category="PLAYER_FOCUSED_PREPARATION",
                    title=f"High-impact player prep: {pt.player_name}",
                    suggested_action=(
                        f"Prepare early-round anti-aggression setups around `{pt.player_name}` "
                        f"(opening duel {pt.opening_duel_win_rate:.1%}, "
                        f"K/D {pt.kd_ratio or 0:.2f}, "
                        f"DPR {pt.damage_per_round or 0:.1f})."
                    ),
                    supporting_evidence_ids=pt.evidence_ids[:15] or (f"player:{pt.player_id}",),
                    explanation_of_relevance="; ".join(pt.threat_signals)
                    or "Sustained opening duel and combat impact.",
                    applicable_opponent_id=opp_id,
                    evidence_strength=pt.support_tier,
                    priority_breakdown=compute_priority_breakdown(
                        support_tier=pt.support_tier,
                        effect_magnitude=abs((pt.opening_duel_win_rate or 0.5) - 0.5) * 2.0,
                        independent_series_count=pt.series_played,
                        sample_size=pt.opening_kills + pt.opening_deaths,
                        recency_factor=0.85,
                        opponent_specific=True,
                        map_specific=False,
                        warning_fraction=warn_frac,
                        practical_usefulness=0.86,
                        weights=weights,
                    ),
                    historical_cutoff=cutoff_iso,
                    limitations=(
                        "Reflects historical in-game metrics with match-level attribution.",
                    ),
                    non_applicability_conditions=("Subject to role/agent shifts across patches.",),
                )
            )

    # 4. Agent composition & utility cast-origin review
    if target_profile.top_compositions:
        top_c = target_profile.top_compositions[0]
        gp = int(top_c.get("games_played") or 0)
        if gp >= 3:
            recs.append(
                UnifiedRecommendation(
                    recommendation_id=f"rec_comp_{target_profile.team_id}",
                    category="AGENT_COMPOSITION_REVIEW",
                    title=f"Review signature 5-agent lineup ({top_c.get('composition_key')})",
                    suggested_action=(
                        f"Prepare counter-setups for `{target_profile.team_name}`'s most frequent "
                        f"lineup `{top_c.get('composition_key')}` ({gp} games, "
                        f"{top_c.get('games_won')}/{gp} won)."
                    ),
                    supporting_evidence_ids=(
                        findings[0].evidence_references[:10]
                        if findings
                        else (f"team:{target_profile.team_id}",)
                    ),
                    explanation_of_relevance=(
                        "Repeatedly observed 5-agent composition in scoped matches."
                    ),
                    applicable_opponent_id=opp_id,
                    evidence_strength="MODERATELY_SUPPORTED" if gp >= 5 else "PRELIMINARY",
                    priority_breakdown=compute_priority_breakdown(
                        support_tier="MODERATELY_SUPPORTED" if gp >= 5 else "PRELIMINARY",
                        effect_magnitude=0.25,
                        independent_series_count=target_profile.series_played,
                        sample_size=gp,
                        recency_factor=0.75,
                        opponent_specific=opponent_profile is not None,
                        map_specific=False,
                        warning_fraction=warn_frac,
                        practical_usefulness=0.78,
                        weights=weights,
                    ),
                    historical_cutoff=cutoff_iso,
                    limitations=(
                        "Compositions vary by map and patch; descriptive frequency only.",
                    ),
                    non_applicability_conditions=("Patch balance updates may alter agent picks.",),
                )
            )

    util_sum = target_profile.utility_cast_summary
    if util_sum.get("available") and int(util_sum.get("cluster_count") or 0) > 0:
        recs.append(
            UnifiedRecommendation(
                recommendation_id=f"rec_util_{target_profile.team_id}_{util_sum.get('map_id')}",
                category="HISTORICAL_UTILITY_PATTERN_REVIEW",
                title=f"Inspect cast-origin utility clusters on {util_sum.get('map_id')}",
                suggested_action=(
                    f"Review high-density caster origin zones on `{util_sum.get('map_id')}` "
                    f"({util_sum.get('cluster_count')} HDBSCAN cast-origin clusters from "
                    f"{util_sum.get('points_used')} in-bounds non-1Hz activations)."
                ),
                supporting_evidence_ids=(f"spatial:{util_sum.get('map_id')}",),
                explanation_of_relevance=(
                    "Repeated spatial caster origin clusters observed in development corpus."
                ),
                applicable_opponent_id=opp_id,
                applicable_map_id=str(util_sum.get("map_id")) if util_sum.get("map_id") else None,
                evidence_strength="MODERATELY_SUPPORTED",
                priority_breakdown=compute_priority_breakdown(
                    support_tier="MODERATELY_SUPPORTED",
                    effect_magnitude=0.25,
                    independent_series_count=target_profile.series_played,
                    sample_size=int(util_sum.get("points_used") or 0),
                    recency_factor=0.75,
                    opponent_specific=opponent_profile is not None,
                    map_specific=True,
                    warning_fraction=warn_frac,
                    practical_usefulness=0.72,
                    weights=weights,
                ),
                historical_cutoff=cutoff_iso,
                limitations=(
                    "Clusters reflect caster activation origins only, NOT projectile landings.",
                ),
                non_applicability_conditions=(
                    "Detailed lineup/placement recommendations belong to Phase 5.1.",
                ),
            )
        )

    # Ensure at least one baseline scouting recommendation if data is too sparse.
    if not recs:
        recs.append(
            UnifiedRecommendation(
                recommendation_id=f"rec_baseline_scout_{target_profile.team_id}",
                category="ADDITIONAL_SCOUTING_REQUIREMENTS",
                title=f"Expand scouting coverage for {target_profile.team_name}",
                suggested_action=(
                    f"Supplement automated analytics with manual match review for "
                    f"`{target_profile.team_name}` ({target_profile.series_played} scoped series)."
                ),
                supporting_evidence_ids=(f"team:{target_profile.team_id}",),
                explanation_of_relevance="Low scoped sample count or absent statistical anomalies.",
                applicable_opponent_id=opp_id,
                evidence_strength="PRELIMINARY"
                if target_profile.series_played >= 2
                else "INSUFFICIENT_EVIDENCE",
                priority_breakdown=compute_priority_breakdown(
                    support_tier="PRELIMINARY",
                    effect_magnitude=0.10,
                    independent_series_count=target_profile.series_played,
                    sample_size=target_profile.rounds_played,
                    recency_factor=0.60,
                    opponent_specific=opponent_profile is not None,
                    map_specific=False,
                    warning_fraction=warn_frac,
                    practical_usefulness=0.60,
                    weights=weights,
                ),
                historical_cutoff=cutoff_iso,
                limitations=(
                    "Fallback advisory prompt when statistical screens are neutral/sparse.",
                ),
                non_applicability_conditions=("Superseded once more series accumulate.",),
            )
        )

    return deduplicate_recommendations(recs)


def evaluate_ranking_sensitivity(
    *,
    own_profile: UnifiedTeamProfile,
    opponent_profile: UnifiedTeamProfile | None = None,
    map_items: tuple[MapPreparationItem, ...] = (),
    player_threats: tuple[PlayerThreatProfile, ...] = (),
    findings: tuple[UnifiedFinding, ...] = (),
    cutoff_iso: str | None = None,
) -> dict[str, Any]:
    """Measure top-recommendation rank stability across perturbed priority weight profiles."""
    base = generate_unified_recommendations(
        own_profile=own_profile,
        opponent_profile=opponent_profile,
        map_items=map_items,
        player_threats=player_threats,
        findings=findings,
        cutoff_iso=cutoff_iso,
        weights=DEFAULT_PRIORITY_WEIGHTS,
    )
    alt_weights = {
        **DEFAULT_PRIORITY_WEIGHTS,
        "evidence_strength": 0.28,
        "effect_magnitude": 0.12,
        "data_quality": 0.12,
        "practical_usefulness": 0.03,
    }
    perturbed = generate_unified_recommendations(
        own_profile=own_profile,
        opponent_profile=opponent_profile,
        map_items=map_items,
        player_threats=player_threats,
        findings=findings,
        cutoff_iso=cutoff_iso,
        weights=alt_weights,
    )
    base_top3 = [r.recommendation_id for r in base[:3]]
    alt_top3 = [r.recommendation_id for r in perturbed[:3]]
    overlap = len(set(base_top3) & set(alt_top3))
    return {
        "base_top3": base_top3,
        "perturbed_top3": alt_top3,
        "top3_overlap_count": overlap,
        "top1_unchanged": bool(base_top3 and alt_top3 and base_top3[0] == alt_top3[0]),
    }
