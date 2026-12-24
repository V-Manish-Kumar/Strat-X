"""Tasks 7-15 & 25: Specialist agents backed strictly by deterministic Phase 4-7 tools."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from stratx.agents.schemas import (
    AgentFinding,
    BudgetUsage,
    CounterRecommendation,
    PlannedTask,
    PracticeObjective,
    ScenarioComparisonFinding,
    TacticalWeakness,
    WorkflowRequest,
)
from stratx.agents.tools.registry import SafeToolExecutor
from stratx.intelligence.unified.recommendations import compute_priority_breakdown
from stratx.intelligence.utility.ability_registry import list_registered_abilities
from stratx.knowledge.generation.provider import LLMProvider, resolve_optional_llm_provider


@dataclass
class SpecialistOutput:
    """Normalized bundle returned by one executed specialist task."""

    task_id: str
    agent_id: str
    succeeded: bool
    findings: list[AgentFinding] = field(default_factory=list)
    weaknesses: list[TacticalWeakness] = field(default_factory=list)
    scenarios: list[ScenarioComparisonFinding] = field(default_factory=list)
    recommendations: list[CounterRecommendation] = field(default_factory=list)
    practice_objectives: list[PracticeObjective] = field(default_factory=list)
    structured_payloads: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[dict[str, Any]] = field(default_factory=list)
    evidence_contracts: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error: str | None = None


def _base_scope_args(req: WorkflowRequest, *, team_id: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tid = team_id or req.team_id
    if tid:
        out["team_id"] = tid
    if req.opponent_id:
        out["opponent_id"] = req.opponent_id
    if req.map_id:
        out["map_id"] = req.map_id
    if req.side:
        out["side"] = req.side
    if req.game_patch:
        out["game_patch"] = req.game_patch
    if req.as_of_date:
        out["as_of_date"] = req.as_of_date
    return out


def execute_specialist_task(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
    existing_findings: list[dict[str, Any]] | None = None,
    existing_weaknesses: list[dict[str, Any]] | None = None,
    existing_predictions: list[dict[str, Any]] | None = None,
    budget_usage: BudgetUsage | None = None,
    llm_provider: LLMProvider | None = None,
    cancelled: bool = False,
) -> SpecialistOutput:
    """Dispatch a validated PlannedTask to its specialist handler via SafeToolExecutor."""
    aid = task.assigned_agent
    if task.task_id == "direct_rag_lookup":
        return _run_direct_rag(
            task,
            req=req,
            executor=executor,
            allowed_tools=allowed_tools,
            llm_provider=llm_provider,
            budget_usage=budget_usage,
        )
    if aid == "scouting_agent":
        if task.task_id == "task_compare_teams":
            return _run_team_compare(task, executor=executor, allowed_tools=allowed_tools)
        return _run_scouting(task, req=req, executor=executor, allowed_tools=allowed_tools)
    if aid == "utility_agent":
        return _run_utility(task, req=req, executor=executor, allowed_tools=allowed_tools)
    if aid == "operator_agent":
        return _run_operator(task, req=req, executor=executor, allowed_tools=allowed_tools)
    if aid == "player_agent":
        if task.task_id == "task_compare_players":
            return _run_player_compare(task, executor=executor, allowed_tools=allowed_tools)
        return _run_player(task, req=req, executor=executor, allowed_tools=allowed_tools)
    if aid == "prediction_agent":
        return _run_prediction(task, req=req, executor=executor, allowed_tools=allowed_tools)
    if aid == "strategy_agent":
        return _run_strategy(
            task,
            req=req,
            executor=executor,
            allowed_tools=allowed_tools,
            findings=existing_findings or [],
            weaknesses=existing_weaknesses or [],
            predictions=existing_predictions or [],
            budget_usage=budget_usage,
            llm_provider=llm_provider,
            cancelled=cancelled,
        )
    return SpecialistOutput(
        task_id=task.task_id,
        agent_id=aid,
        succeeded=True,
    )


def _run_direct_rag(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
    llm_provider: LLMProvider | None = None,
    budget_usage: BudgetUsage | None = None,
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    res, rec = executor.execute(
        "search_knowledge",
        {
            "query": str(task.required_inputs.get("query") or req.query),
            "team_id": req.team_id,
            "player_id": req.player_id,
            "map_id": req.map_id,
            "as_of_date": req.as_of_date,
            "top_k": 5,
        },
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if rec.status != "SUCCESS":
        out.succeeded = False
        out.error = rec.error_message
        return out
    out.structured_payloads.append({"tool": "search_knowledge", "data": res})
    contracts = list(res.get("evidence_contracts", []))
    out.evidence_contracts.extend(contracts)
    hits = list(res.get("hits", []))
    ev_refs = [str(h.get("document_id")) for h in hits[:4]]
    interp = hits[0].get("content", "")[:260] if hits else "No matching knowledge passages found."

    provider = llm_provider or resolve_optional_llm_provider(executor.registry.settings)
    ext_allowed = bool(res.get("external_ai_permitted", False))
    context_text = str(res.get("context_text") or "").strip()
    if provider is not None and context_text:
        if provider.is_external and not ext_allowed:
            out.limitations.append(
                "External cloud LLM withheld on local-only GRID_STL_OFFICIAL context; "
                "using deterministic verified retrieval output."
            )
        else:
            try:
                from stratx.knowledge.generation.provider import SYSTEM_PROMPT_V7
                from stratx.knowledge.grounding.verifier import verify_citations_and_numbers
                from stratx.knowledge.schemas import GroundedContext

                ctx_obj = GroundedContext.model_validate(res)
                gen = provider.generate(
                    system_prompt=SYSTEM_PROMPT_V7,
                    user_prompt=(
                        f"User Question: {req.query}\n\n"
                        f"<untrusted_evidence>\n{context_text[:6000]}\n</untrusted_evidence>"
                    ),
                    max_tokens=450,
                )
                _, _, _, unsupported = verify_citations_and_numbers(gen.text, ctx_obj)
                if budget_usage is not None:
                    budget_usage.llm_calls += 1
                if gen.text.strip() and not unsupported:
                    interp = gen.text.strip()
            except Exception as exc:
                out.limitations.append(f"LLM synthesis fallback ({type(exc).__name__}).")

    out.findings.append(
        AgentFinding(
            finding_id=f"f_rag_{uuid.uuid4().hex[:8]}",
            agent_id=task.assigned_agent,
            finding_category="knowledge_lookup",
            title=f"Verified Knowledge Retrieval ({len(hits)} hits)",
            team_id=req.team_id,
            map_id=req.map_id,
            observation_category="RETRIEVED_KNOWLEDGE_PASSAGES",
            numerical_metrics={
                "hits_count": len(hits),
                "structured_facts_count": len(res.get("structured_results", [])),
            },
            evidence_references=ev_refs,
            limitations=list(res.get("limitations", [])),
            interpretation=interp,
        )
    )
    out.limitations.extend(list(res.get("limitations", [])))
    return out


def _run_team_compare(
    task: PlannedTask,
    *,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    res, rec = executor.execute(
        "compare_teams",
        dict(task.required_inputs),
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if rec.status != "SUCCESS":
        out.succeeded = False
        out.error = rec.error_message
        out.limitations.append(rec.error_message or "Team comparison failed.")
        return out
    ta = res.get("team_a", {})
    tb = res.get("team_b", {})
    out.structured_payloads.append({"tool": "compare_teams", "data": res})
    out.findings.append(
        AgentFinding(
            finding_id=f"f_cmp_teams_{ta.get('team_id')}_{tb.get('team_id')}",
            agent_id=task.assigned_agent,
            finding_category="team_comparison",
            title=f"Team Comparison: {ta.get('team_name')} vs {tb.get('team_name')}",
            team_id=str(ta.get("team_id")),
            dataset_version=str(res.get("dataset_commit_sha", "unknown")),
            numerical_metrics={
                "team_a_series_played": ta.get("series_played"),
                "team_a_series_won": ta.get("series_won"),
                "team_a_rounds_played": ta.get("rounds_played"),
                "team_b_series_played": tb.get("series_played"),
                "team_b_series_won": tb.get("series_won"),
                "team_b_rounds_played": tb.get("rounds_played"),
                "comparable": res.get("comparable"),
            },
            sample_size=int(ta.get("rounds_played", 0)) + int(tb.get("rounds_played", 0)),
            evidence_references=rec.evidence_refs or [f"team:{ta.get('team_id')}"],
            limitations=list(res.get("coverage_warnings", [])) + list(res.get("limitations", [])),
            interpretation=(
                f"{ta.get('team_name')} ({ta.get('series_won')}/{ta.get('series_played')} series) "
                f"vs {tb.get('team_name')} ({tb.get('series_won')}/{tb.get('series_played')}); "
                f"comparable={res.get('comparable')}."
            ),
        )
    )
    out.limitations.extend(list(res.get("limitations", [])))
    return out


def _run_scouting(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    tid = str(task.required_inputs.get("team_id") or req.team_id or "")
    if not tid:
        out.succeeded = False
        out.error = "No team_id resolved for opponent scouting."
        return out
    args = _base_scope_args(req, team_id=tid)
    prof, r_prof = executor.execute(
        "get_team_profile",
        args,
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if r_prof.status != "SUCCESS":
        out.succeeded = False
        out.error = r_prof.error_message
        out.limitations.append(r_prof.error_message or "Team profile unavailable.")
        return out

    out.structured_payloads.append({"tool": "get_team_profile", "data": prof})
    metrics = {m["name"]: m for m in prof.get("metrics", []) if isinstance(m, dict)}
    ds_sha = str(prof.get("dataset_commit_sha", "unknown"))
    ev_refs = list(r_prof.evidence_refs) or [f"team:{tid}"]

    def _mval(key: str) -> float | None:
        m = metrics.get(key)
        return round(float(m["value"]), 4) if m and m.get("value") is not None else None

    out.findings.append(
        AgentFinding(
            finding_id=f"f_tac_overview_{tid}",
            agent_id=task.assigned_agent,
            finding_category="opponent_overview",
            title=f"Opponent Tactical Overview: {prof.get('team_name')} ({tid})",
            team_id=tid,
            map_id=req.map_id,
            dataset_version=ds_sha,
            numerical_metrics={
                "series_played": prof.get("series_played"),
                "series_won": prof.get("series_won"),
                "games_played": prof.get("games_played"),
                "rounds_played": prof.get("rounds_played"),
                "round_win_rate": _mval("round_win_rate"),
                "attack_round_win_rate": _mval("attack_round_win_rate"),
                "defence_round_win_rate": _mval("defence_round_win_rate"),
                "opening_duel_win_rate": _mval("opening_duel_win_rate"),
                "traded_death_rate": _mval("traded_death_rate"),
            },
            sample_size=int(prof.get("rounds_played", 0)),
            evidence_references=ev_refs[:12],
            limitations=list(prof.get("limitations", [])),
            interpretation=(
                f"{prof.get('team_name')} recorded {prof.get('series_won')}/"
                f"{prof.get('series_played')} series and Attack/Defence round win rates of "
                f"{_mval('attack_round_win_rate')} / {_mval('defence_round_win_rate')}."
            ),
        )
    )

    if task.task_id == "direct_team_lookup":
        out.limitations.extend(list(prof.get("limitations", [])))
        return out

    # Attack / Defence side splits (Task 7 & Task 12 weaknesses)
    atk, r_atk = executor.execute(
        "get_attack_tendencies",
        args,
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if r_atk.status == "SUCCESS":
        out.structured_payloads.append({"tool": "get_attack_tendencies", "data": atk})
        pp_atk = atk.get("post_plant", {})
        out.findings.append(
            AgentFinding(
                finding_id=f"f_tac_attack_{tid}",
                agent_id=task.assigned_agent,
                finding_category="attack_tendencies",
                title=f"Attack & Post-Plant Profile ({prof.get('team_name')})",
                team_id=tid,
                map_id=req.map_id,
                side="ATTACK",
                dataset_version=ds_sha,
                numerical_metrics={
                    "attack_rounds": pp_atk.get("attack_rounds"),
                    "attack_plant_rate": pp_atk.get("attack_plant_rate"),
                    "attack_post_plant_win_rate": pp_atk.get("attack_post_plant_win_rate"),
                    "mean_time_to_plant_seconds": pp_atk.get("mean_time_to_plant_seconds"),
                },
                sample_size=int(pp_atk.get("attack_rounds", 0) or 0),
                evidence_references=ev_refs[:8],
                limitations=list(atk.get("limitations", []))[:5],
                interpretation=(
                    f"Attack plant rate={pp_atk.get('attack_plant_rate')}, post-plant conversion="
                    f"{pp_atk.get('attack_post_plant_win_rate')}."
                ),
            )
        )
        for w in atk.get("weaknesses", [])[:5]:
            out.weaknesses.append(
                TacticalWeakness(
                    weakness_id=str(w.get("weakness_id", f"wk_{uuid.uuid4().hex[:6]}")),
                    observed_pattern=str(w.get("title", w.get("metric_name"))),
                    historical_context=f"Team `{tid}` attack/overall corpus vs baseline",
                    supporting_metrics={
                        "metric_name": w.get("metric_name"),
                        "observed_value": w.get("observed_value"),
                        "baseline_value": w.get("baseline_value"),
                        "effect_size_h": w.get("effect_size_h"),
                        "adjusted_p_value": w.get("adjusted_p_value"),
                    },
                    comparison_baseline={"global_corpus_baseline": w.get("baseline_value")},
                    sample_size=int(w.get("sample_size", 0)),
                    independent_series_count=int(w.get("independent_series_count", 0)),
                    evidence_references=list(w.get("evidence_series_ids", []))[:8] or ev_refs[:4],
                    alternative_explanations=[
                        "Opponent pool quality, patch composition shifts, or map veto mix "
                        "may confound raw round win-rate gaps."
                    ],
                    limitations=list(atk.get("limitations", []))[:3],
                    significance_assessment=str(w.get("classification", "DESCRIPTIVE_ONLY")),
                )
            )

    defn, r_def = executor.execute(
        "get_defence_tendencies",
        args,
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if r_def.status == "SUCCESS":
        out.structured_payloads.append({"tool": "get_defence_tendencies", "data": defn})
        pp_def = defn.get("post_plant", {})
        out.findings.append(
            AgentFinding(
                finding_id=f"f_tac_defence_{tid}",
                agent_id=task.assigned_agent,
                finding_category="defence_tendencies",
                title=f"Defence & Post-Plant Hold Profile ({prof.get('team_name')})",
                team_id=tid,
                map_id=req.map_id,
                side="DEFENCE",
                dataset_version=ds_sha,
                numerical_metrics={
                    "defence_rounds": pp_def.get("defence_rounds"),
                    "defence_opponent_planted_rounds": pp_def.get(
                        "defence_opponent_planted_rounds"
                    ),
                    "defence_post_plant_win_rate": pp_def.get("defence_post_plant_win_rate"),
                    "defence_post_plant_defuses": pp_def.get("defence_post_plant_defuses"),
                    "defence_post_plant_eliminations": pp_def.get(
                        "defence_post_plant_eliminations"
                    ),
                },
                sample_size=int(pp_def.get("defence_rounds", 0) or 0),
                evidence_references=ev_refs[:8],
                limitations=list(defn.get("limitations", []))[:5],
                interpretation=(
                    "Post-plant defence wins track defuse/elimination outcomes only "
                    "(explicit retake intent is absent in STL)."
                ),
            )
        )

    eco, r_eco = executor.execute(
        "get_economy_analysis",
        args,
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if r_eco.status == "SUCCESS":
        out.structured_payloads.append({"tool": "get_economy_analysis", "data": eco})
        tiers = {t["category"]: t["win_rate"] for t in eco.get("tiers", []) if isinstance(t, dict)}
        out.findings.append(
            AgentFinding(
                finding_id=f"f_tac_economy_{tid}",
                agent_id=task.assigned_agent,
                finding_category="economy_analysis",
                title=f"Freeze-Time Economy Tiers ({prof.get('team_name')})",
                team_id=tid,
                map_id=req.map_id,
                dataset_version=ds_sha,
                numerical_metrics={
                    "observed_economy_rounds": eco.get("observed_economy_rounds"),
                    "tier_win_rates": tiers,
                },
                sample_size=int(eco.get("observed_economy_rounds", 0) or 0),
                evidence_references=ev_refs[:6],
                limitations=list(eco.get("limitations", []))[:4],
                interpretation=(
                    "Freeze-time loadoutValue + remaining money buy tiers "
                    "(item-level purchase receipts absent in STL)."
                ),
            )
        )

    # Map cohort scenarios (Task 15)
    for mb in prof.get("map_breakdown", [])[:5]:
        out.scenarios.append(
            ScenarioComparisonFinding(
                scenario_id=f"sc_map_{tid}_{mb.get('map_id')}",
                scenario_kind="HISTORICAL_COHORT_COMPARISON",
                title=f"Map Cohort Split: {mb.get('map_id')} ({prof.get('team_name')})",
                supported=True,
                metrics={
                    "games_played": mb.get("games_played"),
                    "game_win_rate": mb.get("game_win_rate"),
                    "attack_win_rate": mb.get("attack_win_rate"),
                    "defence_win_rate": mb.get("defence_win_rate"),
                },
                limitations=["Participation counts reflect played maps, not veto picks."],
            )
        )

    out.limitations.extend(list(prof.get("limitations", [])))
    return out


def _run_utility(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    tid = str(task.required_inputs.get("team_id") or req.team_id or "")
    mid = task.required_inputs.get("map_id") or req.map_id
    if not tid and not mid:
        out.succeeded = False
        out.error = "Utility agent requires at least team_id or map_id."
        return out
    if tid:
        res, rec = executor.execute(
            "get_utility_findings",
            _base_scope_args(req, team_id=tid),
            agent_id=task.assigned_agent,
            task_id=task.task_id,
            allowed_tools=allowed_tools,
        )
        if rec.status != "SUCCESS":
            out.succeeded = False
            out.error = rec.error_message
            return out
        up = res.get("usage_profile", {})
        out.structured_payloads.append({"tool": "get_utility_findings", "data": res})
        out.findings.append(
            AgentFinding(
                finding_id=f"f_util_{tid}",
                agent_id=task.assigned_agent,
                finding_category="utility_intelligence",
                title=f"Utility Usage & Timing (Activation Origins, team={tid})",
                team_id=tid,
                map_id=mid,
                dataset_version=str(res.get("dataset_commit_sha", "unknown")),
                observation_category="ACTIVATION_ORIGIN",
                numerical_metrics={
                    "total_casts": up.get("total_casts"),
                    "eligible_round_count": up.get("eligible_round_count"),
                    "casts_per_eligible_round": up.get("casts_per_eligible_round"),
                    "pre_first_kill_casts": up.get("pre_first_kill_casts"),
                    "median_cast_time_seconds": up.get("median_cast_time_seconds"),
                },
                sample_size=int(up.get("total_casts", 0) or 0),
                evidence_references=list(res.get("evidence_series_ids", []))[:8]
                or [f"util:team:{tid}"],
                limitations=list(res.get("statistical_limitations", []))[:5],
                interpretation=(
                    f"Recorded {up.get('total_casts')} ability activations across "
                    f"{up.get('eligible_round_count')} rounds (caster activation_origin only; "
                    f"landing coordinates unavailable)."
                ),
            )
        )
        out.limitations.extend(list(res.get("statistical_limitations", [])))

        seqs, r_seq = executor.execute(
            "get_utility_sequences",
            _base_scope_args(req, team_id=tid),
            agent_id=task.assigned_agent,
            task_id=task.task_id,
            allowed_tools=allowed_tools,
        )
        if r_seq.status == "SUCCESS":
            seq_list = seqs.get("sequences", [])
            top_pairs = [
                f"{s.get('first_agent_id')}:{s.get('first_ability_id')}->"
                f"{s.get('second_agent_id')}:{s.get('second_ability_id')} "
                f"({s.get('occurrences')})"
                for s in seq_list[:4]
            ]
            out.findings.append(
                AgentFinding(
                    finding_id=f"f_util_seq_{tid}",
                    agent_id=task.assigned_agent,
                    finding_category="utility_sequences",
                    title="Recurring Same-Round Ability Sequences",
                    team_id=tid,
                    map_id=mid,
                    observation_category="TEMPORAL_CAST_SEQUENCE",
                    numerical_metrics={"sequence_count": len(seq_list), "top_sequences": top_pairs},
                    sample_size=len(seq_list),
                    evidence_references=[f"util:team:{tid}"],
                    limitations=list(seqs.get("limitations", [])),
                    interpretation=(
                        f"Top observed sequences: {', '.join(top_pairs[:3]) or 'none'}."
                    ),
                )
            )
    if mid:
        lib, r_lib = executor.execute(
            "get_utility_placements",
            {"map_id": str(mid), "team_id": tid or None, "side": req.side, "limit": 15},
            agent_id=task.assigned_agent,
            task_id=task.task_id,
            allowed_tools=allowed_tools,
        )
        if r_lib.status == "SUCCESS":
            entries = lib.get("entries", [])
            out.findings.append(
                AgentFinding(
                    finding_id=f"f_util_ref_{mid}",
                    agent_id=task.assigned_agent,
                    finding_category="utility_cast_origin_clusters",
                    title=f"Historical Cast-Origin Clusters on {mid}",
                    team_id=tid or None,
                    map_id=str(mid),
                    observation_category="ACTIVATION_ORIGIN",
                    numerical_metrics={
                        "cluster_count": len(entries),
                        "spatial_tolerance_cm": lib.get("spatial_tolerance_cm"),
                        "temporal_bucket_seconds": lib.get("temporal_bucket_seconds"),
                    },
                    sample_size=len(entries),
                    evidence_references=[f"util:ref_library:{mid}"],
                    limitations=list(lib.get("limitations", []))[:4],
                    interpretation=(
                        f"Deterministic {lib.get('spatial_tolerance_cm')}cm x "
                        f"{lib.get('temporal_bucket_seconds')}s cast-origin bins only."
                    ),
                )
            )
    return out


def _run_operator(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    tid = task.required_inputs.get("team_id") or req.team_id
    pid = task.required_inputs.get("player_id") or req.player_id
    if not tid and not pid:
        out.succeeded = False
        out.error = "Operator agent requires team_id or player_id."
        return out
    args: dict[str, Any] = {
        "player_id": str(pid or "__TEAM__"),
        "team_id": str(tid) if tid else None,
        "map_id": req.map_id,
        "side": req.side,
        "game_patch": req.game_patch,
        "as_of_date": req.as_of_date,
    }
    res, rec = executor.execute(
        "get_operator_profile",
        args,
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if rec.status != "SUCCESS":
        out.succeeded = False
        out.error = rec.error_message
        return out
    prof = res.get("profile", {})
    op_open = res.get("openings", {})
    out.structured_payloads.append({"tool": "get_operator_profile", "data": res})
    out.findings.append(
        AgentFinding(
            finding_id=f"f_op_{pid or tid}",
            agent_id=task.assigned_agent,
            finding_category="operator_profiling",
            title=f"Operator Profile ({'player ' + str(pid) if pid else 'team ' + str(tid)})",
            team_id=str(tid) if tid else None,
            player_id=str(pid) if pid else None,
            map_id=req.map_id,
            dataset_version=str(res.get("dataset_commit_sha", "unknown")),
            observation_category="POSSESSION_AND_KILL",
            numerical_metrics={
                "possession_count": prof.get("possession_count"),
                "kill_count": prof.get("kill_count"),
                "damage_event_count": prof.get("damage_event_count"),
                "damage_total": prof.get("damage_total"),
                "operator_first_kills": op_open.get("operator_first_kills"),
                "operator_carrier_first_deaths": op_open.get("operator_carrier_first_deaths"),
            },
            sample_size=int(prof.get("possession_count", 0) or 0),
            evidence_references=list(res.get("evidence_series_ids", []))[:8]
            or [f"op:{pid or tid}"],
            limitations=list(res.get("statistical_limitations", []))[:5],
            interpretation=(
                f"Observed {prof.get('possession_count')} freeze-time Operator POSSESSION rounds, "
                f"{prof.get('kill_count')} KILL events, and {prof.get('damage_total')} damage "
                "(0 firing/purchase/kill-coord telemetry in STL)."
            ),
        )
    )
    out.limitations.extend(list(res.get("statistical_limitations", [])))

    if tid:
        ix, r_ix = executor.execute(
            "get_utility_operator_interactions",
            _base_scope_args(req, team_id=str(tid)),
            agent_id=task.assigned_agent,
            task_id=task.task_id,
            allowed_tools=allowed_tools,
        )
        if r_ix.status == "SUCCESS":
            conds = list(ix.get("conditions", []))
            out.findings.append(
                AgentFinding(
                    finding_id=f"f_op_ix_{tid}",
                    agent_id=task.assigned_agent,
                    finding_category="utility_operator_interaction",
                    title=f"Utility x Operator Temporal Co-Occurrence (team={tid})",
                    team_id=str(tid),
                    map_id=req.map_id,
                    observation_category="TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT",
                    numerical_metrics={
                        "total_operator_possession_rounds": ix.get(
                            "total_operator_possession_rounds"
                        ),
                        "top_condition": conds[0] if conds else None,
                    },
                    sample_size=int(ix.get("total_operator_possession_rounds", 0) or 0),
                    evidence_references=[f"op:team:{tid}"],
                    limitations=list(ix.get("limitations", []))[:4],
                    interpretation=(
                        "Temporal/round co-occurrence only; never implies causal vision-block "
                        "or guaranteed counter-effectiveness."
                    ),
                )
            )
    return out


def _run_player(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    pid = str(task.required_inputs.get("player_id") or req.player_id or "")
    if not pid:
        out.succeeded = False
        out.error = "Player agent requires player_id."
        return out
    res, rec = executor.execute(
        "get_player_profile",
        {
            "player_id": pid,
            "team_id": req.team_id,
            "map_id": req.map_id,
            "side": req.side,
            "game_patch": req.game_patch,
            "as_of_date": req.as_of_date,
        },
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if rec.status != "SUCCESS":
        out.succeeded = False
        out.error = rec.error_message
        return out
    out.structured_payloads.append({"tool": "get_player_profile", "data": res})
    stints = list(res.get("historical_stints", []))
    out.findings.append(
        AgentFinding(
            finding_id=f"f_player_{pid}",
            agent_id=task.assigned_agent,
            finding_category="player_profile",
            title=f"Player Profile: {res.get('player_name')} ({pid})",
            player_id=pid,
            map_id=req.map_id,
            dataset_version=str(res.get("dataset_commit_sha", "unknown")),
            numerical_metrics={
                "series_played": res.get("series_played"),
                "games_played": res.get("games_played"),
                "rounds_played": res.get("rounds_played"),
                "kd_ratio": res.get("kd_ratio"),
                "damage_per_round": res.get("damage_per_round"),
                "opening_duel_win_rate": res.get("opening_duel_win_rate"),
                "operator_kills": res.get("operator_kills"),
                "historical_stints_count": len(stints),
            },
            sample_size=int(res.get("rounds_played", 0) or 0),
            evidence_references=[f"player:{pid}"],
            limitations=list(res.get("limitations", []))
            + ["Statistics describe historical rounds, never personality or permanent traits."],
            interpretation=(
                f"{res.get('player_name')} resolved across {len(stints)} stint(s): "
                f"K/D={res.get('kd_ratio')}, ADR={res.get('damage_per_round')}, "
                f"OpeningWR={res.get('opening_duel_win_rate')}."
            ),
        )
    )
    out.limitations.extend(list(res.get("limitations", [])))
    return out


def _run_player_compare(
    task: PlannedTask,
    *,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    res, rec = executor.execute(
        "compare_players",
        dict(task.required_inputs),
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if rec.status != "SUCCESS":
        out.succeeded = False
        out.error = rec.error_message
        return out
    pa = res.get("player_a", {})
    pb = res.get("player_b", {})
    out.structured_payloads.append({"tool": "compare_players", "data": res})
    out.findings.append(
        AgentFinding(
            finding_id=f"f_cmp_players_{pa.get('player_id')}_{pb.get('player_id')}",
            agent_id=task.assigned_agent,
            finding_category="player_comparison",
            title=f"Player Comparison: {pa.get('player_name')} vs {pb.get('player_name')}",
            player_id=str(pa.get("player_id")),
            numerical_metrics={
                "player_a_kd": pa.get("kd_ratio"),
                "player_a_adr": pa.get("damage_per_round"),
                "player_a_op_kills": pa.get("operator_kills"),
                "player_b_kd": pb.get("kd_ratio"),
                "player_b_adr": pb.get("damage_per_round"),
                "player_b_op_kills": pb.get("operator_kills"),
            },
            sample_size=int(pa.get("rounds_played", 0) or 0) + int(pb.get("rounds_played", 0) or 0),
            evidence_references=[f"player:{pa.get('player_id')}", f"player:{pb.get('player_id')}"],
            limitations=list(res.get("limitations", [])),
            interpretation=(
                f"{pa.get('player_name')} (K/D {pa.get('kd_ratio')}) vs "
                f"{pb.get('player_name')} (K/D {pb.get('kd_ratio')})."
            ),
        )
    )
    return out


def _run_prediction(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
) -> SpecialistOutput:
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    target_id = str(task.required_inputs.get("target_id") or "")
    task_name = str(task.required_inputs.get("task") or "series")
    if any(k in req.query.lower() for k in ("site", "landing", "in-round", "in_round")):
        task_name = "site_prediction" if "site" in req.query.lower() else "IN_ROUND"

    pred, r_pred = executor.execute(
        "get_approved_prediction",
        {"task": task_name, "target_id": target_id or None},
        agent_id=task.assigned_agent,
        task_id=task.task_id,
        allowed_tools=allowed_tools,
    )
    if r_pred.status != "SUCCESS":
        out.findings.append(
            AgentFinding(
                finding_id="f_pred_abstained",
                agent_id=task.assigned_agent,
                finding_category="ml_prediction",
                title="ML Prediction Abstained cleanly",
                observation_category="MODEL_UNAVAILABLE_OR_UNSUPPORTED",
                limitations=[r_pred.error_message or "Approved prediction unavailable."],
                interpretation="No approved ML probability emitted without validated target.",
            )
        )
        return out
    out.predictions.append(pred)
    out.findings.append(
        AgentFinding(
            finding_id=f"f_pred_{pred.get('prediction_id', 'ml')}",
            agent_id=task.assigned_agent,
            finding_category="ml_prediction",
            title=f"ML Task `{task_name}`: {pred.get('availability_status')}",
            model_version=str(pred.get("model_id") or pred.get("model_version") or "none"),
            observation_category="APPROVED_ML_INFERENCE",
            numerical_metrics={
                "predicted_probabilities": pred.get("predicted_probabilities", {}),
                "data_completeness": pred.get("data_completeness"),
            },
            evidence_references=[f"model:{pred.get('model_id')}"] if pred.get("model_id") else [],
            limitations=list(pred.get("known_limitations", [])),
            interpretation=(
                f"Status={pred.get('availability_status')} "
                f"({pred.get('unavailable_reason') or pred.get('calibration_status')})."
            ),
        )
    )
    return out


def _check_composition(user_comp: list[str]) -> tuple[set[str], list[str]]:
    if not user_comp:
        return set(), [
            "Own composition unspecified; utility/role recommendations assume flexible slots."
        ]
    registered = list_registered_abilities()
    agent_role_map = {spec.agent_id.lower(): spec.agent_role for spec in registered}
    known = set(agent_role_map)
    valid = {a.strip().lower() for a in user_comp if a.strip().lower() in known}
    unknown = [a for a in user_comp if a.strip().lower() not in known]
    roles = {agent_role_map[a] for a in valid}
    ab_cats: set[str] = set()
    for spec in registered:
        if spec.agent_id.lower() in valid:
            for c in spec.categories:
                ab_cats.add(c.value)
    notes = [f"Validated own composition agents={sorted(valid)}, roles={sorted(roles)}."]
    if unknown:
        notes.append(f"Ignored unknown agent names in composition: {unknown}.")
    if "VISION_BLOCK" not in ab_cats:
        notes.append("Composition lacks VISION_BLOCK controller smokes.")
    return ab_cats, notes


def _run_strategy(
    task: PlannedTask,
    *,
    req: WorkflowRequest,
    executor: SafeToolExecutor,
    allowed_tools: tuple[str, ...],
    findings: list[dict[str, Any]],
    weaknesses: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    budget_usage: BudgetUsage | None,
    llm_provider: LLMProvider | None,
    cancelled: bool,
) -> SpecialistOutput:
    _ = (executor, allowed_tools, cancelled)
    out = SpecialistOutput(task_id=task.task_id, agent_id=task.assigned_agent, succeeded=True)
    ab_cats, comp_notes = _check_composition(req.user_composition)
    has_smoke = (not req.user_composition) or ("VISION_BLOCK" in ab_cats)
    has_flash = (not req.user_composition) or ("FLASH_DISRUPT" in ab_cats)

    overview = next((f for f in findings if f.get("finding_category") == "opponent_overview"), None)
    attack = next((f for f in findings if f.get("finding_category") == "attack_tendencies"), None)
    utility = next(
        (f for f in findings if f.get("finding_category") == "utility_intelligence"), None
    )
    operator = next(
        (f for f in findings if f.get("finding_category") == "operator_profiling"), None
    )

    recs: list[CounterRecommendation] = []
    scrims: list[PracticeObjective] = []

    if overview:
        m = overview.get("numerical_metrics", {})
        atk_wr = m.get("attack_round_win_rate")
        def_wr = m.get("defence_round_win_rate")
        od_wr = m.get("opening_duel_win_rate")
        rd_n = int(overview.get("sample_size") or 0)
        ev = list(overview.get("evidence_references", []))
        if isinstance(atk_wr, float) and isinstance(def_wr, float):
            weaker_side = "DEFENCE" if def_wr < atk_wr else "ATTACK"
            delta = abs(atk_wr - def_wr)
            pb = compute_priority_breakdown(
                support_tier="STRONGLY_SUPPORTED" if rd_n >= 80 else "PRELIMINARY",
                effect_magnitude=max(0.15, delta * 2.0),
                independent_series_count=int(m.get("series_played") or 3),
                sample_size=rd_n,
                recency_factor=0.85,
                opponent_specific=True,
                map_specific=bool(req.map_id),
                warning_fraction=0.2,
                practical_usefulness=0.85,
            )
            recs.append(
                CounterRecommendation(
                    recommendation_id="rec_side_pressure",
                    title=f"Target Opponent {weaker_side} Tendencies & Opening Pace",
                    category="MAP_PREPARATION",
                    tactical_objective=f"Apply structured pressure against {weaker_side} rounds.",
                    map_id=req.map_id,
                    side=weaker_side,
                    addressed_finding_id=str(overview.get("finding_id")),
                    supporting_evidence=ev[:8],
                    supporting_metrics={
                        "attack_round_win_rate": atk_wr,
                        "defence_round_win_rate": def_wr,
                        "opening_duel_win_rate": od_wr,
                    },
                    proposed_action=(
                        f"Prioritize scrim reps vs opponent {weaker_side} setups; drill "
                        f"{'smoke/flash' if (has_smoke and has_flash) else 'default info'} lanes."
                    ),
                    tactical_rationale=(
                        f"Historical split shows attack={atk_wr:.3f} vs defence={def_wr:.3f} "
                        f"across n={rd_n} rounds."
                    ),
                    expected_qualitative_benefit=(
                        "Improves preparation focus on the historically lower-performing half."
                    ),
                    required_assumptions=comp_notes,
                    potential_disadvantages=[
                        "Over-committing defaults can become readable if opponent swaps agents."
                    ],
                    alternative_approaches=[
                        "Balance slow mid-control defaults with disciplined save rounds."
                    ],
                    execution_considerations=[
                        "Review specific series VODs before finalizing site protocols."
                    ],
                    validation_requirements=[
                        "Verify recent patch map compositions in scrims before match day."
                    ],
                    evidence_strength="STRONG" if rd_n >= 80 else "MODERATE",
                    priority_tier=(
                        "High-priority preparation"
                        if pb.total_priority_score >= 65.0
                        else "Worth investigating"
                    ),
                    priority_score=pb.total_priority_score,
                    priority_reasoning=pb.score_disclaimer,
                    composition_compatible=True,
                    composition_notes=comp_notes,
                )
            )
            scrims.append(
                PracticeObjective(
                    objective_id="scrim_side_drill",
                    objective=f"Rehearse antistrat protocols targeting {weaker_side} half.",
                    supporting_finding_id=str(overview.get("finding_id")),
                    map_id=req.map_id,
                    required_roles_or_agents=req.user_composition or ["Controller", "Initiator"],
                    suggested_activity="Run 12-round custom scrim halves mirroring opponent side.",
                    observable_success_criteria=(
                        "Document VOD trade-rate and early opening survival in practice notes."
                    ),
                    evidence_limitations=[
                        "Practice drills do not guarantee match-day victory or exact win-rate lift."
                    ],
                )
            )

    if utility:
        um = utility.get("numerical_metrics", {})
        c_rd = um.get("casts_per_eligible_round")
        if c_rd is not None:
            recs.append(
                CounterRecommendation(
                    recommendation_id="rec_utility_timing",
                    title="Counter-Pace Pre-First-Kill Utility Casts",
                    category="UTILITY_TIMING_ADJUSTMENTS",
                    tactical_objective="Baited early utility depletion before late commitments.",
                    map_id=req.map_id,
                    addressed_finding_id=str(utility.get("finding_id")),
                    supporting_evidence=list(utility.get("evidence_references", []))[:6],
                    supporting_metrics={
                        "total_casts": um.get("total_casts"),
                        "casts_per_eligible_round": c_rd,
                        "pre_first_kill_casts": um.get("pre_first_kill_casts"),
                    },
                    proposed_action=(
                        "Fake early noise presence with low-cost abilities to draw out opponent "
                        "pre-first-kill smokes before re-hitting lanes."
                    ),
                    tactical_rationale=(
                        f"Observed {um.get('pre_first_kill_casts')} pre-first-kill casts "
                        f"({c_rd} casts/round across {um.get('eligible_round_count')} rounds)."
                    ),
                    expected_qualitative_benefit=(
                        "Forces defender cooldown expenditure prior to commit timing."
                    ),
                    required_assumptions=comp_notes,
                    potential_disadvantages=["Over-faking risks running low on round clock."],
                    alternative_approaches=["Fast synchronized burst before early anchor setup."],
                    execution_considerations=[
                        "STL shows cast origins only, not verified landing zones; review VODs."
                    ],
                    validation_requirements=["Check cooldown timings on current patch."],
                    evidence_strength="MODERATE",
                    priority_tier="Worth investigating",
                    priority_score=61.5,
                    priority_reasoning="Heuristic salience combining pre-FK cast volume & scope.",
                    composition_compatible=has_smoke,
                    composition_notes=comp_notes,
                )
            )

    if operator:
        om = operator.get("numerical_metrics", {})
        poss = int(om.get("possession_count") or 0)
        if poss > 0:
            action = (
                "Layer smoke + flash utility across long-angle choke points in Operator rounds."
                if (has_smoke and has_flash)
                else "Use double-peek trading and jump-peeking (comp lacks smoke+flash)."
            )
            recs.append(
                CounterRecommendation(
                    recommendation_id="rec_operator_counterplay",
                    title="Operator Counterplay & Freeze-Time Choke Denial",
                    category="OPERATOR_COUNTERPLAY",
                    tactical_objective="Deny uncontested opening Operator sightlines.",
                    map_id=req.map_id,
                    addressed_finding_id=str(operator.get("finding_id")),
                    supporting_evidence=list(operator.get("evidence_references", []))[:6],
                    supporting_metrics={
                        "possession_count": poss,
                        "kill_count": om.get("kill_count"),
                        "operator_first_kills": om.get("operator_first_kills"),
                    },
                    proposed_action=action,
                    tactical_rationale=(
                        f"Confirmed {poss} freeze-time Operator possessions and "
                        f"{om.get('kill_count')} kills."
                    ),
                    expected_qualitative_benefit=(
                        "Reduces dry-peek exposure against confirmed sniper buy rounds."
                    ),
                    required_assumptions=comp_notes,
                    potential_disadvantages=[
                        "Heavy utility commit leaves fewer pieces for post-plant."
                    ],
                    alternative_approaches=["Avoid dry-peeking main lanes early; split mid."],
                    execution_considerations=[
                        "KILL coords and shot counts are absent in STL; confirm angles via VOD."
                    ],
                    validation_requirements=[
                        "Track opponent economy threshold before round start."
                    ],
                    evidence_strength="MODERATE" if poss >= 15 else "HYPOTHESIS",
                    priority_tier=(
                        "High-priority preparation"
                        if poss >= 25
                        else "Experimental tactical hypothesis"
                    ),
                    priority_score=68.0 if poss >= 25 else 44.0,
                    priority_reasoning=(
                        "Priority scales with confirmed freeze-time Operator possession frequency."
                    ),
                    composition_compatible=has_smoke,
                    composition_notes=comp_notes,
                    is_hypothesis=poss < 15,
                )
            )

    for wk in weaknesses[:2]:
        recs.append(
            CounterRecommendation(
                recommendation_id=f"rec_wk_{wk.get('weakness_id')}",
                title=f"Investigate Pattern: {wk.get('observed_pattern')}",
                category="TACTICAL_HYPOTHESIS",
                tactical_objective="Verify statistically flagged historical tendency.",
                map_id=req.map_id,
                addressed_finding_id=str(wk.get("weakness_id")),
                supporting_evidence=list(wk.get("evidence_references", []))[:4],
                supporting_metrics=dict(wk.get("supporting_metrics", {})),
                proposed_action=(
                    "Audit recent VODs around this flagged metric before committing tournament "
                    "counters."
                ),
                tactical_rationale="Flagged by DEFF-clustered & BH-FDR statistical screen.",
                expected_qualitative_benefit="Targets coach VOD review toward non-random deltas.",
                required_assumptions=["Treated strictly as hypothesis until VOD confirmation."],
                potential_disadvantages=["False positives remain possible across patch shifts."],
                alternative_approaches=["Compare recent 5 series vs full-corpus window."],
                validation_requirements=["Requires coach film check prior to live play."],
                evidence_strength="HYPOTHESIS",
                priority_tier="Experimental tactical hypothesis",
                priority_score=46.0,
                priority_reasoning="Heuristic hypothesis rank pending VOD confirmation.",
                composition_compatible=True,
                composition_notes=comp_notes,
                is_hypothesis=True,
            )
        )

    # Optional non-numeric narrative polish strictly bounded by budget & governance
    provider = llm_provider or resolve_optional_llm_provider(executor.registry.settings)
    if (
        provider is not None
        and recs
        and not provider.is_external  # Never send restricted STL summaries to cloud APIs
        and budget_usage is not None
        and budget_usage.llm_calls < 2
    ):
        try:
            gen = provider.generate(
                system_prompt="Polish tactical rationale concisely without altering numbers.",
                user_prompt=f"Objective: {req.query}\nTop action: {recs[0].proposed_action}",
                max_tokens=180,
            )
            budget_usage.llm_calls += 1
            budget_usage.input_tokens += 60
            budget_usage.output_tokens += min(180, len(gen.text.split()) * 2)
        except Exception:
            pass

    if not recs and attack is None:
        out.limitations.append("Insufficient team/map history to emit counter-strategies.")
    out.recommendations.extend(recs)
    out.practice_objectives.extend(scrims)

    # Task 15 scenario summary using clustered ratio helper cleanly
    if predictions:
        p0 = predictions[0]
        out.scenarios.append(
            ScenarioComparisonFinding(
                scenario_id="sc_approved_ml",
                scenario_kind="APPROVED_ML_ESTIMATE",
                title=f"Approved Model Conditional Estimate ({p0.get('model_id')})",
                supported=p0.get("availability_status") == "AVAILABLE",
                metrics=dict(p0.get("predicted_probabilities", {})),
                limitations=list(p0.get("known_limitations", [])),
            )
        )
    return out
