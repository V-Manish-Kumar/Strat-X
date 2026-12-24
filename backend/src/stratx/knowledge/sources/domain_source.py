"""Verified VALORANT Domain Knowledge Base builder (Task 5)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from stratx.core.config import Settings
from stratx.intelligence.operator.weapon_registry import list_canonical_weapons
from stratx.intelligence.utility.ability_registry import list_registered_abilities
from stratx.knowledge.schemas import AccessClassification, KnowledgeDocument
from stratx.storage.analytical import resolve_analytical_paths

_REGISTERED_STAT_METRICS: tuple[str, ...] = (
    "series_win_rate",
    "map_win_rate",
    "attack_round_win_rate",
    "defence_round_win_rate",
    "pistol_round_win_rate",
    "overtime_round_win_rate",
    "opening_duel_win_rate",
    "first_kill_round_conversion",
    "round_recovery_after_first_death",
    "traded_death_rate",
    "attack_post_plant_win_rate",
    "defence_post_plant_win_rate",
    "economy_eco_win_rate",
    "economy_force_half_win_rate",
    "economy_full_buy_win_rate",
)


def _doc_checksum(title: str, content: str, facts_key: str) -> str:
    payload = f"{title}\n{content}\n{facts_key}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def _make_domain_doc(
    *,
    doc_id: str,
    doc_type: str,
    title: str,
    content: str,
    structured_facts: dict[str, object],
    agent_ids: list[str] | None = None,
    ability_ids: list[str] | None = None,
    weapon_ids: list[str] | None = None,
    map_ids: list[str] | None = None,
    limitations: list[str] | None = None,
    evidence_refs: list[str] | None = None,
    access: AccessClassification = "EDUCATIONAL_DERIVED",
) -> KnowledgeDocument:
    now = datetime.now(UTC)
    return KnowledgeDocument(
        document_id=doc_id,
        source_id="domain_valorant",
        document_type=doc_type,
        title=title,
        content=content,
        structured_facts=structured_facts,
        knowledge_category="official_game_knowledge",
        agent_ids=agent_ids or [],
        ability_ids=ability_ids or [],
        weapon_ids=weapon_ids or [],
        map_ids=map_ids or [],
        evidence_refs=evidence_refs or ["domain_valorant:v7.0.0"],
        limitations=limitations or [],
        source_authority="STRAT-X Verified Domain Registry v7.0",
        access_classification=access,
        content_checksum=_doc_checksum(title, content, repr(sorted(structured_facts.items()))),
        created_at=now,
        updated_at=now,
    )


def build_domain_knowledge_documents(settings: Settings) -> list[KnowledgeDocument]:
    """Generate verified game-mechanics, agent, weapon, map, metric, and tactic documents."""
    docs: list[KnowledgeDocument] = []

    docs.append(
        _make_domain_doc(
            doc_id="dom:fundamental:round_structure_and_objectives",
            doc_type="domain_fundamental",
            title="VALORANT Competitive Match, Round Structure & Objectives",
            content=(
                "Standard VALORANT competitive matches pit two five-player teams (Attackers vs "
                "Defenders) across 24 regulation rounds, swapping sides after Round 12. The first "
                "team to reach 13 rounds wins unless tied 12-12, which triggers win-by-two "
                "overtime (round > 24) alternating sides per round with fixed 5,000-credit "
                "resets. Attackers win via eliminating all Defenders or detonating the Spike "
                "(4.0s plant, 45.0s countdown to detonation). Defenders win by eliminating "
                "Attackers before plant, expiring the round clock, or defusing a planted Spike "
                "(7.0s full defuse or two 3.5s half-ticks)."
            ),
            structured_facts={
                "regulation_rounds": 24,
                "half_length": 12,
                "target_rounds_to_win": 13,
                "overtime_start_round": 25,
                "overtime_credits": 5000,
                "spike_plant_seconds": 4.0,
                "spike_defuse_seconds": 7.0,
                "spike_detonation_seconds": 45.0,
            },
            limitations=[
                "Standard competitive ruleset; swiftplay or custom modifiers are out of scope."
            ],
            evidence_refs=["domain:valorant_competitive_ruleset"],
        )
    )

    docs.append(
        _make_domain_doc(
            doc_id="dom:fundamental:economy_tiers_and_buy_conventions",
            doc_type="domain_fundamental",
            title="VALORANT Economy Mechanics & STRAT-X Buy Tier Conventions",
            content=(
                "Teams earn round credits from wins, loss-bonus streaks, kills, and Spike plants. "
                "STRAT-X classifies freeze-time round economy using verified total team loadout "
                "values (`loadoutValue` + remaining credits) into four analytical tiers: PISTOL "
                "(Round 1 and Round 13), ECO (loadout < 8,500 credits), FORCE_HALF (8,500 to "
                "16,999 credits), and FULL_BUY (>= 17,000 team loadout credits). Anti-eco rounds "
                "denote FULL_BUY teams facing ECO opponents. Because GRID_STL_OFFICIAL logs omit "
                "per-item purchase events (`equipment_ids = NULL`), tiers reflect total loadout "
                "monetary thresholds rather than verified individual gun buy counts."
            ),
            structured_facts={
                "pistol_rounds": [1, 13],
                "eco_max_loadout": 8500,
                "full_buy_min_loadout": 17000,
                "individual_purchase_events_in_stl": 0,
            },
            limitations=[
                "Buy-tier boundaries are transparent STRAT-X conventions, not official Riot terms.",
                "STL datasets omit per-item buy logs and individual credit drops.",
            ],
            evidence_refs=["domain:economy_conventions", "stratx.domain.models:EconomyConfig"],
        )
    )

    docs.append(
        _make_domain_doc(
            doc_id="dom:tactics:execution_defaults_retakes_trading",
            doc_type="domain_fundamental",
            title="VALORANT Tactical Concepts & Analytical Distinction Boundaries",
            content=(
                "Coaches analyze round execution via established concepts: (1) Defaults split "
                "early presence across lanes to probe utility and deny information before "
                "late-round grouping; (2) Fast executes layer flashes, smokes, and molotovs "
                "inside <8s bursts onto one site; (3) Split attacks pinch a site simultaneously "
                "from main and mid; "
                "(4) Retakes coordinate utility from defender rotations to clear post-plant angles "
                "and stick half/full defuses; (5) Trading uses staggered spacing so teammates "
                "refrag within <= 5.0 seconds. Analytical caveat: STRAT-X measures trading within "
                "a 5.0s window and utility coordination within 8.0s as observable temporal "
                "associations—not proof of intentional baiting, comms, or smoke vision-blocking."
            ),
            structured_facts={
                "trade_window_seconds": 5.0,
                "utility_coordination_window_seconds": 8.0,
                "post_plant_analysis_supported": True,
                "bombsite_abc_labels_available": False,
                "continuous_rotation_telemetry_available": False,
            },
            limitations=[
                "Interpretation note: Tactical archetypes reflect general coaching terminology.",
                "GRID_STL_OFFICIAL lacks A/B/C site IDs and continuous full-round coordinates.",
            ],
            evidence_refs=["docs/TACTICAL_ENGINE.md", "docs/UTILITY_OPERATOR_INTERACTIONS.md"],
        )
    )

    # Group verified abilities per agent (29 agents, 111 abilities) so each agent stays coherent
    by_agent: dict[str, list[dict[str, object]]] = {}
    for spec in list_registered_abilities():
        by_agent.setdefault(spec.agent_id, []).append(
            {
                "agent_name": spec.agent_name,
                "agent_role": spec.agent_role,
                "ability_id": spec.ability_id,
                "ability_name": spec.ability_name,
                "categories": [c.value for c in spec.categories],
                "slots": list(spec.observed_slots),
                "damage_weapon_id": spec.damage_weapon_id,
                "notes": spec.slot_notes,
            }
        )

    for agent_id, specs in sorted(by_agent.items()):
        agent_name = str(specs[0]["agent_name"])
        agent_role = str(specs[0]["agent_role"])
        lines = [
            f"Agent: {agent_name} (`{agent_id}`), Role: {agent_role}.",
            "Verified ability specs from STRAT-X Ability Registry (`GRID_STL_OFFICIAL` v5.0):",
        ]
        ab_ids: list[str] = []
        for s in specs:
            ab_id = str(s["ability_id"])
            ab_ids.append(ab_id)
            cats = ", ".join(s["categories"])  # type: ignore[arg-type]
            slots = "/".join(s["slots"])  # type: ignore[arg-type]
            extra = f" | Damage source: `{s['damage_weapon_id']}`" if s["damage_weapon_id"] else ""
            note = f" | Note: {s['notes']}" if s["notes"] else ""
            lines.append(
                f"- `{s['ability_name']}` (`{ab_id}`, slots: {slots}): [{cats}]{extra}{note}"
            )
        docs.append(
            _make_domain_doc(
                doc_id=f"dom:agent:{agent_id}",
                doc_type="agent_ability",
                title=f"VALORANT Agent & Abilities: {agent_name} ({agent_role})",
                content="\n".join(lines),
                structured_facts={
                    "agent_id": agent_id,
                    "agent_name": agent_name,
                    "agent_role": agent_role,
                    "ability_count": len(specs),
                    "abilities": specs,
                },
                agent_ids=[agent_id],
                ability_ids=ab_ids,
                limitations=[
                    "Ability spatial supplement records caster origin/aim only, "
                    "not projectile landings."
                ],
                evidence_refs=["stratx.intelligence.utility.ability_registry:v5.0.0"],
            )
        )

    # Weapons summary & Operator deep spec from verified weapon registry
    weapons = list_canonical_weapons()
    sniper_lines = []
    other_lines = []
    for w in weapons:
        cost_txt = (
            f"{w.equipment_cost_credits} credits" if w.equipment_cost_credits is not None else "n/a"
        )
        line = (
            f"- `{w.weapon_name}` (`{w.weapon_id}`): "
            f"category `{w.category.value}`, base cost `{cost_txt}`"
        )
        if w.is_operator or w.is_other_sniper:
            sniper_lines.append(line)
        else:
            other_lines.append(line)
    docs.append(
        _make_domain_doc(
            doc_id="dom:weapon:operator_and_snipers",
            doc_type="weapon_spec",
            title="VALORANT Operator & Sniper Rifles Specification (51-ID Weapon Registry)",
            content=(
                "Verified sniper specifications distinguishing the 4,700-credit Operator from "
                "Outlaw (2,400 credits) and Marshal (950 credits):\n"
                + "\n".join(sniper_lines)
                + "\n\nObservation & telemetry boundaries in GRID_STL_OFFICIAL:\n"
                "- Freeze-time `POSSESSION`: 11,659 Operator snapshots with coordinates.\n"
                "- Combat `KILL` (8,191) and `DAMAGE` (8,853): 0 coordinates.\n"
                "- `FIRE`/`PURCHASE`/`EQUIP`: 0 rows in STL; `unknown` kills never Operator."
            ),
            structured_facts={
                "operator_cost_credits": 4700,
                "outlaw_cost_credits": 2400,
                "marshal_cost_credits": 950,
                "canonical_weapon_count": len(weapons),
                "stl_operator_possession_rows": 11659,
                "stl_operator_kill_rows": 8191,
                "stl_operator_damage_rows": 8853,
                "stl_operator_fire_purchase_equip_rows": 0,
            },
            weapon_ids=[w.weapon_id for w in weapons],
            limitations=[
                "Credit costs reflect standard buy pricing; saved guns require no purchase.",
                "STL omits firing shots and kill/damage coordinates.",
            ],
            evidence_refs=["stratx.intelligence.operator.weapon_registry:v5.0.0"],
        )
    )
    docs.append(
        _make_domain_doc(
            doc_id="dom:weapon:canonical_catalog",
            doc_type="weapon_spec",
            title="VALORANT Complete 51-Identifier Weapon & Damage Source Catalog",
            content="Verified weapons and ability damage sources:\n" + "\n".join(other_lines),
            structured_facts={"total_weapon_ids": len(weapons)},
            weapon_ids=[w.weapon_id for w in weapons],
            limitations=["Exact match to normalized GRID weapon_id and damageDealtSources."],
            evidence_refs=["stratx.preprocessing.normalization:CANONICAL_WEAPON_CATEGORIES"],
        )
    )

    # Verified metric definitions aligned with CorpusTacticalEngine & statistical methodology
    metric_lines = [f"- `{k}`" for k in _REGISTERED_STAT_METRICS]
    docs.append(
        _make_domain_doc(
            doc_id="dom:metrics:statistical_methodology_and_definitions",
            doc_type="domain_fundamental",
            title="STRAT-X Metric Definitions, Clustered DEFF & BH-FDR Methodology",
            content=(
                "Every analytical percentage in STRAT-X reports raw numerator/denominator, "
                "Wilson 95% confidence intervals, Taylor-linearized series-cluster variance "
                "(accounting for BO3/BO5 round correlation via design effect DEFF >= 1.0), "
                "Cohen's h effect size vs global "
                "corpus baseline, and Benjamini-Hochberg false discovery rate (FDR q <= 0.10).\n"
                "Registered tactical statistical metrics:\n" + "\n".join(metric_lines)
            ),
            structured_facts={
                "wilson_confidence_level": 0.95,
                "fdr_threshold": 0.10,
                "min_pattern_samples": 10,
                "min_weakness_samples": 15,
                "min_weakness_series": 3,
                "supported_metrics": list(_REGISTERED_STAT_METRICS),
            },
            limitations=["Statistical FDR screening detects association, not causal proof."],
            evidence_refs=["docs/METRIC_DEFINITIONS.md", "docs/STATISTICAL_METHODOLOGY.md"],
        )
    )

    # Map inventory & empirical coordinate bounds (from DuckDB if available, else canonical names)
    analytical = resolve_analytical_paths(settings)
    map_rows: list[tuple[str, str, int]] = []
    if analytical.duckdb_path.is_file():
        import duckdb

        conn = duckdb.connect(str(analytical.duckdb_path), read_only=True)
        try:
            map_rows = [
                (str(r[0]), str(r[1]), int(r[2]))
                for r in conn.execute(
                    """
                    SELECT g.map_id, COALESCE(MAX(m.name), g.map_id) AS name, COUNT(*) AS games
                    FROM games g
                    LEFT JOIN maps m ON m.map_id = g.map_id
                    JOIN series s ON s.series_id = g.series_id
                    WHERE s.session_valid = TRUE
                    GROUP BY g.map_id
                    ORDER BY games DESC, g.map_id
                    """
                ).fetchall()
            ]
        finally:
            conn.close()
    if not map_rows:
        map_rows = [
            (m, m.title(), 0)
            for m in (
                "haven",
                "lotus",
                "split",
                "ascent",
                "pearl",
                "sunset",
                "bind",
                "icebox",
                "fracture",
                "corrode",
                "breeze",
                "abyss",
                "summit",
            )
        ]

    for mid, mname, game_count in map_rows:
        docs.append(
            _make_domain_doc(
                doc_id=f"dom:map:{mid}",
                doc_type="map_spec",
                title=f"VALORANT Competitive Map Profile: {mname} (`{mid}`)",
                content=(
                    f"Map: {mname} (`{mid}`). Observed in `{game_count}` analytical games under "
                    "GRID_STL_OFFICIAL (`grid_valorant_map_cm`, 2D x/y event coords and 3D z_up "
                    "ability cast origins). STL Limitation: Explicit named callouts and A/B/C "
                    "bombsite polygon coordinates are absent from official STL feeds "
                    "(`bombsite_abc_labels = 0`), so STRAT-X uses verified `500 cm` spatial bins "
                    "and region coordinates rather than fabricated callouts or bombsite win rates."
                ),
                structured_facts={
                    "map_id": mid,
                    "map_name": mname,
                    "observed_stl_games": game_count,
                    "coordinate_unit": "centimeters",
                    "site_polygons_available": False,
                },
                map_ids=[mid],
                limitations=[
                    "Callout names and A/B/C site boundaries are not supplied by GRID_STL_OFFICIAL."
                ],
                evidence_refs=[
                    f"map:{mid}",
                    "stratx.preprocessing.normalization:COORDINATE_SYSTEM_SPEC",
                ],
            )
        )

    return docs
