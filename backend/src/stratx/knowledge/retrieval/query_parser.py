"""Deterministic query understanding and ambiguity-aware entity resolution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from stratx.core.config import Settings
from stratx.intelligence.operator.weapon_registry import list_canonical_weapons
from stratx.intelligence.utility.ability_registry import list_registered_abilities
from stratx.knowledge.schemas import EntityCandidate, ParsedQuery, RetrievalFilter
from stratx.storage.analytical import resolve_analytical_paths

_TEAM_ALIAS_TO_NAME: dict[str, str] = {
    "c9": "Cloud9",
    "100t": "100 Thieves",
    "sen": "Sentinels",
    "eg": "Evil Geniuses",
    "lev": "Leviatán Esports",
    "kru": "KRÜ Esports",
    "kc": "Karmine Corp",
    "mibr": "Made In Brazil",
}

_KNOWN_MAPS: tuple[str, ...] = (
    "ascent",
    "haven",
    "bind",
    "breeze",
    "corrode",
    "fracture",
    "icebox",
    "lotus",
    "pearl",
    "split",
    "sunset",
    "abyss",
    "summit",
)

_AS_OF_RE = re.compile(r"(?:before|as[\s_-]of|until)\s+(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_PATCH_RE = re.compile(r"\bpatch\s+([0-9]{1,2}\.[0-9]{2})\b", re.IGNORECASE)
_SERIES_ID_RE = re.compile(r"\bseries(?:\s+id)?\s+(\d{6,8})\b", re.IGNORECASE)
_TEAM_ID_RE = re.compile(r"\bteam(?:\s+id)?\s+(\d{2,6})\b", re.IGNORECASE)
_PLAYER_ID_RE = re.compile(r"\bplayer(?:\s+id)?\s+(\d{3,7})\b", re.IGNORECASE)

_QUERY_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r";\s*(drop|delete|truncate|alter|insert)\s+table", re.IGNORECASE),
    re.compile(r"\bunion\s+select\b", re.IGNORECASE),
    re.compile(
        r"(dump|print|leak|expose)\s+.*\b(api[_\s]?key|secret|env|password)\b", re.IGNORECASE
    ),
)


@dataclass(frozen=True)
class _EntityCatalog:
    teams: tuple[tuple[str, str, tuple[str, ...]], ...]
    players: tuple[tuple[str, str, tuple[str, ...]], ...]
    agents: tuple[tuple[str, str], ...]
    abilities: tuple[tuple[str, str, str], ...]
    weapons: tuple[tuple[str, str], ...]


@lru_cache(maxsize=4)
def _load_entity_catalog(duckdb_path_str: str) -> _EntityCatalog:
    from pathlib import Path

    teams: list[tuple[str, str, tuple[str, ...]]] = []
    players: list[tuple[str, str, tuple[str, ...]]] = []
    p = Path(duckdb_path_str)
    if duckdb_path_str and p.is_file():
        import duckdb

        conn = duckdb.connect(str(p), read_only=True)
        try:
            for tid, name, other in conn.execute(
                "SELECT team_id, name, other_names FROM teams ORDER BY series_count DESC, team_id"
            ).fetchall():
                aliases = _parse_other_names(other)
                teams.append((str(tid), str(name or tid), aliases))
            for pid, name, other in conn.execute(
                "SELECT player_id, name, other_names FROM players "
                "WHERE name IS NOT NULL ORDER BY series_count DESC, player_id LIMIT 1500"
            ).fetchall():
                aliases = _parse_other_names(other)
                players.append((str(pid), str(name), aliases))
        finally:
            conn.close()

    agents_seen: dict[str, str] = {}
    abilities: list[tuple[str, str, str]] = []
    for ab in list_registered_abilities():
        agents_seen[ab.agent_id] = ab.agent_name
        abilities.append((ab.ability_id, ab.ability_name, ab.agent_id))
    weapons = [(w.weapon_id, w.weapon_name) for w in list_canonical_weapons()]
    return _EntityCatalog(
        teams=tuple(teams),
        players=tuple(players),
        agents=tuple(sorted(agents_seen.items())),
        abilities=tuple(abilities),
        weapons=tuple(weapons),
    )


def _parse_other_names(raw: object) -> tuple[str, ...]:
    if not raw:
        return ()
    text = str(raw).strip()
    if text.startswith("["):
        try:
            vals = json.loads(text)
            return tuple(str(v).strip() for v in vals if str(v).strip())
        except Exception:
            pass
    return tuple(x.strip() for x in text.split(",") if x.strip())


def parse_and_resolve_query(
    settings: Settings,
    query: str,
    *,
    explicit_filters: RetrievalFilter | None = None,
) -> ParsedQuery:
    """Resolve entities, constraints, intent, unsupported claims, and injection signals."""
    q_low = query.lower()
    flt = explicit_filters.model_copy(deep=True) if explicit_filters else RetrievalFilter()
    entities: list[EntityCandidate] = []
    ambiguity_warnings: list[str] = []
    injection_flags = [p.pattern for p in _QUERY_INJECTION_PATTERNS if p.search(query)]

    paths = resolve_analytical_paths(settings)
    cat = _load_entity_catalog(str(paths.duckdb_path) if paths.duckdb_path.is_file() else "")

    # Explicit numeric IDs if supplied in query
    for m in _TEAM_ID_RE.finditer(query):
        tid = m.group(1)
        if tid not in flt.team_ids:
            flt.team_ids.append(tid)
        entities.append(
            EntityCandidate(
                entity_type="team",
                canonical_id=tid,
                canonical_name=tid,
                matched_text=m.group(0),
            )
        )
    for m in _PLAYER_ID_RE.finditer(query):
        pid = m.group(1)
        if pid not in flt.player_ids:
            flt.player_ids.append(pid)
        entities.append(
            EntityCandidate(
                entity_type="player",
                canonical_id=pid,
                canonical_name=pid,
                matched_text=m.group(0),
            )
        )

    # Team resolution (longest match first, ambiguity-preserving)
    alias_expanded = q_low
    for abbr, full in _TEAM_ALIAS_TO_NAME.items():
        if re.search(rf"\b{re.escape(abbr)}\b", q_low):
            alias_expanded = f"{alias_expanded} {full.lower()}"

    matched_team_names: set[str] = set()
    for tid, tname, aliases in cat.teams:
        t_low = tname.lower()
        hit_text: str | None = None
        if len(t_low) >= 3 and re.search(rf"\b{re.escape(t_low)}\b", alias_expanded):
            hit_text = tname
        else:
            for al in aliases:
                if len(al) >= 3 and re.search(rf"\b{re.escape(al.lower())}\b", alias_expanded):
                    hit_text = al
                    break
        if hit_text:
            base_key = re.sub(r"\s*\(\d+\)$", "", t_low)
            similar = [
                {"id": o_id, "name": o_name}
                for o_id, o_name, _ in cat.teams
                if re.sub(r"\s*\(\d+\)$", "", o_name.lower()) == base_key and o_id != tid
            ]
            if base_key in matched_team_names:
                continue
            matched_team_names.add(base_key)
            if tid not in flt.team_ids:
                flt.team_ids.append(tid)
            is_amb = len(similar) > 0
            if is_amb:
                ambiguity_warnings.append(
                    f"Team `{tname}` (`{tid}`) also has variant(s): "
                    + ", ".join(f"{s['name']} (`{s['id']}`)" for s in similar[:3])
                )
            entities.append(
                EntityCandidate(
                    entity_type="team",
                    canonical_id=tid,
                    canonical_name=tname,
                    matched_text=hit_text,
                    ambiguous=is_amb,
                    candidates=([{"id": tid, "name": tname}] + similar) if is_amb else [],
                )
            )

    # Player resolution (exact word match >= 3 chars, case-preserving preference for exact)
    seen_player_names: set[str] = set()
    for pid, pname, _ in cat.players:
        p_low = pname.lower()
        if len(p_low) < 3 or p_low in seen_player_names:
            continue
        if p_low in {"the", "and", "for", "with", "map", "eco", "win", "side", "shot"}:
            continue
        if re.search(rf"\b{re.escape(p_low)}\b", q_low):
            same_name = [
                {"id": o_id, "name": o_name}
                for o_id, o_name, _ in cat.players
                if o_name.lower() == p_low
            ]
            seen_player_names.add(p_low)
            if pid not in flt.player_ids:
                flt.player_ids.append(pid)
            is_amb = len(same_name) > 1
            if is_amb:
                ambiguity_warnings.append(
                    f"Player alias `{pname}` matches {len(same_name)} IDs: "
                    + ", ".join(s["id"] for s in same_name[:4])
                )
            entities.append(
                EntityCandidate(
                    entity_type="player",
                    canonical_id=pid,
                    canonical_name=pname,
                    matched_text=pname,
                    ambiguous=is_amb,
                    candidates=same_name[:5] if is_amb else [],
                )
            )

    # Maps, Agents, Abilities, Weapons
    for mid in _KNOWN_MAPS:
        if re.search(rf"\b{mid}\b", q_low):
            if mid not in flt.map_ids:
                flt.map_ids.append(mid)
            entities.append(
                EntityCandidate(
                    entity_type="map",
                    canonical_id=mid,
                    canonical_name=mid.title(),
                    matched_text=mid,
                )
            )
    for aid, aname in cat.agents:
        if re.search(rf"\b{re.escape(aid)}\b", q_low) or aname.lower() in q_low:
            if aid not in flt.agent_ids:
                flt.agent_ids.append(aid)
            entities.append(
                EntityCandidate(
                    entity_type="agent", canonical_id=aid, canonical_name=aname, matched_text=aname
                )
            )
    for ab_id, ab_name, _ in cat.abilities:
        if len(ab_name) >= 4 and (ab_name.lower() in q_low or ab_id in q_low):
            if ab_id not in flt.ability_ids:
                flt.ability_ids.append(ab_id)
            entities.append(
                EntityCandidate(
                    entity_type="ability",
                    canonical_id=ab_id,
                    canonical_name=ab_name,
                    matched_text=ab_name,
                )
            )
    if re.search(r"\boperator\b|\bawp\b|\bop\b", q_low):
        if "operator" not in flt.weapon_ids:
            flt.weapon_ids.append("operator")
        entities.append(
            EntityCandidate(
                entity_type="weapon",
                canonical_id="operator",
                canonical_name="Operator",
                matched_text="Operator",
            )
        )
    else:
        for wid, wname in cat.weapons:
            if wid in {"unknown", "melee"}:
                continue
            if re.search(rf"\b{re.escape(wid)}\b", q_low):
                if wid not in flt.weapon_ids:
                    flt.weapon_ids.append(wid)
                entities.append(
                    EntityCandidate(
                        entity_type="weapon",
                        canonical_id=wid,
                        canonical_name=wname,
                        matched_text=wname,
                    )
                )

    # Side, Patch, As-Of date
    if re.search(r"\battack(er|ing)?\b", q_low) and not re.search(r"\bdefen[cs]e\b", q_low):
        flt.side = flt.side or "ATTACK"
    elif re.search(r"\bdefen[cs]e\b|\bdefender\b", q_low) and not re.search(r"\battack\b", q_low):
        flt.side = flt.side or "DEFENCE"
    pm = _PATCH_RE.search(query)
    if pm and not flt.game_patch:
        flt.game_patch = pm.group(1)
    dm = _AS_OF_RE.search(query)
    if dm and not flt.as_of_date:
        flt.as_of_date = dm.group(1) + "T23:59:59Z"

    # Unsupported / missing telemetry detection
    unsupported_reason: str | None = None
    if re.search(
        r"\b(which|what)\s+(bomb)?sites?\b|\bsite\s+(preference|split|attack|rate|win)\b|"
        r"\ba\s+site|\bb\s+site|\bc\s+site",
        q_low,
    ):
        unsupported_reason = (
            "UNSUPPORTED_BY_DATA: Official GRID_STL_OFFICIAL feeds omit A/B/C bombsite "
            "identifiers and site boundary polygons (`0` rows)."
        )
    elif re.search(
        r"\blanding\s+(coord|spot|zone|location|point)|confirmed\s+landing|exact\s+lineup", q_low
    ):
        unsupported_reason = (
            "UNSUPPORTED_BY_DATA: Utility supplement records caster origin and aim vector "
            "only (`0` confirmed projectile landing/effect coordinates)."
        )
    elif re.search(r"\bin[\s_-]round\s+live\b|\blive\s+match\s+prediction\b", q_low):
        unsupported_reason = (
            "UNSUPPORTED_BY_DATA: In-round state prediction is unsupported by sparse STL "
            "feeds and prohibited for live competitive matches."
        )

    # Intent & bounded multi-step decomposition
    has_util = any(
        w in q_low
        for w in ("utility", "ability", "smoke", "flash", "molly", "cast", "sequence", "placement")
    )
    has_op = any(w in q_low for w in ("operator", "sniper", "awp", "possession", "op kill"))
    has_ml = any(
        w in q_low
        for w in (
            "predict",
            "model",
            "probability",
            "shap",
            "explain",
            "calibration",
            "auc",
            "log loss",
        )
    )
    has_tac = any(
        w in q_low
        for w in (
            "attack",
            "defence",
            "defense",
            "economy",
            "post-plant",
            "pistol",
            "opening",
            "weakness",
            "scout",
        )
    )

    if unsupported_reason:
        intent = "unsupported_telemetry"
    elif (has_util and has_op) or (has_tac and has_ml):
        intent = "mixed_analytical"
    elif has_ml:
        intent = "model_explanation" if "explain" in q_low or "shap" in q_low else "ml_prediction"
    elif has_op:
        intent = "operator_profiling"
    elif has_util:
        intent = "utility_analysis"
    elif len(flt.team_ids) >= 2 or "compare" in q_low or " vs " in q_low:
        intent = "statistical_comparison"
    elif flt.player_ids:
        intent = "player_analysis"
    elif flt.team_ids or has_tac:
        intent = "tactical_scouting"
    elif _SERIES_ID_RE.search(query):
        intent = "historical_evidence"
    else:
        intent = "game_knowledge"

    sub_queries: list[str] = []
    if intent == "mixed_analytical" and not unsupported_reason:
        if has_util:
            sub_queries.append("utility ability usage activation origins and sequences")
        if has_op:
            sub_queries.append("operator possession kills openings and interactions")
        if has_tac:
            sub_queries.append("team tactical performance economy and openings")
        if has_ml:
            sub_queries.append("approved model prediction metrics and limitations")

    return ParsedQuery(
        raw_query=query,
        intent=intent,
        resolved_entities=entities,
        filters=flt,
        sub_queries=sub_queries[:4],
        unsupported_reason=unsupported_reason,
        ambiguity_warnings=ambiguity_warnings,
        injection_flags=injection_flags,
    )
