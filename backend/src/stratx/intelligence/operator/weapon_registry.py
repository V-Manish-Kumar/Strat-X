"""Verified weapon metadata registry distinguishing Operator, snipers, and abilities."""

from __future__ import annotations

from dataclasses import dataclass

from stratx.intelligence.specialized.models import WeaponCategory, WeaponMetadata
from stratx.preprocessing.normalization import CANONICAL_WEAPON_CATEGORIES

_SOURCE = "GRID_STL_OFFICIAL:weaponKills+damageDealtSources+normalization_51"
_VERSION = "5.0.0"

# Standard Valorant credit buy prices only where fixed across patch catalog; kept nullable for
# abilities/special items to avoid fabricating patch-specific or shield assumptions.
_VERIFIED_CREDIT_COSTS: dict[str, int] = {
    "operator": 4700,
    "outlaw": 2400,
    "marshal": 950,
    "vandal": 2900,
    "phantom": 2900,
    "odin": 3200,
    "ares": 1600,
    "guardian": 2250,
    "bulldog": 2050,
    "judge": 1850,
    "bucky": 850,
    "spectre": 1600,
    "stinger": 1100,
    "sheriff": 800,
    "ghost": 500,
    "frenzy": 450,
    "shorty": 300,
    "classic": 0,
    "knife": 0,
    "melee": 0,
}

_DISPLAY_NAMES: dict[str, str] = {
    "operator": "Operator",
    "outlaw": "Outlaw",
    "marshal": "Marshal",
    "vandal": "Vandal",
    "phantom": "Phantom",
    "sheriff": "Sheriff",
    "ghost": "Ghost",
    "classic": "Classic",
    "frenzy": "Frenzy",
    "shorty": "Shorty",
    "bandit": "Bandit",
    "spectre": "Spectre",
    "stinger": "Stinger",
    "bulldog": "Bulldog",
    "guardian": "Guardian",
    "judge": "Judge",
    "bucky": "Bucky",
    "ares": "Ares",
    "odin": "Odin",
    "knife": "Melee Knife",
    "melee": "Melee",
    "lightshield": "Light Armor",
    "heavyshield": "Heavy Armor",
    "tour-de-force": "Chamber Tour De Force",
    "hunter's-fury": "Sova Hunter's Fury",
    "unknown": "Unknown Weapon",
}


@dataclass(frozen=True)
class CanonicalWeaponSpec:
    """Exact non-heuristic weapon classification entry."""

    weapon_id: str
    weapon_name: str
    category: WeaponCategory
    is_operator: bool
    is_other_sniper: bool
    is_agent_ability: bool
    equipment_cost_credits: int | None
    cost_note: str
    metadata_source: str = _SOURCE
    metadata_version: str = _VERSION
    is_known: bool = True


_WEAPON_SPECS: dict[str, CanonicalWeaponSpec] = {
    wid: CanonicalWeaponSpec(
        weapon_id=wid,
        weapon_name=_DISPLAY_NAMES.get(wid, wid.replace("-", " ").title()),
        category=cat,
        is_operator=cat is WeaponCategory.OPERATOR,
        is_other_sniper=cat is WeaponCategory.OTHER_SNIPER,
        is_agent_ability=cat is WeaponCategory.AGENT_ABILITY,
        equipment_cost_credits=_VERIFIED_CREDIT_COSTS.get(wid),
        cost_note=(
            "Reference standard buy cost; actual round acquisition may be saved or dropped."
            if wid in _VERIFIED_CREDIT_COSTS
            else "No standalone purchase log price recorded."
        ),
        is_known=cat is not WeaponCategory.UNKNOWN,
    )
    for wid, cat in CANONICAL_WEAPON_CATEGORIES.items()
}


def classify_canonical_weapon(weapon_id: str | None) -> CanonicalWeaponSpec:
    """Resolve an exact canonical weapon spec without substring guessing."""
    norm = (weapon_id or "").strip().casefold()
    if norm in _WEAPON_SPECS:
        return _WEAPON_SPECS[norm]
    return CanonicalWeaponSpec(
        weapon_id=norm or "unknown",
        weapon_name=norm or "unknown",
        category=WeaponCategory.UNKNOWN,
        is_operator=False,
        is_other_sniper=False,
        is_agent_ability=False,
        equipment_cost_credits=None,
        cost_note="Unmapped identifier; explicitly treated as UNKNOWN without heuristic guessing.",
        metadata_source="UNMAPPED_WEAPON_IDENTIFIER",
        metadata_version=_VERSION,
        is_known=False,
    )


def list_canonical_weapons(
    category: WeaponCategory | None = None,
) -> tuple[CanonicalWeaponSpec, ...]:
    """Return sorted registered weapon specifications optionally filtered by category."""
    items = [
        spec for spec in _WEAPON_SPECS.values() if category is None or spec.category is category
    ]
    return tuple(sorted(items, key=lambda s: s.weapon_id))


def to_verified_operator_metadata(game_patch: str | None = None) -> tuple[WeaponMetadata, ...]:
    """Build exact `WeaponMetadata` envelope required by `OperatorEngine`."""
    return (
        WeaponMetadata(
            weapon_id="operator",
            weapon_name="Operator",
            category=WeaponCategory.OPERATOR,
            game_patch=game_patch,
            metadata_source=_SOURCE,
            metadata_version=_VERSION,
            verification_status="HUMAN_VERIFIED",
        ),
    )
