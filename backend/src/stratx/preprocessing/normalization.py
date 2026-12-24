"""Coordinate, ability, and weapon identifier normalization rules from verified GRID data."""

from __future__ import annotations

from dataclasses import dataclass

from stratx.intelligence.specialized.models import WeaponCategory

COORDINATE_SYSTEM_SPEC: dict[str, object] = {
    "coordinate_system_id": "grid_valorant_map_cm",
    "units_position": "centimeters (cm)",
    "units_velocity": "cm/s",
    "vertical_axis": "z_up",
    "view_vector": "unit_3d_direction",
    "event_grid_dimensionality": "2D (x, y) at discrete event timestamps",
    "ability_supplement_dimensionality": "3D (x, y, z) interpolated/extrapolated around casts",
    "continuous_movement_available": False,
    "confirmed_ability_landing_available": False,
}

# Verified non-heuristic weapon/ability damage-source mapping for all 51 observed identifiers.
CANONICAL_WEAPON_CATEGORIES: dict[str, WeaponCategory] = {
    "operator": WeaponCategory.OPERATOR,
    "outlaw": WeaponCategory.OTHER_SNIPER,
    "marshal": WeaponCategory.OTHER_SNIPER,
    "vandal": WeaponCategory.OTHER_WEAPON,
    "phantom": WeaponCategory.OTHER_WEAPON,
    "sheriff": WeaponCategory.OTHER_WEAPON,
    "ghost": WeaponCategory.OTHER_WEAPON,
    "classic": WeaponCategory.OTHER_WEAPON,
    "frenzy": WeaponCategory.OTHER_WEAPON,
    "shorty": WeaponCategory.OTHER_WEAPON,
    "bandit": WeaponCategory.OTHER_WEAPON,
    "spectre": WeaponCategory.OTHER_WEAPON,
    "stinger": WeaponCategory.OTHER_WEAPON,
    "bulldog": WeaponCategory.OTHER_WEAPON,
    "guardian": WeaponCategory.OTHER_WEAPON,
    "judge": WeaponCategory.OTHER_WEAPON,
    "bucky": WeaponCategory.OTHER_WEAPON,
    "ares": WeaponCategory.OTHER_WEAPON,
    "odin": WeaponCategory.OTHER_WEAPON,
    "knife": WeaponCategory.OTHER_WEAPON,
    "melee": WeaponCategory.OTHER_WEAPON,
    "lightshield": WeaponCategory.OTHER_WEAPON,
    "heavyshield": WeaponCategory.OTHER_WEAPON,
    "aftershock": WeaponCategory.AGENT_ABILITY,
    "annihilation": WeaponCategory.AGENT_ABILITY,
    "armageddon": WeaponCategory.AGENT_ABILITY,
    "blade-storm": WeaponCategory.AGENT_ABILITY,
    "blast-pack": WeaponCategory.AGENT_ABILITY,
    "blaze": WeaponCategory.AGENT_ABILITY,
    "boom-bot": WeaponCategory.AGENT_ABILITY,
    "frag-ment": WeaponCategory.AGENT_ABILITY,
    "guided-salvo": WeaponCategory.AGENT_ABILITY,
    "hot-hands": WeaponCategory.AGENT_ABILITY,
    "hunter's-fury": WeaponCategory.AGENT_ABILITY,
    "incendiary": WeaponCategory.AGENT_ABILITY,
    "meddle": WeaponCategory.AGENT_ABILITY,
    "mosh-pit": WeaponCategory.AGENT_ABILITY,
    "nanoswarm": WeaponCategory.AGENT_ABILITY,
    "orbital-strike": WeaponCategory.AGENT_ABILITY,
    "overdrive": WeaponCategory.AGENT_ABILITY,
    "paint-shells": WeaponCategory.AGENT_ABILITY,
    "razorvine": WeaponCategory.AGENT_ABILITY,
    "shock-bolt": WeaponCategory.AGENT_ABILITY,
    "showstopper": WeaponCategory.AGENT_ABILITY,
    "snake-bite": WeaponCategory.AGENT_ABILITY,
    "special-delivery": WeaponCategory.AGENT_ABILITY,
    "tour-de-force": WeaponCategory.AGENT_ABILITY,
    "trailblazer": WeaponCategory.AGENT_ABILITY,
    "trapwire": WeaponCategory.AGENT_ABILITY,
    "turret": WeaponCategory.AGENT_ABILITY,
    "unknown": WeaponCategory.UNKNOWN,
}


@dataclass(frozen=True)
class MapCoordinateBounds:
    """Observed GRID game.map.bounds rectangle in centimeters without fabricating geometry."""

    map_id: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def normalize_2d(self, x: float, y: float) -> tuple[float, float] | None:
        """Normalize raw map coordinates onto [0, 1]^2 when spans are strictly positive."""
        span_x = self.max_x - self.min_x
        span_y = self.max_y - self.min_y
        if span_x <= 0 or span_y <= 0:
            return None
        return (round((x - self.min_x) / span_x, 6), round((y - self.min_y) / span_y, 6))

    def contains_2d(self, x: float, y: float) -> bool:
        """Check whether an observed point falls within GRID's reported bounds."""
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


def classify_weapon_category(weapon_id: str | None) -> WeaponCategory:
    """Classify an observed weapon identifier using verified mappings without guessing."""
    if not weapon_id:
        return WeaponCategory.UNKNOWN
    key = weapon_id.strip().casefold()
    if key in CANONICAL_WEAPON_CATEGORIES:
        return CANONICAL_WEAPON_CATEGORIES[key]
    return WeaponCategory.UNKNOWN
