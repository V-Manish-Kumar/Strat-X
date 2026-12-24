"""Verified VALORANT agent and ability metadata registry aligned with GRID_STL_OFFICIAL."""

from __future__ import annotations

from dataclasses import dataclass

from stratx.intelligence.specialized.models import AbilityCategory

_SOURCE = "GRID_STL_OFFICIAL:ability_casts+val-ability-supplements"
_VERSION = "5.0.0"

_C = AbilityCategory


@dataclass(frozen=True)
class CanonicalAbilitySpec:
    """Verified agent ability specification with multi-label tactical categories."""

    agent_id: str
    agent_name: str
    agent_role: str
    ability_id: str
    ability_name: str
    categories: tuple[AbilityCategory, ...]
    observed_slots: tuple[str, ...]
    damage_weapon_id: str | None = None
    slot_notes: str | None = None
    metadata_source: str = _SOURCE
    metadata_version: str = _VERSION
    is_known: bool = True


_AGENT_ROLES: dict[str, tuple[str, str]] = {
    "astra": ("Astra", "Controller"),
    "breach": ("Breach", "Initiator"),
    "brimstone": ("Brimstone", "Controller"),
    "chamber": ("Chamber", "Sentinel"),
    "clove": ("Clove", "Controller"),
    "cypher": ("Cypher", "Sentinel"),
    "deadlock": ("Deadlock", "Sentinel"),
    "fade": ("Fade", "Initiator"),
    "gekko": ("Gekko", "Initiator"),
    "harbor": ("Harbor", "Controller"),
    "iso": ("Iso", "Duelist"),
    "jett": ("Jett", "Duelist"),
    "kay/o": ("KAY/O", "Initiator"),
    "killjoy": ("Killjoy", "Sentinel"),
    "miks": ("Miks", "Controller"),
    "neon": ("Neon", "Duelist"),
    "omen": ("Omen", "Controller"),
    "phoenix": ("Phoenix", "Duelist"),
    "raze": ("Raze", "Duelist"),
    "reyna": ("Reyna", "Duelist"),
    "sage": ("Sage", "Sentinel"),
    "skye": ("Skye", "Initiator"),
    "sova": ("Sova", "Initiator"),
    "tejo": ("Tejo", "Initiator"),
    "veto": ("Veto", "Sentinel"),
    "viper": ("Viper", "Controller"),
    "vyse": ("Vyse", "Sentinel"),
    "waylay": ("Waylay", "Duelist"),
    "yoru": ("Yoru", "Duelist"),
}


def _spec(
    agent_id: str,
    ability_id: str,
    ability_name: str,
    categories: tuple[AbilityCategory, ...],
    slots: tuple[str, ...],
    *,
    damage_weapon_id: str | None = None,
    slot_notes: str | None = None,
) -> CanonicalAbilitySpec:
    agent_name, agent_role = _AGENT_ROLES[agent_id]
    return CanonicalAbilitySpec(
        agent_id=agent_id,
        agent_name=agent_name,
        agent_role=agent_role,
        ability_id=ability_id,
        ability_name=ability_name,
        categories=categories,
        observed_slots=slots,
        damage_weapon_id=damage_weapon_id,
        slot_notes=slot_notes,
    )


_REGISTRY_ITEMS: tuple[CanonicalAbilitySpec, ...] = (
    # Astra
    _spec("astra", "stars", "Stars (Astral Form)", (_C.DEFENSIVE,), ("PASSIVE", "GRID_ONLY")),
    _spec(
        "astra",
        "nebula-dissipate",
        "Nebula / Dissipate",
        (_C.VISION_BLOCKING,),
        ("ABILITY_2",),
    ),
    _spec(
        "astra", "nova-pulse", "Nova Pulse", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("ABILITY_1",)
    ),
    _spec("astra", "gravity-well", "Gravity Well", (_C.AREA_DENIAL,), ("GRENADE",)),
    _spec(
        "astra",
        "cosmic-divide",
        "Cosmic Divide",
        (_C.VISION_BLOCKING, _C.DEFENSIVE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Breach
    _spec(
        "breach",
        "aftershock",
        "Aftershock",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="aftershock",
    ),
    _spec("breach", "flashpoint", "Flashpoint", (_C.VISION_DISRUPTION,), ("ABILITY_1",)),
    _spec(
        "breach", "fault-line", "Fault Line", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("ABILITY_2",)
    ),
    _spec(
        "breach",
        "rolling-thunder",
        "Rolling Thunder",
        (_C.VISION_DISRUPTION, _C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Brimstone
    _spec(
        "brimstone", "stim-beacon", "Stim Beacon", (_C.HEALING_SUPPORT, _C.MOVEMENT), ("GRENADE",)
    ),
    _spec(
        "brimstone",
        "incendiary",
        "Incendiary",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("ABILITY_1",),
        damage_weapon_id="incendiary",
    ),
    _spec("brimstone", "sky-smoke", "Sky Smoke", (_C.VISION_BLOCKING,), ("ABILITY_2", "GRID_ONLY")),
    _spec(
        "brimstone",
        "orbital-strike",
        "Orbital Strike",
        (_C.AREA_DENIAL, _C.DAMAGE, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="orbital-strike",
    ),
    # Chamber
    _spec(
        "chamber",
        "trademark",
        "Trademark",
        (_C.RECONNAISSANCE, _C.DEFENSIVE, _C.AREA_DENIAL),
        ("GRENADE", "GRID_ONLY"),
    ),
    _spec("chamber", "headhunter", "Headhunter", (_C.DAMAGE,), ("ABILITY_1",)),
    _spec("chamber", "rendezvous", "Rendezvous", (_C.MOVEMENT, _C.DEFENSIVE), ("ABILITY_2",)),
    _spec(
        "chamber",
        "tour-de-force",
        "Tour De Force",
        (_C.DAMAGE, _C.DEFENSIVE, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="tour-de-force",
    ),
    # Clove
    _spec("clove", "pick-me-up", "Pick-me-up", (_C.HEALING_SUPPORT, _C.MOVEMENT), ("GRENADE",)),
    _spec(
        "clove",
        "meddle",
        "Meddle",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("ABILITY_1",),
        damage_weapon_id="meddle",
    ),
    _spec("clove", "ruse", "Ruse", (_C.VISION_BLOCKING,), ("ABILITY_2",)),
    _spec("clove", "not-dead-yet", "Not Dead Yet", (_C.DEFENSIVE, _C.ULTIMATE), ("ULTIMATE",)),
    # Cypher
    _spec(
        "cypher",
        "trapwire",
        "Trapwire",
        (_C.RECONNAISSANCE, _C.DEFENSIVE, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="trapwire",
    ),
    _spec(
        "cypher",
        "cyber-cage",
        "Cyber Cage",
        (_C.VISION_BLOCKING, _C.DEFENSIVE),
        ("ABILITY_1",),
    ),
    _spec("cypher", "spycam", "Spycam", (_C.RECONNAISSANCE, _C.DEFENSIVE), ("ABILITY_2",)),
    _spec(
        "cypher",
        "neural-theft",
        "Neural Theft",
        (_C.RECONNAISSANCE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Deadlock (slot rework observed across patches in STL: GRENADE <-> ABILITY_2)
    _spec(
        "deadlock",
        "barrier-mesh",
        "Barrier Mesh",
        (_C.DEFENSIVE, _C.AREA_DENIAL),
        ("GRENADE", "ABILITY_2"),
        slot_notes="Observed in both GRENADE and ABILITY_2 across patches 10.xx-12.xx.",
    ),
    _spec(
        "deadlock",
        "sonic-sensor",
        "Sonic Sensor",
        (_C.RECONNAISSANCE, _C.DEFENSIVE, _C.AREA_DENIAL),
        ("ABILITY_1",),
    ),
    _spec(
        "deadlock",
        "gravnet",
        "GravNet",
        (_C.AREA_DENIAL, _C.DEFENSIVE),
        ("ABILITY_2", "GRENADE"),
        slot_notes="Observed in both ABILITY_2 and GRENADE across patches 10.xx-12.xx.",
    ),
    _spec(
        "deadlock",
        "annihilation",
        "Annihilation",
        (_C.DAMAGE, _C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="annihilation",
    ),
    # Fade
    _spec("fade", "prowler", "Prowler", (_C.RECONNAISSANCE, _C.VISION_DISRUPTION), ("GRENADE",)),
    _spec("fade", "seize", "Seize", (_C.AREA_DENIAL, _C.DAMAGE), ("ABILITY_1",)),
    _spec("fade", "haunt", "Haunt", (_C.RECONNAISSANCE,), ("ABILITY_2",)),
    _spec(
        "fade",
        "nightfall",
        "Nightfall",
        (_C.RECONNAISSANCE, _C.VISION_DISRUPTION, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Gekko
    _spec(
        "gekko",
        "mosh-pit",
        "Mosh Pit",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="mosh-pit",
    ),
    _spec("gekko", "wingman", "Wingman", (_C.RECONNAISSANCE, _C.AREA_DENIAL), ("ABILITY_1",)),
    _spec("gekko", "dizzy", "Dizzy", (_C.RECONNAISSANCE, _C.VISION_DISRUPTION), ("ABILITY_2",)),
    _spec(
        "gekko",
        "thrash",
        "Thrash",
        (_C.RECONNAISSANCE, _C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Harbor (slot rework observed across patches)
    _spec("harbor", "cascade", "Cascade", (_C.VISION_BLOCKING, _C.DEFENSIVE), ("GRENADE",)),
    _spec(
        "harbor",
        "cove",
        "Cove",
        (_C.VISION_BLOCKING, _C.DEFENSIVE),
        ("ABILITY_2", "ABILITY_1"),
        slot_notes="Observed in ABILITY_2 and ABILITY_1 across patch rework.",
    ),
    _spec(
        "harbor",
        "high-tide",
        "High Tide",
        (_C.VISION_BLOCKING,),
        ("ABILITY_2", "ABILITY_1"),
        slot_notes="Observed in ABILITY_2 and ABILITY_1 across patch rework.",
    ),
    _spec(
        "harbor", "storm-surge", "Storm Surge", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("GRENADE",)
    ),
    _spec("harbor", "reckoning", "Reckoning", (_C.AREA_DENIAL, _C.ULTIMATE), ("ULTIMATE",)),
    # Iso
    _spec("iso", "contingency", "Contingency", (_C.DEFENSIVE, _C.VISION_BLOCKING), ("GRENADE",)),
    _spec("iso", "undercut", "Undercut", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("ABILITY_1",)),
    _spec("iso", "double-tap", "Double Tap", (_C.DEFENSIVE,), ("ABILITY_2",)),
    _spec("iso", "kill-contract", "Kill Contract", (_C.AREA_DENIAL, _C.ULTIMATE), ("ULTIMATE",)),
    # Jett
    _spec("jett", "cloudburst", "Cloudburst", (_C.VISION_BLOCKING,), ("GRENADE",)),
    _spec("jett", "updraft", "Updraft", (_C.MOVEMENT,), ("ABILITY_1",)),
    _spec("jett", "tailwind", "Tailwind", (_C.MOVEMENT,), ("ABILITY_2",)),
    _spec(
        "jett",
        "blade-storm",
        "Blade Storm",
        (_C.DAMAGE, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="blade-storm",
    ),
    # KAY/O
    _spec(
        "kay/o",
        "frag-ment",
        "FRAG/ment",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="frag-ment",
    ),
    _spec(
        "kay/o",
        "flash-drive",
        "FLASH/drive",
        (_C.VISION_DISRUPTION,),
        ("ABILITY_1", "GRID_ONLY"),
    ),
    _spec(
        "kay/o",
        "zero-point",
        "ZERO/point",
        (_C.RECONNAISSANCE, _C.DEFENSIVE),
        ("ABILITY_2",),
    ),
    _spec(
        "kay/o",
        "null-cmd",
        "NULL/cmd",
        (_C.DEFENSIVE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Killjoy
    _spec(
        "killjoy",
        "nanoswarm",
        "Nanoswarm",
        (_C.AREA_DENIAL, _C.DAMAGE, _C.DEFENSIVE),
        ("GRENADE", "GRID_ONLY"),
        damage_weapon_id="nanoswarm",
    ),
    _spec("killjoy", "alarmbot", "Alarmbot", (_C.RECONNAISSANCE, _C.DEFENSIVE), ("ABILITY_1",)),
    _spec(
        "killjoy",
        "turret",
        "Turret",
        (_C.RECONNAISSANCE, _C.DEFENSIVE, _C.DAMAGE),
        ("ABILITY_2", "GRID_ONLY"),
        damage_weapon_id="turret",
    ),
    _spec(
        "killjoy",
        "lockdown",
        "Lockdown",
        (_C.AREA_DENIAL, _C.DEFENSIVE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Miks
    _spec("miks", "m-pulse", "M-Pulse", (_C.AREA_DENIAL,), ("GRENADE",)),
    _spec("miks", "harmonize", "Harmonize", (_C.HEALING_SUPPORT,), ("ABILITY_1",)),
    _spec("miks", "waveform", "Waveform", (_C.VISION_BLOCKING,), ("ABILITY_2",)),
    _spec("miks", "bassquake", "Bassquake", (_C.AREA_DENIAL, _C.ULTIMATE), ("ULTIMATE",)),
    # Neon
    _spec(
        "neon",
        "fast-lane",
        "Fast Lane",
        (_C.VISION_BLOCKING, _C.MOVEMENT),
        ("GRENADE", "GRID_ONLY"),
    ),
    _spec(
        "neon", "relay-bolt", "Relay Bolt", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("ABILITY_1",)
    ),
    _spec("neon", "high-gear", "High Gear", (_C.MOVEMENT,), ("ABILITY_2", "GRID_ONLY")),
    _spec(
        "neon",
        "overdrive",
        "Overdrive",
        (_C.DAMAGE, _C.MOVEMENT, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="overdrive",
    ),
    # Omen
    _spec("omen", "shrouded-step", "Shrouded Step", (_C.MOVEMENT,), ("GRENADE",)),
    _spec("omen", "paranoia", "Paranoia", (_C.VISION_DISRUPTION,), ("ABILITY_1",)),
    _spec("omen", "dark-cover", "Dark Cover", (_C.VISION_BLOCKING,), ("ABILITY_2", "GRID_ONLY")),
    _spec(
        "omen",
        "from-the-shadows",
        "From the Shadows",
        (_C.MOVEMENT, _C.RECONNAISSANCE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Phoenix
    _spec(
        "phoenix",
        "blaze",
        "Blaze",
        (_C.VISION_BLOCKING, _C.HEALING_SUPPORT, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="blaze",
    ),
    _spec(
        "phoenix",
        "hot-hands",
        "Hot Hands",
        (_C.AREA_DENIAL, _C.DAMAGE, _C.HEALING_SUPPORT),
        ("ABILITY_1",),
        damage_weapon_id="hot-hands",
    ),
    _spec("phoenix", "curveball", "Curveball", (_C.VISION_DISRUPTION,), ("ABILITY_2",)),
    _spec("phoenix", "run-it-back", "Run it Back", (_C.DEFENSIVE, _C.ULTIMATE), ("ULTIMATE",)),
    # Raze
    _spec(
        "raze",
        "boom-bot",
        "Boom Bot",
        (_C.RECONNAISSANCE, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="boom-bot",
    ),
    _spec(
        "raze",
        "blast-pack",
        "Blast Pack",
        (_C.MOVEMENT, _C.DAMAGE),
        ("ABILITY_1",),
        damage_weapon_id="blast-pack",
    ),
    _spec(
        "raze",
        "paint-shells",
        "Paint Shells",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("ABILITY_2",),
        damage_weapon_id="paint-shells",
    ),
    _spec(
        "raze",
        "showstopper",
        "Showstopper",
        (_C.DAMAGE, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="showstopper",
    ),
    # Reyna
    _spec("reyna", "leer", "Leer", (_C.VISION_DISRUPTION,), ("GRENADE",)),
    _spec("reyna", "devour", "Devour", (_C.HEALING_SUPPORT,), ("ABILITY_1",)),
    _spec("reyna", "dismiss", "Dismiss", (_C.MOVEMENT, _C.DEFENSIVE), ("ABILITY_2",)),
    _spec("reyna", "empress", "Empress", (_C.ULTIMATE,), ("ULTIMATE",)),
    # Sage
    _spec("sage", "barrier-orb", "Barrier Orb", (_C.DEFENSIVE, _C.VISION_BLOCKING), ("GRENADE",)),
    _spec("sage", "slow-orb", "Slow Orb", (_C.AREA_DENIAL, _C.DEFENSIVE), ("ABILITY_1",)),
    _spec("sage", "healing-orb", "Healing Orb", (_C.HEALING_SUPPORT,), ("ABILITY_2",)),
    _spec("sage", "resurrection", "Resurrection", (_C.HEALING_SUPPORT, _C.ULTIMATE), ("ULTIMATE",)),
    # Skye
    _spec("skye", "regrowth", "Regrowth", (_C.HEALING_SUPPORT,), ("GRENADE",)),
    _spec(
        "skye",
        "trailblazer",
        "Trailblazer",
        (_C.RECONNAISSANCE, _C.VISION_DISRUPTION, _C.DAMAGE),
        ("ABILITY_1",),
        damage_weapon_id="trailblazer",
    ),
    _spec(
        "skye",
        "guiding-light",
        "Guiding Light",
        (_C.RECONNAISSANCE, _C.VISION_DISRUPTION),
        ("ABILITY_2",),
    ),
    _spec("skye", "seekers", "Seekers", (_C.RECONNAISSANCE, _C.ULTIMATE), ("ULTIMATE",)),
    # Sova
    _spec("sova", "owl-drone", "Owl Drone", (_C.RECONNAISSANCE,), ("GRENADE",)),
    _spec(
        "sova",
        "shock-bolt",
        "Shock Bolt",
        (_C.DAMAGE, _C.AREA_DENIAL),
        ("ABILITY_1",),
        damage_weapon_id="shock-bolt",
    ),
    _spec("sova", "recon-bolt", "Recon Bolt", (_C.RECONNAISSANCE,), ("ABILITY_2", "GRID_ONLY")),
    _spec(
        "sova",
        "hunter's-fury",
        "Hunter's Fury",
        (_C.DAMAGE, _C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="hunter's-fury",
    ),
    # Tejo
    _spec("tejo", "stealth-drone", "Stealth Drone", (_C.RECONNAISSANCE,), ("GRENADE",)),
    _spec(
        "tejo",
        "special-delivery",
        "Special Delivery",
        (_C.VISION_DISRUPTION, _C.DAMAGE),
        ("ABILITY_1",),
        damage_weapon_id="special-delivery",
    ),
    _spec(
        "tejo",
        "guided-salvo",
        "Guided Salvo",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("ABILITY_2",),
        damage_weapon_id="guided-salvo",
    ),
    _spec(
        "tejo",
        "armageddon",
        "Armageddon",
        (_C.AREA_DENIAL, _C.DAMAGE, _C.ULTIMATE),
        ("ULTIMATE",),
        damage_weapon_id="armageddon",
    ),
    # Veto
    _spec("veto", "crosscut", "Crosscut", (_C.MOVEMENT, _C.DEFENSIVE), ("GRENADE",)),
    _spec("veto", "chokehold", "Chokehold", (_C.AREA_DENIAL, _C.DEFENSIVE), ("ABILITY_1",)),
    _spec("veto", "interceptor", "Interceptor", (_C.DEFENSIVE,), ("ABILITY_2",)),
    # Viper
    _spec(
        "viper",
        "snake-bite",
        "Snake Bite",
        (_C.AREA_DENIAL, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="snake-bite",
    ),
    _spec(
        "viper",
        "poison-cloud",
        "Poison Cloud",
        (_C.VISION_BLOCKING, _C.AREA_DENIAL),
        ("ABILITY_1", "GRID_ONLY"),
    ),
    _spec(
        "viper",
        "toxic-screen",
        "Toxic Screen",
        (_C.VISION_BLOCKING,),
        ("ABILITY_2", "GRID_ONLY"),
    ),
    _spec(
        "viper",
        "viper's-pit",
        "Viper's Pit",
        (_C.VISION_BLOCKING, _C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Vyse
    _spec(
        "vyse",
        "razorvine",
        "Razorvine",
        (_C.AREA_DENIAL, _C.DEFENSIVE, _C.DAMAGE),
        ("GRENADE",),
        damage_weapon_id="razorvine",
    ),
    _spec("vyse", "shear", "Shear", (_C.DEFENSIVE, _C.VISION_BLOCKING), ("ABILITY_1",)),
    _spec("vyse", "arc-rose", "Arc Rose", (_C.VISION_DISRUPTION, _C.DEFENSIVE), ("ABILITY_2",)),
    _spec(
        "vyse",
        "steel-garden",
        "Steel Garden",
        (_C.AREA_DENIAL, _C.DEFENSIVE, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Waylay
    _spec("waylay", "saturate", "Saturate", (_C.VISION_DISRUPTION, _C.AREA_DENIAL), ("GRENADE",)),
    _spec("waylay", "light-speed", "Light Speed", (_C.MOVEMENT,), ("ABILITY_1",)),
    _spec("waylay", "refract", "Refract", (_C.MOVEMENT, _C.DEFENSIVE), ("ABILITY_2",)),
    _spec(
        "waylay",
        "convergent-paths",
        "Convergent Paths",
        (_C.AREA_DENIAL, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
    # Yoru
    _spec("yoru", "fakeout", "Fakeout", (_C.VISION_DISRUPTION, _C.RECONNAISSANCE), ("GRENADE",)),
    _spec("yoru", "blindside", "Blindside", (_C.VISION_DISRUPTION,), ("ABILITY_1",)),
    _spec("yoru", "gatecrash", "Gatecrash", (_C.MOVEMENT,), ("ABILITY_2",)),
    _spec(
        "yoru",
        "dimensional-drift",
        "Dimensional Drift",
        (_C.RECONNAISSANCE, _C.MOVEMENT, _C.ULTIMATE),
        ("ULTIMATE",),
    ),
)

ABILITY_REGISTRY_BY_PAIR: dict[tuple[str, str], CanonicalAbilitySpec] = {
    (spec.agent_id, spec.ability_id): spec for spec in _REGISTRY_ITEMS
}
ABILITY_REGISTRY_BY_ID: dict[str, CanonicalAbilitySpec] = {
    spec.ability_id: spec for spec in _REGISTRY_ITEMS
}
ABILITY_REGISTRY_BY_DAMAGE_WEAPON: dict[str, CanonicalAbilitySpec] = {
    spec.damage_weapon_id: spec for spec in _REGISTRY_ITEMS if spec.damage_weapon_id is not None
}


def classify_ability(
    ability_id: str | None,
    *,
    agent_id: str | None = None,
) -> CanonicalAbilitySpec:
    """Resolve verified agent/ability metadata; returns explicit unknown spec if unmapped."""
    norm_ab = (ability_id or "").strip().casefold()
    norm_ag = (agent_id or "").strip().casefold()
    if norm_ag and norm_ab and (norm_ag, norm_ab) in ABILITY_REGISTRY_BY_PAIR:
        return ABILITY_REGISTRY_BY_PAIR[(norm_ag, norm_ab)]
    if norm_ab and norm_ab in ABILITY_REGISTRY_BY_ID:
        return ABILITY_REGISTRY_BY_ID[norm_ab]
    agent_name, agent_role = _AGENT_ROLES.get(norm_ag, (norm_ag or "unknown", "Unknown"))
    return CanonicalAbilitySpec(
        agent_id=norm_ag or "unknown",
        agent_name=agent_name,
        agent_role=agent_role,
        ability_id=norm_ab or "unknown",
        ability_name=norm_ab or "unknown",
        categories=(),
        observed_slots=(),
        slot_notes="Unmapped ability identifier; explicit unknown handling preserved.",
        metadata_source="UNMAPPED_ABILITY_IDENTIFIER",
        metadata_version=_VERSION,
        is_known=False,
    )


def list_registered_abilities(agent_id: str | None = None) -> tuple[CanonicalAbilitySpec, ...]:
    """Return sorted registered abilities optionally filtered by `agent_id`."""
    target = (agent_id or "").strip().casefold()
    items = [spec for spec in _REGISTRY_ITEMS if not target or spec.agent_id == target]
    return tuple(sorted(items, key=lambda s: (s.agent_id, s.ability_id)))


def ability_ids_for_category(category: AbilityCategory) -> tuple[str, ...]:
    """Return sorted verified ability identifiers carrying `category`."""
    return tuple(sorted(spec.ability_id for spec in _REGISTRY_ITEMS if category in spec.categories))
