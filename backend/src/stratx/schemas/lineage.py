"""Data lineage, evidence traceability, and canonical event representation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceReference(BaseModel):
    """Secret-free provenance citation linking derived findings back to official records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(min_length=1)
    source_label: str = Field(min_length=1)
    dataset_commit_sha: str | None = None
    series_id: str | None = None
    game_id: str | None = None
    round_id: str | None = None
    event_id: str | None = None
    source_file: str | None = None
    source_sha256: str | None = None
    record_offset: int | None = Field(default=None, ge=0)
    transformation_version: str = Field(default="3.0.0", min_length=1)
    processed_at: datetime | None = None


class CanonicalEventRecord(BaseModel):
    """Normalized internal VALORANT event envelope populated only from observed fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    internal_event_id: str = Field(min_length=1)
    provider_event_id: str = Field(min_length=1)
    series_id: str = Field(min_length=1)
    game_id: str = Field(min_length=1)
    round_id: str | None = None
    event_category: Literal[
        "KILL",
        "DAMAGE",
        "SPIKE_PLANT",
        "SPIKE_DEFUSE",
        "SPIKE_DETONATE",
        "ABILITY_CAST",
        "WEAPON_OBSERVATION",
        "ECONOMY_FREEZETIME",
        "UNKNOWN",
    ]
    raw_event_type: str = Field(min_length=1)
    occurred_at: datetime | None = None
    relative_round_seconds: float | None = Field(default=None, ge=0.0)
    sequence: int | None = Field(default=None, ge=0)
    player_id: str | None = None
    team_id: str | None = None
    target_id: str | None = None
    agent_id: str | None = None
    weapon_id: str | None = None
    ability_id: str | None = None
    pos_x: float | None = None
    pos_y: float | None = None
    pos_z: float | None = None
    is_derived: bool = False
    schema_version: str = "2.2.0"
    evidence: EvidenceReference
