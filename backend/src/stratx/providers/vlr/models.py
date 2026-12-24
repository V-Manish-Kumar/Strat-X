"""Typed models and provenance definitions for the supplementary VLR provider."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SourceProvenance(StrEnum):
    """Explicit data provenance labels; VLR data is never labeled as GRID_STL_OFFICIAL."""

    GRID_STL_OFFICIAL = "GRID_STL_OFFICIAL"
    SYNTHETIC = "SYNTHETIC"
    LOCAL_FIXTURE = "LOCAL_FIXTURE"
    VLR_UNOFFICIAL = "VLR_UNOFFICIAL"


class VLRHealthStatus(BaseModel):
    """Health snapshot of the VLR API service and circuit breaker."""

    enabled: bool
    healthy: bool
    circuit_state: str = "closed"
    base_url: str
    last_checked_at: datetime | None = None
    error: str | None = None


class VLRSearchResult(BaseModel):
    """Normalized search hit from /v2/search."""

    vlr_id: str
    entity_type: str
    name: str
    url: str | None = None
    logo_url: str | None = None
    country: str | None = None
    provenance: SourceProvenance = SourceProvenance.VLR_UNOFFICIAL


class VLRTeamProfile(BaseModel):
    """Normalized team profile from /v2/team/{team_id}."""

    vlr_id: str
    name: str
    tag: str | None = None
    region: str | None = None
    country: str | None = None
    logo_url: str | None = None
    rank: int | None = None
    rating: float | None = None
    roster: list[dict[str, Any]] = Field(default_factory=list)
    provenance: SourceProvenance = SourceProvenance.VLR_UNOFFICIAL
    fetched_at: datetime | None = None


class VLRPlayerProfile(BaseModel):
    """Normalized player profile from /v2/player/{player_id}."""

    vlr_id: str
    ign: str
    real_name: str | None = None
    country: str | None = None
    avatar_url: str | None = None
    current_team: str | None = None
    current_team_id: str | None = None
    past_teams: list[dict[str, Any]] = Field(default_factory=list)
    agent_stats: list[dict[str, Any]] = Field(default_factory=list)
    provenance: SourceProvenance = SourceProvenance.VLR_UNOFFICIAL
    fetched_at: datetime | None = None


class VLREntityMapping(BaseModel):
    """Evidence-backed mapping between a canonical GRID ID and a VLR ID."""

    canonical_id: str
    entity_type: str  # "team" | "player"
    canonical_name: str
    vlr_id: str | None = None
    vlr_name: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: str = "unmapped"  # "verified" | "manual_review" | "unmapped"
    evidence: list[str] = Field(default_factory=list)


class VLRAssetRecord(BaseModel):
    """Validated asset entry for the centralized asset registry."""

    canonical_id: str
    external_id: str | None = None
    entity_type: str
    asset_type: str  # "logo" | "portrait"
    url: str
    source_provider: SourceProvenance
    source_url: str
    attribution: str
    license: str
    usage: str = "identification"
    verification: str = "pending"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    last_verified: datetime
