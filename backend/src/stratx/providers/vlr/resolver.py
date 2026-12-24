"""Entity resolution, asset validation, normalization, and provider facade for VLR."""

from __future__ import annotations

import ipaddress
import socket
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from stratx.providers.vlr.client import VLRApiClient
from stratx.providers.vlr.models import (
    SourceProvenance,
    VLRAssetRecord,
    VLREntityMapping,
    VLRPlayerProfile,
    VLRSearchResult,
    VLRTeamProfile,
)


def is_safe_remote_asset_url(url: str) -> bool:
    """Validate that a remote asset URL is HTTPS, non-private, and not an unsafe SVG."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith((".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        try:
            for info in socket.getaddrinfo(host, None):
                ip_str = info[4][0]
                ip = ipaddress.ip_address(ip_str)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    return False
        except OSError:
            return False
    return True


class VLRResponseNormalizer:
    """Normalizes raw vlrggapi v2 payloads into typed STRAT-X models."""

    @staticmethod
    def normalize_search(payload: dict[str, Any] | None) -> list[VLRSearchResult]:
        if not payload:
            return []
        data = payload.get("data", payload)
        items = data.get("results", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        results: list[VLRSearchResult] = []
        for item in items:
            if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
                continue
            results.append(
                VLRSearchResult(
                    vlr_id=str(item["id"]),
                    entity_type=str(item.get("type", "unknown")),
                    name=str(item["name"]),
                    url=item.get("url"),
                    logo_url=item.get("logo") or item.get("img"),
                    country=item.get("country"),
                )
            )
        return results

    @staticmethod
    def normalize_team(vlr_id: str, payload: dict[str, Any] | None) -> VLRTeamProfile | None:
        if not payload:
            return None
        data = payload.get("data", payload)
        if not isinstance(data, dict) or not data.get("name"):
            return None
        roster_raw = data.get("roster")
        roster = roster_raw if isinstance(roster_raw, list) else []
        return VLRTeamProfile(
            vlr_id=str(vlr_id),
            name=str(data["name"]),
            tag=data.get("tag"),
            region=data.get("region"),
            country=data.get("country"),
            logo_url=data.get("logo") or data.get("img"),
            rank=data.get("rank"),
            rating=data.get("rating"),
            roster=roster,
            fetched_at=datetime.now(UTC),
        )

    @staticmethod
    def normalize_player(vlr_id: str, payload: dict[str, Any] | None) -> VLRPlayerProfile | None:
        if not payload:
            return None
        data = payload.get("data", payload)
        if not isinstance(data, dict) or not (data.get("ign") or data.get("name")):
            return None
        past_raw = data.get("past_teams")
        past_teams = past_raw if isinstance(past_raw, list) else []
        agent_raw = data.get("agent_stats")
        agent_stats = agent_raw if isinstance(agent_raw, list) else []
        return VLRPlayerProfile(
            vlr_id=str(vlr_id),
            ign=str(data.get("ign") or data.get("name")),
            real_name=data.get("real_name"),
            country=data.get("country"),
            avatar_url=data.get("avatar") or data.get("img"),
            current_team=data.get("current_team"),
            current_team_id=str(data["current_team_id"]) if data.get("current_team_id") else None,
            past_teams=past_teams,
            agent_stats=agent_stats,
            fetched_at=datetime.now(UTC),
        )


class VLREntityResolver:
    """Resolves canonical GRID IDs to VLR IDs with confidence and evidence."""

    def resolve_team(
        self,
        canonical_id: str,
        canonical_name: str,
        candidates: list[VLRSearchResult],
        *,
        region: str | None = None,
    ) -> VLREntityMapping:
        norm_target = canonical_name.split(" (")[0].strip().lower()
        for c in candidates:
            if c.entity_type not in {"team", "unknown"}:
                continue
            if c.name.strip().lower() == norm_target:
                evidence = ["exact_canonical_name"]
                confidence = 0.90
                if region and c.country and region.lower() in c.country.lower():
                    evidence.append("region_match")
                    confidence = 0.95
                return VLREntityMapping(
                    canonical_id=canonical_id,
                    entity_type="team",
                    canonical_name=canonical_name,
                    vlr_id=c.vlr_id,
                    vlr_name=c.name,
                    confidence=confidence,
                    status="verified",
                    evidence=evidence,
                )
        if candidates:
            top = candidates[0]
            return VLREntityMapping(
                canonical_id=canonical_id,
                entity_type="team",
                canonical_name=canonical_name,
                vlr_id=top.vlr_id,
                vlr_name=top.name,
                confidence=0.45,
                status="manual_review",
                evidence=["ambiguous_search_candidate"],
            )
        return VLREntityMapping(
            canonical_id=canonical_id,
            entity_type="team",
            canonical_name=canonical_name,
            status="unmapped",
        )


class VLRAssetResolver:
    """Builds validated asset records from VLR profiles."""

    @staticmethod
    def build_team_logo_asset(
        canonical_id: str,
        team: VLRTeamProfile,
        *,
        confidence: float = 0.9,
    ) -> VLRAssetRecord | None:
        if not team.logo_url or not is_safe_remote_asset_url(team.logo_url):
            return None
        return VLRAssetRecord(
            canonical_id=canonical_id,
            external_id=team.vlr_id,
            entity_type="team",
            asset_type="logo",
            url=team.logo_url,
            source_provider=SourceProvenance.VLR_UNOFFICIAL,
            source_url=f"https://www.vlr.gg/team/{team.vlr_id}",
            attribution=f"{team.name} via vlr.gg",
            license="VLR_UNOFFICIAL",
            usage="identification",
            verification="verified" if confidence >= 0.85 else "pending",
            confidence=confidence,
            last_verified=datetime.now(UTC),
        )


class VLRDataProvider:
    """Supplementary VLR data provider with graceful degradation."""

    def __init__(self, client: VLRApiClient) -> None:
        self.client = client
        self.normalizer = VLRResponseNormalizer()
        self.entity_resolver = VLREntityResolver()
        self.asset_resolver = VLRAssetResolver()

    def search(self, query: str) -> list[VLRSearchResult]:
        payload = self.client.get_json("/v2/search", params={"q": query})
        return self.normalizer.normalize_search(payload)

    def get_team(self, vlr_id: str) -> VLRTeamProfile | None:
        payload = self.client.get_json(f"/v2/team/{vlr_id}")
        return self.normalizer.normalize_team(vlr_id, payload)

    def get_player(self, vlr_id: str) -> VLRPlayerProfile | None:
        payload = self.client.get_json(f"/v2/player/{vlr_id}")
        return self.normalizer.normalize_player(vlr_id, payload)
