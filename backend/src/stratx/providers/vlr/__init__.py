"""Supplementary VLR API provider package."""

from stratx.providers.vlr.client import VLRApiClient, VLRCacheRepository, VLRProviderHealthMonitor
from stratx.providers.vlr.models import (
    SourceProvenance,
    VLRAssetRecord,
    VLREntityMapping,
    VLRHealthStatus,
    VLRPlayerProfile,
    VLRSearchResult,
    VLRTeamProfile,
)
from stratx.providers.vlr.resolver import (
    VLRAssetResolver,
    VLRDataProvider,
    VLREntityResolver,
    VLRResponseNormalizer,
    is_safe_remote_asset_url,
)

__all__ = [
    "SourceProvenance",
    "VLRApiClient",
    "VLRAssetRecord",
    "VLRAssetResolver",
    "VLRCacheRepository",
    "VLRDataProvider",
    "VLREntityMapping",
    "VLREntityResolver",
    "VLRHealthStatus",
    "VLRPlayerProfile",
    "VLRProviderHealthMonitor",
    "VLRResponseNormalizer",
    "VLRSearchResult",
    "VLRTeamProfile",
    "is_safe_remote_asset_url",
]
