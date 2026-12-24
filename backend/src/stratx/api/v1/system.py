"""Task 6 & 42: Health probes, capability discovery, version & observability metrics."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter

from stratx.api.dependencies import ContainerDep, OptionalPrincipalDep, SystemReadDep

health_router = APIRouter(tags=["system-health"])
router = APIRouter(prefix="/system", tags=["system"])


@health_router.get("/health/live", summary="Process liveness probe")
def health_live() -> dict[str, str]:
    """Return immediate operational status without external I/O."""
    return {"status": "alive"}


@health_router.get("/health/ready", summary="Infrastructure & service readiness")
def health_ready(container: ContainerDep) -> dict[str, Any]:
    """Assess database, corpus, ML models & worker readiness cleanly."""
    return container.readiness_snapshot()


@router.get("/capabilities", summary="Genuine Phase 1-8 API capability registry")
def system_capabilities(
    container: ContainerDep,
    principal: OptionalPrincipalDep = None,
) -> dict[str, Any]:
    """Expose actual availability & fail-closed gaps for the frontend."""
    return container.capabilities_registry(
        user_id=principal.user_id if principal else None,
        session_id=principal.session_id if principal else None,
    )


@router.get("/version", summary="Application, dataset & Alembic schema versions")
def system_version(container: ContainerDep) -> dict[str, Any]:
    readiness = container.readiness_snapshot()
    return {
        "application_name": container.settings.application_name,
        "application_version": container.settings.application_version,
        "api_version": "v1",
        "environment": container.settings.environment,
        "dataset_version": readiness["historical_corpus"]["dataset_version"],
        "alembic_revision": readiness["database"]["alembic_revision"],
    }


@router.get("/metrics", summary="Lightweight backend observability counters")
def system_metrics(
    principal: SystemReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return {
        "uptime_seconds": round(time.monotonic() - container.started_at_monotonic, 2),
        "http_requests_total": container.request_count,
        "http_errors_total": container.error_count,
        "rate_limit_blocked_total": container.rate_limiter.blocked_events_total,
        "active_sse_connections": container.active_sse_connections,
        "cache": container.cache.stats(),
    }
