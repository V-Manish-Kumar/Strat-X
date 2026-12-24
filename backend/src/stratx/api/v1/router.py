"""Consolidated Phase 9 versioned router assembly (`/api/v1`)."""

from __future__ import annotations

from fastapi import APIRouter

from stratx.api.v1 import analytics, auth, discovery, intelligence, system, workflows


def build_v1_router() -> APIRouter:
    router = APIRouter()
    router.include_router(system.router)
    router.include_router(auth.router)
    router.include_router(discovery.router)
    router.include_router(analytics.router)
    router.include_router(intelligence.router)
    router.include_router(workflows.router)
    return router
