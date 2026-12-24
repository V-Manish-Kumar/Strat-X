"""Phase 9 main FastAPI application factory, lifespan management & CORS assembly."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from stratx.analytics.storage import DatasetStore
from stratx.api.errors import ObservabilityAndSecurityMiddleware, register_exception_handlers
from stratx.api.v1.router import build_v1_router
from stratx.api.v1.system import health_router
from stratx.core.config import Settings, load_settings
from stratx.core.logging import configure_logging
from stratx.ml.registry import ModelRegistry
from stratx.services.platform import BackendContainer


def build_application(
    *,
    settings: Settings | None = None,
    dataset_store: DatasetStore | None = None,
    model_registry: ModelRegistry | None = None,
    enable_legacy_loopback_routes: bool | None = None,
    require_legacy_auth: bool = True,
) -> FastAPI:
    """Create the STRAT-X modular-monolith FastAPI application."""
    active_settings = settings or load_settings()
    configure_logging(active_settings)
    container = BackendContainer(active_settings)

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        _ = app_inst
        if active_settings.api_enable_embedded_worker:
            container.platform.start_embedded_worker()
        try:
            yield
        finally:
            container.close()

    docs_url = "/docs" if active_settings.api_docs_enabled else None
    redoc_url = "/redoc" if active_settings.api_docs_enabled else None
    openapi_url = "/openapi.json" if active_settings.api_docs_enabled else None

    app = FastAPI(
        title="STRAT-X Backend & Intelligence API",
        version=active_settings.application_version,
        description=(
            "Versioned, evidence-grounded FastAPI backend exposing verified VALORANT scouting, "
            "utility intelligence, Operator profiling, calibrated ML inference, Hybrid RAG, "
            "and LangGraph coaching workflows."
        ),
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=_lifespan,
    )
    app.state.container = container

    # CORS configured strictly via explicit origins (never '*' with allow_credentials=True).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.api_allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-CSRF-Token",
            "Idempotency-Key",
            "Last-Event-ID",
            "X-Request-ID",
        ],
    )
    app.add_middleware(ObservabilityAndSecurityMiddleware, container=container)
    register_exception_handlers(app, container=container)

    # Mount legacy loopback compatibility routes before parameterized v1 wildcards
    # only when explicitly enabled, and enforce RBAC auth by default.
    legacy_enabled = (
        active_settings.api_enable_legacy_loopback_routes
        if enable_legacy_loopback_routes is None
        else enable_legacy_loopback_routes
    )
    if legacy_enabled:
        from stratx.api.app import register_legacy_loopback_routes

        register_legacy_loopback_routes(
            app,
            settings=active_settings,
            dataset_store=dataset_store,
            model_registry=model_registry,
            require_auth=require_legacy_auth,
        )

    # Phase 9 Liveness/Readiness + Secured Versioned API (/api/v1)
    app.include_router(health_router)
    app.include_router(build_v1_router(), prefix=active_settings.api_prefix.rstrip("/"))

    return app


app = build_application()
