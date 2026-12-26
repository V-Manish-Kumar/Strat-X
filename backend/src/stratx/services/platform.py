"""Task 1, 4, 6 & 37: Shared lazy service container & API capability registry."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import text

from stratx.agents.config import AGENT_REGISTRY, assess_agent_readiness
from stratx.auth.service import AuthService, BackendDatabase, build_backend_database
from stratx.cache.store import VersionedTTLCache
from stratx.core.config import Settings
from stratx.core.security import SlidingWindowRateLimiter
from stratx.jobs.service import PersistentPlatformService
from stratx.knowledge.generation.provider import (
    LLMProvider,
    build_user_llm_provider,
    resolve_optional_llm_provider,
)
from stratx.knowledge.sources.registry import assess_knowledge_readiness
from stratx.ml.corpus_service import CorpusMLService
from stratx.providers.vlr import VLRApiClient, VLRDataProvider
from stratx.repositories.discovery import DiscoveryRepository
from stratx.services.ai_keys import SessionAIKeyStore
from stratx.storage.analytical.object_storage import R2StorageAdapter


class BackendContainer:
    """Thread-safe container holding initialized Phase 9 DB, auth, cache, jobs & engines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.started_at_monotonic = time.monotonic()
        self._lock = threading.RLock()

        self.db: BackendDatabase = build_backend_database(settings)
        self.auth = AuthService(settings, self.db)
        self.cache = VersionedTTLCache(
            max_entries=settings.api_cache_max_entries,
            ttl_seconds=settings.api_cache_ttl_seconds,
        )
        self.rate_limiter = SlidingWindowRateLimiter()
        self.discovery = DiscoveryRepository(settings)
        self.ai_keys = SessionAIKeyStore()
        self.platform = PersistentPlatformService(settings, self.db, ai_keys=self.ai_keys)
        self.vlr = VLRDataProvider(
            VLRApiClient(
                enabled=settings.vlr_api_enabled,
                base_url=settings.vlr_api_base_url,
                timeout_seconds=settings.vlr_api_timeout_seconds,
                max_retries=settings.vlr_api_max_retries,
                cache_enabled=settings.vlr_api_cache_enabled,
            )
        )
        self.object_storage = R2StorageAdapter(settings)

        self._ml_service: CorpusMLService | None = None
        self._metrics_lock = threading.Lock()
        self.request_count = 0
        self.error_count = 0
        self.active_sse_connections = 0

    def get_ml_service(self) -> CorpusMLService:
        if self._ml_service is None:
            with self._lock:
                if self._ml_service is None:
                    self._ml_service = CorpusMLService(self.settings)
        return self._ml_service

    def cached_dataset_value(
        self,
        namespace: str,
        *,
        params: dict[str, Any] | None = None,
        compute_fn: Callable[[], dict[str, Any]],
        version_override: str | None = None,
    ) -> dict[str, Any]:
        """Return dataset-versioned shared cache entry or compute and cache it."""
        ckey = self.cache.make_key(
            namespace,
            dataset_version=version_override or self.discovery.dataset_version(),
            scope="shared",
            params=params,
        )
        hit, val = self.cache.get(ckey)
        if hit and isinstance(val, dict):
            return val
        out = compute_fn()
        self.cache.set(ckey, out)
        return out

    def record_http_metric(self, *, status_code: int) -> None:
        with self._metrics_lock:
            self.request_count += 1
            if status_code >= 400:
                self.error_count += 1

    def _live_db_status(self) -> tuple[bool, bool, str | None]:
        configured = self.settings.database_url is not None
        if not configured or self.db.is_fallback_sqlite:
            return configured, False, None
        try:
            with self.db.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                rev_row = conn.execute(
                    text("SELECT version_num FROM alembic_version LIMIT 1")
                ).first()
                revision = str(rev_row[0]) if rev_row and rev_row[0] else None
            return True, True, revision
        except Exception:
            return True, False, None

    def readiness_snapshot(self) -> dict[str, Any]:
        """Task 6 infrastructure readiness without failing merely when optional LLM is absent."""
        configured, connected, revision = self._live_db_status()
        has_corpus = self.discovery.has_corpus()
        dataset_ver = self.discovery.dataset_version()
        ckey = self.cache.make_key(
            "readiness_meta",
            dataset_version=dataset_ver,
            params={
                "has_corpus": has_corpus,
                "llm_fp": resolve_optional_llm_provider(self.settings) is not None,
            },
        )
        hit, meta = self.cache.get(ckey)
        if not hit or not isinstance(meta, dict):
            agent_r = assess_agent_readiness(self.settings)
            knowledge_r = assess_knowledge_readiness(self.settings)
            meta = {
                "approved_ml_models": agent_r.get("approved_ml_count", 0),
                "knowledge_documents": knowledge_r.get("active_documents", 0),
                "optional_llm_configured": bool(agent_r["llm_configuration"]["configured"]),
            }
            self.cache.set(ckey, meta)
        return {
            "status": "ready",
            "database": {
                "backend": self.db.dialect,
                "configured": configured,
                "connected": connected,
                "alembic_revision": revision,
                "fallback_sqlite_active": self.db.is_fallback_sqlite,
            },
            "historical_corpus": {
                "available": has_corpus,
                "scope": "GRID_STL_OFFICIAL" if has_corpus else "UNAVAILABLE_LOCAL_FIXTURES_ONLY",
                "dataset_version": dataset_ver,
            },
            "object_storage": self.object_storage.health_status().as_dict(),
            "approved_ml_models": meta["approved_ml_models"],
            "knowledge_documents": meta["knowledge_documents"],
            "optional_llm_configured": meta["optional_llm_configured"],
            "worker_running": (
                self.platform._worker_thread is not None and self.platform._worker_thread.is_alive()
            ),
            "redis_configured": self.settings.redis_url is not None,
        }

    def resolve_user_ai_provider(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        header_provider: str | None = None,
        header_api_key: str | None = None,
        header_model: str | None = None,
        header_endpoint: str | None = None,
    ) -> LLMProvider | None:
        """Resolve active session BYOK key, per-request header key, or server LLM."""
        if user_id:
            session_prov = self.ai_keys.build_provider(
                self.settings, user_id=user_id, session_id=session_id
            )
            if session_prov is not None:
                return session_prov
        if header_provider or header_api_key:
            return build_user_llm_provider(
                self.settings,
                provider=header_provider or "openrouter",
                api_key=header_api_key,
                model=header_model,
                endpoint=header_endpoint,
            )
        return resolve_optional_llm_provider(self.settings)

    def ensure_ai_access(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        header_provider: str | None = None,
        header_api_key: str | None = None,
        header_model: str | None = None,
        header_endpoint: str | None = None,
    ) -> LLMProvider | None:
        """Enforce BYOK API key gate when auth_require_user_llm_key is enabled."""
        resolved = self.resolve_user_ai_provider(
            user_id=user_id,
            session_id=session_id,
            header_provider=header_provider,
            header_api_key=header_api_key,
            header_model=header_model,
            header_endpoint=header_endpoint,
        )
        if resolved is None and self.settings.auth_require_user_llm_key:
            raise PermissionError(
                "AI_API_KEY_REQUIRED: Enter an LLM API key (or configure local Ollama) "
                "in Settings or AI Coach to use AI chat, coaching workflows, and AI Q&A."
            )
        return resolved

    def capabilities_registry(
        self, *, user_id: str | None = None, session_id: str | None = None
    ) -> dict[str, Any]:
        """Task 1 API capability registry exposing genuine Phase 1-8 availability honestly."""
        has_corpus = self.discovery.has_corpus()
        agent_r = assess_agent_readiness(self.settings)
        knowledge_r = assess_knowledge_readiness(self.settings)
        llm_cfg = agent_r["llm_configuration"]
        session_key = (
            self.ai_keys.get_entry(user_id=user_id, session_id=session_id) if user_id else None
        )
        has_active_ai = bool(llm_cfg["configured"] or session_key is not None)
        requires_key = bool(self.settings.auth_require_user_llm_key and not has_active_ai)

        def _cap(
            status: str,
            reason: str,
            endpoints: list[str],
        ) -> dict[str, Any]:
            return {"status": status, "reason": reason, "endpoints": endpoints}

        return {
            "dataset_version": self.discovery.dataset_version(),
            "authentication": _cap(
                "AVAILABLE",
                "Argon2id + HS256 JWT + HttpOnly cookies + rotating refresh + RBAC.",
                ["/api/v1/auth/login", "/api/v1/auth/refresh", "/api/v1/auth/me"],
            ),
            "historical_data": _cap(
                "AVAILABLE" if has_corpus else "BLOCKED_BY_MISSING_DATA",
                (
                    "817 valid GRID_STL_OFFICIAL series in DuckDB/Parquet; "
                    "live GRID file API is 403 Forbidden."
                ),
                ["/api/v1/tournaments", "/api/v1/series", "/api/v1/teams", "/api/v1/players"],
            ),
            "tactical_analytics": _cap(
                "PARTIALLY_AVAILABLE" if has_corpus else "BLOCKED_BY_MISSING_DATA",
                (
                    "Overview/Attack/Defence/Openings/Economy/Post-plant available; "
                    "site-preferences/rotations/retakes fail closed (0 STL rows)."
                ),
                ["/api/v1/tactical/teams/{team_id}/overview", "/api/v1/tactical/compare"],
            ),
            "utility_intelligence": _cap(
                "PARTIALLY_AVAILABLE" if has_corpus else "BLOCKED_BY_MISSING_DATA",
                (
                    "Activation origins, timing, sequences & 500cm bins available; "
                    "landing & effect coords fail closed."
                ),
                ["/api/v1/utility/teams/{team_id}/overview", "/api/v1/utility/heatmap"],
            ),
            "operator_profiling": _cap(
                "PARTIALLY_AVAILABLE" if has_corpus else "BLOCKED_BY_MISSING_DATA",
                (
                    "Freeze-time POSSESSION & KILL/DAMAGE available; "
                    "FIRE/PURCHASE/EQUIP rows & kill coords are 0 in STL."
                ),
                ["/api/v1/operator/teams/{team_id}/overview", "/api/v1/operator/heatmap"],
            ),
            "spatial_visualization": _cap(
                "PARTIALLY_AVAILABLE" if has_corpus else "BLOCKED_BY_MISSING_DATA",
                (
                    "Cast-origin & freeze-time possession grids available; "
                    "continuous trajectories unavailable."
                ),
                ["/api/v1/maps/{map_id}", "/api/v1/rounds/{round_id}/replay"],
            ),
            "ml_inference": _cap(
                "PARTIALLY_AVAILABLE"
                if agent_r.get("approved_ml_count", 0) > 0
                else "BLOCKED_BY_MISSING_DATA",
                (
                    f"{agent_r.get('approved_ml_count', 0)} APPROVED_FOR_INFERENCE models ready; "
                    "site/strategy/IN_ROUND tasks fail closed."
                ),
                [
                    "/api/v1/ml/tasks",
                    "/api/v1/ml/models",
                    "/api/v1/ml/predict",
                    "/api/v1/ml/explain",
                ],
            ),
            "knowledge_retrieval": _cap(
                "AVAILABLE"
                if knowledge_r.get("active_documents", 0) > 0
                else "REQUIRES_CONFIGURATION",
                (
                    f"{knowledge_r.get('active_documents', 0)} indexed docs; "
                    "restricted STL docs excluded from external cloud LLMs."
                ),
                ["/api/v1/knowledge/search", "/api/v1/knowledge/ask", "/api/v1/knowledge/sources"],
            ),
            "agent_workflows": _cap(
                "REQUIRES_CONFIGURATION" if requires_key else "AVAILABLE",
                (
                    "Enter an LLM API key in Settings or AI Coach to run agent workflows."
                    if requires_key
                    else (
                        f"LangGraph {len(AGENT_REGISTRY)} agents + persistent worker "
                        "+ SSE streaming"
                        + (
                            f" ({session_key.provider}:{session_key.model} active)."
                            if session_key is not None
                            else "."
                        )
                    )
                ),
                ["/api/v1/workflows", "/api/v1/workflows/{workflow_id}/events", "/api/v1/jobs"],
            ),
            "ai_coaching": _cap(
                "REQUIRES_CONFIGURATION"
                if requires_key
                else ("AVAILABLE" if has_active_ai else "PARTIALLY_AVAILABLE"),
                (
                    "Provide an LLM API key (OpenRouter, Gemini, OpenAI, Anthropic, Grok, "
                    "or local Ollama) in Settings or AI Coach to unlock AI chat & Q&A."
                )
                if requires_key
                else (
                    f"Active session provider: {session_key.provider} ({session_key.model}). "
                    "Restricted STL remains local-only."
                    if session_key is not None
                    else (
                        "Conversations & grounded synthesis active via deterministic "
                        "extractive mode without cloud API keys."
                        if not llm_cfg["configured"]
                        else (
                            f"Active LLM chain: {llm_cfg['fallback_chain']}. "
                            "Restricted STL remains local-only."
                        )
                    )
                ),
                [
                    "/api/v1/auth/ai-key",
                    "/api/v1/conversations",
                    "/api/v1/conversations/{conversation_id}/messages",
                    "/api/v1/knowledge/ask",
                ],
            ),
            "report_export": _cap(
                "AVAILABLE",
                (
                    "Owned JSON, Markdown, and sanitized CSV exports preserving "
                    "citations & limitations; PDF deferred."
                ),
                ["/api/v1/reports", "/api/v1/reports/{report_id}/export"],
            ),
        }

    def close(self) -> None:
        self.platform.stop_embedded_worker()
        self.db.dispose()
