"""In-memory session-scoped BYOK (Bring Your Own API Key) vault for AI access."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings
from stratx.knowledge.generation.provider import (
    SUPPORTED_BYOK_PROVIDERS,
    LLMProvider,
    build_user_llm_provider,
)


def mask_api_key(raw_key: str | None) -> str | None:
    """Return a non-recoverable masked key preview (never exposing raw secret characters)."""
    if not raw_key:
        return None
    s = raw_key.strip()
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


@dataclass(frozen=True)
class SessionAIKeyEntry:
    """Ephemeral authenticated-session LLM credential (kept strictly in process memory)."""

    user_id: str
    session_id: str
    provider: str
    api_key: str | None
    model: str
    endpoint: str | None
    is_external: bool
    masked_key: str | None
    configured_at: str

    def __repr__(self) -> str:
        return (
            f"SessionAIKeyEntry(user_id={self.user_id!r}, session_id={self.session_id!r}, "
            f"provider={self.provider!r}, model={self.model!r}, key={self.masked_key!r})"
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "configured": True,
            "source": "user_session",
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "is_external": self.is_external,
            "masked_key": self.masked_key,
            "configured_at": self.configured_at,
        }


class SessionAIKeyStore:
    """Thread-safe in-memory per-login session BYOK vault (never persisted to disk/DB)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], SessionAIKeyEntry] = {}

    @staticmethod
    def _key(user_id: str, session_id: str | None) -> tuple[str, str]:
        return (user_id, session_id or "__direct__")

    def set_key(
        self,
        settings: Settings,
        *,
        user_id: str,
        session_id: str | None,
        provider: str,
        api_key: str | None = None,
        model: str | None = None,
        endpoint: str | None = None,
    ) -> dict[str, Any]:
        built = build_user_llm_provider(
            settings,
            provider=provider,
            api_key=api_key,
            model=model,
            endpoint=endpoint,
        )
        clean_key = api_key.strip() if api_key and api_key.strip() else None
        entry = SessionAIKeyEntry(
            user_id=user_id,
            session_id=session_id or "__direct__",
            provider=built.provider_name if built.provider_name != "ollama_local" else "ollama",
            api_key=clean_key,
            model=built.model_name,
            endpoint=endpoint.strip().rstrip("/") if endpoint and endpoint.strip() else None,
            is_external=built.is_external,
            masked_key=mask_api_key(clean_key),
            configured_at=datetime.now(UTC).isoformat(),
        )
        with self._lock:
            self._entries[self._key(user_id, session_id)] = entry
        return entry.to_public_dict()

    def get_entry(self, *, user_id: str, session_id: str | None) -> SessionAIKeyEntry | None:
        with self._lock:
            return self._entries.get(self._key(user_id, session_id))

    def build_provider(
        self, settings: Settings, *, user_id: str, session_id: str | None
    ) -> LLMProvider | None:
        entry = self.get_entry(user_id=user_id, session_id=session_id)
        if entry is None:
            return None
        return build_user_llm_provider(
            settings,
            provider=entry.provider,
            api_key=entry.api_key,
            model=entry.model,
            endpoint=entry.endpoint,
        )

    def clear_session(self, *, user_id: str, session_id: str | None) -> bool:
        with self._lock:
            return self._entries.pop(self._key(user_id, session_id), None) is not None

    def clear_user(self, *, user_id: str) -> int:
        with self._lock:
            victim_keys = [k for k in self._entries if k[0] == user_id]
            for k in victim_keys:
                self._entries.pop(k, None)
            return len(victim_keys)

    def status_for(
        self, settings: Settings, *, user_id: str, session_id: str | None, server_has_llm: bool
    ) -> dict[str, Any]:
        entry = self.get_entry(user_id=user_id, session_id=session_id)
        if entry is not None:
            base = entry.to_public_dict()
        elif server_has_llm:
            base = {
                "configured": True,
                "source": "server_default",
                "provider": "server_configured",
                "model": None,
                "endpoint": None,
                "is_external": None,
                "masked_key": None,
                "configured_at": None,
            }
        else:
            base = {
                "configured": False,
                "source": "none",
                "provider": None,
                "model": None,
                "endpoint": None,
                "is_external": None,
                "masked_key": None,
                "configured_at": None,
            }
        return {
            **base,
            "key_required": settings.auth_require_user_llm_key,
            "storage_policy": (
                "Held strictly in server process memory for the active login session; "
                "cleared on sign-out or server restart and never persisted to the database."
            ),
            "governance_policy": (
                "Restricted GRID_STL_OFFICIAL records never leave the local host to cloud LLMs; "
                "external keys synthesize permitted domain knowledge and local/synthetic runs only."
            ),
            "supported_providers": list(SUPPORTED_BYOK_PROVIDERS),
        }
