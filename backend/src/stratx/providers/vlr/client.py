"""HTTP client, caching, rate limiting, and circuit breaker for vlrggapi."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from stratx.providers.vlr.models import VLRHealthStatus


class VLRCacheRepository:
    """Thread-safe in-memory TTL cache for VLR API responses."""

    def __init__(self, ttl_seconds: float = 300.0, max_entries: int = 512) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if time.monotonic() > expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if len(self._store) >= self._max_entries:
                oldest_key = next(iter(self._store))
                self._store.pop(oldest_key, None)
            self._store[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class VLRProviderHealthMonitor:
    """Tracks circuit breaker state and service availability."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 60.0) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.RLock()
        self.last_error: str | None = None
        self.last_checked_at: datetime | None = None

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self._recovery_seconds:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self.last_error = None
            self.last_checked_at = datetime.now(UTC)

    def record_failure(self, error: str) -> None:
        with self._lock:
            self._failures += 1
            self.last_error = error
            self.last_checked_at = datetime.now(UTC)
            if self._failures >= self._failure_threshold:
                self._opened_at = time.monotonic()


class VLRApiClient:
    """Resilient synchronous HTTP client for the self-hosted vlrggapi service."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        base_url: str = "http://127.0.0.1:3001",
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache_enabled: bool = True,
        min_interval_seconds: float = 0.2,
    ) -> None:
        self.enabled = enabled
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache_enabled = cache_enabled
        self._min_interval = min_interval_seconds
        self._last_request_at = 0.0
        self._rate_lock = threading.Lock()
        self.cache = VLRCacheRepository()
        self.health_monitor = VLRProviderHealthMonitor()

    def _throttle(self) -> None:
        with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request_at = time.monotonic()

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Fetch JSON from vlrggapi with caching, rate limiting, retries, and circuit breaker."""
        if not self.enabled:
            return None
        if not self.health_monitor.allow_request():
            return None

        cache_key = f"{path}?{sorted((params or {}).items())}"
        if self.cache_enabled:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict):
                return cached
            return None

        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
                    resp = client.get(url, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
                    self.health_monitor.record_success()
                    if isinstance(payload, dict):
                        if self.cache_enabled:
                            self.cache.set(cache_key, payload)
                        return payload
                    return None
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.25 * (2**attempt))

        self.health_monitor.record_failure(str(last_exc) if last_exc else "unknown error")
        return None

    def health(self) -> VLRHealthStatus:
        if not self.enabled:
            return VLRHealthStatus(
                enabled=False,
                healthy=False,
                circuit_state="disabled",
                base_url=self.base_url,
            )
        payload = self.get_json("/v2/health")
        return VLRHealthStatus(
            enabled=True,
            healthy=payload is not None,
            circuit_state=self.health_monitor.state,
            base_url=self.base_url,
            last_checked_at=self.health_monitor.last_checked_at,
            error=self.health_monitor.last_error,
        )
