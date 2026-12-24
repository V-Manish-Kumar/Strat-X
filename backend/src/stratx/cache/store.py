"""Version-aware bounded TTL cache scoped cleanly by dataset SHA, filters & principal."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class VersionedTTLCache:
    """Thread-safe LRU + TTL cache keyed by dataset commit SHA and access scope."""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: int = 120) -> None:
        self.max_entries = max(8, max_entries)
        self.ttl_seconds = max(0, ttl_seconds)
        self._lock = threading.RLock()
        self._items: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        namespace: str,
        *,
        dataset_version: str,
        scope: str = "shared",
        params: dict[str, Any] | None = None,
    ) -> str:
        """Build deterministic SHA-256 key encoding dataset version, user scope & filters."""
        payload = json.dumps(
            {
                "ns": namespace,
                "dv": dataset_version,
                "sc": scope,
                "p": params or {},
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[bool, Any]:
        """Return `(found, value)` honoring TTL expiration and LRU recency."""
        if self.ttl_seconds <= 0:
            self.misses += 1
            return False, None
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self.misses += 1
                return False, None
            if entry.expires_at <= now:
                self._items.pop(key, None)
                self.misses += 1
                return False, None
            self._items.move_to_end(key)
            self.hits += 1
            return True, entry.value

    def set(self, key: str, value: Any) -> None:
        """Insert or update cache entry, evicting oldest when capacity exceeded."""
        if self.ttl_seconds <= 0:
            return
        with self._lock:
            self._items[key] = _CacheEntry(
                value=value,
                expires_at=time.monotonic() + self.ttl_seconds,
            )
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def invalidate_all(self) -> int:
        """Clear all entries returning evicted count."""
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n

    def stats(self) -> dict[str, Any]:
        """Return cache metrics without exposing stored values."""
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._items),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }
