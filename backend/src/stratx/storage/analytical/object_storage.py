"""S3-compatible Cloudflare R2 adapter, bounded LRU disk cache, and query limiter.

Uses pure Python + httpx with AWS SigV4 signing (zero extra runtime dependencies).
Streams objects directly to disk to avoid loading full analytical datasets into RAM.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from stratx.core.config import Settings


@dataclass(frozen=True)
class R2StorageStatus:
    """Health/readiness snapshot for analytical object storage."""

    provider: str
    enabled: bool
    configured: bool
    bucket: str | None
    available: bool
    cache_max_bytes: int
    cache_used_bytes: int
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "enabled": self.enabled,
            "configured": self.configured,
            "bucket": self.bucket,
            "available": self.available,
            "cache_max_bytes": self.cache_max_bytes,
            "cache_used_bytes": self.cache_used_bytes,
            "error": self.error,
        }


class BoundedAnalyticalCache:
    """Thread-safe LRU disk cache enforcing a strict maximum byte budget."""

    def __init__(self, cache_dir: Path, max_bytes: int) -> None:
        self.cache_dir = cache_dir
        self.max_bytes = max_bytes
        self._lock = threading.RLock()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, object_key: str) -> Path:
        digest = hashlib.sha256(object_key.encode("utf-8")).hexdigest()
        suffix = Path(object_key).suffix.lower()
        safe_suffix = suffix if suffix in {".parquet", ".json", ".duckdb", ".png", ".webp"} else ""
        return self.cache_dir / f"{digest}{safe_suffix}"

    def used_bytes(self) -> int:
        with self._lock:
            return sum(
                p.stat().st_size for p in self.cache_dir.iterdir() if p.is_file()
            )

    def get(self, object_key: str) -> Path | None:
        with self._lock:
            path = self._key_path(object_key)
            if not path.is_file():
                return None
            now = time.time()
            os.utime(path, (now, now))
            return path

    def put_stream(self, object_key: str, chunks: Iterator[bytes]) -> Path:
        """Write streamed chunks atomically to cache and evict oldest entries if over budget."""
        with self._lock:
            target = self._key_path(object_key)
            tmp = target.with_suffix(target.suffix + ".part")
            written = 0
            try:
                with tmp.open("wb") as fh:
                    for chunk in chunks:
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > self.max_bytes:
                            raise ValueError(
                                f"Object '{object_key}' exceeds analytical cache budget "
                                f"({self.max_bytes} bytes)."
                            )
                        fh.write(chunk)
                tmp.replace(target)
                self._evict_locked()
                return target
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

    def _evict_locked(self) -> None:
        files = [
            p for p in self.cache_dir.iterdir() if p.is_file() and not p.name.endswith(".part")
        ]
        total = sum(p.stat().st_size for p in files)
        if total <= self.max_bytes:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        for p in files:
            if total <= self.max_bytes:
                break
            size = p.stat().st_size
            p.unlink(missing_ok=True)
            total -= size


class AnalyticalQueryLimiter:
    """Bounds concurrent analytical DuckDB/R2 operations with a timeout."""

    def __init__(self, max_concurrency: int = 2, timeout_seconds: float = 30.0) -> None:
        self._sem = threading.BoundedSemaphore(max(1, max_concurrency))
        self.timeout_seconds = timeout_seconds

    @contextmanager
    def acquire(self) -> Iterator[None]:
        acquired = self._sem.acquire(timeout=self.timeout_seconds)
        if not acquired:
            raise TimeoutError(
                f"Analytical query concurrency limit reached (waited {self.timeout_seconds}s)."
            )
        try:
            yield
        finally:
            self._sem.release()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sign_s3_headers(
    *,
    method: str,
    url: str,
    access_key: str,
    secret_key: str,
    region: str = "auto",
    payload_sha256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
) -> dict[str, str]:
    parsed = urlparse(url)
    now = datetime.now(UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    host = parsed.netloc
    canonical_uri = quote(parsed.path or "/", safe="/-_.~")
    canonical_querystring = parsed.query
    canonical_headers = (
        f"host:{host}\n"
        f"x-amz-content-sha256:{payload_sha256}\n"
        f"x-amz-date:{amz_date}\n"
    )
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_querystring,
            canonical_headers,
            signed_headers,
            payload_sha256,
        ]
    )
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode(), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth_header = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return {
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_sha256,
        "Authorization": auth_header,
    }


class R2StorageAdapter:
    """Read-only S3-compatible Cloudflare R2 adapter with bounded streaming cache."""

    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.r2_enabled
        self.endpoint_url = (settings.r2_endpoint_url or "").rstrip("/")
        self.bucket = settings.r2_bucket
        self.region = settings.r2_region or "auto"
        self.prefix = (settings.r2_prefix or "").strip("/")
        self.timeout_seconds = settings.r2_timeout_seconds
        self._access_key = (
            settings.r2_access_key_id.get_secret_value() if settings.r2_access_key_id else None
        )
        self._secret_key = (
            settings.r2_secret_access_key.get_secret_value()
            if settings.r2_secret_access_key
            else None
        )
        self.cache = BoundedAnalyticalCache(
            settings.resolve_path(settings.analytical_cache_dir),
            max_bytes=settings.analytical_cache_max_bytes,
        )
        self.limiter = AnalyticalQueryLimiter(
            max_concurrency=settings.analytical_query_max_concurrency,
            timeout_seconds=settings.analytical_query_timeout_seconds,
        )

    @property
    def is_configured(self) -> bool:
        return bool(
            self.endpoint_url
            and self.endpoint_url.startswith("https://")
            and self.bucket
            and self._access_key
            and self._secret_key
        )

    def _object_url(self, key: str) -> str:
        clean_key = key.lstrip("/")
        if self.prefix and not clean_key.startswith(f"{self.prefix}/"):
            clean_key = f"{self.prefix}/{clean_key}"
        return f"{self.endpoint_url}/{self.bucket}/{clean_key}"

    def fetch_to_cache(self, key: str, *, chunk_size: int = 1024 * 1024) -> Path | None:
        """Return cached file path, streaming from R2 on cache miss. Degrades gracefully."""
        if not self.enabled or not self.is_configured:
            return None
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        assert self._access_key is not None and self._secret_key is not None
        url = self._object_url(key)
        headers = _sign_s3_headers(
            method="GET",
            url=url,
            access_key=self._access_key,
            secret_key=self._secret_key,
            region=self.region,
        )
        with self.limiter.acquire():
            try:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
                    with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code != 200:
                            return None
                        return self.cache.put_stream(
                            key, resp.iter_bytes(chunk_size=chunk_size)
                        )
            except (httpx.HTTPError, ValueError):
                return None

    def health_status(self) -> R2StorageStatus:
        used = self.cache.used_bytes()
        if not self.enabled:
            return R2StorageStatus(
                provider="cloudflare_r2",
                enabled=False,
                configured=self.is_configured,
                bucket=self.bucket,
                available=False,
                cache_max_bytes=self.cache.max_bytes,
                cache_used_bytes=used,
            )
        if not self.is_configured:
            return R2StorageStatus(
                provider="cloudflare_r2",
                enabled=True,
                configured=False,
                bucket=self.bucket,
                available=False,
                cache_max_bytes=self.cache.max_bytes,
                cache_used_bytes=used,
                error="R2 credentials, bucket, or HTTPS endpoint URL missing.",
            )
        assert self._access_key is not None and self._secret_key is not None
        url = f"{self.endpoint_url}/{self.bucket}"
        headers = _sign_s3_headers(
            method="HEAD",
            url=url,
            access_key=self._access_key,
            secret_key=self._secret_key,
            region=self.region,
        )
        try:
            with httpx.Client(timeout=min(self.timeout_seconds, 5.0), follow_redirects=False) as c:
                resp = c.head(url, headers=headers)
            available = resp.status_code in {200, 403}  # 403 can occur on list-less scoped tokens
            return R2StorageStatus(
                provider="cloudflare_r2",
                enabled=True,
                configured=True,
                bucket=self.bucket,
                available=available,
                cache_max_bytes=self.cache.max_bytes,
                cache_used_bytes=used,
                error=None if available else f"HTTP {resp.status_code}",
            )
        except httpx.HTTPError as exc:
            return R2StorageStatus(
                provider="cloudflare_r2",
                enabled=True,
                configured=True,
                bucket=self.bucket,
                available=False,
                cache_max_bytes=self.cache.max_bytes,
                cache_used_bytes=used,
                error=str(exc),
            )
