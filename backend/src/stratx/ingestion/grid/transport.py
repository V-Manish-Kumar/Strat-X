"""Shared synchronous GRID HTTP transport with safe authentication and bounded retries."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import SecretStr

from stratx.ingestion.grid.authentication import authentication_headers
from stratx.ingestion.grid.errors import (
    GridAPIError,
    GridAuthenticationError,
    GridGraphQLError,
    GridRateLimitError,
    GridResponseError,
    GridTransportError,
)
from stratx.ingestion.grid.rate_limiter import RateLimiter
from stratx.ingestion.grid.retry import RetryPolicy

logger = logging.getLogger("stratx.ingestion.grid")
_RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


@dataclass(frozen=True)
class GraphQLResult:
    """GraphQL data and errors, retaining partial data for explicit caller handling."""

    data: Mapping[str, Any] | None
    errors: tuple[str, ...] = ()
    request_id: str | None = None


@dataclass
class TransportStats:
    """In-memory request counters; no credentials or URL values are retained."""

    requests: int = 0
    retries: int = 0
    failures: int = 0
    rate_limit_events: int = 0


class GridTransport:
    """Connection-pooled HTTP transport for GRID APIs and signed file URLs."""

    def __init__(
        self,
        api_key: SecretStr | None,
        *,
        connect_timeout_seconds: float = 5.0,
        read_timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        backoff_seconds: float = 0.5,
        max_concurrent_requests: int = 1,
        requests_per_minute: Mapping[str, int] | None = None,
        http_client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        timeout = httpx.Timeout(
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=read_timeout_seconds,
            pool=connect_timeout_seconds,
        )
        self._client = http_client or httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            verify=True,
            limits=httpx.Limits(max_connections=max_concurrent_requests),
        )
        self._owns_client = http_client is None
        self._api_key = api_key
        self._retry = RetryPolicy(max_attempts, backoff_seconds, random_value=random_value)
        self._sleep = sleeper
        self._semaphore = threading.BoundedSemaphore(max_concurrent_requests)
        limits = requests_per_minute or {"central": 20, "series_state": 6, "files": 20}
        self._limiters = {
            name: RateLimiter(limit, sleeper=sleeper) for name, limit in limits.items()
        }
        self.stats = TransportStats()

    def close(self) -> None:
        """Close the underlying client only when this transport created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> GridTransport:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def request_json(
        self,
        method: str,
        url: str,
        *,
        service: str,
        json_body: Mapping[str, Any] | None = None,
    ) -> tuple[Any, str | None]:
        """Perform an authenticated GRID request and decode its JSON body."""
        headers = authentication_headers(self._api_key, url)
        headers["accept"] = "application/json"
        if json_body is not None:
            headers["content-type"] = "application/json"
        response = self._request(method, url, service=service, headers=headers, json_body=json_body)
        try:
            body = response.json()
        except (ValueError, UnicodeDecodeError) as exc:
            self.stats.failures += 1
            raise GridResponseError(
                "GRID returned a non-JSON response", status_code=response.status_code
            ) from exc
        return body, self._request_id(response)

    def graphql(
        self,
        url: str,
        query: str,
        *,
        service: str,
        variables: Mapping[str, Any] | None = None,
        allow_partial: bool = False,
    ) -> GraphQLResult:
        """Execute GraphQL and reject error-bearing responses unless partial data is requested."""
        payload: dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = dict(variables)
        body, request_id = self.request_json("POST", url, service=service, json_body=payload)
        if not isinstance(body, dict):
            raise GridResponseError("GRID GraphQL response must be a JSON object")
        data = body.get("data")
        errors_value = body.get("errors", [])
        if not isinstance(errors_value, list):
            raise GridResponseError("GRID GraphQL errors field must be a list")
        messages = [
            str(error.get("message", "Unspecified GraphQL error"))
            for error in errors_value
            if isinstance(error, dict)
        ]
        if errors_value and not messages:
            messages = ["GRID GraphQL response contained malformed errors"]
        key_value = self._api_key.get_secret_value() if self._api_key is not None else ""
        if key_value:
            messages = [message.replace(key_value, "[REDACTED]") for message in messages]
        if data is not None and not isinstance(data, dict):
            raise GridResponseError("GRID GraphQL data field must be an object or null")
        result = GraphQLResult(data=data, errors=tuple(messages), request_id=request_id)
        if messages:
            self.stats.failures += 1
        if messages and not allow_partial:
            raise GridGraphQLError(messages, partial_data=data, request_id=request_id)
        if data is None and not messages:
            raise GridResponseError("GRID GraphQL response omitted both data and errors")
        return result

    def stream_download(self, url: str, target: Path, *, max_bytes: int) -> tuple[int, str]:
        """Stream a signed HTTPS URL to a caller-owned temporary path without API headers."""
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, self._retry.max_attempts + 1):
            self.stats.requests += 1
            response_status: int | None = None
            retry_after: str | None = None
            try:
                with self._semaphore:
                    limiter = self._limiters.get("files")
                    if limiter is not None:
                        limiter.wait()
                    with self._open_download_stream(url) as (response, final_url):
                        response_status = response.status_code
                        if response_status in _RETRYABLE_STATUSES:
                            retry_after = response.headers.get("Retry-After")
                            if response_status == 429:
                                self.stats.rate_limit_events += 1
                            response.close()
                        elif response_status != 200:
                            self.stats.failures += 1
                            if response_status in {401, 403}:
                                raise GridAuthenticationError(
                                    "GRID denied the file download", status_code=response_status
                                )
                            raise GridAPIError(
                                "GRID file download failed", status_code=response_status
                            )
                        else:
                            content_length = response.headers.get("Content-Length")
                            if content_length is not None:
                                try:
                                    declared_size = int(content_length)
                                except ValueError as exc:
                                    raise GridResponseError(
                                        "GRID returned an invalid file size"
                                    ) from exc
                                if declared_size > max_bytes:
                                    raise GridResponseError(
                                        "GRID download exceeds the configured size limit"
                                    )
                            hasher = hashlib.sha256()
                            total = 0
                            with target.open("wb") as output:
                                for chunk in response.iter_raw():
                                    total += len(chunk)
                                    if total > max_bytes:
                                        raise GridResponseError(
                                            "GRID download exceeds the configured size limit"
                                        )
                                    output.write(chunk)
                                    hasher.update(chunk)
                                output.flush()
                                os.fsync(output.fileno())
                            if content_length is not None and total != int(content_length):
                                raise GridTransportError(
                                    "GRID download ended before the declared size"
                                )
                            logger.info(
                                "GRID file downloaded host=%s bytes=%s",
                                urlsplit(final_url).hostname,
                                total,
                            )
                            return total, hasher.hexdigest()
            except (httpx.TimeoutException, httpx.NetworkError, OSError):
                if attempt >= self._retry.max_attempts:
                    self.stats.failures += 1
                    target.unlink(missing_ok=True)
                    raise GridTransportError("GRID file download could not be completed") from None
                self._retry_wait(attempt, None)
                continue
            except Exception:
                target.unlink(missing_ok=True)
                raise
            if response_status in _RETRYABLE_STATUSES:
                if attempt >= self._retry.max_attempts:
                    self.stats.failures += 1
                    target.unlink(missing_ok=True)
                    if response_status == 429:
                        raise GridRateLimitError(
                            "GRID file download rate limit remained active",
                            status_code=response_status,
                        )
                    raise GridAPIError(
                        "GRID file download temporarily failed", status_code=response_status
                    )
                self._retry_wait(attempt, retry_after)
        raise GridTransportError("GRID file download retry loop terminated unexpectedly")

    def _open_download_stream(self, url: str) -> Any:
        """Open a redirect-safe unauthenticated stream for a signed URL."""
        current_url = url
        for _ in range(6):
            self._validate_public_https_url(current_url)
            response_context = self._client.stream(
                "GET", current_url, headers={"accept-encoding": "identity"}
            )
            response = response_context.__enter__()
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("Location")
                response_context.__exit__(None, None, None)
                if not location:
                    raise GridResponseError("GRID file redirect omitted its destination")
                current_url = urljoin(current_url, location)
                continue
            return _ResponseContext(response_context, response, current_url)
        raise GridResponseError("GRID file download exceeded the redirect limit")

    @staticmethod
    def _validate_public_https_url(url: str) -> None:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise GridResponseError("GRID file URL must be a public HTTPS URL")
        if parsed.hostname.casefold() in {"localhost", "localhost.localdomain"}:
            raise GridResponseError("GRID file URL host is not permitted")
        try:
            ip = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            return
        if not ip.is_global:
            raise GridResponseError("GRID file URL host is not permitted")

    def _request(
        self,
        method: str,
        url: str,
        *,
        service: str,
        headers: Mapping[str, str],
        json_body: Mapping[str, Any] | None = None,
    ) -> httpx.Response:
        limiter = self._limiters.get(service)
        for attempt in range(1, self._retry.max_attempts + 1):
            if limiter is not None:
                limiter.wait()
            self.stats.requests += 1
            try:
                with self._semaphore:
                    response = self._client.request(
                        method, url, headers=dict(headers), json=json_body, follow_redirects=False
                    )
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt >= self._retry.max_attempts:
                    self.stats.failures += 1
                    raise GridTransportError("GRID request could not be completed") from None
                self._retry_wait(attempt, None)
                continue
            if response.status_code in _RETRYABLE_STATUSES:
                retry_after = response.headers.get("Retry-After")
                if response.status_code == 429:
                    self.stats.rate_limit_events += 1
                response.close()
                if attempt >= self._retry.max_attempts:
                    self.stats.failures += 1
                    if response.status_code == 429:
                        raise GridRateLimitError(
                            "GRID request rate limit remained active",
                            status_code=response.status_code,
                        )
                    raise GridAPIError(
                        "GRID service temporarily failed", status_code=response.status_code
                    )
                self._retry_wait(attempt, retry_after)
                continue
            if response.status_code in {401, 403}:
                self.stats.failures += 1
                raise GridAuthenticationError(
                    "GRID denied the request", status_code=response.status_code
                )
            if response.status_code >= 400:
                self.stats.failures += 1
                raise GridAPIError("GRID rejected the request", status_code=response.status_code)
            if 300 <= response.status_code < 400:
                self.stats.failures += 1
                raise GridAPIError(
                    "GRID API redirect was refused to protect credentials",
                    status_code=response.status_code,
                )
            return response
        raise GridTransportError("GRID request retry loop terminated unexpectedly")

    def _retry_wait(self, failed_attempt: int, retry_after: str | None) -> None:
        self.stats.retries += 1
        delay = self._retry.delay(failed_attempt, retry_after)
        if delay:
            self._sleep(delay)

    @staticmethod
    def _request_id(response: httpx.Response) -> str | None:
        request_id = response.headers.get("x-request-id") or response.headers.get("request-id")
        return str(request_id) if request_id else None


class _ResponseContext:
    """Context-manager adapter for a response after safe redirect traversal."""

    def __init__(self, context: Any, response: httpx.Response, final_url: str) -> None:
        self._context = context
        self.response = response
        self.final_url = final_url

    def __enter__(self) -> tuple[httpx.Response, str]:
        return self.response, self.final_url

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._context.__exit__(exc_type, exc, traceback)
