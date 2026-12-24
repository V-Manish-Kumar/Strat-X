"""Tasks 39, 41 & 42: Structured errors, correlation IDs, security headers & telemetry."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stratx.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    DataValidationError,
    StorageError,
    StratXError,
)
from stratx.services.platform import BackendContainer

logger = logging.getLogger("stratx.api")


class _PayloadTooLargeError(Exception):
    """Raised when streamed request body exceeds api_max_request_bytes."""


def error_payload(
    *,
    code: str,
    message: str,
    request_id: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "details": details or {},
        }
    }


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")


class ObservabilityAndSecurityMiddleware:
    """Pure ASGI middleware for correlation IDs, bounded bodies, zero-buffer SSE & CSP headers."""

    def __init__(self, app: ASGIApp, *, container: BackendContainer) -> None:
        self.app = app
        self.container = container

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_req_id = raw_headers.get(b"x-request-id", b"").decode("latin-1", errors="ignore")
        req_id = raw_req_id or f"req_{uuid.uuid4().hex[:12]}"
        if len(req_id) > 64 or any(c in req_id for c in "\r\n"):
            req_id = f"req_{uuid.uuid4().hex[:12]}"
        scope.setdefault("state", {})["request_id"] = req_id

        max_bytes = self.container.settings.api_max_request_bytes
        content_len = raw_headers.get(b"content-length", b"").decode("latin-1", errors="ignore")
        path = str(scope.get("path", "/"))
        method = str(scope.get("method", "GET"))

        if content_len and content_len.isdigit() and int(content_len) > max_bytes:
            await self._send_413(scope, receive, send, req_id=req_id, max_bytes=max_bytes)
            return

        received_bytes = 0
        response_started = False
        status_code = 500
        t0 = time.perf_counter()

        async def _bounded_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > max_bytes:
                    scope.setdefault("state", {})["_payload_too_large"] = True
                    raise _PayloadTooLargeError()
            return message

        async def _secured_send(message: Message) -> None:
            nonlocal response_started, status_code
            if scope.get("state", {}).get("_payload_too_large"):
                return
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = req_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["X-XSS-Protection"] = "0"
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                if path.startswith(("/docs", "/redoc")):
                    headers.setdefault(
                        "Content-Security-Policy",
                        "default-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                        "img-src 'self' data: https:; frame-ancestors 'none'; base-uri 'self'",
                    )
                else:
                    headers.setdefault(
                        "Content-Security-Policy",
                        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
                    )
                if path.startswith("/api/v1/auth"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        try:
            await self.app(scope, _bounded_receive, _secured_send)
        except _PayloadTooLargeError:
            if not response_started:
                await self._send_413(scope, receive, send, req_id=req_id, max_bytes=max_bytes)
                return
            raise

        if scope.get("state", {}).get("_payload_too_large") and not response_started:
            await self._send_413(scope, receive, send, req_id=req_id, max_bytes=max_bytes)
            return

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.container.record_http_metric(status_code=status_code)
        logger.info(
            "http_request method=%s path=%s status=%s duration_ms=%s request_id=%s",
            method,
            path,
            status_code,
            duration_ms,
            req_id,
        )

    async def _send_413(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        req_id: str,
        max_bytes: int,
    ) -> None:
        self.container.record_http_metric(status_code=413)
        resp = JSONResponse(
            status_code=413,
            headers={
                "X-Request-ID": req_id,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "X-XSS-Protection": "0",
                "Content-Security-Policy": (
                    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                ),
            },
            content=error_payload(
                code="PAYLOAD_TOO_LARGE",
                message=f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
                request_id=req_id,
            ),
        )
        await resp(scope, receive, send)


def register_exception_handlers(app: FastAPI, *, container: BackendContainer) -> None:
    """Register global handlers mapping domain & HTTP errors to machine-readable envelopes."""

    @app.exception_handler(AuthenticationError)
    async def _auth_err(request: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content=error_payload(
                code="AUTHENTICATION_FAILED",
                message=str(exc),
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(PermissionError)
    async def _perm_err(request: Request, exc: PermissionError) -> JSONResponse:
        msg = str(exc)
        code = (
            "AI_API_KEY_REQUIRED"
            if msg.startswith("AI_API_KEY_REQUIRED:")
            else "AUTHORIZATION_DENIED"
        )
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content=error_payload(
                code=code,
                message=msg.removeprefix("AI_API_KEY_REQUIRED:").strip()
                if code == "AI_API_KEY_REQUIRED"
                else msg,
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(DataValidationError)
    async def _val_err(request: Request, exc: DataValidationError) -> JSONResponse:
        msg = str(exc)
        is_unsupported = msg.startswith("UNSUPPORTED") or msg.startswith("UNAVAILABLE")
        return JSONResponse(
            status_code=422,
            content=error_payload(
                code="UNSUPPORTED_CAPABILITY" if is_unsupported else "INVALID_INPUT",
                message=msg,
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(StorageError)
    async def _storage_err(request: Request, exc: StorageError) -> JSONResponse:
        msg = str(exc)
        if "not found" in msg.lower():
            return JSONResponse(
                status_code=404,
                content=error_payload(
                    code="RESOURCE_NOT_FOUND",
                    message=msg,
                    request_id=_request_id(request),
                ),
            )
        return JSONResponse(
            status_code=503,
            content=error_payload(
                code="SERVICE_UNAVAILABLE",
                message=msg,
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(ConfigurationError)
    async def _cfg_err(request: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(
            status_code=404 if "not found" in str(exc).lower() else 500,
            content=error_payload(
                code="CONFIGURATION_ERROR",
                message=str(exc),
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(OverflowError)
    async def _rate_err(request: Request, exc: OverflowError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content=error_payload(
                code="RESOURCE_LIMIT_EXCEEDED",
                message=str(exc),
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(ValueError)
    async def _conflict_err(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=409 if "Idempotency" in str(exc) else 422,
            content=error_payload(
                code="CONFLICT" if "Idempotency" in str(exc) else "VALIDATION_ERROR",
                message=str(exc),
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(HTTPException)
    async def _http_err(request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "BAD_REQUEST",
            401: "AUTHENTICATION_FAILED",
            403: "AUTHORIZATION_DENIED",
            404: "RESOURCE_NOT_FOUND",
            409: "CONFLICT",
            422: "UNSUPPORTED_OR_INVALID",
            429: "RATE_LIMIT_EXCEEDED",
            501: "UNSUPPORTED_CAPABILITY",
            503: "SERVICE_UNAVAILABLE",
        }
        headers = dict(exc.headers) if exc.headers else None
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content=error_payload(
                code=code_map.get(exc.status_code, "HTTP_ERROR"),
                message=str(exc.detail),
                request_id=_request_id(request),
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def _pydantic_err(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=error_payload(
                code="REQUEST_VALIDATION_FAILED",
                message="Request parameters failed schema validation.",
                request_id=_request_id(request),
                details={"errors": jsonable_encoder(exc.errors())},
            ),
        )

    @app.exception_handler(StratXError)
    async def _stratx_err(request: Request, exc: StratXError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=error_payload(
                code="STRATX_INTERNAL_ERROR",
                message=str(exc)
                if container.settings.environment != "production"
                else "An internal domain error occurred.",
                request_id=_request_id(request),
            ),
        )
