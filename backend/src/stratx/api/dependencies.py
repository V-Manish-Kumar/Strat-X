"""Task 9, 10 & 38: FastAPI dependency injection, Auth/CSRF checks, RBAC & rate limiting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from stratx.auth.service import AuthenticatedPrincipal, permissions_for_roles
from stratx.core.exceptions import AuthenticationError
from stratx.core.security import decode_access_token, verify_csrf_double_submit
from stratx.knowledge.generation.provider import LLMProvider
from stratx.services.platform import BackendContainer

ACCESS_COOKIE_NAME = "stratx_access_token"
REFRESH_COOKIE_NAME = "stratx_refresh_token"
CSRF_COOKIE_NAME = "stratx_csrf_token"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def get_container(request: Request) -> BackendContainer:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("BackendContainer is not bound on app.state.")
    return container  # type: ignore[no-any-return]


ContainerDep = Annotated[BackendContainer, Depends(get_container)]


def _extract_token_and_method(request: Request) -> tuple[str | None, str]:
    auth_hdr = request.headers.get("Authorization")
    if auth_hdr and auth_hdr.lower().startswith("bearer "):
        return auth_hdr.split(" ", 1)[1].strip(), "bearer"
    cookie_tok = request.cookies.get(ACCESS_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip(), "cookie"
    return None, "none"


def get_current_principal(
    request: Request,
    container: ContainerDep,
) -> AuthenticatedPrincipal:
    """Authenticate Bearer JWT or HttpOnly cookie, enforcing live revocation & CSRF."""
    token, transport = _extract_token_and_method(request)
    if not token:
        if container.settings.auth_demo_mode and request.method in _SAFE_METHODS:
            # Restricted read-only local demonstration principal (never admin/mutating!)
            return AuthenticatedPrincipal(
                user_id="demo_viewer",
                username="demo_viewer",
                display_name="Local Demo Viewer",
                roles=("viewer",),
                permissions=permissions_for_roles(("viewer",)),
                is_demo=True,
            )
        raise AuthenticationError("Authentication credentials were not provided.")

    if transport == "cookie" and request.method not in _SAFE_METHODS:
        csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME)
        csrf_header = request.headers.get("X-CSRF-Token")
        if not verify_csrf_double_submit(csrf_cookie, csrf_header):
            raise HTTPException(
                status_code=403,
                detail="CSRF double-submit validation failed for cookie session.",
            )

    claims = decode_access_token(container.settings, token)
    return container.auth.validate_session_and_user(
        user_id=claims.user_id,
        session_id=claims.session_id,
    )


CurrentPrincipalDep = Annotated[AuthenticatedPrincipal, Depends(get_current_principal)]


def get_optional_principal(
    request: Request,
    container: ContainerDep,
) -> AuthenticatedPrincipal | None:
    """Resolve authenticated principal when present without rejecting anonymous callers."""
    token, _ = _extract_token_and_method(request)
    if not token:
        return None
    try:
        claims = decode_access_token(container.settings, token)
        return container.auth.validate_session_and_user(
            user_id=claims.user_id,
            session_id=claims.session_id,
        )
    except Exception:
        return None


OptionalPrincipalDep = Annotated[AuthenticatedPrincipal | None, Depends(get_optional_principal)]


def require_ai_provider(
    request: Request,
    principal: CurrentPrincipalDep,
    container: ContainerDep,
) -> LLMProvider | None:
    """Ensure caller has a valid session BYOK key, header BYOK key, or configured server LLM."""
    return container.ensure_ai_access(
        user_id=principal.user_id,
        session_id=principal.session_id,
        header_provider=request.headers.get("X-AI-Provider"),
        header_api_key=request.headers.get("X-AI-API-Key"),
        header_model=request.headers.get("X-AI-Model"),
        header_endpoint=request.headers.get("X-AI-Endpoint"),
    )


AiProviderDep = Annotated[LLMProvider | None, Depends(require_ai_provider)]


def require_permission(permission: str) -> Callable[..., AuthenticatedPrincipal]:
    """Enforce RBAC permission independently of route presence."""

    def _checker(principal: CurrentPrincipalDep) -> AuthenticatedPrincipal:
        if not principal.has_permission(permission):
            raise PermissionError(f"Missing required permission `{permission}`.")
        return principal

    return _checker


def enforce_rate_limit(
    *,
    bucket: str,
    limit_attr: str = "rate_limit_general_per_minute",
) -> Callable[..., None]:
    """Dependency enforcing per-subject sliding window rate limits with HTTP 429 headers."""

    def _limiter(request: Request, container: ContainerDep) -> None:
        token, _ = _extract_token_and_method(request)
        subject = request.client.host if request.client else "unknown"
        if token:
            try:
                subject = decode_access_token(container.settings, token).user_id
            except Exception:
                pass
        limit = int(getattr(container.settings, limit_attr))
        allowed, _, retry_after = container.rate_limiter.check(
            bucket=bucket,
            subject=subject,
            limit=limit,
            window_seconds=60.0,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for `{bucket}`; retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    return _limiter


SystemReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("system:read"))]
DiscoveryReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("discovery:read"))]
AnalyticsReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("analytics:read"))]
MlReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("ml:read"))]
MlPredictDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("ml:predict"))]
KnowledgeReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("knowledge:read"))]
EvidenceReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("evidence:read"))]
DashboardReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("dashboard:read"))]
AgentsReadDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("agents:read"))]
WorkflowCreateDep = Annotated[
    AuthenticatedPrincipal, Depends(require_permission("workflows:create"))
]
WorkflowCancelDep = Annotated[
    AuthenticatedPrincipal, Depends(require_permission("workflows:cancel"))
]
WorkflowReviewDep = Annotated[
    AuthenticatedPrincipal, Depends(require_permission("workflows:review"))
]
ConversationManageDep = Annotated[
    AuthenticatedPrincipal, Depends(require_permission("conversations:manage"))
]
ReportCreateDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("reports:create"))]
ReportExportDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("reports:export"))]
AdminUsersDep = Annotated[AuthenticatedPrincipal, Depends(require_permission("admin:users"))]

AuthRateLimitDep = Annotated[
    None, Depends(enforce_rate_limit(bucket="auth", limit_attr="rate_limit_auth_per_minute"))
]
SearchRateLimitDep = Annotated[
    None, Depends(enforce_rate_limit(bucket="search", limit_attr="rate_limit_general_per_minute"))
]
HeavyRateLimitDep = Annotated[
    None,
    Depends(enforce_rate_limit(bucket="heavy_analytics", limit_attr="rate_limit_heavy_per_minute")),
]
KnowledgeRateLimitDep = Annotated[
    None,
    Depends(enforce_rate_limit(bucket="knowledge", limit_attr="rate_limit_general_per_minute")),
]
MlPredictRateLimitDep = Annotated[
    None, Depends(enforce_rate_limit(bucket="ml_predict", limit_attr="rate_limit_heavy_per_minute"))
]
WorkflowRateLimitDep = Annotated[
    None,
    Depends(enforce_rate_limit(bucket="workflow_create", limit_attr="rate_limit_heavy_per_minute")),
]
