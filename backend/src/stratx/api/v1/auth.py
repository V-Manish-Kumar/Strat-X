"""Tasks 9 & 10: Argon2id authentication, HttpOnly cookies, rotating refresh & RBAC."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from stratx.api.dependencies import (
    ACCESS_COOKIE_NAME,
    CSRF_COOKIE_NAME,
    REFRESH_COOKIE_NAME,
    AdminUsersDep,
    AuthRateLimitDep,
    ContainerDep,
    CurrentPrincipalDep,
)
from stratx.api.schemas_v1 import (
    AdminUserCreateRequest,
    AiKeyConfigRequest,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
)
from stratx.core.exceptions import AuthenticationError, DataValidationError
from stratx.core.security import generate_csrf_token, verify_csrf_double_submit
from stratx.knowledge.generation.provider import resolve_optional_llm_provider
from stratx.services.platform import BackendContainer

router = APIRouter(prefix="/auth", tags=["authentication"])


def _set_auth_cookies(
    response: Response,
    container: BackendContainer,
    *,
    access_token: str,
    refresh_token: str,
) -> str:
    samesite = container.settings.auth_cookie_samesite.lower()
    secure = container.settings.auth_cookie_secure or samesite == "none"
    csrf_tok = generate_csrf_token()
    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        httponly=True,
        samesite=samesite,  # type: ignore[arg-type]
        secure=secure,
        max_age=container.settings.auth_access_token_minutes * 60,
        path="/",
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        samesite=samesite,  # type: ignore[arg-type]
        secure=secure,
        max_age=container.settings.auth_refresh_token_days * 86400,
        path="/api/v1/auth",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_tok,
        httponly=False,
        samesite=samesite,  # type: ignore[arg-type]
        secure=secure,
        max_age=container.settings.auth_refresh_token_days * 86400,
        path="/",
    )
    return csrf_tok


@router.post("/register", status_code=201, summary="Register a non-privileged local account")
def register(
    body: RegisterRequest,
    request: Request,
    _: AuthRateLimitDep,
    container: ContainerDep,
) -> dict[str, Any]:
    if not container.settings.auth_registration_enabled:
        raise PermissionError("Self-service registration is disabled by server policy.")
    created = container.auth.register_user(
        username=body.username,
        password=body.password,
        email=body.email,
        display_name=body.display_name,
        roles=("analyst",),
    )
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=created["user_id"],
        action="auth.register",
        resource_type="user",
        resource_id=created["user_id"],
        status_code=201,
    )
    return created


@router.post("/login", summary="Authenticate with username/password and mint JWT + cookies")
def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    _: AuthRateLimitDep,
    container: ContainerDep,
) -> dict[str, Any]:
    ua = request.headers.get("User-Agent")
    ip = request.client.host if request.client else None
    issued = container.auth.issue_login_tokens(
        username=body.username,
        password=body.password,
        user_agent=ua,
        ip_address=ip,
    )
    csrf_tok = _set_auth_cookies(
        response,
        container,
        access_token=issued["access_token"],
        refresh_token=issued["refresh_token"],
    )
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=issued["user"]["user_id"],
        action="auth.login",
        resource_type="auth_session",
        resource_id=issued["session_id"],
        status_code=200,
    )
    return {**issued, "csrf_token": csrf_tok}


@router.post("/refresh", summary="Rotate refresh token atomically (revokes on reuse)")
def refresh(
    request: Request,
    response: Response,
    _: AuthRateLimitDep,
    container: ContainerDep,
    body: RefreshRequest | None = None,
) -> dict[str, Any]:
    explicit_ref = body.refresh_token if body and body.refresh_token else None
    cookie_ref = request.cookies.get(REFRESH_COOKIE_NAME)
    if not explicit_ref and cookie_ref:
        if not verify_csrf_double_submit(
            request.cookies.get(CSRF_COOKIE_NAME),
            request.headers.get("X-CSRF-Token"),
        ):
            raise HTTPException(
                status_code=403,
                detail="CSRF double-submit validation failed for cookie session.",
            )
    raw_ref = explicit_ref or cookie_ref
    if not raw_ref:
        raise AuthenticationError("Refresh token not supplied.")
    rotated = container.auth.rotate_refresh_token(raw_ref)
    csrf_tok = _set_auth_cookies(
        response,
        container,
        access_token=rotated["access_token"],
        refresh_token=rotated["refresh_token"],
    )
    return {**rotated, "csrf_token": csrf_tok}


@router.post("/logout", summary="Revoke session and clear authentication cookies")
def logout(
    request: Request,
    response: Response,
    principal: CurrentPrincipalDep,
    container: ContainerDep,
) -> dict[str, Any]:
    revoked = container.auth.logout_session(principal.session_id) if principal.session_id else False
    container.ai_keys.clear_session(user_id=principal.user_id, session_id=principal.session_id)
    response.delete_cookie(ACCESS_COOKIE_NAME, path="/")
    response.delete_cookie(REFRESH_COOKIE_NAME, path="/api/v1/auth")
    response.delete_cookie(CSRF_COOKIE_NAME, path="/")
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=principal.user_id,
        action="auth.logout",
        resource_type="auth_session",
        resource_id=principal.session_id,
        status_code=200,
    )
    return {"logged_out": True, "session_revoked": revoked}


@router.get("/me", summary="Retrieve authenticated user identity & permissions")
def auth_me(principal: CurrentPrincipalDep, container: ContainerDep) -> dict[str, Any]:
    server_has_llm = resolve_optional_llm_provider(container.settings) is not None
    ai_status = container.ai_keys.status_for(
        container.settings,
        user_id=principal.user_id,
        session_id=principal.session_id,
        server_has_llm=server_has_llm,
    )
    return {
        "user_id": principal.user_id,
        "username": principal.username,
        "display_name": principal.display_name,
        "roles": list(principal.roles),
        "permissions": sorted(principal.permissions),
        "session_id": principal.session_id,
        "is_demo": principal.is_demo,
        "ai_key": ai_status,
    }


@router.get("/ai-key", summary="Inspect session-scoped BYOK AI API key status")
def get_session_ai_key(
    principal: CurrentPrincipalDep,
    container: ContainerDep,
) -> dict[str, Any]:
    server_has_llm = resolve_optional_llm_provider(container.settings) is not None
    return container.ai_keys.status_for(
        container.settings,
        user_id=principal.user_id,
        session_id=principal.session_id,
        server_has_llm=server_has_llm,
    )


@router.put("/ai-key", summary="Configure session-scoped BYOK AI API key (in memory only)")
def set_session_ai_key(
    body: AiKeyConfigRequest,
    request: Request,
    principal: CurrentPrincipalDep,
    container: ContainerDep,
) -> dict[str, Any]:
    if principal.is_demo:
        raise PermissionError("Demo viewer accounts cannot store session AI keys.")
    saved = container.ai_keys.set_key(
        container.settings,
        user_id=principal.user_id,
        session_id=principal.session_id,
        provider=body.provider,
        api_key=body.api_key,
        model=body.model,
        endpoint=body.endpoint,
    )
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=principal.user_id,
        action="auth.ai_key.set",
        resource_type="ai_key",
        resource_id=str(saved["provider"]),
        status_code=200,
    )
    server_has_llm = resolve_optional_llm_provider(container.settings) is not None
    return container.ai_keys.status_for(
        container.settings,
        user_id=principal.user_id,
        session_id=principal.session_id,
        server_has_llm=server_has_llm,
    )


@router.delete("/ai-key", summary="Clear session-scoped BYOK AI API key from memory")
def delete_session_ai_key(
    request: Request,
    principal: CurrentPrincipalDep,
    container: ContainerDep,
) -> dict[str, Any]:
    cleared = container.ai_keys.clear_session(
        user_id=principal.user_id, session_id=principal.session_id
    )
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=principal.user_id,
        action="auth.ai_key.clear",
        resource_type="ai_key",
        resource_id=principal.session_id,
        status_code=200,
    )
    server_has_llm = resolve_optional_llm_provider(container.settings) is not None
    return {
        "cleared": cleared,
        **container.ai_keys.status_for(
            container.settings,
            user_id=principal.user_id,
            session_id=principal.session_id,
            server_has_llm=server_has_llm,
        ),
    }


@router.post("/admin/users", status_code=201, summary="Admin-provisioned account with RBAC roles")
def admin_create_user(
    body: AdminUserCreateRequest,
    principal: AdminUsersDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    return container.auth.register_user(
        username=body.username,
        password=body.password,
        email=body.email,
        display_name=body.display_name,
        roles=tuple(body.roles),
        allow_privileged_roles=True,
    )


@router.post("/admin/users/{user_id}/disable", summary="Disable user account and revoke sessions")
def admin_disable_user(
    user_id: str,
    principal: AdminUsersDep,
    container: ContainerDep,
) -> dict[str, Any]:
    if user_id == principal.user_id:
        raise DataValidationError("Administrator cannot disable their own active session.")
    return container.auth.set_user_active(user_id, is_active=False)
