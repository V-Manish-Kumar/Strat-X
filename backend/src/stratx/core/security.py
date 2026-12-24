"""Phase 9 cryptographic helpers, Argon2id hashing, JWT, CSRF, sanitization & rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import VerifyMismatchError

from stratx.core.config import Settings
from stratx.core.exceptions import AuthenticationError, DataValidationError

_JWT_ALGORITHMS = ("HS256",)
_PASSWORD_HASHER = PasswordHasher(type=Type.ID, time_cost=2, memory_cost=65536, parallelism=2)
_DUMMY_ARGON2_HASH = _PASSWORD_HASHER.hash("stratx_timing_equalization_placeholder_key")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if len(password) < 8 or len(password) > 256:
        raise DataValidationError("Password must be between 8 and 256 characters.")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, plaintext: str) -> bool:
    """Verify a plaintext password against its stored Argon2id digest."""
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, plaintext))
    except VerifyMismatchError:
        return False
    except Exception:
        return False


def verify_dummy_password(plaintext: str) -> None:
    """Run constant-cost Argon2id verification when a username is absent to resist timing leaks."""
    verify_password(_DUMMY_ARGON2_HASH, plaintext)


def hash_opaque_token(token: str, *, secret: str) -> str:
    """Derive a keyed HMAC-SHA256 digest for opaque refresh tokens stored at rest."""
    return hmac.new(secret.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class AccessTokenClaims:
    """Validated JWT claims extracted from an authenticated request."""

    user_id: str
    username: str
    roles: tuple[str, ...]
    session_id: str
    token_id: str
    expires_at: datetime


def create_access_token(
    settings: Settings,
    *,
    user_id: str,
    username: str,
    roles: tuple[str, ...],
    session_id: str,
    expires_minutes: int | None = None,
) -> tuple[str, str, datetime]:
    """Sign a bounded HS256 JWT access token with strict iss/aud/exp/jti claims."""
    now = datetime.now(UTC)
    exp_mins = (
        expires_minutes if expires_minutes is not None else settings.auth_access_token_minutes
    )
    exp = now + timedelta(minutes=exp_mins)
    jti = f"tok_{uuid.uuid4().hex}"
    payload: dict[str, Any] = {
        "sub": user_id,
        "username": username,
        "roles": list(roles),
        "sid": session_id,
        "jti": jti,
        "typ": "access",
        "iss": settings.auth_issuer,
        "aud": settings.auth_audience,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    encoded = jwt.encode(payload, settings.effective_auth_secret(), algorithm="HS256")
    return encoded, jti, exp


def decode_access_token(settings: Settings, token: str) -> AccessTokenClaims:
    """Decode and strictly verify issuer, audience, algorithm, signature & expiration."""
    try:
        payload = jwt.decode(
            token,
            settings.effective_auth_secret(),
            algorithms=list(_JWT_ALGORITHMS),
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            options={"require": ["sub", "exp", "iat", "iss", "aud", "jti", "sid"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Authentication token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Invalid authentication token.") from exc

    if payload.get("typ") != "access":
        raise AuthenticationError("Unexpected token type.")
    roles_raw = payload.get("roles") or []
    return AccessTokenClaims(
        user_id=str(payload["sub"]),
        username=str(payload.get("username") or payload["sub"]),
        roles=tuple(str(r) for r in roles_raw),
        session_id=str(payload["sid"]),
        token_id=str(payload["jti"]),
        expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
    )


def generate_csrf_token() -> str:
    """Return a URL-safe random token for CSRF double-submit verification."""
    return secrets.token_urlsafe(24)


def verify_csrf_double_submit(cookie_csrf: str | None, header_csrf: str | None) -> bool:
    """Constant-time double-submit check for state-changing cookie-authenticated routes."""
    if not cookie_csrf or not header_csrf:
        return False
    return hmac.compare_digest(cookie_csrf, header_csrf)


def sanitize_export_filename(raw_name: str, *, ext: str) -> str:
    """Prevent path traversal and unsafe characters in Content-Disposition export filenames."""
    base = raw_name.strip().replace("..", "_")
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._-")
    if not cleaned:
        cleaned = "stratx_report"
    cleaned = cleaned[:64]
    safe_ext = ext.lower().lstrip(".")
    return f"{cleaned}.{safe_ext}"


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, tab, CR) in CSV cells."""
    text = "" if value is None else str(value)
    stripped = text.lstrip(" ")
    if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
        return f"'{text}"
    return text


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-process sliding-window rate limiter keyed by bucket + subject."""

    def __init__(self, *, max_tracked_keys: int = 8192) -> None:
        self._lock = threading.Lock()
        self._windows: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._max_tracked_keys = max(64, max_tracked_keys)
        self.blocked_events_total = 0

    def _prune_expired(self, cutoff: float) -> None:
        stale = [k for k, q in self._windows.items() if not q or q[-1] <= cutoff]
        for k in stale:
            self._windows.pop(k, None)
        while len(self._windows) > self._max_tracked_keys:
            oldest_key = next(iter(self._windows))
            self._windows.pop(oldest_key, None)

    def check(
        self,
        *,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: float = 60.0,
    ) -> tuple[bool, int, int]:
        """Record request if within budget; returns `(allowed, remaining, retry_after_s)`."""
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (bucket, subject)
        with self._lock:
            if key not in self._windows and len(self._windows) >= self._max_tracked_keys:
                self._prune_expired(cutoff)
                while len(self._windows) >= self._max_tracked_keys:
                    oldest_key = next(iter(self._windows))
                    self._windows.pop(oldest_key, None)
            q = self._windows[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                self.blocked_events_total += 1
                retry_after = max(1, int(window_seconds - (now - q[0])) + 1)
                return False, 0, retry_after
            q.append(now)
            return True, max(0, limit - len(q)), 0
