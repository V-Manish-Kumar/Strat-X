"""Task 8, 9, 10 & 43: SQLAlchemy persistence, Argon2id auth, rotating refresh & RBAC."""

from __future__ import annotations

import json
import secrets
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

import stratx.auth.orm  # noqa: F401
import stratx.jobs.orm  # noqa: F401
from stratx.auth.orm import (
    AuditEventORM,
    AuthenticationSessionORM,
    RefreshTokenORM,
    RoleORM,
    UserORM,
    UserRoleORM,
)
from stratx.core.config import Settings
from stratx.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    DataValidationError,
    StorageError,
)
from stratx.core.security import (
    create_access_token,
    hash_opaque_token,
    hash_password,
    verify_dummy_password,
    verify_password,
)
from stratx.database.models import Base
from stratx.database.session import check_database_status, create_db_engine

ROLE_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "viewer": (
        "system:read",
        "discovery:read",
        "analytics:read",
        "ml:read",
        "knowledge:read",
        "evidence:read",
        "dashboard:read",
        "agents:read",
    ),
    "analyst": (
        "system:read",
        "discovery:read",
        "analytics:read",
        "ml:read",
        "knowledge:read",
        "evidence:read",
        "dashboard:read",
        "agents:read",
        "ml:predict",
        "scouting:run",
        "workflows:create",
        "workflows:cancel",
        "conversations:manage",
        "reports:create",
        "reports:export",
    ),
    "coach": (
        "system:read",
        "discovery:read",
        "analytics:read",
        "ml:read",
        "knowledge:read",
        "evidence:read",
        "dashboard:read",
        "agents:read",
        "ml:predict",
        "scouting:run",
        "workflows:create",
        "workflows:cancel",
        "workflows:review",
        "conversations:manage",
        "reports:create",
        "reports:export",
    ),
    "admin": (
        "system:read",
        "discovery:read",
        "analytics:read",
        "ml:read",
        "knowledge:read",
        "evidence:read",
        "dashboard:read",
        "agents:read",
        "ml:predict",
        "scouting:run",
        "workflows:create",
        "workflows:cancel",
        "workflows:review",
        "conversations:manage",
        "reports:create",
        "reports:export",
        "admin:users",
        "admin:config",
        "jobs:admin",
    ),
}

_ROLE_DESCRIPTIONS: dict[str, str] = {
    "viewer": "Read-only historical analytics, discovery & evidence inspection.",
    "analyst": "Scouting workflows, ML predictions, conversations & report exports.",
    "coach": "Full scouting workflows plus human review approvals & cancellations.",
    "admin": "Administrative account provisioning, job oversight & diagnostics.",
}


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Resolved request identity used for RBAC and object ownership enforcement."""

    user_id: str
    username: str
    display_name: str
    roles: tuple[str, ...]
    permissions: frozenset[str]
    session_id: str | None = None
    is_demo: bool = False

    def has_permission(self, perm: str) -> bool:
        return perm in self.permissions


class BackendDatabase:
    """Thread-safe SQLAlchemy engine & session provider for Phase 9 backend tables."""

    def __init__(self, *, engine: Engine, dialect: str, is_fallback_sqlite: bool) -> None:
        self.engine = engine
        self.dialect = dialect
        self.is_fallback_sqlite = is_fallback_sqlite
        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )
        self._seed_lock = threading.Lock()
        self._seeded = False

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session with safe commit/rollback/close."""
        db = self.session_factory()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def ensure_roles_seeded(self) -> None:
        """Idempotently seed canonical RBAC roles."""
        if self._seeded:
            return
        with self._seed_lock:
            if self._seeded:
                return
            with self.session() as db:
                for rid, perms in ROLE_PERMISSIONS.items():
                    row = db.get(RoleORM, rid)
                    if row is None:
                        db.add(
                            RoleORM(
                                role_id=rid,
                                description=_ROLE_DESCRIPTIONS[rid],
                                permissions_json=json.dumps(list(perms)),
                            )
                        )
            self._seeded = True

    def dispose(self) -> None:
        self.engine.dispose()


def build_backend_database(settings: Settings) -> BackendDatabase:
    """Resolve configured PostgreSQL engine or local SQLite WAL dev/test fallback."""
    if settings.database_url is not None:
        status = check_database_status(settings)
        if status.connected:
            engine = create_db_engine(settings)
            db = BackendDatabase(
                engine=engine, dialect=status.dialect or "postgresql", is_fallback_sqlite=False
            )
            try:
                db.ensure_roles_seeded()
            except Exception as exc:
                # Readiness still surfaces revision cleanly when schema is not yet migrated.
                if settings.environment == "production":
                    raise StorageError("Database schema is not migrated.") from exc
            return db
        if settings.environment == "production":
            raise StorageError("Production database connection failed.")

    # Local dev / offline unit-test SQLite WAL store (never claimed as PostgreSQL behavior)
    base_dir: Path
    if settings.backend_storage_dir is not None:
        base_dir = settings.resolve_path(settings.backend_storage_dir)
    else:
        base_dir = settings.resolve_path(settings.data_dir) / "processed" / "backend"
    base_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = base_dir / "stratx_backend.sqlite3"
    engine = create_engine(
        f"sqlite+pysqlite:///{sqlite_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30.0},
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn: Any, _: Any) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(engine)
    db = BackendDatabase(engine=engine, dialect="sqlite", is_fallback_sqlite=True)
    db.ensure_roles_seeded()
    return db


def permissions_for_roles(roles: tuple[str, ...]) -> frozenset[str]:
    perms: set[str] = set()
    for role in roles:
        perms.update(ROLE_PERMISSIONS.get(role, ()))
    return frozenset(perms)


class AuthService:
    """Local Argon2id authentication, rotating refresh tokens & RBAC service."""

    def __init__(self, settings: Settings, db: BackendDatabase) -> None:
        self.settings = settings
        self.db = db

    def register_user(
        self,
        *,
        username: str,
        password: str,
        email: str | None = None,
        display_name: str | None = None,
        roles: tuple[str, ...] = ("analyst",),
        allow_privileged_roles: bool = False,
    ) -> dict[str, Any]:
        """Create a new local account; public registration stays non-admin cleanly."""
        self.db.ensure_roles_seeded()
        clean_user = username.strip()
        if len(clean_user) < 3 or len(clean_user) > 64:
            raise DataValidationError("Username must be between 3 and 64 characters.")
        assigned_roles = tuple(r.lower() for r in roles) or ("analyst",)
        for r in assigned_roles:
            if r not in ROLE_PERMISSIONS:
                raise DataValidationError(f"Unknown role `{r}`.")
            if r == "admin" and not allow_privileged_roles:
                raise DataValidationError("Self-registration cannot assign `admin` role.")

        pw_hash = hash_password(password)
        now = datetime.now(UTC)
        uid = f"usr_{uuid.uuid4().hex[:12]}"
        clean_email = email.strip().lower() if email and email.strip() else None

        with self.db.session() as db:
            if (
                db.execute(select(UserORM).where(UserORM.username == clean_user)).first()
                is not None
            ):
                raise DataValidationError(f"Username `{clean_user}` is already registered.")
            if clean_email is not None:
                if (
                    db.execute(select(UserORM).where(UserORM.email == clean_email)).first()
                    is not None
                ):
                    raise DataValidationError("Email address is already registered.")
            user = UserORM(
                user_id=uid,
                username=clean_user,
                email=clean_email,
                password_hash=pw_hash,
                display_name=(display_name or clean_user).strip()[:128],
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            db.add(user)
            db.flush()
            for r in assigned_roles:
                db.add(UserRoleORM(user_id=uid, role_id=r, assigned_at=now))

        return {
            "user_id": uid,
            "username": clean_user,
            "email": clean_email,
            "display_name": (display_name or clean_user).strip()[:128],
            "roles": list(assigned_roles),
            "permissions": sorted(permissions_for_roles(assigned_roles)),
            "is_active": True,
        }

    def authenticate_user(self, *, username: str, password: str) -> tuple[UserORM, tuple[str, ...]]:
        """Validate username & password with Argon2id, rejecting disabled accounts."""
        with self.db.session() as db:
            user = db.execute(
                select(UserORM).where(UserORM.username == username.strip())
            ).scalar_one_or_none()
            if user is None:
                verify_dummy_password(password)
                raise AuthenticationError("Invalid username or password.")
            if not verify_password(user.password_hash, password):
                raise AuthenticationError("Invalid username or password.")
            if not user.is_active:
                raise AuthenticationError("Account is disabled.")
            roles = tuple(
                db.execute(select(UserRoleORM.role_id).where(UserRoleORM.user_id == user.user_id))
                .scalars()
                .all()
            )
            if not roles:
                roles = ("viewer",)
        return user, roles

    def issue_login_tokens(
        self,
        *,
        username: str,
        password: str,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Authenticate and mint short-lived JWT access token + rotating refresh token."""
        user, roles = self.authenticate_user(username=username, password=password)
        now = datetime.now(UTC)
        sess_id = f"auth_{uuid.uuid4().hex[:14]}"
        ref_exp = now + timedelta(days=self.settings.auth_refresh_token_days)
        raw_refresh = f"rft_{secrets.token_urlsafe(40)}"
        ref_id = f"rtok_{uuid.uuid4().hex[:12]}"
        ref_hash = hash_opaque_token(raw_refresh, secret=self.settings.effective_auth_secret())

        with self.db.session() as db:
            db.add(
                AuthenticationSessionORM(
                    session_id=sess_id,
                    user_id=user.user_id,
                    is_revoked=False,
                    user_agent=(user_agent or "")[:250] or None,
                    ip_address=(ip_address or "")[:64] or None,
                    created_at=now,
                    expires_at=ref_exp,
                )
            )
            db.flush()
            db.add(
                RefreshTokenORM(
                    token_id=ref_id,
                    session_id=sess_id,
                    user_id=user.user_id,
                    token_hash=ref_hash,
                    parent_token_id=None,
                    revoked=False,
                    expires_at=ref_exp,
                    created_at=now,
                )
            )

        access_tok, _, access_exp = create_access_token(
            self.settings,
            user_id=user.user_id,
            username=user.username,
            roles=roles,
            session_id=sess_id,
        )
        return {
            "access_token": access_tok,
            "refresh_token": raw_refresh,
            "token_type": "bearer",
            "expires_at": access_exp.isoformat(),
            "session_id": sess_id,
            "user": {
                "user_id": user.user_id,
                "username": user.username,
                "display_name": user.display_name,
                "roles": list(roles),
                "permissions": sorted(permissions_for_roles(roles)),
                "is_active": user.is_active,
            },
        }

    def rotate_refresh_token(self, raw_refresh_token: str) -> dict[str, Any]:
        """Rotate refresh token atomically and revoke entire session on token reuse."""
        if not raw_refresh_token.strip():
            raise AuthenticationError("Refresh token is missing.")
        now = datetime.now(UTC)
        tok_hash = hash_opaque_token(
            raw_refresh_token.strip(), secret=self.settings.effective_auth_secret()
        )
        reuse_detected = False
        expired_or_invalid: str | None = None
        with self.db.session() as db:
            row = db.execute(
                select(RefreshTokenORM).where(RefreshTokenORM.token_hash == tok_hash)
            ).scalar_one_or_none()
            if row is None:
                raise AuthenticationError("Invalid refresh token.")
            sess = db.get(AuthenticationSessionORM, row.session_id)
            if sess is None or sess.is_revoked or sess.expires_at.replace(tzinfo=UTC) <= now:
                raise AuthenticationError("Authentication session has expired or been revoked.")
            if row.revoked or row.used_at is not None:
                # Commit session & sibling revocation cleanly before raising AuthenticationError!
                sess.is_revoked = True
                for sib in (
                    db.execute(
                        select(RefreshTokenORM).where(RefreshTokenORM.session_id == sess.session_id)
                    )
                    .scalars()
                    .all()
                ):
                    sib.revoked = True
                reuse_detected = True
            elif row.expires_at.replace(tzinfo=UTC) <= now:
                row.revoked = True
                expired_or_invalid = "Refresh token expired."
            else:
                user = db.get(UserORM, row.user_id)
                if user is None or not user.is_active:
                    sess.is_revoked = True
                    expired_or_invalid = "Account is disabled or unavailable."
                else:
                    roles = tuple(
                        db.execute(
                            select(UserRoleORM.role_id).where(UserRoleORM.user_id == user.user_id)
                        )
                        .scalars()
                        .all()
                    ) or ("viewer",)
                    row.used_at = now
                    row.revoked = True
                    new_raw = f"rft_{secrets.token_urlsafe(40)}"
                    new_id = f"rtok_{uuid.uuid4().hex[:12]}"
                    new_exp = now + timedelta(days=self.settings.auth_refresh_token_days)
                    db.add(
                        RefreshTokenORM(
                            token_id=new_id,
                            session_id=sess.session_id,
                            user_id=user.user_id,
                            token_hash=hash_opaque_token(
                                new_raw, secret=self.settings.effective_auth_secret()
                            ),
                            parent_token_id=row.token_id,
                            revoked=False,
                            expires_at=new_exp,
                            created_at=now,
                        )
                    )
                    session_id_out = row.session_id
                    user_id_out = user.user_id
                    username_out = user.username
                    display_out = user.display_name
                    active_out = user.is_active
        if reuse_detected:
            raise AuthenticationError("Refresh token reuse detected; session revoked.")
        if expired_or_invalid is not None:
            raise AuthenticationError(expired_or_invalid)

        access_tok, _, access_exp = create_access_token(
            self.settings,
            user_id=user_id_out,
            username=username_out,
            roles=roles,
            session_id=session_id_out,
        )
        return {
            "access_token": access_tok,
            "refresh_token": new_raw,
            "token_type": "bearer",
            "expires_at": access_exp.isoformat(),
            "session_id": session_id_out,
            "user": {
                "user_id": user_id_out,
                "username": username_out,
                "display_name": display_out,
                "roles": list(roles),
                "permissions": sorted(permissions_for_roles(roles)),
                "is_active": active_out,
            },
        }

    def logout_session(self, session_id: str) -> bool:
        """Revoke an active session and its refresh tokens immediately."""
        with self.db.session() as db:
            sess = db.get(AuthenticationSessionORM, session_id)
            if sess is None:
                return False
            sess.is_revoked = True
            for tok in (
                db.execute(select(RefreshTokenORM).where(RefreshTokenORM.session_id == session_id))
                .scalars()
                .all()
            ):
                tok.revoked = True
        return True

    def validate_session_and_user(
        self, *, user_id: str, session_id: str | None
    ) -> AuthenticatedPrincipal:
        """Verify live account activation + session revocation state on each request."""
        now = datetime.now(UTC)
        with self.db.session() as db:
            user = db.get(UserORM, user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("Account is disabled or unavailable.")
            if session_id is not None:
                sess = db.get(AuthenticationSessionORM, session_id)
                if sess is None or sess.is_revoked or sess.expires_at.replace(tzinfo=UTC) <= now:
                    raise AuthenticationError("Session has been logged out or revoked.")
            roles = tuple(
                db.execute(select(UserRoleORM.role_id).where(UserRoleORM.user_id == user_id))
                .scalars()
                .all()
            ) or ("viewer",)
        return AuthenticatedPrincipal(
            user_id=user.user_id,
            username=user.username,
            display_name=user.display_name,
            roles=roles,
            permissions=permissions_for_roles(roles),
            session_id=session_id,
        )

    def set_user_active(self, user_id: str, *, is_active: bool) -> dict[str, Any]:
        """Enable or disable a user account, revoking sessions cleanly when disabled."""
        with self.db.session() as db:
            user = db.get(UserORM, user_id)
            if user is None:
                raise ConfigurationError(f"User `{user_id}` not found.")
            user.is_active = is_active
            user.updated_at = datetime.now(UTC)
            if not is_active:
                for sess in (
                    db.execute(
                        select(AuthenticationSessionORM).where(
                            AuthenticationSessionORM.user_id == user_id
                        )
                    )
                    .scalars()
                    .all()
                ):
                    sess.is_revoked = True
                for tok in (
                    db.execute(select(RefreshTokenORM).where(RefreshTokenORM.user_id == user_id))
                    .scalars()
                    .all()
                ):
                    tok.revoked = True
            return {"user_id": user.user_id, "username": user.username, "is_active": user.is_active}

    def record_audit_event(
        self,
        *,
        request_id: str,
        actor_user_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str | None,
        status_code: int,
        detail: str | None = None,
    ) -> None:
        with self.db.session() as db:
            db.add(
                AuditEventORM(
                    audit_id=f"aud_{uuid.uuid4().hex[:14]}",
                    request_id=request_id,
                    actor_user_id=actor_user_id,
                    action=action,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    status_code=status_code,
                    detail=detail,
                    created_at=datetime.now(UTC),
                )
            )
