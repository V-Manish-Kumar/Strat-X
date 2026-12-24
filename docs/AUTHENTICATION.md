# STRAT-X Authentication Architecture (Phase 9)

## Design Summary

STRAT-X implements local account authentication using **Argon2id** password hashing, short-lived **HS256 JWT** access tokens, **HMAC-SHA256 keyed opaque refresh tokens** with atomic rotation and reuse-triggered session revocation, **`HttpOnly` browser cookies** paired with **double-submit CSRF** protection, and **Bearer header** support for API clients/tests.

## Cryptographic & Token Controls (`stratx.core.security`, `stratx.auth.service`)

| Control | Implementation | Parameters / Policy |
| --- | --- | --- |
| Password hashing | `argon2-cffi` (`Type.ID`) | `time_cost=2`, `memory_cost=65536` (`64 MiB`), `parallelism=2`; passwords `8–256` chars |
| Access JWT | `pyjwt` (`HS256` pinned allowlist) | Claims required: `sub`, `username`, `roles`, `sid`, `jti`, `typ="access"`, `iss`, `aud`, `iat`, `exp` (default `15 min`) |
| Refresh token | `secrets.token_urlsafe(32)` opaque string | Only keyed `HMAC-SHA256` digest stored in `refresh_tokens.token_hash`; TTL default `7 days` |
| Token rotation | Single-use atomic rotation (`rotate_refresh_token`) | Issuing child token marks parent `revoked_at` + `replaced_by_token_id` |
| Reuse detection | Replay of already-revoked refresh token | Immediately revokes the entire `authentication_sessions` family (`is_revoked=True`) and rejects (`401`) |
| Browser cookies | `stratx_access_token` (`HttpOnly`), `stratx_refresh_token` (`HttpOnly`, `path=/api/v1/auth`), `stratx_csrf_token` (`HttpOnly=False`) | `SameSite=Lax`, `Secure=auth_cookie_secure`, `/api/v1/auth*` responses include `Cache-Control: no-store` |
| CSRF mitigation | Double-submit cookie check (`verify_csrf_double_submit`) | Required (`X-CSRF-Token` matching `stratx_csrf_token`) on all non-safe (`POST`/`PATCH`/`DELETE`) cookie-authenticated calls |

## Production Safety Guards

When `STRATX_ENVIRONMENT=production`:
- `auth_secret_key` must be configured and at least `32` characters long without placeholder strings (`CHANGE_ME`).
- `auth_demo_mode=True`, `debug=True`, and wildcard CORS `api_allowed_origins=*` cause fail-fast startup rejection (`ConfigurationError`).

## Local Development Demo Mode (`auth_demo_mode`)

- Disabled by default (`auth_demo_mode=False`).
- When explicitly enabled in local development (`environment != "production"`), unauthenticated `GET`/`HEAD`/`OPTIONS` requests resolve to a restricted read-only `demo_viewer` principal carrying `viewer` permissions (`is_demo=True`). Mutating requests (`POST`/`PATCH`/`DELETE`) and administrative operations still require full login credentials.
- No unrestricted administrative demo account exists.

## Trade-offs

- **Symmetric HS256 vs asymmetric RS256:** HS256 fits a single modular-monolith backend cleanly without external JWKS key distribution; rotating to RS256/EdDSA later requires changing only `create_access_token` / `decode_access_token`.
- **Database-backed session checks:** Every authenticated API call validates `user.is_active` and `session.is_revoked` so logout, refresh-reuse detection, and user deactivation take effect immediately (`~1–4 ms` overhead) rather than waiting up to `15 min` for JWT expiry.
