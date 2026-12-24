"""Allow-listed GRID API key header construction."""

from __future__ import annotations

from urllib.parse import urlsplit

from pydantic import SecretStr

from stratx.ingestion.grid.errors import GridAuthenticationError

_ALLOWED_HOSTS = {"api-op.grid.gg", "api.grid.gg"}


def authentication_headers(api_key: SecretStr | None, url: str) -> dict[str, str]:
    """Build GRID authentication headers only for documented GRID hosts."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "https" or parsed.username or parsed.password or host not in _ALLOWED_HOSTS:
        raise GridAuthenticationError("Refusing to send GRID credentials to an unapproved host")
    if api_key is None or not api_key.get_secret_value().strip():
        raise GridAuthenticationError("GRID_API_KEY is required for this operation")
    return {"x-api-key": api_key.get_secret_value()}
