"""GRID-specific failures translated into safe application exceptions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stratx.core.exceptions import AuthenticationError, ExternalServiceError, RateLimitError


class GridAPIError(ExternalServiceError):
    """A GRID API returned an unsuccessful or unusable response."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GridAuthenticationError(AuthenticationError, GridAPIError):
    """GRID rejected the configured credentials or denied the requested API."""


class GridRateLimitError(RateLimitError, GridAPIError):
    """GRID rate-limited a request after the configured retries were exhausted."""


class GridGraphQLError(GridAPIError):
    """A GraphQL operation returned errors, optionally alongside partial data."""

    def __init__(
        self,
        messages: list[str],
        *,
        partial_data: Mapping[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        safe_messages = [message[:500] for message in messages]
        super().__init__("GRID GraphQL operation returned errors: " + "; ".join(safe_messages))
        self.messages = tuple(safe_messages)
        self.partial_data = partial_data
        self.request_id = request_id


class GridTransportError(GridAPIError):
    """A GRID request could not be completed safely."""


class GridResponseError(GridAPIError):
    """A GRID response did not match the documented response envelope."""
