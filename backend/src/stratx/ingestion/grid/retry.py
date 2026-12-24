"""Bounded exponential retry policy with jitter and Retry-After support."""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime


def retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse a standard Retry-After delay or HTTP date, returning None if invalid."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        current = now or datetime.now(UTC)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - current).total_seconds())


class RetryPolicy:
    """Compute finite exponential delays with full randomized jitter."""

    def __init__(
        self,
        max_attempts: int,
        base_delay_seconds: float,
        *,
        max_delay_seconds: float = 30.0,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        if max_attempts < 1 or base_delay_seconds < 0 or max_delay_seconds < 0:
            raise ValueError("Invalid retry policy bounds")
        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self._random = random_value

    def delay(self, failed_attempt: int, retry_after: str | None = None) -> float:
        """Use a valid provider Retry-After value or bounded exponential jitter."""
        provider_delay = retry_after_seconds(retry_after)
        if provider_delay is not None:
            return provider_delay
        ceiling = min(
            self.max_delay_seconds,
            self.base_delay_seconds * (2 ** max(0, failed_attempt - 1)),
        )
        random_fraction = min(1.0, max(0.0, float(self._random())))
        return float(ceiling * random_fraction)
