"""Shared, domain-oriented exception hierarchy for STRAT-X."""


class StratXError(Exception):
    """Base class for expected STRAT-X application errors."""


class ConfigurationError(StratXError):
    """Application settings are missing or invalid."""


class DataValidationError(StratXError):
    """Input data failed validation."""


class ExternalServiceError(StratXError):
    """An invoked external service returned an unusable result."""


class AuthenticationError(ExternalServiceError):
    """An invoked external service rejected authentication."""


class RateLimitError(ExternalServiceError):
    """An invoked external service reported a rate limit."""


class DataIngestionError(StratXError):
    """A data ingestion operation failed."""


class StorageError(StratXError):
    """A data storage operation failed."""


class ModelExecutionError(StratXError):
    """A model execution operation failed."""
