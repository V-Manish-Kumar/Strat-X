"""Validated environment-based application settings and project paths."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    AnyHttpUrl,
    Field,
    SecretStr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from stratx.core.exceptions import ConfigurationError

_EPHEMERAL_DEV_AUTH_SECRET = secrets.token_urlsafe(48)


def _discover_project_root() -> Path:
    """Find the repository root for editable installs, falling back to the current directory."""
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file():
                return candidate
    return Path.cwd().resolve()


def _default_grid_api_endpoint() -> AnyHttpUrl:
    """Return the validated default GRID endpoint without network access."""
    return TypeAdapter(AnyHttpUrl).validate_python("https://api-op.grid.gg/central-data/graphql")


def _default_series_state_endpoint() -> AnyHttpUrl:
    """Return the documented GRID Series State endpoint without network access."""
    return TypeAdapter(AnyHttpUrl).validate_python(
        "https://api-op.grid.gg/live-data-feed/series-state/graphql"
    )


def _default_file_download_endpoint() -> AnyHttpUrl:
    """Return the documented GRID File Download API host without network access."""
    return TypeAdapter(AnyHttpUrl).validate_python("https://api.grid.gg")


class Settings(BaseSettings):
    """Application settings; secrets are stored as redacted Pydantic secret values."""

    model_config = SettingsConfigDict(
        env_prefix="STRATX_",
        env_file=str(_discover_project_root() / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        validate_by_name=True,
    )

    application_name: str = Field(default="STRAT-X", min_length=1)
    application_version: str = Field(default="0.1.0", min_length=1)
    environment: Literal["development", "testing", "production"] = "development"
    debug: bool = False
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = "INFO"
    log_json: bool = False

    project_root: Path = Field(default_factory=_discover_project_root)
    data_dir: Path = Path("data")

    grid_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_GRID_API_KEY", "GRID_API_KEY"),
    )
    grid_api_endpoint: AnyHttpUrl = Field(
        default_factory=_default_grid_api_endpoint,
        validation_alias=AliasChoices("STRATX_GRID_API_ENDPOINT", "GRID_API_ENDPOINT"),
    )
    grid_series_state_endpoint: AnyHttpUrl = Field(default_factory=_default_series_state_endpoint)
    grid_file_download_endpoint: AnyHttpUrl = Field(default_factory=_default_file_download_endpoint)
    grid_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=120)
    grid_read_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    grid_max_retry_attempts: int = Field(default=3, ge=1, le=10)
    grid_retry_backoff_seconds: float = Field(default=0.5, ge=0, le=60)
    grid_max_concurrent_requests: int = Field(default=1, ge=1, le=20)
    grid_central_requests_per_minute: int = Field(default=20, ge=1, le=600)
    grid_series_state_requests_per_minute: int = Field(default=6, ge=1, le=600)
    grid_file_requests_per_minute: int = Field(default=20, ge=1, le=600)
    grid_cache_dir: Path = Path("data/cache/grid")
    grid_raw_data_dir: Path = Path("data/raw/grid")
    grid_max_download_bytes: int = Field(default=1_073_741_824, ge=1)
    grid_max_json_validation_bytes: int = Field(default=67_108_864, ge=1)
    grid_max_extract_bytes: int = Field(default=2_147_483_648, ge=1)
    grid_max_archive_entries: int = Field(default=10_000, ge=1)
    grid_default_game_title: str = Field(default="valorant", min_length=1)
    grid_page_size: int = Field(default=10, ge=1, le=50)
    grid_default_collection_limit: int = Field(default=1, ge=1, le=100)
    grid_max_collection_limit: int = Field(default=5, ge=1, le=100)
    database_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_DATABASE_URL", "DATABASE_URL"),
    )
    llm_provider: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_LLM_PROVIDER", "LLM_PROVIDER"),
    )
    llm_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_LLM_MODEL", "LLM_MODEL"),
    )
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_LLM_API_KEY", "LLM_API_KEY"),
    )
    llm_api_endpoint: AnyHttpUrl | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_LLM_API_ENDPOINT", "LLM_API_ENDPOINT"),
    )
    llm_fallback_order: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_LLM_FALLBACK_ORDER", "LLM_FALLBACK_ORDER"),
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_OPENAI_MODEL", "OPENAI_MODEL"),
    )
    openai_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://api.openai.com/v1"),
        validation_alias=AliasChoices("STRATX_OPENAI_ENDPOINT", "OPENAI_BASE_URL"),
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_GEMINI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    gemini_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_GEMINI_MODEL", "GEMINI_MODEL"),
    )
    gemini_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://generativelanguage.googleapis.com/v1beta"),
        validation_alias=AliasChoices("STRATX_GEMINI_ENDPOINT", "GEMINI_ENDPOINT"),
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "STRATX_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY"
        ),
    )
    anthropic_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_ANTHROPIC_MODEL", "ANTHROPIC_MODEL", "CLAUDE_MODEL"),
    )
    anthropic_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://api.anthropic.com/v1"),
        validation_alias=AliasChoices("STRATX_ANTHROPIC_ENDPOINT", "ANTHROPIC_ENDPOINT"),
    )
    grok_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_GROK_API_KEY", "GROK_API_KEY", "XAI_API_KEY"),
    )
    grok_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_GROK_MODEL", "GROK_MODEL", "XAI_MODEL"),
    )
    grok_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://api.x.ai/v1"),
        validation_alias=AliasChoices("STRATX_GROK_ENDPOINT", "XAI_ENDPOINT"),
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    )
    openrouter_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_OPENROUTER_MODEL", "OPENROUTER_MODEL"),
    )
    openrouter_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://openrouter.ai/api/v1"),
        validation_alias=AliasChoices("STRATX_OPENROUTER_ENDPOINT", "OPENROUTER_ENDPOINT"),
    )
    ollama_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("STRATX_OLLAMA_ENABLED", "OLLAMA_ENABLED"),
    )
    ollama_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("http://127.0.0.1:11434"),
        validation_alias=AliasChoices("STRATX_OLLAMA_ENDPOINT", "OLLAMA_HOST"),
    )
    ollama_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_OLLAMA_MODEL", "OLLAMA_MODEL"),
    )

    # Supplementary VLR API integration (disabled by default)
    vlr_api_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("STRATX_VLR_API_ENABLED", "VLR_API_ENABLED"),
    )
    vlr_api_base_url: str = Field(
        default="http://127.0.0.1:3001",
        validation_alias=AliasChoices("STRATX_VLR_API_BASE_URL", "VLR_API_BASE_URL"),
    )
    vlr_api_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120,
        validation_alias=AliasChoices("STRATX_VLR_API_TIMEOUT_SECONDS", "VLR_API_TIMEOUT_SECONDS"),
    )
    vlr_api_cache_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("STRATX_VLR_API_CACHE_ENABLED", "VLR_API_CACHE_ENABLED"),
    )
    vlr_api_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        validation_alias=AliasChoices("STRATX_VLR_API_MAX_RETRIES", "VLR_API_MAX_RETRIES"),
    )
    vlr_assets_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("STRATX_VLR_ASSETS_ENABLED", "VLR_ASSETS_ENABLED"),
    )

    # Analytical object storage (Cloudflare R2 S3-compatible, disabled by default)
    r2_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("STRATX_R2_ENABLED", "R2_ENABLED"),
    )
    r2_endpoint_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_R2_ENDPOINT_URL", "R2_ENDPOINT_URL"),
    )
    r2_bucket: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_R2_BUCKET", "R2_BUCKET"),
    )
    r2_access_key_id: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_R2_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID"),
    )
    r2_secret_access_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_R2_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY"),
    )
    r2_region: str = Field(
        default="auto",
        validation_alias=AliasChoices("STRATX_R2_REGION", "R2_REGION"),
    )
    r2_prefix: str = Field(
        default="analytical",
        validation_alias=AliasChoices("STRATX_R2_PREFIX", "R2_PREFIX"),
    )
    r2_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120,
        validation_alias=AliasChoices("STRATX_R2_TIMEOUT_SECONDS", "R2_TIMEOUT_SECONDS"),
    )
    analytical_cache_dir: str = Field(
        default="data/cache/analytical",
        validation_alias=AliasChoices("STRATX_ANALYTICAL_CACHE_DIR", "ANALYTICAL_CACHE_DIR"),
    )
    analytical_cache_max_bytes: int = Field(
        default=512 * 1024 * 1024,
        ge=1024 * 1024,
        le=50 * 1024 * 1024 * 1024,
        validation_alias=AliasChoices(
            "STRATX_ANALYTICAL_CACHE_MAX_BYTES", "ANALYTICAL_CACHE_MAX_BYTES"
        ),
    )
    analytical_query_max_concurrency: int = Field(
        default=2,
        ge=1,
        le=32,
        validation_alias=AliasChoices(
            "STRATX_ANALYTICAL_QUERY_MAX_CONCURRENCY", "ANALYTICAL_QUERY_MAX_CONCURRENCY"
        ),
    )
    analytical_query_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
        validation_alias=AliasChoices(
            "STRATX_ANALYTICAL_QUERY_TIMEOUT_SECONDS", "ANALYTICAL_QUERY_TIMEOUT_SECONDS"
        ),
    )

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: str = "/api/v1"
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    api_docs_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("STRATX_API_DOCS_ENABLED", "API_DOCS_ENABLED"),
    )
    api_allowed_origins: tuple[str, ...] = Field(
        default=("http://localhost:5173", "http://127.0.0.1:5173"),
        validation_alias=AliasChoices("STRATX_API_ALLOWED_ORIGINS", "API_ALLOWED_ORIGINS"),
    )
    api_max_request_bytes: int = Field(default=1_048_576, ge=4096, le=33_554_432)
    api_enable_embedded_worker: bool = True
    api_enable_legacy_loopback_routes: bool = False
    api_worker_poll_interval_seconds: float = Field(default=0.2, gt=0.02, le=10.0)
    api_cache_ttl_seconds: int = Field(default=120, ge=0, le=86_400)
    api_cache_max_entries: int = Field(default=256, ge=8, le=10_000)

    database_pool_size: int = Field(default=5, ge=1, le=50)
    database_max_overflow: int = Field(default=10, ge=0, le=100)
    database_timeout_seconds: float = Field(default=10.0, ge=1.0, le=120.0)
    redis_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_REDIS_URL", "REDIS_URL"),
    )

    auth_secret_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("STRATX_AUTH_SECRET_KEY", "AUTH_SECRET_KEY"),
    )
    auth_issuer: str = Field(default="stratx-api", min_length=1)
    auth_audience: str = Field(default="stratx-web", min_length=1)
    auth_access_token_minutes: int = Field(default=30, ge=1, le=1440)
    auth_refresh_token_days: int = Field(default=7, ge=1, le=90)
    auth_registration_enabled: bool = True
    auth_cookie_secure: bool = False
    auth_cookie_samesite: Literal["lax", "strict", "none"] = Field(
        default="lax",
        validation_alias=AliasChoices(
            "STRATX_AUTH_COOKIE_SAMESITE", "AUTH_COOKIE_SAMESITE"
        ),
    )
    auth_demo_mode: bool = False
    auth_require_user_llm_key: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "STRATX_REQUIRE_USER_AI_KEY",
            "STRATX_AUTH_REQUIRE_USER_LLM_KEY",
        ),
    )

    rate_limit_general_per_minute: int = Field(default=180, ge=1, le=10_000)
    rate_limit_auth_per_minute: int = Field(default=25, ge=1, le=1000)
    rate_limit_heavy_per_minute: int = Field(default=30, ge=1, le=1000)
    rate_limit_max_concurrent_jobs_per_user: int = Field(default=3, ge=1, le=20)
    backend_storage_dir: Path | None = None

    stl_data_dir: Path = Field(
        default=Path("../stl-hackathon-2026-grid-starter"),
        validation_alias=AliasChoices("STRATX_STL_DATA_DIR", "STL_DATA_DIR"),
    )
    stl_default_collection_limit: int = Field(
        default=5,
        ge=1,
        le=200,
        validation_alias=AliasChoices(
            "STRATX_STL_DEFAULT_COLLECTION_LIMIT", "STL_DEFAULT_COLLECTION_LIMIT"
        ),
    )
    stl_max_collection_limit: int = Field(
        default=50,
        ge=1,
        le=200,
        validation_alias=AliasChoices(
            "STRATX_STL_MAX_COLLECTION_LIMIT", "STL_MAX_COLLECTION_LIMIT"
        ),
    )
    stl_enable_ability_supplements: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "STRATX_STL_ENABLE_ABILITY_SUPPLEMENTS", "STL_ENABLE_ABILITY_SUPPLEMENTS"
        ),
    )
    stl_processed_dir: Path = Path("data/processed/stl")
    stl_restricted_dir: Path = Field(
        default=Path("data/restricted/grid_stl"),
        validation_alias=AliasChoices("STRATX_STL_RESTRICTED_DIR", "STL_RESTRICTED_DIR"),
    )
    stl_processing_workers: int = Field(
        default=2,
        ge=1,
        le=8,
        validation_alias=AliasChoices("STRATX_STL_PROCESSING_WORKERS", "STL_PROCESSING_WORKERS"),
    )
    stl_processing_batch_size: int = Field(
        default=10,
        ge=1,
        le=100,
        validation_alias=AliasChoices(
            "STRATX_STL_PROCESSING_BATCH_SIZE", "STL_PROCESSING_BATCH_SIZE"
        ),
    )
    stl_analytics_memory_limit_mb: int = Field(
        default=1024,
        ge=256,
        le=16384,
        validation_alias=AliasChoices(
            "STRATX_STL_ANALYTICS_MEMORY_LIMIT_MB", "STL_ANALYTICS_MEMORY_LIMIT_MB"
        ),
    )
    stl_min_free_disk_gb: float = Field(
        default=10.0,
        ge=1.0,
        le=500.0,
        validation_alias=AliasChoices("STRATX_STL_MIN_FREE_DISK_GB", "STL_MIN_FREE_DISK_GB"),
    )
    stl_parquet_compression: Literal["zstd", "snappy", "gzip", "none"] = Field(
        default="zstd",
        validation_alias=AliasChoices("STRATX_STL_PARQUET_COMPRESSION", "STL_PARQUET_COMPRESSION"),
    )
    stl_enable_checkpoints: bool = Field(
        default=True,
        validation_alias=AliasChoices("STRATX_STL_ENABLE_CHECKPOINTS", "STL_ENABLE_CHECKPOINTS"),
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: Any) -> Any:
        """Accept common case variants while validating supported standard levels."""
        return value.upper() if isinstance(value, str) else value

    @field_validator(
        "grid_api_key",
        "database_url",
        "redis_url",
        "auth_secret_key",
        "llm_api_key",
        "openai_api_key",
        "gemini_api_key",
        "anthropic_api_key",
        "grok_api_key",
        "openrouter_api_key",
        mode="before",
    )
    @classmethod
    def normalize_empty_secrets(cls, value: Any) -> Any:
        """Treat documented blank optional secret values as absent."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("api_allowed_origins", mode="before")
    @classmethod
    def normalize_allowed_origins(cls, value: Any) -> Any:
        """Accept comma-separated CORS origins from env vars as a tuple."""
        if isinstance(value, str):
            parts = tuple(p.strip() for p in value.split(",") if p.strip())
            return parts or ("http://localhost:5173",)
        return value

    @model_validator(mode="after")
    def validate_production_guards(self) -> Settings:
        """Reject insecure defaults when environment == 'production' (Phase 9 Task 5)."""
        if self.environment == "production":
            if self.debug:
                raise ValueError("debug=True is prohibited in production mode")
            secret = self.auth_secret_key.get_secret_value() if self.auth_secret_key else ""
            if len(secret) < 32 or "CHANGE_ME" in secret.upper():
                raise ValueError(
                    "Production environment requires STRATX_AUTH_SECRET_KEY >= 32 characters"
                )
            if "*" in self.api_allowed_origins:
                raise ValueError("Wildcard CORS origins are prohibited with credentials")
            if self.auth_demo_mode:
                raise ValueError("auth_demo_mode must remain disabled in production")
            if self.api_enable_legacy_loopback_routes:
                raise ValueError("api_enable_legacy_loopback_routes is prohibited in production")
        return self

    def effective_auth_secret(self) -> str:
        """Return configured secret or an in-memory ephemeral process secret in dev/testing."""
        if self.auth_secret_key is not None and self.auth_secret_key.get_secret_value().strip():
            return self.auth_secret_key.get_secret_value()
        if self.environment == "production":
            raise ConfigurationError("Production auth_secret_key is missing.")
        return _EPHEMERAL_DEV_AUTH_SECRET

    @field_validator(
        "llm_provider",
        "llm_model",
        "llm_api_endpoint",
        "llm_fallback_order",
        "openai_model",
        "gemini_model",
        "anthropic_model",
        "grok_model",
        "openrouter_model",
        "ollama_model",
        mode="before",
    )
    @classmethod
    def normalize_empty_provider(cls, value: Any) -> Any:
        """Treat a blank optional provider or model setting as unset."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator(
        "grid_api_endpoint", "grid_series_state_endpoint", "grid_file_download_endpoint"
    )
    @classmethod
    def require_https_grid_endpoints(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        """Require TLS for all configured GRID service endpoints."""
        if value.scheme != "https":
            raise ValueError("GRID endpoints must use HTTPS")
        return value

    @field_validator("grid_max_collection_limit")
    @classmethod
    def collection_limit_covers_default(cls, value: int, info: Any) -> int:
        """Ensure the configured hard limit cannot be below the default batch size."""
        default_limit = info.data.get("grid_default_collection_limit", 1)
        if value < default_limit:
            raise ValueError("GRID maximum collection limit must be at least the default limit")
        return value

    @field_validator("stl_max_collection_limit")
    @classmethod
    def stl_limit_covers_default(cls, value: int, info: Any) -> int:
        """Ensure the STL dataset hard limit cannot be below its default batch size."""
        default_limit = info.data.get("stl_default_collection_limit", 1)
        if value < default_limit:
            raise ValueError("STL maximum collection limit must be at least the default limit")
        return value

    def resolve_path(self, path: str | Path) -> Path:
        """Resolve a configured path against the repository root on any supported OS."""
        candidate = Path(path).expanduser()
        root = self.project_root.expanduser().resolve()
        return (candidate if candidate.is_absolute() else root / candidate).resolve()

    @property
    def data_directories(self) -> dict[str, Path]:
        """Return the standard data storage locations without creating them."""
        root = self.resolve_path(self.data_dir)
        return {
            "raw": root / "raw",
            "interim": root / "interim",
            "processed": root / "processed",
            "external": root / "external",
        }

    def initialize_data_directories(self) -> dict[str, Path]:
        """Create standard data directories and return their resolved paths."""
        directories = self.data_directories
        for directory in directories.values():
            directory.mkdir(parents=True, exist_ok=True)
        return directories


def load_settings(**overrides: Any) -> Settings:
    """Load settings and raise a secret-safe project exception on invalid input."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        raise ConfigurationError(
            "Invalid STRAT-X configuration; check configured values and supported settings."
        ) from exc
