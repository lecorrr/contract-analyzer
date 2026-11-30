import base64
import binascii
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# arq cancels a contract job at this limit without letting it record a failure, so a job's
# own deadline must end first, leaving time to write the failure.
JOB_TIMEOUT_S = 900


class ChatProvider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class EmbeddingProvider(StrEnum):
    OPENAI = "openai"
    GEMINI = "gemini"


class _EnvSettings(BaseSettings):
    # Empty variables count as unset, so compose can pass optional values through as ${NAME:-}.
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore", frozen=True
    )


class DatabaseSettings(_EnvSettings):
    """The part of the configuration that migrations and the admin CLI need."""

    database_url: str = "postgresql+asyncpg://ca_app:ca_app@localhost:5432/contract_analyzer"
    database_pool_size: int = Field(10, ge=1, le=100)
    # The schema owner; the application role (DATABASE_URL) cannot change the schema.
    migrations_database_url: str | None = None

    @property
    def migrations_url(self) -> str:
        return self.migrations_database_url or self.database_url


class ProviderSettings(_EnvSettings):
    """Model and embedding providers and how they are called; enough for the evaluation harness."""

    llm_provider: ChatProvider = ChatProvider.OPENAI
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-5.4-mini"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    llm_timeout_s: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=10)
    extraction_max_input_tokens: int = Field(24_000, ge=2_000)
    extraction_max_output_tokens: int = Field(4_000, ge=500)
    assistant_max_steps: int = Field(4, ge=1, le=10)
    assistant_max_output_tokens: int = Field(1_500, ge=200)

    embedding_provider: EmbeddingProvider = EmbeddingProvider.OPENAI
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(768, ge=64, le=4096)

    @model_validator(mode="after")
    def _check_provider_keys(self) -> Self:
        if self.llm_provider not in self.chat_providers:
            raise ValueError(
                f"LLM_PROVIDER={self.llm_provider} needs {self.llm_provider.upper()}_API_KEY"
            )
        embedding_key = {
            EmbeddingProvider.OPENAI: self.openai_api_key,
            EmbeddingProvider.GEMINI: self.gemini_api_key,
        }[self.embedding_provider]
        if embedding_key is None:
            raise ValueError(
                f"EMBEDDING_PROVIDER={self.embedding_provider} needs "
                f"{self.embedding_provider.upper()}_API_KEY"
            )
        return self

    @property
    def chat_providers(self) -> list[ChatProvider]:
        """Providers that have an API key, so extractions can be re-run with any of them."""
        keys = {
            ChatProvider.OPENAI: self.openai_api_key,
            ChatProvider.ANTHROPIC: self.anthropic_api_key,
            ChatProvider.GEMINI: self.gemini_api_key,
        }
        return [provider for provider, key in keys.items() if key is not None]


class Settings(DatabaseSettings, ProviderSettings):
    """Configuration from environment variables (or .env); validated once at startup."""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "contract_chunks"

    embedding_cache_ttl_s: int = Field(30 * 24 * 3600, ge=0)

    max_upload_mb: int = Field(20, ge=1, le=200)

    rate_limit_per_minute: int = Field(120, ge=1)
    question_rate_limit_per_minute: int = Field(20, ge=1)

    webhook_secret_key: SecretStr
    webhook_allow_private_urls: bool = False
    webhook_timeout_s: float = Field(10.0, gt=0)
    webhook_max_attempts: int = Field(6, ge=1, le=20)

    worker_max_jobs: int = Field(4, ge=1, le=64)
    worker_metrics_port: int = Field(9101, ge=0, le=65535)
    worker_job_deadline_s: float = Field(840, gt=0, le=JOB_TIMEOUT_S - 30)

    @field_validator("webhook_secret_key")
    @classmethod
    def _check_secret_key(cls, value: SecretStr) -> SecretStr:
        try:
            key = base64.b64decode(value.get_secret_value(), validate=True)
        except binascii.Error as e:
            raise ValueError("WEBHOOK_SECRET_KEY must be base64") from e
        if len(key) != 32:
            raise ValueError("WEBHOOK_SECRET_KEY must decode to 32 bytes")
        return value

    @property
    def webhook_key_bytes(self) -> bytes:
        return base64.b64decode(self.webhook_secret_key.get_secret_value())

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
