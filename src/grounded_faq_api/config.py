"""Typed configuration with provider-aware defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ai_provider: Literal["ollama", "openai"] = Field(
        default="ollama", validation_alias="AI_PROVIDER"
    )
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    chat_model: str | None = Field(default=None, validation_alias="CHAT_MODEL")
    embedding_model: str | None = Field(default=None, validation_alias="EMBEDDING_MODEL")
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434", validation_alias="OLLAMA_BASE_URL"
    )
    chroma_path: Path = Field(default=Path(".data/index"), validation_alias="CHROMA_PATH")
    database_url: str = Field(
        default="sqlite:///.data/grounded_faq.sqlite3", validation_alias="DATABASE_URL"
    )
    top_k: int = Field(default=3, ge=1, le=10, validation_alias="TOP_K")
    similarity_threshold: float = Field(
        default=0.50, ge=0, le=1, validation_alias="SIMILARITY_THRESHOLD"
    )
    session_ttl_hours: int = Field(default=24, ge=1, le=720, validation_alias="SESSION_TTL_HOURS")
    cookie_secure: bool = Field(default=False, validation_alias="COOKIE_SECURE")
    max_message_chars: int = Field(
        default=2_000, ge=1, le=20_000, validation_alias="MAX_MESSAGE_CHARS"
    )
    session_rate_limit: int = Field(default=20, ge=1, le=200, validation_alias="SESSION_RATE_LIMIT")
    provider_timeout_seconds: float = Field(
        default=30, ge=1, le=120, validation_alias="PROVIDER_TIMEOUT_SECONDS"
    )
    max_output_tokens: int = Field(
        default=800, ge=64, le=4_096, validation_alias="MAX_OUTPUT_TOKENS"
    )
    history_message_limit: int = Field(
        default=12, ge=0, le=50, validation_alias="HISTORY_MESSAGE_LIMIT"
    )
    evidence_excerpt_chars: int = Field(
        default=4_000, ge=100, le=20_000, validation_alias="EVIDENCE_EXCERPT_CHARS"
    )
    max_active_sessions: int = Field(
        default=1_000, ge=1, le=100_000, validation_alias="MAX_ACTIVE_SESSIONS"
    )
    max_messages_per_session: int = Field(
        default=100, ge=2, le=10_000, validation_alias="MAX_MESSAGES_PER_SESSION"
    )
    history_page_size: int = Field(default=50, ge=1, le=100, validation_alias="HISTORY_PAGE_SIZE")

    @field_validator("database_url")
    @classmethod
    def only_sqlite_is_supported(cls, value: str) -> str:
        if not value.startswith("sqlite:///"):
            raise ValueError("DATABASE_URL must use sqlite:///path")
        return value

    @property
    def database_path(self) -> Path:
        return Path(self.database_url.removeprefix("sqlite:///"))

    @property
    def resolved_chat_model(self) -> str:
        return self.chat_model or ("qwen3:1.7b" if self.ai_provider == "ollama" else "gpt-5.6-luna")

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or (
            "qwen3-embedding:0.6b" if self.ai_provider == "ollama" else "text-embedding-3-small"
        )

    @property
    def is_provider_configured(self) -> bool:
        return self.ai_provider == "ollama" or bool(
            self.openai_api_key and self.openai_api_key.get_secret_value()
        )

    @property
    def missing_configuration(self) -> list[str]:
        return [] if self.is_provider_configured else ["OPENAI_API_KEY"]

    @property
    def provider_api_key(self) -> str:
        if self.ai_provider == "ollama":
            return "ollama"
        return self.openai_api_key.get_secret_value() if self.openai_api_key else ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
