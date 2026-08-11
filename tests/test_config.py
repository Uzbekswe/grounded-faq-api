from pathlib import Path

import pytest

from grounded_faq_api.config import Settings, get_settings


def test_ollama_defaults_are_local_and_safe(tmp_path: Path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    assert settings.ai_provider == "ollama"
    assert settings.resolved_chat_model == "qwen3:1.7b"
    assert settings.resolved_embedding_model == "qwen3-embedding:0.6b"
    assert settings.similarity_threshold == 0.5
    assert settings.is_provider_configured
    assert settings.missing_configuration == []


def test_openai_requires_key_without_revealing_values(tmp_path: Path) -> None:
    settings = Settings(ai_provider="openai", database_url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    assert not settings.is_provider_configured
    assert settings.missing_configuration == ["OPENAI_API_KEY"]
    assert settings.provider_api_key == ""


def test_invalid_database_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="sqlite"):
        Settings(database_url="postgres://example")


def test_cached_settings_is_a_singleton():
    get_settings.cache_clear()
    assert get_settings() is get_settings()
