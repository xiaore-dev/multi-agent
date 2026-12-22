"""Tests for configuration management."""

import os
import pytest

from app.core.config import Settings, clear_settings_cache, get_settings


class TestSettings:
    """Tests for Settings class."""

    def test_settings_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test loading settings from environment variables."""
        monkeypatch.setenv("LLM_API_KEY", "test-api-key")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
        monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
        monkeypatch.setenv("LLM_TIMEOUT", "60")
        monkeypatch.setenv("LLM_MAX_RETRIES", "5")

        clear_settings_cache()
        settings = Settings()

        assert settings.api_key == "test-api-key"
        assert settings.llm_model == "gpt-4o"
        assert settings.llm_base_url == "https://api.example.com/v1"
        assert settings.llm_temperature == 0.5
        assert settings.llm_timeout == 60
        assert settings.llm_max_retries == 5

    def test_settings_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test default values for optional settings."""
        # Clear all LLM env vars to test defaults
        for key in ["LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "LLM_TEMPERATURE", "LLM_TIMEOUT", "LLM_MAX_RETRIES"]:
            monkeypatch.delenv(key, raising=False)
        
        # Create Settings directly without .env file
        settings = Settings(
            _env_file=None,
            llm_api_key="test-api-key",
            llm_model="gpt-4o",
        )

        assert settings.llm_base_url == "https://api.openai.com/v1"
        assert settings.llm_temperature == 0.7
        assert settings.llm_timeout == 30
        assert settings.llm_max_retries == 3

    def test_settings_missing_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that missing API key raises validation error."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            Settings(_env_file=None, llm_api_key="", llm_model="gpt-4o")

    def test_settings_missing_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that missing model raises validation error."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            Settings(_env_file=None, llm_api_key="test-api-key", llm_model="")

    def test_settings_empty_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that empty API key raises validation error."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            Settings(_env_file=None, llm_api_key="   ", llm_model="gpt-4o")

    def test_settings_invalid_temperature(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that invalid temperature raises validation error."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            Settings(
                _env_file=None,
                llm_api_key="test-api-key",
                llm_model="gpt-4o",
                llm_temperature=3.0,
            )

    def test_settings_base_url_trailing_slash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that trailing slash is removed from base URL."""
        settings = Settings(
            _env_file=None,
            llm_api_key="test-api-key",
            llm_model="gpt-4o",
            llm_base_url="https://api.example.com/v1/",
        )

        assert settings.llm_base_url == "https://api.example.com/v1"

    def test_api_key_is_secret_str(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that API key is stored as SecretStr."""
        settings = Settings(
            _env_file=None,
            llm_api_key="test-api-key",
            llm_model="gpt-4o",
        )

        # Should not expose the key in string representation
        assert "test-api-key" not in str(settings)


class TestGetSettings:
    """Tests for get_settings function."""

    def test_get_settings_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that get_settings returns cached instance."""
        monkeypatch.setenv("LLM_API_KEY", "test-api-key")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")

        clear_settings_cache()
        settings1 = get_settings()
        settings2 = get_settings()

        assert settings1 is settings2

    def test_clear_settings_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that clear_settings_cache creates new instance."""
        monkeypatch.setenv("LLM_API_KEY", "test-api-key")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")

        clear_settings_cache()
        settings1 = get_settings()

        clear_settings_cache()
        settings2 = get_settings()

        assert settings1 is not settings2
