"""Tests for typed configuration parsing and credential validation."""

from __future__ import annotations

import pytest

from clipforge.config import Settings


def test_parse_comma_separated_settings() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        telegram_allowed_user_ids="111, 222, 333",  # type: ignore[arg-type]
        preferred_languages="RO, en , fr",  # type: ignore[arg-type]
        color_lut_path="",  # type: ignore[arg-type]
        logo_path="  ",  # type: ignore[arg-type]
    )
    assert settings.telegram_allowed_user_ids == [111, 222, 333]
    assert settings.preferred_languages == ["ro", "en", "fr"]
    assert settings.color_lut_path is None
    assert settings.logo_path is None


def test_placeholder_credentials_raise_clear_errors() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-your-openai-api-key-here",
        telegram_bot_token="123456789:your-telegram-bot-token-here",
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        settings.require_openai_key()
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        settings.require_telegram_token()
