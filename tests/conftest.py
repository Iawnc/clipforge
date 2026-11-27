"""Shared pytest fixtures for ClipForge unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from clipforge.config import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Isolated Settings instance pointing at temporary directories."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-test-1234567890",
        telegram_bot_token="123456:test-token",
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "output",
        models_cache_dir=tmp_path / "models",
        logo_path=tmp_path / "logo.png",
        video_encoder="libx264",
    )
