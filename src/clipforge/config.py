"""Typed application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from clipforge.models import ColorPreset, LogoPosition, SubtitleStyle, VideoEncoderChoice


class Settings(BaseSettings):
    """Central validated runtime configuration for ClipForge."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Credentials
    openai_api_key: SecretStr = Field(default=SecretStr(""))
    telegram_bot_token: SecretStr = Field(default=SecretStr(""))
    telegram_allowed_user_ids: Annotated[list[int], NoDecode] = Field(default_factory=list)

    # OpenAI (or OpenAI-compatible: Gemini, Groq, OpenRouter, Ollama) viral clip detection
    openai_base_url: str = Field(default="")
    openai_model: str = Field(default="gpt-4.1-mini")
    default_max_clips: int = Field(default=4, ge=1, le=15)
    clip_min_duration_sec: int = Field(default=25, ge=10, le=120)
    clip_max_duration_sec: int = Field(default=65, ge=15, le=180)
    preferred_languages: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["ro", "en"])

    # Local GPU transcription (faster-whisper)
    whisper_model: str = Field(default="large-v3-turbo")
    whisper_device: str = Field(default="auto")
    whisper_compute_type: str = Field(default="auto")
    whisper_language: str = Field(default="")

    # Visual aesthetic & watermark branding
    color_preset: ColorPreset = Field(default="monolitic_warm")
    color_lut_path: Path | None = Field(default=None)
    logo_path: Path | None = Field(default=Path("assets/logo.png"))
    logo_opacity: float = Field(default=0.28, ge=0.0, le=1.0)
    logo_scale_width: float = Field(default=0.085, ge=0.03, le=0.5)
    logo_position: LogoPosition = Field(default="center")

    # Burned-in subtitles
    subtitles_enabled: bool = Field(default=True)
    subtitle_style: SubtitleStyle = Field(default="minimal")
    subtitle_font: str = Field(default="Arial")
    subtitle_max_words: int = Field(default=3, ge=1, le=8)
    subtitle_strip_diacritics: bool = Field(default=False)
    subtitle_lowercase: bool = Field(default=False)

    # Video rendering & filesystem paths
    video_encoder: VideoEncoderChoice = Field(default="auto")
    output_width: int = Field(default=1080, ge=360, le=2160)
    output_height: int = Field(default=1920, ge=640, le=3840)
    output_fps: int = Field(default=30, ge=24, le=60)
    telegram_max_file_size_mb: float = Field(default=48.0, ge=5.0, le=50.0)
    work_dir: Path = Field(default=Path("work"))
    output_dir: Path = Field(default=Path("output"))
    models_cache_dir: Path = Field(default=Path("models_cache"))
    keep_output_files: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    @field_validator("telegram_allowed_user_ids", mode="before")
    @classmethod
    def _parse_user_ids(cls, value: object) -> list[int]:
        if value is None or value == "":
            return []
        if isinstance(value, int):
            return [value]
        if isinstance(value, str):
            parts = [item.strip() for item in value.split(",") if item.strip()]
            return [int(item) for item in parts]
        if isinstance(value, list):
            return [int(item) for item in value]
        raise ValueError("TELEGRAM_ALLOWED_USER_IDS must be a comma-separated list of integers.")

    @field_validator("preferred_languages", mode="before")
    @classmethod
    def _parse_languages(cls, value: object) -> list[str]:
        if value is None or value == "":
            return ["ro", "en"]
        if isinstance(value, str):
            langs = [item.strip().lower() for item in value.split(",") if item.strip()]
            return langs or ["ro", "en"]
        if isinstance(value, list):
            return [str(item).strip().lower() for item in value if str(item).strip()]
        raise ValueError("PREFERRED_LANGUAGES must be a comma-separated list of language codes.")

    @field_validator("color_lut_path", "logo_path", mode="before")
    @classmethod
    def _parse_optional_path(cls, value: object) -> Path | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return Path(str(value).strip())

    def require_openai_key(self) -> str:
        """Return OpenAI/compatible API key (or local dummy key for localhost Ollama)."""
        key = self.openai_api_key.get_secret_value().strip()
        if not key or key.startswith("sk-your-"):
            base = self.openai_base_url.lower()
            if "localhost" in base or "127.0.0.1" in base:
                return "ollama"
            raise ValueError(
                "OPENAI_API_KEY is missing or still a placeholder. Set a valid key in `.env`."
            )
        return key

    def require_telegram_token(self) -> str:
        """Return Telegram Bot token or raise a clear configuration error."""
        token = self.telegram_bot_token.get_secret_value().strip()
        if not token or "your-telegram-bot-token" in token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN is missing or still a placeholder. Set a valid token in `.env`."
            )
        return token

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Instantiate validated application settings."""
    return Settings()
