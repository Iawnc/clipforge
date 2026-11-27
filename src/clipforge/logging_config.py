"""Structured Rich logging configuration for ClipForge."""

from __future__ import annotations

import logging

from rich.logging import RichHandler


def configure_logging(level: str = "INFO") -> None:
    """Configure root and application loggers with clean Rich formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
        force=True,
    )
    # Reduce noisy third-party loggers while preserving warnings/errors
    for noisy in ("httpx", "httpcore", "telegram", "faster_whisper", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
