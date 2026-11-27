"""Tests for YouTube URL parsing, text extraction, and transcript compaction."""

from __future__ import annotations

import pytest

from clipforge.exceptions import InvalidYouTubeURLError
from clipforge.media.youtube import (
    compact_transcript_for_llm,
    extract_video_id,
    extract_youtube_url_from_text,
    format_timestamp,
)
from clipforge.models import TranscriptSegment


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://www.youtube.com/watch?v=euzVu1fq4Qg", "euzVu1fq4Qg"),
        ("https://youtu.be/euzVu1fq4Qg?si=abc123", "euzVu1fq4Qg"),
        ("https://www.youtube.com/shorts/euzVu1fq4Qg", "euzVu1fq4Qg"),
        ("https://m.youtube.com/watch?v=euzVu1fq4Qg&t=42s", "euzVu1fq4Qg"),
        ("https://www.youtube.com/live/euzVu1fq4Qg", "euzVu1fq4Qg"),
        ("euzVu1fq4Qg", "euzVu1fq4Qg"),
    ],
)
def test_extract_video_id_valid(raw: str, expected: str) -> None:
    assert extract_video_id(raw) == expected


@pytest.mark.parametrize("bad", ["", "https://example.com/watch?v=123", "not-a-valid-id"])
def test_extract_video_id_invalid(bad: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        extract_video_id(bad)


def test_extract_youtube_url_from_telegram_share_text() -> None:
    msg = "Uite podcastul asta fain: https://youtu.be/euzVu1fq4Qg?t=120! Fa 3 clipuri."
    assert extract_youtube_url_from_text(msg) == "https://youtu.be/euzVu1fq4Qg?t=120"
    assert extract_youtube_url_from_text("salut fara link") is None


def test_compact_transcript_reduces_line_count() -> None:
    segments = [
        TranscriptSegment(start=0.0, duration=3.0, text="Primul fragment"),
        TranscriptSegment(start=3.0, duration=4.0, text="al doilea fragment"),
        TranscriptSegment(start=7.0, duration=4.0, text="al treilea fragment"),
        TranscriptSegment(start=18.0, duration=5.0, text="alt bloc dupa fereastra"),
    ]
    compacted = compact_transcript_for_llm(segments, block_window_sec=15.0)
    lines = compacted.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("[00:00 | 0.0s]")
    assert "Primul fragment al doilea fragment al treilea fragment" in lines[0]
    assert lines[1].startswith("[00:18 | 18.0s]")


def test_format_timestamp_hours_and_minutes() -> None:
    assert format_timestamp(65.0) == "01:05"
    assert format_timestamp(3665.0) == "01:01:05"
