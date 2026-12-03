"""Tests for word-level grouping and ASS subtitle rendering."""

from __future__ import annotations

from pathlib import Path

from clipforge.media.subtitles import (
    build_subtitle_cues,
    format_ass_timestamp,
    render_ass_content,
    strip_romanian_diacritics,
    write_ass_file,
)
from clipforge.models import WordTimestamp


def test_format_ass_timestamp() -> None:
    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(62.345) == "0:01:02.35"


def test_strip_romanian_diacritics() -> None:
    assert strip_romanian_diacritics("Și viața își are rostul țării ăsteia.") == (
        "Si viata isi are rostul tarii asteia."
    )


def test_build_subtitle_cues_splits_on_max_words_and_pauses() -> None:
    words = [
        WordTimestamp(text="de", start=0.0, end=0.2),
        WordTimestamp(text="astea", start=0.21, end=0.5),
        WordTimestamp(text="care", start=0.52, end=0.8),
        WordTimestamp(text="nu", start=0.85, end=1.0),
        WordTimestamp(text="-i", start=1.01, end=1.2),
        WordTimestamp(text="pauză!", start=2.0, end=2.5),
    ]
    cues = build_subtitle_cues(words, max_words=3, strip_diacritics=True)
    assert [c.text for c in cues] == ["de astea care", "nu-i", "pauza!"]
    assert cues[0].end <= cues[1].start


def test_write_ass_file_contains_minimal_style(tmp_path: Path) -> None:
    words = [
        WordTimestamp(text="de", start=0.1, end=0.3),
        WordTimestamp(text="astea", start=0.32, end=0.6),
        WordTimestamp(text="care", start=0.62, end=0.9),
    ]
    ass_path = write_ass_file(words, tmp_path / "captions.ass", style="minimal")
    content = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    assert "Dialogue: 0,0:00:00.10,0:00:00.90,Default,,0,0,0,,de astea care" in content

    bold_content = render_ass_content(build_subtitle_cues(words), style="bold_pop")
    assert r"\fscx92" in bold_content
