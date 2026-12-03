"""Minimalist burned-in ASS subtitle generator matching clean Shorts aesthetics."""

from __future__ import annotations

import math
import re
from pathlib import Path

from clipforge.models import SubtitleCue, SubtitleStyle, WordTimestamp

_ROMANIAN_DIACRITICS_MAP = str.maketrans(
    {
        "ă": "a",
        "â": "a",
        "î": "i",
        "ș": "s",
        "ş": "s",
        "ț": "t",
        "ţ": "t",
        "Ă": "A",
        "Â": "A",
        "Î": "I",
        "Ș": "S",
        "Ş": "S",
        "Ț": "T",
        "Ţ": "T",
    }
)

_STRONG_END_PUNCTUATION = (".", "!", "?", ";", ":")


def strip_romanian_diacritics(text: str) -> str:
    """Convert Romanian diacritics to plain ASCII equivalents."""
    return text.translate(_ROMANIAN_DIACRITICS_MAP)


def format_ass_timestamp(seconds: float) -> str:
    """Convert seconds into ASS timecode format `H:MM:SS.cc` (centiseconds)."""
    clamped = max(0.0, seconds)
    total_cs = math.floor(clamped * 100.0 + 0.5)
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text: str) -> str:
    """Escape characters that carry control meaning inside ASS dialogue lines."""
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def build_subtitle_cues(
    words: list[WordTimestamp],
    max_words: int = 3,
    max_chars: int = 24,
    pause_threshold_sec: float = 0.45,
    strip_diacritics: bool = False,
    lowercase: bool = False,
) -> list[SubtitleCue]:
    """Group word timestamps into concise, readable 2-4 word visual cues."""
    if not words:
        return []

    cues: list[SubtitleCue] = []
    bucket: list[WordTimestamp] = []

    def _flush() -> None:
        if not bucket:
            return
        joined = " ".join(w.text.strip() for w in bucket if w.text.strip())
        # Normalize Whisper split hyphen tokens (e.g. Romanian "nu -i" -> "nu-i")
        joined = re.sub(r"\s+-\s*", "-", joined)
        # Keep expressive punctuation (? / !), strip trailing commas/periods for sleek look
        joined = joined.rstrip(",.;:")
        if strip_diacritics:
            joined = strip_romanian_diacritics(joined)
        if lowercase:
            joined = joined.lower()
        joined = joined.strip()
        if joined:
            start_t = bucket[0].start
            end_t = max(start_t + 0.18, bucket[-1].end)
            cues.append(SubtitleCue(start=start_t, end=end_t, text=joined))
        bucket.clear()

    for word in words:
        clean_word = word.text.strip()
        if not clean_word:
            continue

        if bucket:
            gap = word.start - bucket[-1].end
            prospective_len = sum(len(w.text) for w in bucket) + len(bucket) + len(clean_word)
            if (
                len(bucket) >= max_words
                or gap >= pause_threshold_sec
                or prospective_len > max_chars
            ):
                _flush()

        bucket.append(word)
        if clean_word.endswith(_STRONG_END_PUNCTUATION):
            _flush()

    _flush()

    # Prevent overlapping timestamps between adjacent cues
    for idx in range(len(cues) - 1):
        if cues[idx].end > cues[idx + 1].start:
            cues[idx] = cues[idx].model_copy(
                update={"end": max(cues[idx].start + 0.08, cues[idx + 1].start - 0.02)}
            )
    return cues


def render_ass_content(
    cues: list[SubtitleCue],
    width: int = 1080,
    height: int = 1920,
    style: SubtitleStyle = "minimal",
    font_name: str = "Arial",
) -> str:
    """Generate full Advanced SubStation Alpha (.ass) subtitle content."""
    if style == "bold_pop":
        font_size = max(48, round(height * 0.038))
        bold = -1
        outline = 3.2
        shadow = 2.5
        primary_color = "&H00FFFFFF"
        outline_color = "&H20000000"
        back_color = "&H80000000"
        margin_v = round(height * 0.27)
        anim_prefix = r"{\fscx92\fscy92\t(0,80,\fscx100\fscy100)}"
    else:
        # Minimal clean white lower-third matching @TheMonolitic screenshot
        font_size = max(42, round(height * 0.031))
        bold = 0
        outline = 1.2
        shadow = 2.2
        primary_color = "&H00F2F2F2"
        outline_color = "&H70000000"
        back_color = "&H88000000"
        margin_v = round(height * 0.265)
        anim_prefix = ""

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,{font_name},{font_size},{primary_color},&H000000FF,{outline_color},{back_color},"
            f"{bold},0,0,0,100,100,0.4,0,1,{outline:.1f},{shadow:.1f},2,80,80,{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    event_lines: list[str] = []
    for cue in cues:
        start_str = format_ass_timestamp(cue.start)
        end_str = format_ass_timestamp(cue.end)
        escaped = escape_ass_text(cue.text)
        event_lines.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{anim_prefix}{escaped}")

    return header + "\n" + "\n".join(event_lines) + "\n"


def write_ass_file(
    words: list[WordTimestamp],
    output_path: Path,
    width: int = 1080,
    height: int = 1920,
    style: SubtitleStyle = "minimal",
    font_name: str = "Arial",
    max_words: int = 3,
    strip_diacritics: bool = False,
    lowercase: bool = False,
) -> Path:
    """Build grouped cues from Whisper word timings and write an ASS file."""
    cues = build_subtitle_cues(
        words=words,
        max_words=max_words,
        strip_diacritics=strip_diacritics,
        lowercase=lowercase,
    )
    content = render_ass_content(
        cues=cues,
        width=width,
        height=height,
        style=style,
        font_name=font_name,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path
