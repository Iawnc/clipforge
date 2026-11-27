"""Typed domain models shared across ClipForge modules."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ColorPreset = Literal["monolitic_warm", "cinematic_cold", "punchy", "none"]
LogoPosition = Literal["center", "top_center", "bottom_center", "top_right"]
SubtitleStyle = Literal["minimal", "bold_pop"]
VideoEncoderChoice = Literal["auto", "h264_nvenc", "libx264"]


class TranscriptSegment(BaseModel):
    """A timestamped segment from YouTube captions or local Whisper transcription."""

    start: float = Field(ge=0.0)
    duration: float = Field(ge=0.0)
    text: str

    @property
    def end(self) -> float:
        return self.start + self.duration


class VideoMetadata(BaseModel):
    """Basic metadata for a source YouTube video."""

    video_id: str
    url: str
    title: str
    channel: str = ""
    duration_sec: float = Field(ge=0.0)
    language: str = "ro"


class WordTimestamp(BaseModel):
    """Single word with precise start/end timings from faster-whisper."""

    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _ensure_order(self) -> WordTimestamp:
        if self.end < self.start:
            self.end = self.start
        return self


class SubtitleCue(BaseModel):
    """Grouped caption cue rendered onto the vertical video (typically 2-4 words)."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


class ViralClipCandidate(BaseModel):
    """Structured viral moment returned by OpenAI Structured Outputs."""

    start_sec: float = Field(ge=0.0, description="Clip start timestamp in seconds.")
    end_sec: float = Field(gt=0.0, description="Clip end timestamp in seconds.")
    viral_score: int = Field(ge=1, le=10, description="Estimated viral potential from 1 to 10.")
    title: str = Field(min_length=2, max_length=120, description="Short hook title for reposting.")
    hashtags: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Relevant hashtags without or with leading '#'.",
    )
    hook_reason: str = Field(
        default="",
        max_length=300,
        description="Brief explanation of why this moment hooks viewers.",
    )

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def formatted_caption(self) -> str:
        """Build a ready-to-copy caption with title and normalized hashtags."""
        cleaned_tags: list[str] = []
        seen: set[str] = set()
        for raw in self.hashtags:
            tag = raw.strip().lstrip("#").replace(" ", "")
            if not tag:
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                cleaned_tags.append(f"#{tag}")
        tags_str = " ".join(cleaned_tags)
        return f"{self.title.strip()} {tags_str}".strip()


class ViralMomentsResponse(BaseModel):
    """Schema passed to OpenAI Responses API structured outputs."""

    clips: list[ViralClipCandidate] = Field(default_factory=list)


class CropSegment(BaseModel):
    """A single piecewise-linear horizontal crop trajectory segment for FFmpeg."""

    t_start: float = Field(ge=0.0)
    t_end: float = Field(gt=0.0)
    x_start: float = Field(ge=0.0)
    x_end: float = Field(ge=0.0)
    is_cut: bool = False


class CropPlan(BaseModel):
    """Complete dynamic 9:16 crop trajectory for a clip."""

    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    crop_width: int = Field(gt=0)
    crop_height: int = Field(gt=0)
    crop_y: int = Field(ge=0)
    duration_sec: float = Field(gt=0.0)
    segments: list[CropSegment] = Field(min_length=1)
    detected_faces_ratio: float = Field(ge=0.0, le=1.0, default=0.0)


class RenderedClip(BaseModel):
    """Final rendered vertical clip artifact ready for delivery."""

    index: int = Field(ge=1)
    candidate: ViralClipCandidate
    output_path: Path
    file_size_bytes: int = Field(ge=0)
    duration_sec: float = Field(ge=0.0)
    encoder_used: str
    subtitles_burned: bool


class PipelineResult(BaseModel):
    """Aggregate output of a full ClipForge pipeline execution."""

    metadata: VideoMetadata
    transcript_source: Literal["youtube", "whisper"]
    clips: list[RenderedClip] = Field(default_factory=list)
    estimated_openai_cost_usd: float = Field(ge=0.0, default=0.0)
    elapsed_sec: float = Field(ge=0.0, default=0.0)
