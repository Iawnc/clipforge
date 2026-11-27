"""Integration tests for pipeline orchestration and real FFmpeg synthetic render smoke test."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from clipforge.ai.viral_detector import DetectionReport
from clipforge.bot.telegram_bot import format_clip_telegram_caption, parse_clip_count
from clipforge.cli import generate_default_logo
from clipforge.config import Settings
from clipforge.media.face_tracker import FaceTracker
from clipforge.media.renderer import VideoRenderer, probe_video
from clipforge.media.subtitles import write_ass_file
from clipforge.models import (
    RenderedClip,
    TranscriptSegment,
    VideoMetadata,
    ViralClipCandidate,
    WordTimestamp,
)
from clipforge.pipeline.orchestrator import ClipForgePipeline


def test_telegram_helpers() -> None:
    assert parse_clip_count("https://youtu.be/euzVu1fq4Qg 5", default_count=4) == 5
    assert parse_clip_count("https://youtu.be/euzVu1fq4Qg", default_count=4) == 4
    assert parse_clip_count("https://youtu.be/euzVu1fq4Qg 99", default_count=4) == 10

    clip = RenderedClip(
        index=1,
        candidate=ViralClipCandidate(
            start_sec=12.0,
            end_sec=48.0,
            viral_score=9,
            title="Despre relatii",
            hashtags=["familie", "credinta"],
            hook_reason="Hook clar",
        ),
        output_path=Path("clip_01.mp4"),
        file_size_bytes=5_000_000,
        duration_sec=36.0,
        encoder_used="h264_nvenc",
        subtitles_burned=True,
    )
    caption = format_clip_telegram_caption(clip)
    assert "Despre relatii #familie #credinta" in caption
    assert "9/10" in caption


@pytest.mark.asyncio
async def test_pipeline_orchestrator_end_to_end_mocked(test_settings: Settings, tmp_path: Path) -> None:
    fake_source = tmp_path / "raw.mp4"
    fake_source.write_bytes(b"0" * 20_000)
    fake_output = tmp_path / "rendered.mp4"
    fake_output.write_bytes(b"1" * 50_000)

    meta = VideoMetadata(
        video_id="euzVu1fq4Qg",
        url="https://www.youtube.com/watch?v=euzVu1fq4Qg",
        title="Despre relatii",
        duration_sec=120.0,
        language="ro",
    )
    cand = ViralClipCandidate(
        start_sec=10.0,
        end_sec=40.0,
        viral_score=9,
        title="Despre relatii",
        hashtags=["familie", "credinta"],
    )

    detector = AsyncMock()
    detector.detect.return_value = DetectionReport(
        clips=[cand], input_tokens=1000, output_tokens=120, estimated_cost_usd=0.0006
    )

    transcriber = AsyncMock()
    transcriber.transcribe_words = lambda _path, _lang=None: (
        [WordTimestamp(text="de", start=0.1, end=0.4), WordTimestamp(text="astea", start=0.5, end=0.9)],
        "ro",
    )

    face_tracker = AsyncMock()
    from clipforge.models import CropPlan, CropSegment

    face_tracker.analyze_clip = lambda _v, _s, _d: CropPlan(
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        crop_y=0,
        duration_sec=30.0,
        segments=[CropSegment(t_start=0.0, t_end=30.0, x_start=656.0, x_end=656.0)],
    )

    renderer = AsyncMock()
    renderer.extract_clip_audio = lambda _src, _s, _d, wav: wav.write_bytes(b"RIFF") or wav

    def _fake_render(*args: object, **_kwargs: object) -> tuple[Path, str]:
        out_path = args[1]
        assert isinstance(out_path, Path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp4-data")
        return out_path, "libx264"

    renderer.render_clip = _fake_render

    progress_events: list[str] = []
    ready_clips: list[RenderedClip] = []

    async def _on_progress(msg: str) -> None:
        progress_events.append(msg)

    async def _on_clip(clip: RenderedClip) -> None:
        ready_clips.append(clip)

    pipeline = ClipForgePipeline(
        settings=test_settings,
        detector=detector,
        transcriber=transcriber,
        face_tracker=face_tracker,
        renderer=renderer,
    )

    with (
        patch("clipforge.pipeline.orchestrator.fetch_video_metadata", return_value=meta),
        patch(
            "clipforge.pipeline.orchestrator.fetch_youtube_transcript",
            return_value=([TranscriptSegment(start=10.0, duration=30.0, text="de astea care")], "ro"),
        ),
        patch(
            "clipforge.pipeline.orchestrator.download_clip_section",
            return_value=(fake_source, 0.0, 30.0),
        ),
    ):
        result = await pipeline.process_video(
            "https://youtu.be/euzVu1fq4Qg",
            on_progress=_on_progress,
            on_clip_ready=_on_clip,
        )

    assert result.transcript_source == "youtube"
    assert len(result.clips) == 1
    assert len(ready_clips) == 1
    assert ready_clips[0].subtitles_burned is True
    assert len(progress_events) >= 5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg binary not installed")
def test_real_ffmpeg_synthetic_9x16_render_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test verifying real FFmpeg crop, grade, logo, ASS captions & audio mastering."""
    src_video = tmp_path / "synthetic_16x9.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        str(src_video),
    ]
    subprocess.run(cmd, check=True)

    logo_path = generate_default_logo(tmp_path / "logo.png")
    ass_path = write_ass_file(
        words=[
            WordTimestamp(text="de", start=0.2, end=0.5),
            WordTimestamp(text="astea", start=0.55, end=0.9),
            WordTimestamp(text="care", start=0.95, end=1.4),
        ],
        output_path=tmp_path / "captions.ass",
        width=540,
        height=960,
    )

    tracker = FaceTracker(models_cache_dir=tmp_path / "models")
    # Avoid network download in test environment by forcing Haar fallback
    tracker._yunet_path = None
    with patch("clipforge.media.face_tracker.ensure_yunet_model", return_value=None):
        crop_plan = tracker.analyze_clip(src_video, trim_start_sec=0.0, duration_sec=1.8)

    renderer = VideoRenderer(encoder_choice="auto")
    out_mp4 = tmp_path / "vertical_short.mp4"
    rendered, encoder = renderer.render_clip(
        source_video=src_video,
        output_video=out_mp4,
        crop_plan=crop_plan,
        trim_start_sec=0.0,
        duration_sec=1.8,
        work_dir=tmp_path / "work",
        output_width=540,
        output_height=960,
        output_fps=30,
        color_preset="monolitic_warm",
        logo_path=logo_path,
        logo_opacity=0.35,
        ass_subtitle_path=ass_path,
    )

    assert rendered.exists()
    assert rendered.stat().st_size > 10_000
    assert encoder in {"h264_nvenc", "libx264"}

    info = probe_video(rendered)
    assert info.width == 540
    assert info.height == 960
    assert info.has_audio is True
