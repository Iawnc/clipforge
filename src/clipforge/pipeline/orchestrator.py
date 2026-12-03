"""End-to-end async pipeline orchestrator tying together YouTube, OpenAI, Whisper, CV, and FFmpeg."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from clipforge.ai.viral_detector import ViralMomentDetector
from clipforge.config import Settings
from clipforge.exceptions import TranscriptError
from clipforge.media.face_tracker import FaceTracker
from clipforge.media.renderer import VideoRenderer
from clipforge.media.subtitles import write_ass_file
from clipforge.media.transcriber import LocalTranscriber
from clipforge.media.youtube import (
    download_audio_only,
    download_clip_section,
    extract_video_id,
    fetch_video_metadata,
    fetch_youtube_transcript,
)
from clipforge.models import (
    ColorPreset,
    PipelineResult,
    RenderedClip,
    TranscriptSegment,
    VideoMetadata,
    ViralClipCandidate,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], Awaitable[None]]
ClipReadyCallback = Callable[[RenderedClip], Awaitable[None]]


async def _noop_progress(_msg: str) -> None:
    return None


async def _noop_clip_ready(_clip: RenderedClip) -> None:
    return None


class ClipForgePipeline:
    """Orchestrates transcript extraction, viral detection, face tracking, and GPU rendering."""

    def __init__(
        self,
        settings: Settings,
        detector: ViralMomentDetector | None = None,
        transcriber: LocalTranscriber | None = None,
        face_tracker: FaceTracker | None = None,
        renderer: VideoRenderer | None = None,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._transcriber = transcriber or LocalTranscriber(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            cache_dir=settings.models_cache_dir,
        )
        self._face_tracker = face_tracker or FaceTracker(
            models_cache_dir=settings.models_cache_dir
        )
        self._renderer = renderer or VideoRenderer(encoder_choice=settings.video_encoder)

    def _get_detector(self) -> ViralMomentDetector:
        if self._detector is None:
            self._detector = ViralMomentDetector(
                api_key=self._settings.require_openai_key(),
                model=self._settings.openai_model,
                base_url=self._settings.openai_base_url or None,
            )
        return self._detector

    @property
    def transcriber(self) -> LocalTranscriber:
        return self._transcriber

    @property
    def renderer(self) -> VideoRenderer:
        return self._renderer

    async def process_video(
        self,
        url_or_id: str,
        max_clips: int | None = None,
        color_preset: ColorPreset | None = None,
        subtitles_enabled: bool | None = None,
        output_dir: Path | None = None,
        on_progress: ProgressCallback = _noop_progress,
        on_clip_ready: ClipReadyCallback = _noop_clip_ready,
    ) -> PipelineResult:
        """Execute the full clipping pipeline for a YouTube URL or ID."""
        started = time.perf_counter()
        self._settings.ensure_directories()

        video_id = extract_video_id(url_or_id)
        job_id = f"{video_id}_{uuid.uuid4().hex[:8]}"
        job_work_dir = self._settings.work_dir / job_id
        job_work_dir.mkdir(parents=True, exist_ok=True)
        target_output_dir = output_dir or (self._settings.output_dir / job_id)
        target_output_dir.mkdir(parents=True, exist_ok=True)

        active_max_clips = max_clips or self._settings.default_max_clips
        active_preset: ColorPreset = color_preset or self._settings.color_preset
        use_subtitles = (
            self._settings.subtitles_enabled if subtitles_enabled is None else subtitles_enabled
        )

        try:
            await on_progress("🔎 Extrag detaliile videoului de pe YouTube...")
            metadata: VideoMetadata = await asyncio.to_thread(fetch_video_metadata, video_id)

            segments, transcript_source, detected_lang = await self._obtain_transcript(
                metadata=metadata,
                job_work_dir=job_work_dir,
                on_progress=on_progress,
            )
            metadata = metadata.model_copy(update={"language": detected_lang})

            await on_progress(
                f"🧠 Analizez transcriptul cu {self._settings.openai_model} pentru {active_max_clips} momente virale..."
            )
            report = await self._get_detector().detect(
                metadata=metadata,
                segments=segments,
                max_clips=active_max_clips,
                min_duration_sec=self._settings.clip_min_duration_sec,
                max_duration_sec=self._settings.clip_max_duration_sec,
            )

            rendered_clips: list[RenderedClip] = []
            total = len(report.clips)
            for idx, candidate in enumerate(report.clips, start=1):
                rendered = await self._render_single_candidate(
                    metadata=metadata,
                    candidate=candidate,
                    index=idx,
                    total=total,
                    job_work_dir=job_work_dir,
                    output_dir=target_output_dir,
                    color_preset=active_preset,
                    use_subtitles=use_subtitles,
                    on_progress=on_progress,
                )
                rendered_clips.append(rendered)
                await on_clip_ready(rendered)

            elapsed = round(time.perf_counter() - started, 2)
            return PipelineResult(
                metadata=metadata,
                transcript_source=transcript_source,
                clips=rendered_clips,
                estimated_openai_cost_usd=report.estimated_cost_usd,
                elapsed_sec=elapsed,
            )
        finally:
            shutil.rmtree(job_work_dir, ignore_errors=True)

    async def _obtain_transcript(
        self,
        metadata: VideoMetadata,
        job_work_dir: Path,
        on_progress: ProgressCallback,
    ) -> tuple[list[TranscriptSegment], Literal["youtube", "whisper"], str]:
        await on_progress("📝 Extrag subtitrările de pe YouTube...")
        try:
            segments, lang = await asyncio.to_thread(
                fetch_youtube_transcript,
                metadata.video_id,
                self._settings.preferred_languages,
            )
            return segments, "youtube", lang
        except TranscriptError as exc:
            logger.info(
                "YouTube transcript unavailable (%s); using local faster-whisper fallback.",
                exc,
            )

        await on_progress(
            "🎙️ Videoul nu are subtitrări pe YouTube — descarc audio și transcriu local (gratis)..."
        )
        audio_path = await asyncio.to_thread(download_audio_only, metadata.video_id, job_work_dir)
        whisper_lang = self._settings.whisper_language.strip() or None
        segments, lang = await asyncio.to_thread(
            self._transcriber.transcribe_segments, audio_path, whisper_lang
        )
        return segments, "whisper", lang

    async def _render_single_candidate(
        self,
        metadata: VideoMetadata,
        candidate: ViralClipCandidate,
        index: int,
        total: int,
        job_work_dir: Path,
        output_dir: Path,
        color_preset: ColorPreset,
        use_subtitles: bool,
        on_progress: ProgressCallback,
    ) -> RenderedClip:
        clip_dir = job_work_dir / f"clip_{index:02d}"
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_label = f"{metadata.video_id}_clip_{index:02d}"

        await on_progress(
            f"⬇️ [{index}/{total}] Descarc secțiunea video ({candidate.start_sec:.0f}s-{candidate.end_sec:.0f}s)..."
        )
        raw_video, trim_start, target_dur = await asyncio.to_thread(
            download_clip_section,
            metadata.video_id,
            candidate.start_sec,
            candidate.end_sec,
            job_work_dir,
            clip_label,
        )

        await on_progress(f"🎯 [{index}/{total}] Urmăresc fața vorbitorului pentru crop 9:16...")
        crop_plan = await asyncio.to_thread(
            self._face_tracker.analyze_clip,
            raw_video,
            trim_start,
            target_dur,
        )

        ass_path: Path | None = None
        if use_subtitles:
            await on_progress(
                f"💬 [{index}/{total}] Generez subtitrări precise pe GPU (faster-whisper)..."
            )
            clip_wav = clip_dir / "slice.wav"
            await asyncio.to_thread(
                self._renderer.extract_clip_audio,
                raw_video,
                trim_start,
                target_dur,
                clip_wav,
            )
            whisper_lang = self._settings.whisper_language.strip() or metadata.language or None
            words, _ = await asyncio.to_thread(
                self._transcriber.transcribe_words, clip_wav, whisper_lang
            )
            if words:
                ass_path = clip_dir / "captions.ass"
                await asyncio.to_thread(
                    write_ass_file,
                    words,
                    ass_path,
                    self._settings.output_width,
                    self._settings.output_height,
                    self._settings.subtitle_style,
                    self._settings.subtitle_font,
                    self._settings.subtitle_max_words,
                    self._settings.subtitle_strip_diacritics,
                    self._settings.subtitle_lowercase,
                )

        await on_progress(
            f"🎬 [{index}/{total}] Randez clipul final ({color_preset}, logo + audio master)..."
        )
        output_mp4 = output_dir / f"{metadata.video_id}_clip_{index:02d}.mp4"
        rendered_path, encoder_used = await asyncio.to_thread(
            self._renderer.render_clip,
            raw_video,
            output_mp4,
            crop_plan,
            trim_start,
            target_dur,
            clip_dir,
            self._settings.output_width,
            self._settings.output_height,
            self._settings.output_fps,
            color_preset,
            self._settings.color_lut_path,
            self._settings.logo_path,
            self._settings.logo_opacity,
            self._settings.logo_scale_width,
            self._settings.logo_position,
            ass_path,
            self._settings.telegram_max_file_size_mb,
        )

        return RenderedClip(
            index=index,
            candidate=candidate,
            output_path=rendered_path,
            file_size_bytes=rendered_path.stat().st_size,
            duration_sec=round(target_dur, 2),
            encoder_used=encoder_used,
            subtitles_burned=ass_path is not None,
        )
