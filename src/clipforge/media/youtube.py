"""YouTube URL parsing, transcript extraction, and partial clip downloading."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp.utils import download_range_func

from clipforge.exceptions import DownloadError, InvalidYouTubeURLError, TranscriptError
from clipforge.models import TranscriptSegment, VideoMetadata

logger = logging.getLogger(__name__)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_URL_IN_TEXT_RE = re.compile(
    r"(https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s]+|shorts/[A-Za-z0-9_-]{11}[^\s]*|live/[A-Za-z0-9_-]{11}[^\s]*|embed/[A-Za-z0-9_-]{11}[^\s]*)|youtu\.be/[A-Za-z0-9_-]{11}[^\s]*))",
    re.IGNORECASE,
)


def extract_youtube_url_from_text(text: str) -> str | None:
    """Extract the first YouTube URL from arbitrary text (e.g., a Telegram share message)."""
    match = _YOUTUBE_URL_IN_TEXT_RE.search(text.strip())
    if not match:
        return None
    return match.group(1).rstrip(").,;!?'\"")


def extract_video_id(url_or_id: str) -> str:
    """Parse and validate a YouTube 11-character video ID from a URL or bare ID."""
    candidate = url_or_id.strip()
    if _VIDEO_ID_RE.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")

    video_id: str | None = None
    if host == "youtu.be":
        path_parts = [p for p in parsed.path.split("/") if p]
        if path_parts:
            video_id = path_parts[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            qs = parse_qs(parsed.query)
            values = qs.get("v")
            if values:
                video_id = values[0]
        else:
            path_parts = [p for p in parsed.path.split("/") if p]
            if len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
                video_id = path_parts[1]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise InvalidYouTubeURLError(f"Invalid YouTube URL or video ID: {url_or_id!r}")
    return video_id


def canonical_youtube_url(video_id: str) -> str:
    """Return canonical watch URL for a validated video ID."""
    return f"https://www.youtube.com/watch?v={video_id}"


def _detect_yt_dlp_js_runtimes() -> dict[str, dict[str, str]]:
    """Enable installed JavaScript runtimes (deno/node/bun) so yt-dlp solves YouTube EJS challenges."""
    runtimes: dict[str, dict[str, str]] = {}
    for name in ("deno", "node", "bun"):
        if shutil.which(name):
            runtimes[name] = {}
    return runtimes


def _base_ydl_opts() -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    js_runtimes = _detect_yt_dlp_js_runtimes()
    if js_runtimes:
        opts["js_runtimes"] = js_runtimes
    return opts


def fetch_video_metadata(url_or_id: str) -> VideoMetadata:
    """Fetch video metadata (title, channel, duration, language) via yt-dlp without downloading."""
    video_id = extract_video_id(url_or_id)
    url = canonical_youtube_url(video_id)
    ydl_opts: dict[str, Any] = {
        **_base_ydl_opts(),
        "skip_download": True,
        "extract_flat": False,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise DownloadError(f"Failed to read YouTube metadata for {video_id}: {exc}") from exc

    if not isinstance(info, dict):
        raise DownloadError(f"Unexpected yt-dlp metadata payload for {video_id}")

    duration = float(info.get("duration") or 0.0)
    raw_lang = str(info.get("language") or "ro").split("-")[0].lower()
    return VideoMetadata(
        video_id=video_id,
        url=url,
        title=str(info.get("title") or f"YouTube Video {video_id}"),
        channel=str(info.get("channel") or info.get("uploader") or ""),
        duration_sec=max(0.0, duration),
        language=raw_lang or "ro",
    )


def fetch_youtube_transcript(
    video_id: str,
    preferred_languages: list[str] | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Fetch transcript from YouTube preferring manual captions in preferred languages."""
    langs = preferred_languages or ["ro", "en"]
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.list(video_id)

        selected = None
        # 1. Prefer manually crafted captions in preferred languages
        try:
            selected = transcript_list.find_manually_created_transcript(langs)
        except Exception:
            selected = None

        # 2. Fall back to auto-generated captions in preferred languages
        if selected is None:
            try:
                selected = transcript_list.find_transcript(langs)
            except Exception:
                selected = None

        # 3. Fall back to whatever original language transcript exists
        if selected is None:
            available = list(transcript_list)
            if available:
                selected = available[0]

        if selected is None:
            raise TranscriptError(f"No transcripts available on YouTube for {video_id}")

        fetched = selected.fetch()
        language_code = str(getattr(selected, "language_code", langs[0])).split("-")[0].lower()
    except TranscriptError:
        raise
    except Exception as exc:
        raise TranscriptError(f"Could not fetch YouTube transcript for {video_id}: {exc}") from exc

    segments: list[TranscriptSegment] = []
    for snippet in fetched:
        raw_text = str(getattr(snippet, "text", "") or "").replace("\n", " ")
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if not cleaned or re.fullmatch(r"\[[^\]]+\]", cleaned):
            continue
        start = max(0.0, float(getattr(snippet, "start", 0.0)))
        duration = max(0.0, float(getattr(snippet, "duration", 0.0)))
        segments.append(TranscriptSegment(start=start, duration=duration, text=cleaned))

    if not segments:
        raise TranscriptError(f"YouTube transcript for {video_id} contained no usable speech.")

    logger.info(
        "Fetched %d YouTube transcript snippets (%s) for %s",
        len(segments),
        language_code,
        video_id,
    )
    return segments, language_code


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS when >= 1 hour)."""
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def compact_transcript_for_llm(
    segments: list[TranscriptSegment],
    block_window_sec: float = 15.0,
) -> str:
    """Merge short transcript fragments into compact timestamped blocks to save ~60% LLM tokens."""
    if not segments:
        return ""

    lines: list[str] = []
    block_start = segments[0].start
    buffer: list[str] = []

    for seg in segments:
        if buffer and (seg.start - block_start >= block_window_sec):
            lines.append(f"[{format_timestamp(block_start)} | {block_start:.1f}s] {' '.join(buffer)}")
            block_start = seg.start
            buffer = [seg.text]
        else:
            buffer.append(seg.text)

    if buffer:
        lines.append(f"[{format_timestamp(block_start)} | {block_start:.1f}s] {' '.join(buffer)}")

    return "\n".join(lines)


def download_audio_only(url_or_id: str, output_dir: Path) -> Path:
    """Download lightweight audio-only stream for local Whisper fallback."""
    video_id = extract_video_id(url_or_id)
    url = canonical_youtube_url(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(output_dir / f"{video_id}_audio.%(ext)s")

    ydl_opts: dict[str, Any] = {
        **_base_ydl_opts(),
        "format": "bestaudio[ext=m4a][protocol=https]/bestaudio[protocol=https]/bestaudio/best",
        "outtmpl": out_template,
        "overwrites": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
    except Exception as exc:
        raise DownloadError(f"Failed to download audio for {video_id}: {exc}") from exc

    audio_path = Path(filename)
    if not audio_path.exists():
        matches = list(output_dir.glob(f"{video_id}_audio.*"))
        if not matches:
            raise DownloadError(f"Audio download completed but file not found for {video_id}")
        audio_path = matches[0]
    return audio_path


def download_clip_section(
    url_or_id: str,
    start_sec: float,
    end_sec: float,
    output_dir: Path,
    clip_label: str,
    padding_sec: float = 3.0,
) -> tuple[Path, float, float]:
    """Download only the requested time window from YouTube using yt-dlp section downloading.

    Returns:
        Tuple of `(downloaded_video_path, local_trim_start_sec, target_duration_sec)`.
    """
    video_id = extract_video_id(url_or_id)
    url = canonical_youtube_url(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    dl_start = max(0.0, start_sec - padding_sec)
    dl_end = max(dl_start + 1.0, end_sec + padding_sec)
    local_trim_start = max(0.0, start_sec - dl_start)
    target_duration = max(1.0, end_sec - start_sec)

    out_template = str(output_dir / f"{clip_label}.%(ext)s")
    # For --download-sections, prefer HLS (m3u8) H.264 + AAC so FFmpeg jumps straight to the
    # exact segment index (~2-5s) instead of scanning fragmented MP4 DASH moof atoms over HTTP.
    section_format = (
        "bestvideo[height<=1080][vcodec^=avc1][protocol^=m3u8]+bestaudio[protocol^=m3u8]/"
        "bestvideo[height<=1080][protocol^=m3u8]+bestaudio[protocol^=m3u8]/"
        "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]/"
        "best[height<=1080]/best"
    )
    full_format = (
        "bestvideo[height<=1080][vcodec^=avc1][protocol=https]+bestaudio[ext=m4a][protocol=https]/"
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
        "best[height<=1080]/best"
    )

    section_opts: dict[str, Any] = {
        **_base_ydl_opts(),
        "format": section_format,
        "merge_output_format": "mp4",
        "outtmpl": out_template,
        "download_ranges": download_range_func(None, [(dl_start, dl_end)]),
        # Stream-copy slice directly (our GPU VideoRenderer handles exact frame-accurate trim)
        "force_keyframes_at_cuts": False,
        "overwrites": True,
    }

    try:
        with yt_dlp.YoutubeDL(section_opts) as ydl:
            ydl.download([url])
        downloaded = _resolve_downloaded_file(output_dir, clip_label)
        if downloaded is not None and downloaded.stat().st_size > 10_000:
            return downloaded, local_trim_start, target_duration
    except Exception as exc:
        logger.warning(
            "Partial section download failed for %s (%.1f-%.1f): %s. Falling back to full video.",
            video_id,
            dl_start,
            dl_end,
            exc,
        )

    # Fallback: download full source once into cache folder and use absolute seek offset
    full_label = f"{video_id}_full"
    cached_full = _resolve_downloaded_file(output_dir, full_label)
    if cached_full is None:
        full_opts: dict[str, Any] = {
            **_base_ydl_opts(),
            "format": full_format,
            "merge_output_format": "mp4",
            "outtmpl": str(output_dir / f"{full_label}.%(ext)s"),
            "overwrites": True,
        }
        try:
            with yt_dlp.YoutubeDL(full_opts) as ydl:
                ydl.download([url])
            cached_full = _resolve_downloaded_file(output_dir, full_label)
        except Exception as exc:
            raise DownloadError(f"Fallback full download failed for {video_id}: {exc}") from exc

    if cached_full is None:
        raise DownloadError(f"Downloaded media file missing for {video_id}")
    return cached_full, start_sec, target_duration


def _resolve_downloaded_file(output_dir: Path, stem: str) -> Path | None:
    preferred = output_dir / f"{stem}.mp4"
    if preferred.exists():
        return preferred
    for path in sorted(output_dir.glob(f"{stem}.*")):
        if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}:
            return path
    return None
