"""Single-pass GPU/CPU FFmpeg video renderer with color grading, watermark, and ASS captions."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from clipforge.exceptions import RenderError
from clipforge.models import ColorPreset, CropPlan, CropSegment, LogoPosition, VideoEncoderChoice

logger = logging.getLogger(__name__)

# Color grading filterchains tuned for vertical short-form aesthetics
COLOR_PRESET_FILTERS: dict[ColorPreset, str] = {
    # Dark warm moody cinematic look inspired by @TheMonolitic aesthetic
    "monolitic_warm": (
        "eq=contrast=1.14:brightness=-0.04:saturation=0.92:gamma=0.94,"
        "colorbalance=rs=0.06:gs=0.01:bs=-0.07:rm=0.05:gm=0.01:bm=-0.05:rh=0.03:gh=0.00:bh=-0.03,"
        "vignette=PI/5:eval=init"
    ),
    "cinematic_cold": (
        "eq=contrast=1.12:brightness=-0.02:saturation=0.90,"
        "colorbalance=rs=-0.05:gs=0.01:bs=0.07:rh=0.03:bh=-0.02,"
        "vignette=PI/5.5:eval=init"
    ),
    "punchy": "eq=contrast=1.10:brightness=0.01:saturation=1.18,unsharp=5:5:0.5:5:5:0.0",
    "none": "",
}

LOGO_OVERLAY_POSITIONS: dict[LogoPosition, str] = {
    "center": "(W-w)/2:(H-h)/2",
    "top_center": "(W-w)/2:H*0.12",
    "bottom_center": "(W-w)/2:H*0.80",
    "top_right": "W-w-48:64",
}


@dataclass(frozen=True)
class VideoProbeInfo:
    """Basic stream metadata returned by ffprobe."""

    width: int
    height: int
    duration_sec: float
    has_audio: bool


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path (especially Windows drive colons) for FFmpeg filter arguments."""
    posix = path.resolve().as_posix()
    escaped = posix.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    return escaped


def build_crop_x_expression(segments: list[CropSegment]) -> str:
    """Build an O(log N) binary-tree FFmpeg `crop` X expression over piecewise-linear segments."""
    if not segments:
        return "0"

    def _seg_expr(seg: CropSegment) -> str:
        dt = seg.t_end - seg.t_start
        dx = seg.x_end - seg.x_start
        if abs(dx) < 0.5 or dt <= 1e-4:
            return f"{seg.x_start:.1f}"
        return f"({seg.x_start:.1f}+({dx:.1f})*(t-{seg.t_start:.3f})/{dt:.3f})"

    def _build_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return _seg_expr(segments[lo])
        mid = (lo + hi) // 2
        pivot_t = segments[mid].t_end
        left = _build_tree(lo, mid)
        right = _build_tree(mid + 1, hi)
        return f"if(lt(t,{pivot_t:.3f}),{left},{right})"

    return _build_tree(0, len(segments) - 1)


def compute_max_video_bitrate_kbps(
    duration_sec: float,
    max_file_size_mb: float = 48.0,
    audio_bitrate_kbps: int = 128,
    ceiling_kbps: int = 6000,
) -> int:
    """Calculate a safe H.264 video bitrate cap so rendered files stay under Telegram's 50 MB limit."""
    safe_duration = max(1.0, duration_sec)
    total_kbits = max_file_size_mb * 8.0 * 1024.0 * 0.92  # 8% container & VBR overhead margin
    video_kbps = int(total_kbits / safe_duration) - audio_bitrate_kbps
    return max(900, min(ceiling_kbps, video_kbps))


def build_filter_complex(
    crop_plan: CropPlan,
    output_width: int = 1080,
    output_height: int = 1920,
    output_fps: int = 30,
    color_preset: ColorPreset = "monolitic_warm",
    color_lut_path: Path | None = None,
    has_logo: bool = False,
    logo_opacity: float = 0.35,
    logo_scale_width: float = 0.10,
    logo_position: LogoPosition = "center",
    ass_subtitle_filename: str | None = None,
) -> str:
    """Compose the full single-pass FFmpeg filter_complex graph."""
    x_expr = build_crop_x_expression(crop_plan.segments)
    video_steps: list[str] = [
        f"crop=w={crop_plan.crop_width}:h={crop_plan.crop_height}:x='{x_expr}':y={crop_plan.crop_y}",
        f"scale={output_width}:{output_height}:flags=lanczos",
        f"fps={output_fps}",
        "setsar=1",
    ]

    if color_lut_path is not None and color_lut_path.exists():
        video_steps.append(f"lut3d='{escape_ffmpeg_filter_path(color_lut_path)}'")
    else:
        preset_filter = COLOR_PRESET_FILTERS.get(color_preset, "")
        if preset_filter:
            video_steps.append(preset_filter)

    graph_parts: list[str] = [f"[0:v]{','.join(video_steps)}[vbase]"]
    current_label = "[vbase]"

    if has_logo and logo_opacity > 0.0:
        logo_px = max(32, round(output_width * logo_scale_width))
        overlay_xy = LOGO_OVERLAY_POSITIONS.get(logo_position, "(W-w)/2:(H-h)/2")
        graph_parts.append(
            f"[1:v]scale={logo_px}:-1:flags=lanczos,format=rgba,"
            f"colorchannelmixer=aa={logo_opacity:.3f}[wm]"
        )
        graph_parts.append(f"{current_label}[wm]overlay={overlay_xy}:format=auto[vlogo]")
        current_label = "[vlogo]"

    if ass_subtitle_filename:
        graph_parts.append(f"{current_label}ass='{ass_subtitle_filename}'[vsub]")
        current_label = "[vsub]"

    graph_parts.append(f"{current_label}format=yuv420p[vout]")
    return ";\n".join(graph_parts)


def check_ffmpeg_installed() -> tuple[str, str]:
    """Return resolved paths to `(ffmpeg, ffprobe)` or raise RenderError."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RenderError(
            "FFmpeg/ffprobe not found on PATH. Install FFmpeg (with libass and NVENC support)."
        )
    return ffmpeg_bin, ffprobe_bin


def probe_video(video_path: Path) -> VideoProbeInfo:
    """Inspect video dimensions, duration, and audio presence with ffprobe."""
    _, ffprobe_bin = check_ffmpeg_installed()
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RenderError(f"ffprobe failed on {video_path.name}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RenderError(f"No video stream found in {video_path.name}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return VideoProbeInfo(
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        duration_sec=duration,
        has_audio=has_audio,
    )


def detect_working_encoder(choice: VideoEncoderChoice = "auto") -> str:
    """Resolve `h264_nvenc` vs `libx264` by actually probing NVENC hardware availability."""
    if choice == "libx264":
        return "libx264"

    ffmpeg_bin, _ = check_ffmpeg_installed()
    probe_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return "h264_nvenc"

    if choice == "h264_nvenc":
        raise RenderError(f"Requested h264_nvenc encoder is unavailable: {proc.stderr.strip()}")
    logger.info("NVENC probe unavailable; using CPU libx264 encoder.")
    return "libx264"


class VideoRenderer:
    """Renders 9:16 graded, watermarked, subtitled clips in a single FFmpeg pass."""

    def __init__(self, encoder_choice: VideoEncoderChoice = "auto") -> None:
        self._encoder_choice = encoder_choice
        self._resolved_encoder: str | None = None

    @property
    def encoder(self) -> str:
        if self._resolved_encoder is None:
            self._resolved_encoder = detect_working_encoder(self._encoder_choice)
        return self._resolved_encoder

    def extract_clip_audio(
        self,
        source_video: Path,
        trim_start_sec: float,
        duration_sec: float,
        output_wav: Path,
    ) -> Path:
        """Extract clean 16 kHz mono WAV audio slice for ultra-fast local Whisper transcription."""
        ffmpeg_bin, _ = check_ffmpeg_installed()
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{trim_start_sec:.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(source_video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_wav.exists():
            raise RenderError(f"Failed to extract WAV audio slice: {proc.stderr.strip()}")
        return output_wav

    def render_clip(
        self,
        source_video: Path,
        output_video: Path,
        crop_plan: CropPlan,
        trim_start_sec: float,
        duration_sec: float,
        work_dir: Path,
        output_width: int = 1080,
        output_height: int = 1920,
        output_fps: int = 30,
        color_preset: ColorPreset = "monolitic_warm",
        color_lut_path: Path | None = None,
        logo_path: Path | None = None,
        logo_opacity: float = 0.35,
        logo_scale_width: float = 0.10,
        logo_position: LogoPosition = "center",
        ass_subtitle_path: Path | None = None,
        max_file_size_mb: float = 48.0,
    ) -> tuple[Path, str]:
        """Render final vertical MP4 clip using FFmpeg and return `(output_path, encoder_used)`."""
        ffmpeg_bin, _ = check_ffmpeg_installed()
        probe = probe_video(source_video)
        encoder = self.encoder

        work_dir.mkdir(parents=True, exist_ok=True)
        output_video.parent.mkdir(parents=True, exist_ok=True)

        use_logo = logo_path is not None and logo_path.exists() and logo_opacity > 0.0

        # Copy ASS file into work_dir so FFmpeg reads a plain relative filename (avoids Windows C:\ escaping issues)
        ass_rel_name: str | None = None
        if ass_subtitle_path is not None and ass_subtitle_path.exists():
            ass_rel_name = "captions.ass"
            target_ass = work_dir / ass_rel_name
            if ass_subtitle_path.resolve() != target_ass.resolve():
                shutil.copy2(ass_subtitle_path, target_ass)

        filter_graph = build_filter_complex(
            crop_plan=crop_plan,
            output_width=output_width,
            output_height=output_height,
            output_fps=output_fps,
            color_preset=color_preset,
            color_lut_path=color_lut_path,
            has_logo=use_logo,
            logo_opacity=logo_opacity,
            logo_scale_width=logo_scale_width,
            logo_position=logo_position,
            ass_subtitle_filename=ass_rel_name,
        )

        filter_script = work_dir / "filter_complex.txt"
        filter_script.write_text(filter_graph, encoding="utf-8")

        max_bitrate_kbps = compute_max_video_bitrate_kbps(
            duration_sec=duration_sec,
            max_file_size_mb=max_file_size_mb,
        )

        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{trim_start_sec:.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(source_video.resolve()),
        ]
        if use_logo and logo_path is not None:
            cmd.extend(["-i", str(logo_path.resolve())])

        cmd.extend(
            [
                "-filter_complex_script",
                str(filter_script.resolve()),
                "-map",
                "[vout]",
            ]
        )

        if probe.has_audio:
            cmd.extend(
                [
                    "-map",
                    "0:a:0?",
                    "-af",
                    "loudnorm=I=-14:TP=-1.5:LRA=11",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-ar",
                    "48000",
                ]
            )
        else:
            cmd.append("-an")

        if encoder == "h264_nvenc":
            cmd.extend(
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p5",
                    "-rc",
                    "vbr",
                    "-cq",
                    "21",
                    "-b:v",
                    "0",
                    "-maxrate",
                    f"{max_bitrate_kbps}k",
                    "-bufsize",
                    f"{max_bitrate_kbps * 2}k",
                ]
            )
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-maxrate",
                    f"{max_bitrate_kbps}k",
                    "-bufsize",
                    f"{max_bitrate_kbps * 2}k",
                ]
            )

        cmd.extend(["-movflags", "+faststart", str(output_video.resolve())])

        proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_video.exists():
            raise RenderError(f"FFmpeg render failed ({encoder}): {proc.stderr.strip()}")

        logger.info(
            "Rendered %s (%.2f MB) via %s",
            output_video.name,
            output_video.stat().st_size / (1024 * 1024),
            encoder,
        )
        return output_video, encoder
