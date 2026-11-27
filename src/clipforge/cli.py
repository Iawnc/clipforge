"""Command-line entrypoint for ClipForge (`bot`, `clip`, `check`, `generate-logo`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import cast

from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.table import Table

from clipforge.bot.telegram_bot import ClipForgeTelegramBot
from clipforge.config import Settings, load_settings
from clipforge.logging_config import configure_logging
from clipforge.media.renderer import (
    COLOR_PRESET_FILTERS,
    check_ffmpeg_installed,
    detect_working_encoder,
)
from clipforge.media.transcriber import detect_cuda_available
from clipforge.models import ColorPreset, RenderedClip
from clipforge.pipeline.orchestrator import ClipForgePipeline

console = Console()
logger = logging.getLogger(__name__)


def generate_default_logo(output_path: Path, lines: tuple[str, str] = ("MN", "LT")) -> Path:
    """Create a crisp transparent stacked monogram PNG matching a minimalist Shorts watermark."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for candidate in ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(candidate, 96)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    top_text, bottom_text = lines
    for text, center_y in ((top_text, 76), (bottom_text, 174)):
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (size - text_w) / 2 - bbox[0]
        y = center_y - text_h / 2 - bbox[1]
        draw.text((x, y), text, font=font, fill=(255, 255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def _cmd_check(settings: Settings) -> int:
    table = Table(title="ClipForge System Preflight Check")
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Details")

    ok = True
    try:
        ffmpeg_path, _ = check_ffmpeg_installed()
        encoder = detect_working_encoder(settings.video_encoder)
        table.add_row("FFmpeg", "[green]OK[/green]", f"{ffmpeg_path} (encoder: {encoder})")
    except Exception as exc:
        ok = False
        table.add_row("FFmpeg", "[red]MISSING[/red]", str(exc))

    cuda_ok = detect_cuda_available()
    table.add_row(
        "CUDA / Whisper",
        "[green]GPU READY[/green]" if cuda_ok else "[yellow]CPU FALLBACK[/yellow]",
        f"model={settings.whisper_model}, device={settings.whisper_device}",
    )

    try:
        settings.require_openai_key()
        table.add_row("OpenAI API Key", "[green]SET[/green]", f"model={settings.openai_model}")
    except ValueError:
        table.add_row("OpenAI API Key", "[yellow]NOT SET[/yellow]", "Configure OPENAI_API_KEY in .env")

    try:
        settings.require_telegram_token()
        allowed = settings.telegram_allowed_user_ids
        scope = f"restricted to {len(allowed)} user(s)" if allowed else "open (set TELEGRAM_ALLOWED_USER_IDS)"
        table.add_row("Telegram Bot", "[green]SET[/green]", scope)
    except ValueError:
        table.add_row("Telegram Bot", "[yellow]NOT SET[/yellow]", "Configure TELEGRAM_BOT_TOKEN in .env")

    logo_ok = settings.logo_path is not None and settings.logo_path.exists()
    table.add_row(
        "Logo PNG",
        "[green]FOUND[/green]" if logo_ok else "[yellow]NOT FOUND[/yellow]",
        str(settings.logo_path or "disabled"),
    )

    console.print(table)
    return 0 if ok else 1


async def _cmd_clip_async(args: argparse.Namespace, settings: Settings) -> int:
    pipeline = ClipForgePipeline(settings)

    async def _progress(message: str) -> None:
        console.print(f"[cyan]{message}[/cyan]")

    async def _clip_ready(clip: RenderedClip) -> None:
        console.print(
            f"[green]✓ Clip #{clip.index}[/green] -> [bold]{clip.output_path}[/bold] "
            f"({clip.file_size_bytes / (1024 * 1024):.2f} MB, {clip.encoder_used})"
        )
        console.print(f"  Caption: {clip.candidate.formatted_caption()}")

    preset = cast(ColorPreset, args.preset) if args.preset else settings.color_preset
    out_dir = Path(args.output_dir) if args.output_dir else None

    result = await pipeline.process_video(
        url_or_id=args.url,
        max_clips=args.max_clips,
        color_preset=preset,
        subtitles_enabled=not args.no_subtitles if args.no_subtitles else None,
        output_dir=out_dir,
        on_progress=_progress,
        on_clip_ready=_clip_ready,
    )
    console.print(
        f"\n[bold green]Done![/bold green] Rendered {len(result.clips)} clip(s) in "
        f"{result.elapsed_sec:.1f}s (estimated OpenAI cost: ${result.estimated_openai_cost_usd:.5f})."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipforge",
        description="AI-powered YouTube-to-Shorts automated clipping pipeline & Telegram bot.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bot", help="Run the automated Telegram bot daemon.")
    sub.add_parser("check", help="Inspect FFmpeg, NVENC GPU, CUDA Whisper, and .env setup.")

    clip_p = sub.add_parser("clip", help="Process a single YouTube URL directly from the CLI.")
    clip_p.add_argument("url", help="YouTube URL or 11-character video ID.")
    clip_p.add_argument("--max-clips", type=int, default=None, help="Maximum number of clips.")
    clip_p.add_argument(
        "--preset",
        choices=list(COLOR_PRESET_FILTERS.keys()),
        default=None,
        help="Color grading preset.",
    )
    clip_p.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Disable local Whisper burned-in subtitles for this run.",
    )
    clip_p.add_argument("--output-dir", type=str, default=None, help="Directory for rendered clips.")

    logo_p = sub.add_parser("generate-logo", help="Generate a clean transparent watermark PNG.")
    logo_p.add_argument("--top", default="MN", help="Top monogram line (default: MN).")
    logo_p.add_argument("--bottom", default="LT", help="Bottom monogram line (default: LT).")
    logo_p.add_argument("--output", default="assets/logo.png", help="Output PNG path.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)

    if args.command == "check":
        sys.exit(_cmd_check(settings))
    elif args.command == "generate-logo":
        out = generate_default_logo(Path(args.output), (args.top, args.bottom))
        console.print(f"[green]Generated transparent logo at {out}[/green]")
        sys.exit(0)
    elif args.command == "bot":
        bot = ClipForgeTelegramBot(settings)
        bot.run()
    elif args.command == "clip":
        code = asyncio.run(_cmd_clip_async(args, settings))
        sys.exit(code)


if __name__ == "__main__":
    main()
