"""Async Telegram bot with GPU-safe job queue and live progress reporting."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shutil
from dataclasses import dataclass
from typing import Any, cast

from telegram import Update
from telegram.error import BadRequest, TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from clipforge.config import Settings
from clipforge.exceptions import ClipForgeError
from clipforge.media.renderer import COLOR_PRESET_FILTERS
from clipforge.media.youtube import extract_youtube_url_from_text, format_timestamp
from clipforge.models import ColorPreset, RenderedClip
from clipforge.pipeline.orchestrator import ClipForgePipeline

logger = logging.getLogger(__name__)

_COUNT_ARG_RE = re.compile(r"(?:^|\s)(\d{1,2})(?:\s|$)")


@dataclass(frozen=True)
class ClipJob:
    """Queued video processing request originating from a Telegram chat."""

    chat_id: int
    status_message_id: int
    url: str
    max_clips: int
    color_preset: ColorPreset


def parse_clip_count(text: str, default_count: int) -> int:
    """Extract optional requested clip count (1..10) from message text alongside a URL."""
    cleaned = re.sub(r"https?://\S+", "", text).strip()
    match = _COUNT_ARG_RE.search(cleaned)
    if not match:
        return default_count
    return max(1, min(10, int(match.group(1))))


def format_clip_telegram_caption(clip: RenderedClip) -> str:
    """Format ready-to-post Telegram video caption (under Telegram's 1024-char limit)."""
    cand = clip.candidate
    start_lbl = format_timestamp(cand.start_sec)
    end_lbl = format_timestamp(cand.end_sec)
    copy_caption = cand.formatted_caption()
    lines = [
        copy_caption,
        "",
        f"⏱ {start_lbl}–{end_lbl} ({clip.duration_sec:.0f}s) | ⭐ {cand.viral_score}/10 | 🎞 {clip.encoder_used}",
    ]
    if cand.hook_reason:
        lines.append(f"💡 {cand.hook_reason}")
    text = "\n".join(lines)
    return text[:1020] + "..." if len(text) > 1024 else text


class ClipForgeTelegramBot:
    """Manages Telegram bot handlers and a serialized background GPU worker queue."""

    def __init__(self, settings: Settings, pipeline: ClipForgePipeline | None = None) -> None:
        self._settings = settings
        self._pipeline = pipeline or ClipForgePipeline(settings)
        self._active_preset: ColorPreset = settings.color_preset
        self._queue: asyncio.Queue[ClipJob] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._active_job: ClipJob | None = None

    def _is_authorized(self, update: Update) -> bool:
        allowed = self._settings.telegram_allowed_user_ids
        if not allowed:
            return True
        user = update.effective_user
        return user is not None and user.id in allowed

    async def _reject_if_unauthorized(self, update: Update) -> bool:
        if self._is_authorized(update):
            return False
        user_id = update.effective_user.id if update.effective_user else "unknown"
        logger.warning("Blocked unauthorized Telegram user: %s", user_id)
        if update.effective_message:
            await update.effective_message.reply_text(
                f"⛔ Acces restricționat. ID-ul tău Telegram este `{user_id}`.",
                parse_mode="Markdown",
            )
        return True

    async def handle_start(self, update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._reject_if_unauthorized(update) or not update.effective_message:
            return
        msg = (
            "🎬 *ClipForge* — YouTube → Shorts 9:16 automat pe GPU\n\n"
            "Trimite-mi direct un link de YouTube și îți întorc automat clipurile tăiate 9:16 "
            "cu face-tracking, color grading, logo și subtitrări + titlu & hashtag-uri.\n\n"
            "*Exemple:*\n"
            "• `https://youtu.be/VIDEO_ID` (implicit "
            f"{self._settings.default_max_clips} clipuri)\n"
            "• `https://youtu.be/VIDEO_ID 5` (cere exact 5 clipuri)\n\n"
            "*Comenzi:*\n"
            "• `/preset <monolitic_warm|cinematic_cold|punchy|none>`\n"
            "• `/status` — starea GPU, preset și coadă"
        )
        await update.effective_message.reply_text(msg, parse_mode="Markdown")

    async def handle_status(self, update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._reject_if_unauthorized(update) or not update.effective_message:
            return
        logo_ok = self._settings.logo_path is not None and self._settings.logo_path.exists()
        active_str = "Da (procesează un video)" if self._active_job else "Liber"
        msg = (
            "📊 *Status ClipForge*\n"
            f"• Worker: `{active_str}`\n"
            f"• Coadă în așteptare: `{self._queue.qsize()}`\n"
            f"• Encoder video: `{self._pipeline.renderer.encoder}`\n"
            f"• Model OpenAI: `{self._settings.openai_model}`\n"
            f"• Whisper local: `{self._settings.whisper_model}` (`{self._settings.whisper_device}`)\n"
            f"• Preset culori: `{self._active_preset}`\n"
            f"• Logo: `{'Activ' if logo_ok else 'Lipsă'}` (opacitate `{int(self._settings.logo_opacity * 100)}%`)\n"
            f"• Subtitrări: `{'Activate' if self._settings.subtitles_enabled else 'Dezactivate'}`"
        )
        await update.effective_message.reply_text(msg, parse_mode="Markdown")

    async def handle_preset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._reject_if_unauthorized(update) or not update.effective_message:
            return
        valid_presets = list(COLOR_PRESET_FILTERS.keys())
        if not context.args:
            await update.effective_message.reply_text(
                f"Preset curent: `{self._active_preset}`\n"
                f"Disponibile: `{', '.join(valid_presets)}`\n"
                "Folosește: `/preset monolitic_warm`",
                parse_mode="Markdown",
            )
            return

        requested = context.args[0].strip().lower()
        if requested not in COLOR_PRESET_FILTERS:
            await update.effective_message.reply_text(
                f"❌ Preset necunoscut `{requested}`. Alege din: `{', '.join(valid_presets)}`",
                parse_mode="Markdown",
            )
            return

        self._active_preset = cast(ColorPreset, requested)
        await update.effective_message.reply_text(
            f"✅ Preset de culori schimbat în `{self._active_preset}`.",
            parse_mode="Markdown",
        )

    async def handle_message(self, update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._reject_if_unauthorized(update) or not update.effective_message:
            return
        text = update.effective_message.text or ""
        url = extract_youtube_url_from_text(text)
        if not url:
            await update.effective_message.reply_text(
                "Trimite un link valid de YouTube (ex. `https://youtu.be/...`).",
                parse_mode="Markdown",
            )
            return

        max_clips = parse_clip_count(text, self._settings.default_max_clips)
        queue_pos = self._queue.qsize() + (1 if self._active_job else 0)
        initial_text = (
            f"📥 Adăugat în coadă (#{queue_pos + 1}) — voi genera până la {max_clips} clipuri..."
            if queue_pos > 0
            else f"🚀 Pornesc procesarea ({max_clips} clipuri, preset `{self._active_preset}`)..."
        )
        status_msg = await update.effective_message.reply_text(initial_text)
        job = ClipJob(
            chat_id=update.effective_message.chat_id,
            status_message_id=status_msg.message_id,
            url=url,
            max_clips=max_clips,
            color_preset=self._active_preset,
        )
        await self._queue.put(job)

    async def _safe_edit_status(
        self, app: Application[Any, Any, Any, Any, Any, Any], job: ClipJob, text: str
    ) -> None:
        try:
            await app.bot.edit_message_text(
                chat_id=job.chat_id,
                message_id=job.status_message_id,
                text=text,
            )
        except BadRequest as exc:
            if "message is not modified" not in str(exc).lower():
                logger.debug("Could not edit status message: %s", exc)
        except TelegramError as exc:
            logger.debug("Telegram status edit error: %s", exc)

    async def _worker_loop(
        self, app: Application[Any, Any, Any, Any, Any, Any]
    ) -> None:
        logger.info("ClipForge GPU job worker started.")
        while True:
            job = await self._queue.get()
            self._active_job = job
            delivered_count = 0
            output_parent_to_clean = None

            async def _on_progress(stage_msg: str, current_job: ClipJob = job) -> None:
                await self._safe_edit_status(app, current_job, stage_msg)

            async def _on_clip_ready(clip: RenderedClip, current_job: ClipJob = job) -> None:
                nonlocal delivered_count, output_parent_to_clean
                output_parent_to_clean = clip.output_path.parent
                caption = format_clip_telegram_caption(clip)
                size_mb = clip.file_size_bytes / (1024 * 1024)
                if size_mb > 49.5:
                    await app.bot.send_message(
                        chat_id=current_job.chat_id,
                        text=f"⚠️ Clipul #{clip.index} depășește 50 MB ({size_mb:.1f} MB) și nu a putut fi trimis pe Telegram.",
                    )
                    return

                await app.bot.send_video(
                    chat_id=current_job.chat_id,
                    video=clip.output_path,
                    caption=caption,
                    supports_streaming=True,
                    width=self._settings.output_width,
                    height=self._settings.output_height,
                    duration=int(round(clip.duration_sec)),
                    filename=clip.output_path.name,
                )
                delivered_count += 1

            try:
                result = await self._pipeline.process_video(
                    url_or_id=job.url,
                    max_clips=job.max_clips,
                    color_preset=job.color_preset,
                    on_progress=_on_progress,
                    on_clip_ready=_on_clip_ready,
                )
                summary = (
                    f"✅ Gata! {delivered_count} clipuri livrate din:\n"
                    f"«{result.metadata.title}»\n"
                    f"⏱ {result.elapsed_sec:.0f}s total | 💸 ~${result.estimated_openai_cost_usd:.4f} OpenAI"
                )
                await self._safe_edit_status(app, job, summary)
            except ClipForgeError as exc:
                logger.error("Pipeline error for %s: %s", job.url, exc)
                await self._safe_edit_status(app, job, f"❌ Eroare la procesare:\n{exc}")
            except Exception as exc:
                logger.exception("Unexpected worker error for %s", job.url)
                await self._safe_edit_status(
                    app, job, f"❌ Eroare neașteptată: {type(exc).__name__}: {exc}"
                )
            finally:
                if (
                    not self._settings.keep_output_files
                    and output_parent_to_clean is not None
                    and output_parent_to_clean.exists()
                ):
                    shutil.rmtree(output_parent_to_clean, ignore_errors=True)
                self._active_job = None
                self._queue.task_done()

    async def _post_init(
        self, app: Application[Any, Any, Any, Any, Any, Any]
    ) -> None:
        self._worker_task = asyncio.create_task(self._worker_loop(app))

    async def _post_shutdown(
        self, _app: Application[Any, Any, Any, Any, Any, Any]
    ) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task

    def run(self) -> None:
        """Start the Telegram polling bot synchronously."""
        token = self._settings.require_telegram_token()
        # Validate OpenAI key upfront so users get fast feedback on startup
        self._settings.require_openai_key()
        self._settings.ensure_directories()

        if not self._settings.telegram_allowed_user_ids:
            logger.warning(
                "TELEGRAM_ALLOWED_USER_IDS is empty — anyone who finds this bot can trigger jobs. "
                "Set your Telegram user ID in `.env` for private use."
            )

        app = (
            Application.builder()
            .token(token)
            .connect_timeout(30.0)
            .read_timeout(120.0)
            .write_timeout(180.0)
            .post_init(self._post_init)
            .post_shutdown(self._post_shutdown)
            .build()
        )

        app.add_handler(CommandHandler(["start", "help"], self.handle_start))
        app.add_handler(CommandHandler("status", self.handle_status))
        app.add_handler(CommandHandler("preset", self.handle_preset))
        app.add_handler(CommandHandler("clips", self.handle_message))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))

        logger.info("ClipForge Telegram bot is online (polling). Press Ctrl+C to stop.")
        app.run_polling(allowed_updates=Update.ALL_TYPES)
