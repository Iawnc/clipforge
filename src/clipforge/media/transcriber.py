"""Local GPU/CPU speech-to-text transcription via faster-whisper."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Any

from clipforge.exceptions import TranscriptionError
from clipforge.models import TranscriptSegment, WordTimestamp

logger = logging.getLogger(__name__)

_DLL_HANDLES: list[Any] = []
_CUDA_DLLS_REGISTERED = False


def register_windows_cuda_dlls() -> list[Path]:
    """Register pip-installed NVIDIA cuBLAS/cuDNN DLL folders on Windows."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED or sys.platform != "win32":
        return []

    added: list[Path] = []
    candidate_roots = [Path(p) for p in sys.path if p and "site-packages" in p.lower()]
    seen: set[Path] = set()

    for root in candidate_roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            resolved = bin_dir.resolve()
            if not resolved.is_dir() or resolved in seen:
                continue
            seen.add(resolved)
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(str(resolved)))
                except OSError:
                    continue
            current_path = os.environ.get("PATH", "")
            if str(resolved) not in current_path:
                os.environ["PATH"] = f"{resolved}{os.pathsep}{current_path}"
            added.append(resolved)

    _CUDA_DLLS_REGISTERED = True
    if added:
        logger.debug("Registered %d NVIDIA CUDA DLL directories", len(added))
    return added


def detect_cuda_available() -> bool:
    """Safely probe whether CTranslate2 and required CUDA 12 runtime DLLs are usable."""
    register_windows_cuda_dlls()
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) <= 0:
            return False
    except Exception:
        return False

    if sys.platform == "win32":
        # CTranslate2 loads cuBLAS 12 lazily at inference time; verify it is loadable upfront
        try:
            ctypes.WinDLL("cublas64_12.dll")
        except OSError:
            return False

    return True


class LocalTranscriber:
    """Lazy-loading local faster-whisper transcriber with automatic GPU -> CPU fallback."""

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
        cache_dir: Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._requested_compute_type = compute_type
        self._cache_dir = cache_dir
        self._model: Any = None
        self._active_device: str = "unloaded"

    @property
    def active_device(self) -> str:
        return self._active_device

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        device = self._requested_device.lower()
        compute = self._requested_compute_type.lower()

        if device == "auto":
            device = "cuda" if detect_cuda_available() else "cpu"

        if compute == "auto":
            compute = "int8_float16" if device == "cuda" else "int8"
        return device, compute

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        register_windows_cuda_dlls()
        from faster_whisper import WhisperModel

        device, compute_type = self._resolve_device_and_compute()
        download_root = str(self._cache_dir) if self._cache_dir is not None else None

        try:
            logger.info(
                "Loading faster-whisper model '%s' on %s (%s)...",
                self._model_name,
                device,
                compute_type,
            )
            self._model = WhisperModel(
                self._model_name,
                device=device,
                compute_type=compute_type,
                download_root=download_root,
            )
            self._active_device = device
            return self._model
        except Exception as exc:
            if device == "cuda":
                logger.warning(
                    "CUDA Whisper initialization failed (%s); falling back to CPU int8.",
                    exc,
                )
                try:
                    self._model = WhisperModel(
                        self._model_name,
                        device="cpu",
                        compute_type="int8",
                        download_root=download_root,
                    )
                    self._active_device = "cpu"
                    return self._model
                except Exception as cpu_exc:
                    raise TranscriptionError(
                        f"Failed to load Whisper model on both CUDA and CPU: {cpu_exc}"
                    ) from cpu_exc
            raise TranscriptionError(f"Failed to load Whisper model: {exc}") from exc

    def _force_cpu_model(self) -> Any:
        from faster_whisper import WhisperModel

        download_root = str(self._cache_dir) if self._cache_dir is not None else None
        self._model = WhisperModel(
            self._model_name,
            device="cpu",
            compute_type="int8",
            download_root=download_root,
        )
        self._active_device = "cpu"
        return self._model

    def transcribe_words(
        self,
        media_path: Path,
        language: str | None = None,
    ) -> tuple[list[WordTimestamp], str]:
        """Transcribe a short clip and return precise word-level timestamps."""
        if not media_path.exists():
            raise TranscriptionError(f"Media file not found for transcription: {media_path}")

        model = self._get_model()
        lang_arg = language.strip().lower() if language and language.strip() else None
        words: list[WordTimestamp] = []
        detected_lang = lang_arg or "ro"

        for attempt in range(2):
            try:
                segments_iter, info = model.transcribe(
                    str(media_path),
                    language=lang_arg,
                    beam_size=5,
                    word_timestamps=True,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                )
                words = []
                for seg in segments_iter:
                    seg_words = getattr(seg, "words", None) or []
                    for w in seg_words:
                        text = str(getattr(w, "word", "")).strip()
                        if not text:
                            continue
                        start = max(0.0, float(getattr(w, "start", 0.0)))
                        end = max(start + 0.05, float(getattr(w, "end", start + 0.1)))
                        words.append(WordTimestamp(text=text, start=start, end=end))
                detected_lang = str(getattr(info, "language", lang_arg or "ro"))
                break
            except Exception as exc:
                if attempt == 0 and self._active_device == "cuda":
                    logger.warning("CUDA transcription error (%s); retrying on CPU int8.", exc)
                    model = self._force_cpu_model()
                    continue
                raise TranscriptionError(
                    f"Word transcription failed on {media_path.name}: {exc}"
                ) from exc

        logger.info(
            "Transcribed %d word timestamps (%s) on %s",
            len(words),
            detected_lang,
            self._active_device,
        )
        return words, detected_lang

    def transcribe_segments(
        self,
        media_path: Path,
        language: str | None = None,
    ) -> tuple[list[TranscriptSegment], str]:
        """Transcribe full audio into sentence segments as a fallback when YouTube lacks captions."""
        if not media_path.exists():
            raise TranscriptionError(f"Audio file not found for transcription: {media_path}")

        model = self._get_model()
        lang_arg = language.strip().lower() if language and language.strip() else None
        result: list[TranscriptSegment] = []
        detected_lang = lang_arg or "ro"

        for attempt in range(2):
            try:
                segments_iter, info = model.transcribe(
                    str(media_path),
                    language=lang_arg,
                    beam_size=5,
                    word_timestamps=False,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 400},
                )
                result = []
                for seg in segments_iter:
                    text = str(getattr(seg, "text", "")).strip()
                    if not text:
                        continue
                    start = max(0.0, float(getattr(seg, "start", 0.0)))
                    end = max(start + 0.1, float(getattr(seg, "end", start + 0.5)))
                    result.append(
                        TranscriptSegment(start=start, duration=round(end - start, 3), text=text)
                    )
                detected_lang = str(getattr(info, "language", lang_arg or "ro"))
                break
            except Exception as exc:
                if attempt == 0 and self._active_device == "cuda":
                    logger.warning("CUDA transcription error (%s); retrying on CPU int8.", exc)
                    model = self._force_cpu_model()
                    continue
                raise TranscriptionError(f"Full audio transcription failed: {exc}") from exc

        if not result:
            raise TranscriptionError("Local Whisper produced no speech segments.")
        return result, detected_lang
