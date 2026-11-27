"""Domain-specific exception hierarchy for ClipForge."""


class ClipForgeError(Exception):
    """Base exception for all ClipForge errors."""


class InvalidYouTubeURLError(ClipForgeError):
    """Raised when an input string is not a valid YouTube video URL."""


class TranscriptError(ClipForgeError):
    """Raised when fetching or generating a video transcript fails."""


class DownloadError(ClipForgeError):
    """Raised when yt-dlp fails to download video or audio media."""


class ViralDetectionError(ClipForgeError):
    """Raised when OpenAI viral clip selection fails or returns invalid data."""


class TranscriptionError(ClipForgeError):
    """Raised when local faster-whisper transcription fails."""


class FaceTrackingError(ClipForgeError):
    """Raised when face detection or reframing analysis fails."""


class RenderError(ClipForgeError):
    """Raised when FFmpeg rendering or probing fails."""
