# ClipForge

**AI-powered YouTube-to-Shorts automated clipping pipeline** with ultra-low-cost OpenAI viral detection, local GPU word-level transcription (`faster-whisper`), scene-aware YuNet face-tracked 9:16 reframing, cinematic color grading, centered low-opacity watermark compositing, NVENC hardware encoding, and a 100%-automated Telegram bot.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FFmpeg NVENC](https://img.shields.io/badge/FFmpeg-NVENC%20GPU-007808?logo=ffmpeg&logoColor=white)
![CI](https://github.com/Iawnc/clipforge/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

---

## Live Demo & Output Vibe

ClipForge transforms long-form YouTube podcasts, talks, and interviews into ready-to-post vertical 9:16 Shorts directly from Telegram:

- **Input:** Send any YouTube link (e.g., `https://youtu.be/VIDEO_ID` or `https://youtu.be/VIDEO_ID 5`) to your Telegram bot.
- **Output:** Receives each rendered 1080×1920 MP4 clip as soon as it finishes, styled with:
  - Jitter-free active-speaker 9:16 framing
  - Warm dark-cinematic color grade (`monolitic_warm`, or custom `.cube` LUT)
  - Subtle centered low-opacity transparent PNG watermark
  - Minimalist 2–4 word burned-in captions generated locally on GPU (zero Whisper API cost)
  - Copy-paste caption with hook title, hashtags, viral score, and timestamps

> **Screenshots / Demo GIF:** Replace this callout with a side-by-side before/after screenshot or short Telegram demo recording after your first live run.

---

## Architecture

```mermaid
flowchart LR
    TG["Telegram User\n(YouTube URL)"] --> BOT["Telegram Bot\n+ Async GPU Queue"]
    BOT --> META["yt-dlp Metadata\n& Transcript Fetch"]
    META -->|Captions found| AI["OpenAI Responses API\n(Structured Outputs)"]
    META -->|No YT captions| WH1["Local faster-whisper\n(Audio Fallback)"]
    WH1 --> AI
    AI -->|"Ranked Timestamps\n+ Titles & Hashtags"| DL["yt-dlp Partial Section\nDownloader"]
    DL --> CV["OpenCV YuNet Face Tracker\n+ Scene Cut & Dead-Zone EMA"]
    DL --> WH2["Local faster-whisper GPU\n(Word-Level Timestamps)"]
    WH2 --> ASS["Minimalist ASS\nCaption Builder"]
    CV --> FF["Single-Pass FFmpeg\n(Dynamic Crop + LUT/Grade\n+ Logo + ASS + -14 LUFS\n+ h264_nvenc)"]
    ASS --> FF
    FF -->|Streamed MP4 < 48MB| TG
```

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **Runtime & Packaging** | Python 3.12+ + `uv` | Fast, deterministic lockfile & isolated venv management |
| **Bot & Concurrency** | `python-telegram-bot` + `asyncio.Queue` | Native async updates, long upload timeouts, VRAM-safe job serialization |
| **AI Viral Detection** | OpenAI Responses API (`gpt-4.1-mini`, Structured Outputs) | Strict Pydantic JSON schema; ~\$0.002–\$0.006 per 1-hour video |
| **Speech-to-Text** | `faster-whisper` (`large-v3-turbo` on CUDA / CPU fallback) | Free local GPU transcription with pinpoint word-level timestamps & VAD |
| **Computer Vision** | OpenCV `FaceDetectorYN` (YuNet ONNX) + HSV scene cuts | Lightweight (~228 KB), 5-landmark gaze centering, dead-zone jitter suppression |
| **Video Engine** | FFmpeg (`-filter_complex_script`, `h264_nvenc` / `libx264`) | Single-pass dynamic crop, grading, watermark, ASS burn-in & `-14 LUFS` audio |
| **Validation & Quality** | Pydantic v2, `ruff`, `mypy --strict`, `pytest`, GitHub Actions | Strict static typing, automated smoke/unit tests, reproducible Docker builds |

---

## Quick Start (Local Setup)

### Prerequisites
- **Python 3.12+** & [`uv`](https://docs.astral.sh/uv/)
- **FFmpeg & ffprobe** on `PATH` (with `libass` and optionally NVIDIA NVENC)
- An **OpenAI API key** and a **Telegram Bot token** (from `@BotFather`)

### 1. Clone & Install

```bash
git clone https://github.com/Iawnc/clipforge.git
cd clipforge

# With NVIDIA GPU acceleration (RTX / CUDA 12 libraries):
uv sync --extra cuda

# Or CPU-only installation:
uv sync
```

### 2. Configure `.env` and Logo

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, and TELEGRAM_ALLOWED_USER_IDS
```

Drop your transparent PNG watermark at `assets/logo.png` (or generate a minimalist monogram placeholder):

```bash
uv run clipforge generate-logo --top MN --bottom LT --output assets/logo.png
```

### 3. Verify Hardware & Run

```bash
# Run full preflight diagnostics (FFmpeg, NVENC GPU, CUDA Whisper, keys, logo)
uv run clipforge check

# Launch the 100%-automated Telegram bot
uv run clipforge bot

# Or test a single YouTube video directly from the terminal
uv run clipforge clip "https://youtu.be/VIDEO_ID" --max-clips 3 --preset monolitic_warm
```

### 4. Run Tests & Static Checks

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest
```

### 5. Docker (Optional)

```bash
docker compose up --build -d
```

---

## Key Engineering Highlights

1. **60% OpenAI Token Compression & Exact Cost Telemetry**: Micro-segmented YouTube auto-captions are compacted into ~15s timestamped windows and parsed via OpenAI `responses.parse()` with strict Pydantic schemas, sentence-boundary snapping, and overlap deduplication.
2. **Partial Section Downloading (`yt-dlp --download-sections`)**: Downloads only the AI-selected windows (+1.5s buffer) instead of pulling multi-gigabyte 2-hour source videos, with automatic fallback if a stream rejects range requests.
3. **Jitter-Free Dynamic 9:16 Reframing in Pure FFmpeg**: Combines HSV histogram scene-cut detection, 5-landmark YuNet gaze centering, dead-zone + EMA smoothing, and Ramer-Douglas-Peucker simplification compiled into an $O(\log N)$ binary-tree FFmpeg `crop` expression — zero frame re-piping and rock-solid A/V sync.
4. **Zero-Cost Local GPU Subtitles**: Runs `faster-whisper` only on the short cut WAV slices (~1–2s per clip on an RTX 4050) for accurate Romanian/multilingual word timings, rendered as minimalist ASS captions positioned cleanly below the centered watermark.
5. **Telegram Production Guardrails**: Dynamic H.264 bitrate capping guarantees outputs stay under Telegram's 50 MB Bot API ceiling, paired with user allowlisting (`TELEGRAM_ALLOWED_USER_IDS`), live status edits, and immediate clip-by-clip streaming delivery.
