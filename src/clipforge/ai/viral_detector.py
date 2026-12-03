"""OpenAI-powered viral moment detector using Structured Outputs."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from openai import AsyncOpenAI

from clipforge.exceptions import ViralDetectionError
from clipforge.media.youtube import compact_transcript_for_llm
from clipforge.models import (
    TranscriptSegment,
    VideoMetadata,
    ViralClipCandidate,
    ViralMomentsResponse,
)

logger = logging.getLogger(__name__)

# Approximate per-1M-token USD pricing for quick cost observability
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
}

_SYSTEM_PROMPT = """\
You are an elite short-form viral video editor specializing in YouTube Shorts, TikTok, and Instagram Reels.
Given a timestamped video transcript, identify the strongest standalone viral moments.

Rules:
1. Each clip MUST start with an immediate hook (a bold statement, emotional insight, provocative question, counterintuitive lesson, or compelling story beat) within the first 3 seconds.
2. Each clip MUST be completely self-contained: begin at the start of a thought and end on a clear, impactful punchline or conclusion — NEVER cut mid-sentence.
3. Respect the requested duration range strictly ({min_sec}s to {max_sec}s).
4. Use exact numeric timestamps in seconds matching the `[MM:SS | XXX.Xs]` markers in the transcript.
5. Clips MUST NOT overlap each other.
6. Write each `title` and `hashtags` (2 to 4 concise relevant tags) in the SAME language as the transcript (e.g., Romanian if the transcript is Romanian, English if English). Keep titles short, intriguing, and ready to paste as a social caption (no clickbait emojis spam).
7. Score honestly from 1 to 10 based on retention, emotional resonance, and shareability. Return up to {max_clips} highest-scoring clips.
"""


@dataclass(frozen=True)
class DetectionReport:
    """Result of OpenAI viral detection including usage cost telemetry."""

    clips: list[ViralClipCandidate]
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate OpenAI API call cost in USD for observability."""
    in_price, out_price = _MODEL_PRICING_PER_1M.get(model, (0.40, 1.60))
    return (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price


def chunk_transcript_segments(
    segments: list[TranscriptSegment],
    max_chunk_duration_sec: float = 2400.0,
    overlap_sec: float = 90.0,
) -> list[list[TranscriptSegment]]:
    """Split very long transcripts (>40 min) into overlapping chunks for accurate detection."""
    if not segments:
        return []

    total_span = segments[-1].end - segments[0].start
    if total_span <= max_chunk_duration_sec:
        return [segments]

    chunks: list[list[TranscriptSegment]] = []
    window_start = segments[0].start
    max_end = segments[-1].end

    while window_start < max_end:
        window_end = window_start + max_chunk_duration_sec
        chunk = [s for s in segments if s.end >= window_start and s.start <= window_end]
        if chunk:
            chunks.append(chunk)
        if window_end >= max_end:
            break
        window_start = window_end - overlap_sec

    return chunks


def snap_to_transcript_boundaries(
    candidate: ViralClipCandidate,
    segments: list[TranscriptSegment],
    tolerance_sec: float = 2.5,
) -> ViralClipCandidate:
    """Snap AI timestamps to nearest transcript segment boundaries to avoid mid-word cuts."""
    if not segments:
        return candidate

    best_start = candidate.start_sec
    best_start_dist = tolerance_sec + 1.0
    for seg in segments:
        dist = abs(seg.start - candidate.start_sec)
        if dist <= tolerance_sec and dist < best_start_dist:
            best_start = seg.start
            best_start_dist = dist

    best_end = candidate.end_sec
    best_end_dist = tolerance_sec + 1.0
    for seg in segments:
        dist = abs(seg.end - candidate.end_sec)
        if dist <= tolerance_sec and dist < best_end_dist:
            best_end = seg.end
            best_end_dist = dist

    if best_end <= best_start + 5.0:
        return candidate

    return candidate.model_copy(update={"start_sec": round(best_start, 2), "end_sec": round(best_end, 2)})


def _overlap_ratio(a: ViralClipCandidate, b: ViralClipCandidate) -> float:
    inter_start = max(a.start_sec, b.start_sec)
    inter_end = min(a.end_sec, b.end_sec)
    inter = max(0.0, inter_end - inter_start)
    if inter <= 0.0:
        return 0.0
    shortest = min(a.duration_sec, b.duration_sec)
    return inter / shortest if shortest > 0.0 else 0.0


def postprocess_candidates(
    candidates: list[ViralClipCandidate],
    segments: list[TranscriptSegment],
    video_duration_sec: float,
    min_duration_sec: int,
    max_duration_sec: int,
    max_clips: int,
) -> list[ViralClipCandidate]:
    """Validate, boundary-snap, clamp, deduplicate, and rank viral candidates."""
    cleaned: list[ViralClipCandidate] = []
    min_allowed = max(8.0, min_duration_sec * 0.65)
    max_allowed = max_duration_sec * 1.25

    for raw in candidates:
        start = max(0.0, raw.start_sec)
        end = min(video_duration_sec, raw.end_sec) if video_duration_sec > 0 else raw.end_sec
        if end <= start:
            continue

        adjusted = raw.model_copy(update={"start_sec": round(start, 2), "end_sec": round(end, 2)})
        adjusted = snap_to_transcript_boundaries(adjusted, segments)

        if video_duration_sec > 0:
            adjusted = adjusted.model_copy(
                update={
                    "start_sec": max(0.0, adjusted.start_sec),
                    "end_sec": min(video_duration_sec, adjusted.end_sec),
                }
            )

        dur = adjusted.duration_sec
        if dur < min_allowed:
            continue
        if dur > max_allowed:
            adjusted = adjusted.model_copy(
                update={"end_sec": round(adjusted.start_sec + max_duration_sec, 2)}
            )
        cleaned.append(adjusted)

    # Sort best viral score first, then earlier timestamp for determinism
    cleaned.sort(key=lambda c: (-c.viral_score, c.start_sec))

    # Deduplicate overlapping windows
    selected: list[ViralClipCandidate] = []
    for cand in cleaned:
        if any(_overlap_ratio(cand, existing) > 0.30 for existing in selected):
            continue
        selected.append(cand)
        if len(selected) >= max_clips:
            break

    return selected


class ViralMomentDetector:
    """Identifies high-retention viral moments from transcripts using OpenAI Structured Outputs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4.1-mini",
        base_url: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.strip() if base_url and base_url.strip() else None
        self._client = client or AsyncOpenAI(api_key=api_key, base_url=self._base_url)

    async def _call_llm(
        self,
        instructions: str,
        user_prompt: str,
    ) -> tuple[ViralMomentsResponse | None, int, int]:
        if self._base_url is None:
            response = await self._client.responses.parse(
                model=self._model,
                instructions=instructions,
                input=user_prompt,
                text_format=ViralMomentsResponse,
                temperature=0.3,
            )
            usage = getattr(response, "usage", None)
            in_tok = int(getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
            out_tok = int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
            return response.output_parsed, in_tok, out_tok

        # OpenAI-compatible providers (Gemini free tier, Groq, OpenRouter, Ollama)
        completion = await self._client.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_prompt},
            ],
            response_format=ViralMomentsResponse,
            temperature=0.3,
        )
        parsed = completion.choices[0].message.parsed if completion.choices else None
        comp_usage = getattr(completion, "usage", None)
        in_tok = int(getattr(comp_usage, "prompt_tokens", 0) or 0) if comp_usage is not None else 0
        out_tok = (
            int(getattr(comp_usage, "completion_tokens", 0) or 0) if comp_usage is not None else 0
        )
        return parsed, in_tok, out_tok

    async def detect(
        self,
        metadata: VideoMetadata,
        segments: list[TranscriptSegment],
        max_clips: int = 4,
        min_duration_sec: int = 25,
        max_duration_sec: int = 65,
    ) -> DetectionReport:
        """Analyze the transcript and return ranked, non-overlapping viral clips."""
        if not segments:
            raise ViralDetectionError("Cannot detect viral moments from an empty transcript.")

        chunks = chunk_transcript_segments(segments)
        instructions = _SYSTEM_PROMPT.format(
            min_sec=min_duration_sec,
            max_sec=max_duration_sec,
            max_clips=max_clips,
        )

        all_candidates: list[ViralClipCandidate] = []
        total_in = 0
        total_out = 0

        for idx, chunk in enumerate(chunks, start=1):
            compact_text = compact_transcript_for_llm(chunk)
            user_prompt = (
                f"Video Title: {metadata.title}\n"
                f"Channel: {metadata.channel or 'Unknown'}\n"
                f"Detected Language: {metadata.language}\n"
                f"Part: {idx}/{len(chunks)}\n\n"
                f"Transcript:\n{compact_text}"
            )
            try:
                parsed, in_tok, out_tok = await self._call_llm(instructions, user_prompt)
            except Exception as exc:
                raise ViralDetectionError(f"OpenAI viral detection request failed: {exc}") from exc

            if parsed is not None:
                all_candidates.extend(parsed.clips)
            total_in += in_tok
            total_out += out_tok

        video_duration = metadata.duration_sec or (segments[-1].end if segments else 0.0)
        final_clips = postprocess_candidates(
            candidates=all_candidates,
            segments=segments,
            video_duration_sec=video_duration,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            max_clips=max_clips,
        )
        if not final_clips:
            raise ViralDetectionError(
                "OpenAI did not find any valid viral moments matching the duration constraints."
            )

        cost = estimate_cost_usd(self._model, total_in, total_out)
        logger.info(
            "Selected %d viral clips via %s (%d in / %d out tokens, ~$%.5f)",
            len(final_clips),
            self._model,
            total_in,
            total_out,
            cost,
        )
        return DetectionReport(
            clips=final_clips,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=cost,
        )
