"""Tests for OpenAI viral detector post-processing, chunking, and mocked Responses API."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from clipforge.ai.viral_detector import (
    ViralMomentDetector,
    chunk_transcript_segments,
    estimate_cost_usd,
    postprocess_candidates,
)
from clipforge.models import (
    TranscriptSegment,
    VideoMetadata,
    ViralClipCandidate,
    ViralMomentsResponse,
)


def test_postprocess_snaps_deduplicates_and_ranks() -> None:
    segments = [
        TranscriptSegment(start=10.0, duration=15.0, text="A"),
        TranscriptSegment(start=25.0, duration=20.0, text="B"),
        TranscriptSegment(start=100.0, duration=35.0, text="C"),
    ]
    candidates = [
        ViralClipCandidate(
            start_sec=11.0,
            end_sec=44.0,
            viral_score=7,
            title="Overlap slab",
            hashtags=["credinta"],
        ),
        ViralClipCandidate(
            start_sec=10.5,
            end_sec=45.5,
            viral_score=9,
            title="Despre relatii",
            hashtags=["familie", "#credinta", "familie"],
        ),
        ViralClipCandidate(
            start_sec=101.0,
            end_sec=134.5,
            viral_score=8,
            title="Al doilea moment",
            hashtags=["viata"],
        ),
        ViralClipCandidate(
            start_sec=150.0,
            end_sec=154.0,  # too short -> filtered out
            viral_score=10,
            title="Prea scurt",
            hashtags=[],
        ),
    ]

    result = postprocess_candidates(
        candidates=candidates,
        segments=segments,
        video_duration_sec=200.0,
        min_duration_sec=25,
        max_duration_sec=65,
        max_clips=3,
    )
    assert len(result) == 2
    assert result[0].title == "Despre relatii"
    assert result[0].start_sec == 10.0
    assert result[0].end_sec == 45.0
    assert result[0].formatted_caption() == "Despre relatii #familie #credinta"
    assert result[1].title == "Al doilea moment"


def test_chunk_transcript_splits_long_videos() -> None:
    segments = [
        TranscriptSegment(start=float(i * 60), duration=55.0, text=f"Line {i}")
        for i in range(90)  # 90 minutes
    ]
    chunks = chunk_transcript_segments(segments, max_chunk_duration_sec=2400.0, overlap_sec=90.0)
    assert len(chunks) >= 2
    assert chunks[0][-1].end >= chunks[1][0].start


@pytest.mark.asyncio
async def test_viral_detector_calls_responses_parse() -> None:
    fake_parsed = ViralMomentsResponse(
        clips=[
            ViralClipCandidate(
                start_sec=20.0,
                end_sec=55.0,
                viral_score=9,
                title="Despre relatii",
                hashtags=["familie", "credinta"],
                hook_reason="Intrebare puternica din prima secunda",
            )
        ]
    )
    fake_response = SimpleNamespace(
        output_parsed=fake_parsed,
        usage=SimpleNamespace(input_tokens=2000, output_tokens=250),
    )
    fake_client = SimpleNamespace(
        responses=SimpleNamespace(parse=AsyncMock(return_value=fake_response))
    )

    detector = ViralMomentDetector(api_key="sk-test", model="gpt-4.1-mini", client=fake_client)  # type: ignore[arg-type]
    metadata = VideoMetadata(
        video_id="euzVu1fq4Qg",
        url="https://www.youtube.com/watch?v=euzVu1fq4Qg",
        title="Podcast",
        duration_sec=300.0,
        language="ro",
    )
    segments = [TranscriptSegment(start=20.0, duration=35.0, text="Test de vorbire")]

    report = await detector.detect(metadata=metadata, segments=segments, max_clips=2)
    assert len(report.clips) == 1
    assert report.input_tokens == 2000
    assert report.output_tokens == 250
    assert report.estimated_cost_usd == pytest.approx(estimate_cost_usd("gpt-4.1-mini", 2000, 250))


@pytest.mark.asyncio
async def test_viral_detector_supports_openai_compatible_base_url() -> None:
    fake_parsed = ViralMomentsResponse(
        clips=[
            ViralClipCandidate(
                start_sec=30.0,
                end_sec=65.0,
                viral_score=8,
                title="Lectie de credinta",
                hashtags=["credinta", "ortodoxie"],
            )
        ]
    )
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=fake_parsed))],
        usage=SimpleNamespace(prompt_tokens=1500, completion_tokens=180),
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=AsyncMock(return_value=fake_completion)))
    )

    detector = ViralMomentDetector(
        api_key="test-key",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        client=fake_client,  # type: ignore[arg-type]
    )
    metadata = VideoMetadata(
        video_id="kI0yvlEwkV8",
        url="https://www.youtube.com/watch?v=kI0yvlEwkV8",
        title="Sfânta Agafia",
        duration_sec=1972.0,
        language="ro",
    )
    segments = [TranscriptSegment(start=30.0, duration=35.0, text="Test transcript")]

    report = await detector.detect(metadata=metadata, segments=segments, max_clips=1)
    assert len(report.clips) == 1
    assert report.input_tokens == 1500
    assert report.output_tokens == 180
