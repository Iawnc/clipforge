"""Tests for FFmpeg filtergraph builder, binary-tree crop expression, and bitrate cap."""

from __future__ import annotations

from pathlib import Path

from clipforge.media.renderer import (
    build_crop_x_expression,
    build_filter_complex,
    compute_max_video_bitrate_kbps,
    escape_ffmpeg_filter_path,
)
from clipforge.models import CropPlan, CropSegment


def test_build_crop_x_expression_static_and_piecewise() -> None:
    static_expr = build_crop_x_expression(
        [CropSegment(t_start=0.0, t_end=10.0, x_start=656.0, x_end=656.0)]
    )
    assert static_expr == "656.0"

    pan_expr = build_crop_x_expression(
        [
            CropSegment(t_start=0.0, t_end=5.0, x_start=400.0, x_end=600.0),
            CropSegment(t_start=5.0, t_end=10.0, x_start=900.0, x_end=900.0, is_cut=True),
        ]
    )
    assert pan_expr.startswith("if(lt(t,5.000),")
    assert "900.0" in pan_expr


def test_build_filter_complex_includes_grade_logo_and_ass() -> None:
    plan = CropPlan(
        source_width=1920,
        source_height=1080,
        crop_width=608,
        crop_height=1080,
        crop_y=0,
        duration_sec=30.0,
        segments=[CropSegment(t_start=0.0, t_end=30.0, x_start=656.0, x_end=656.0)],
    )
    graph = build_filter_complex(
        crop_plan=plan,
        color_preset="monolitic_warm",
        has_logo=True,
        logo_opacity=0.35,
        logo_scale_width=0.10,
        logo_position="center",
        ass_subtitle_filename="captions.ass",
    )
    assert "crop=w=608:h=1080:x='656.0':y=0" in graph
    assert "colorbalance=" in graph
    assert "colorchannelmixer=aa=0.350" in graph
    assert "overlay=(W-w)/2:(H-h)/2" in graph
    assert "ass='captions.ass'" in graph
    assert "[vout]" in graph


def test_bitrate_cap_protects_telegram_limit() -> None:
    short_kbps = compute_max_video_bitrate_kbps(duration_sec=30.0, max_file_size_mb=48.0)
    long_kbps = compute_max_video_bitrate_kbps(duration_sec=180.0, max_file_size_mb=48.0)
    assert short_kbps == 6000
    assert 900 <= long_kbps < 2500


def test_escape_ffmpeg_filter_path_handles_colons(tmp_path: Path) -> None:
    p = tmp_path / "custom.cube"
    escaped = escape_ffmpeg_filter_path(p)
    assert "\\" not in escaped.replace(r"\:", "").replace(r"\'", "")
