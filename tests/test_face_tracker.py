"""Tests for 9:16 crop math, dead-zone jitter suppression, and scene-cut handling."""

from __future__ import annotations

from clipforge.media.face_tracker import (
    FaceDetection,
    build_crop_segments,
    compute_9x16_crop_box,
    select_primary_face,
    smooth_camera_track,
)


def test_compute_9x16_crop_box_from_1080p() -> None:
    crop_w, crop_h, crop_y = compute_9x16_crop_box(1920, 1080)
    assert crop_h == 1080
    assert crop_w == 608
    assert crop_w % 2 == 0
    assert crop_y == 0


def test_smooth_camera_track_suppresses_micro_jitter_and_snaps_on_cut() -> None:
    timestamps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    # Small jitter (<30px deadzone) around 500, then hard scene cut to 1100 at idx 3
    targets: list[float | None] = [500.0, 512.0, 492.0, 1100.0, 1108.0, 1095.0]
    cuts = [False, False, False, True, False, False]

    smoothed = smooth_camera_track(
        timestamps=timestamps,
        target_crop_x=targets,
        scene_cuts=cuts,
        max_crop_x=1312.0,
        default_crop_x=656.0,
        dead_zone_px=30.0,
    )
    # Camera stays perfectly locked at 500 before cut, snaps instantly to 1100 on cut
    assert smoothed[0] == 500.0
    assert smoothed[1] == 500.0
    assert smoothed[2] == 500.0
    assert smoothed[3] == 1100.0
    assert smoothed[4] == 1100.0

    segments = build_crop_segments(timestamps, smoothed, cuts, duration_sec=1.2)
    assert len(segments) == 2
    assert segments[0].x_start == 500.0
    assert segments[1].is_cut is True
    assert segments[1].x_start == 1100.0


def test_select_primary_face_prefers_larger_continuous_speaker() -> None:
    faces = [
        FaceDetection(x=100, y=100, w=80, h=80, focus_x=140, confidence=0.9),
        FaceDetection(x=800, y=150, w=220, h=220, focus_x=910, confidence=0.92),
    ]
    chosen = select_primary_face(faces, frame_width=1920, prev_focus_x=900.0)
    assert chosen is not None
    assert chosen.focus_x == 910
