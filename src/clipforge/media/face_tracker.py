"""Scene-aware face detection and jitter-free 9:16 dynamic crop planner."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from clipforge.exceptions import FaceTrackingError
from clipforge.models import CropPlan, CropSegment

logger = logging.getLogger(__name__)

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True)
class FaceDetection:
    """Detected face bounding box and gaze-balanced horizontal focus center."""

    x: float
    y: float
    w: float
    h: float
    focus_x: float
    confidence: float

    @property
    def area(self) -> float:
        return self.w * self.h


def ensure_yunet_model(cache_dir: Path) -> Path | None:
    """Download and cache OpenCV Zoo's lightweight (~228 KB) YuNet ONNX face detector."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / YUNET_MODEL_NAME
    if model_path.exists() and model_path.stat().st_size > 50_000:
        return model_path

    try:
        logger.info("Downloading lightweight YuNet face detector (~228 KB)...")
        with httpx.Client(follow_redirects=True, timeout=20.0) as client:
            resp = client.get(YUNET_MODEL_URL)
            resp.raise_for_status()
            model_path.write_bytes(resp.content)
        return model_path
    except Exception as exc:
        logger.warning("Could not download YuNet model (%s); falling back to Haar cascade.", exc)
        return None


def compute_9x16_crop_box(
    source_width: int,
    source_height: int,
    target_aspect: float = 9.0 / 16.0,
) -> tuple[int, int, int]:
    """Compute even-dimensioned `(crop_width, crop_height, crop_y)` for 9:16 reframing."""
    current_aspect = source_width / source_height
    if current_aspect >= target_aspect:
        # Landscape or 4:3 source -> full height, crop width
        crop_h = source_height - (source_height % 2)
        crop_w = round(crop_h * target_aspect)
        crop_w = min(source_width, crop_w - (crop_w % 2))
        crop_y = (source_height - crop_h) // 2
    else:
        # Already taller than 9:16 -> full width, crop height
        crop_w = source_width - (source_width % 2)
        crop_h = round(crop_w / target_aspect)
        crop_h = min(source_height, crop_h - (crop_h % 2))
        crop_y = (source_height - crop_h) // 2
    return max(2, crop_w), max(2, crop_h), max(0, crop_y)


def select_primary_face(
    detections: list[FaceDetection],
    frame_width: int,
    prev_focus_x: float | None = None,
) -> FaceDetection | None:
    """Pick the most prominent speaker face balancing size, centrality, and temporal stability."""
    if not detections:
        return None
    if len(detections) == 1:
        return detections[0]

    max_area = max(d.area for d in detections) or 1.0
    center_x = frame_width / 2.0

    def _score(det: FaceDetection) -> float:
        size_score = det.area / max_area
        center_dist = abs(det.focus_x - center_x) / max(1.0, center_x)
        center_score = 1.0 - 0.35 * center_dist
        continuity_score = 1.0
        if prev_focus_x is not None:
            drift = abs(det.focus_x - prev_focus_x) / max(1.0, float(frame_width))
            continuity_score = max(0.3, 1.0 - 1.2 * drift)
        return det.confidence * (0.55 * size_score + 0.25 * continuity_score + 0.20 * center_score)

    return max(detections, key=_score)


def smooth_camera_track(
    timestamps: list[float],
    target_crop_x: list[float | None],
    scene_cuts: list[bool],
    max_crop_x: float,
    default_crop_x: float,
    dead_zone_px: float,
    ema_alpha: float = 0.16,
    hold_missing_sec: float = 1.8,
) -> list[float]:
    """Smooth raw crop-X samples using scene-cut resets, dead-zone suppression, and EMA."""
    if not timestamps:
        return []

    smoothed: list[float] = []
    current_x = default_crop_x
    last_seen_time = -1e9

    for idx, t in enumerate(timestamps):
        raw_x = target_crop_x[idx]
        is_cut = scene_cuts[idx] if idx < len(scene_cuts) else False

        if is_cut:
            # Snap immediately on hard camera cuts instead of drifting across scenes
            current_x = raw_x if raw_x is not None else default_crop_x
            if raw_x is not None:
                last_seen_time = t
        elif raw_x is not None:
            last_seen_time = t
            if idx == 0:
                current_x = raw_x
            elif abs(raw_x - current_x) > dead_zone_px:
                current_x = current_x + ema_alpha * (raw_x - current_x)
        else:
            # Briefly hold last speaker framing during head turns; ease to center if gone long
            if (t - last_seen_time) > hold_missing_sec:
                current_x = current_x + (ema_alpha * 0.5) * (default_crop_x - current_x)

        clamped = min(max(0.0, current_x), max_crop_x)
        smoothed.append(clamped)

    return smoothed


def _rdp_indices(points: list[tuple[float, float]], epsilon: float) -> list[int]:
    """Ramer-Douglas-Peucker simplification returning kept indices for 1D-over-time trajectories."""
    n = len(points)
    if n <= 2:
        return list(range(n))

    t0, x0 = points[0]
    t1, x1 = points[-1]
    dt = t1 - t0

    max_err = -1.0
    split_idx = 0
    for i in range(1, n - 1):
        ti, xi = points[i]
        interp = x0 if dt <= 1e-6 else x0 + (x1 - x0) * ((ti - t0) / dt)
        err = abs(xi - interp)
        if err > max_err:
            max_err = err
            split_idx = i

    if max_err > epsilon:
        left = _rdp_indices(points[: split_idx + 1], epsilon)
        right = _rdp_indices(points[split_idx:], epsilon)
        return left[:-1] + [split_idx + r for r in right]
    return [0, n - 1]


def build_crop_segments(
    timestamps: list[float],
    smoothed_x: list[float],
    scene_cuts: list[bool],
    duration_sec: float,
    simplify_epsilon_px: float = 4.0,
) -> list[CropSegment]:
    """Convert smoothed per-sample crop X into compact piecewise-linear FFmpeg segments."""
    if not timestamps or not smoothed_x:
        return [
            CropSegment(
                t_start=0.0,
                t_end=max(0.1, duration_sec),
                x_start=0.0,
                x_end=0.0,
                is_cut=False,
            )
        ]

    # Split trajectory into contiguous shots at scene cuts
    shot_bounds: list[tuple[int, int]] = []
    shot_start = 0
    for idx in range(1, len(timestamps)):
        if idx < len(scene_cuts) and scene_cuts[idx]:
            shot_bounds.append((shot_start, idx))
            shot_start = idx
    shot_bounds.append((shot_start, len(timestamps)))

    segments: list[CropSegment] = []
    for shot_idx, (start_i, end_i) in enumerate(shot_bounds):
        pts = [(timestamps[i], smoothed_x[i]) for i in range(start_i, end_i)]
        kept = _rdp_indices(pts, simplify_epsilon_px)
        shot_end_time = (
            timestamps[end_i] if end_i < len(timestamps) else max(duration_sec, pts[-1][0] + 0.05)
        )

        if len(kept) == 1:
            t_s, x_s = pts[0]
            t_start = 0.0 if (shot_idx == 0 and not segments) else t_s
            if shot_end_time > t_start:
                segments.append(
                    CropSegment(
                        t_start=round(t_start, 3),
                        t_end=round(shot_end_time, 3),
                        x_start=round(x_s, 1),
                        x_end=round(x_s, 1),
                        is_cut=shot_idx > 0,
                    )
                )
            continue

        for k_pos in range(len(kept) - 1):
            t_a, x_a = pts[kept[k_pos]]
            t_b, x_b = pts[kept[k_pos + 1]]
            if shot_idx == 0 and k_pos == 0:
                t_a = 0.0
            if k_pos == len(kept) - 2:
                t_b = max(t_b, shot_end_time)
            if t_b <= t_a:
                continue
            segments.append(
                CropSegment(
                    t_start=round(t_a, 3),
                    t_end=round(t_b, 3),
                    x_start=round(x_a, 1),
                    x_end=round(x_b, 1),
                    is_cut=(shot_idx > 0 and k_pos == 0),
                )
            )

    if not segments:
        x_val = round(smoothed_x[0], 1)
        return [
            CropSegment(
                t_start=0.0,
                t_end=max(0.1, duration_sec),
                x_start=x_val,
                x_end=x_val,
                is_cut=False,
            )
        ]

    # Ensure last segment extends all the way to clip end
    if segments[-1].t_end < duration_sec:
        segments[-1] = segments[-1].model_copy(update={"t_end": round(duration_sec, 3)})

    return segments


class FaceTracker:
    """Computes smooth, scene-cut-aware 9:16 crop plans centered on the active speaker."""

    def __init__(
        self,
        models_cache_dir: Path,
        sample_fps: float = 6.0,
        dead_zone_ratio: float = 0.045,
        scene_cut_threshold: float = 0.55,
    ) -> None:
        self._models_cache_dir = models_cache_dir
        self._sample_fps = sample_fps
        self._dead_zone_ratio = dead_zone_ratio
        self._scene_cut_threshold = scene_cut_threshold
        self._yunet_path: Path | None = None
        self._haar_cascade: Any = None

    def _detect_faces_frame(self, frame_bgr: np.ndarray[Any, Any]) -> list[FaceDetection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / max(orig_w, orig_h))
        if scale < 1.0:
            small_w = max(64, round(orig_w * scale))
            small_h = max(64, round(orig_h * scale))
            resized = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            small_w, small_h = orig_w, orig_h
            resized = frame_bgr

        # Prefer YuNet 5-landmark neural detector
        if self._yunet_path is None:
            self._yunet_path = ensure_yunet_model(self._models_cache_dir)

        if self._yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            detector = cv2.FaceDetectorYN.create(
                str(self._yunet_path),
                "",
                (small_w, small_h),
                score_threshold=0.65,
                nms_threshold=0.3,
                top_k=10,
            )
            _, faces = detector.detect(resized)
            if faces is not None and len(faces) > 0:
                results: list[FaceDetection] = []
                inv_scale = 1.0 / scale
                for row in faces:
                    fx, fy, fw, fh = (float(row[i]) * inv_scale for i in range(4))
                    right_eye_x = float(row[4]) * inv_scale
                    left_eye_x = float(row[6]) * inv_scale
                    nose_x = float(row[8]) * inv_scale
                    conf = float(row[14])
                    # Gaze-balanced horizontal anchor using eyes + nose tip
                    focus_x = 0.5 * nose_x + 0.25 * (right_eye_x + left_eye_x)
                    results.append(
                        FaceDetection(
                            x=fx,
                            y=fy,
                            w=max(1.0, fw),
                            h=max(1.0, fh),
                            focus_x=focus_x,
                            confidence=conf,
                        )
                    )
                return results
            return []

        # Fallback: OpenCV 4.x built-in Haar frontal cascade (removed in OpenCV 5.x)
        cv2_mod: Any = cv2
        if not (hasattr(cv2_mod, "CascadeClassifier") and hasattr(cv2_mod, "data")):
            return []

        if self._haar_cascade is None:
            cascade_path = Path(cv2_mod.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if not cascade_path.exists():
                return []
            self._haar_cascade = cv2_mod.CascadeClassifier(str(cascade_path))

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        rects = self._haar_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
        inv_scale = 1.0 / scale
        return [
            FaceDetection(
                x=float(rx) * inv_scale,
                y=float(ry) * inv_scale,
                w=float(rw) * inv_scale,
                h=float(rh) * inv_scale,
                focus_x=(float(rx) + float(rw) / 2.0) * inv_scale,
                confidence=0.8,
            )
            for (rx, ry, rw, rh) in rects
        ]

    @staticmethod
    def _compute_hsv_hist(frame_bgr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    def analyze_clip(
        self,
        video_path: Path,
        trim_start_sec: float = 0.0,
        duration_sec: float | None = None,
    ) -> CropPlan:
        """Analyze video frames and produce a smooth 9:16 dynamic CropPlan."""
        if not video_path.exists():
            raise FaceTrackingError(f"Video file not found for face tracking: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FaceTrackingError(f"OpenCV failed to open video: {video_path}")

        try:
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            file_duration = frame_count / fps if fps > 0 and frame_count > 0 else (duration_sec or 1.0)
            clip_duration = max(0.5, min(duration_sec or file_duration, max(0.5, file_duration - trim_start_sec)))

            if src_w <= 0 or src_h <= 0:
                raise FaceTrackingError(f"Invalid video dimensions: {src_w}x{src_h}")

            crop_w, crop_h, crop_y = compute_9x16_crop_box(src_w, src_h)
            max_crop_x = float(max(0, src_w - crop_w))
            default_crop_x = max_crop_x / 2.0

            # If already vertical (no horizontal panning margin), skip scanning
            if max_crop_x < 4.0:
                return CropPlan(
                    source_width=src_w,
                    source_height=src_h,
                    crop_width=crop_w,
                    crop_height=crop_h,
                    crop_y=crop_y,
                    duration_sec=clip_duration,
                    segments=[
                        CropSegment(
                            t_start=0.0,
                            t_end=round(clip_duration, 3),
                            x_start=round(default_crop_x, 1),
                            x_end=round(default_crop_x, 1),
                        )
                    ],
                    detected_faces_ratio=1.0,
                )

            step_frames = max(1, round(fps / self._sample_fps))
            start_frame = max(0, round(trim_start_sec * fps))
            end_frame = math.ceil((trim_start_sec + clip_duration) * fps)

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            timestamps: list[float] = []
            raw_targets: list[float | None] = []
            scene_cuts: list[bool] = []
            prev_hist: np.ndarray[Any, Any] | None = None
            prev_focus_x: float | None = None
            faces_found = 0

            frame_idx = start_frame
            while frame_idx < end_frame:
                ok, frame = cap.read()
                if not ok:
                    break

                if (frame_idx - start_frame) % step_frames == 0:
                    rel_t = max(0.0, (frame_idx - start_frame) / fps)
                    hist = self._compute_hsv_hist(frame)
                    is_cut = False
                    if prev_hist is not None:
                        corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                        is_cut = corr < self._scene_cut_threshold
                    prev_hist = hist

                    detections = self._detect_faces_frame(frame)
                    primary = select_primary_face(
                        detections,
                        frame_width=src_w,
                        prev_focus_x=None if is_cut else prev_focus_x,
                    )

                    timestamps.append(rel_t)
                    scene_cuts.append(is_cut)
                    if primary is not None:
                        faces_found += 1
                        prev_focus_x = primary.focus_x
                        desired_x = min(max(0.0, primary.focus_x - crop_w / 2.0), max_crop_x)
                        raw_targets.append(desired_x)
                    else:
                        if is_cut:
                            prev_focus_x = None
                        raw_targets.append(None)

                frame_idx += 1
        finally:
            cap.release()

        dead_zone_px = max(8.0, src_w * self._dead_zone_ratio)
        smoothed_x = smooth_camera_track(
            timestamps=timestamps,
            target_crop_x=raw_targets,
            scene_cuts=scene_cuts,
            max_crop_x=max_crop_x,
            default_crop_x=default_crop_x,
            dead_zone_px=dead_zone_px,
        )
        segments = build_crop_segments(
            timestamps=timestamps,
            smoothed_x=smoothed_x,
            scene_cuts=scene_cuts,
            duration_sec=clip_duration,
        )
        ratio = faces_found / len(timestamps) if timestamps else 0.0
        logger.info(
            "Planned 9:16 dynamic crop: %d segments, %.0f%% frames with face tracked",
            len(segments),
            ratio * 100.0,
        )
        return CropPlan(
            source_width=src_w,
            source_height=src_h,
            crop_width=crop_w,
            crop_height=crop_h,
            crop_y=crop_y,
            duration_sec=clip_duration,
            segments=segments,
            detected_faces_ratio=round(ratio, 3),
        )
