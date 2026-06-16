"""Render a tracking video with ball detections, trail, and lane overlays."""

from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from bowlbetter.ball_detection import BallDetection


# BGR colour constants
_COLOUR_LANE    = (0, 255, 255)   # yellow  — lane outline quad
_COLOUR_FOUL    = (0, 255, 0)     # green   — foul line
_COLOUR_BALL    = (0, 255, 0)     # green   — real detection circle
_COLOUR_INTERP  = (0, 255, 255)   # yellow  — interpolated detection circle
_COLOUR_TRAIL   = (255, 255, 0)   # cyan    — trailing path
_COLOUR_HUD     = (255, 255, 255) # white   — text overlay
_MIN_RADIUS     = 10              # minimum drawn circle radius (px)


def _lane_polygon(calib_pts: np.ndarray) -> np.ndarray:
    """4-corner lane outline as (4, 2) int32: foul-left, foul-right, 10-pin, 7-pin."""
    _, pin7, pin10, fl_l, fl_r = calib_pts
    return np.array([fl_l, fl_r, pin10, pin7], dtype=np.int32)


def _draw_static(
    frame: np.ndarray,
    lane_poly: np.ndarray,
    fl_l: tuple[int, int],
    fl_r: tuple[int, int],
) -> None:
    """Draw yellow lane outline and green foul line on frame in-place."""
    cv2.polylines(frame, [lane_poly], isClosed=True, color=_COLOUR_LANE, thickness=2)
    cv2.line(frame, fl_l, fl_r, _COLOUR_FOUL, thickness=2)


def _draw_trail(frame: np.ndarray, trail: list[tuple[int, int]]) -> None:
    """Fading cyan polyline — oldest segment most transparent, newest fully opaque."""
    n = len(trail)
    if n < 2:
        return
    for i in range(n - 1):
        alpha = (i + 1) / (n - 1)
        overlay = frame.copy()
        cv2.line(overlay, trail[i], trail[i + 1], _COLOUR_TRAIL, 2)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    world_pt: Optional[np.ndarray],
    interpolated: bool = False,
) -> None:
    """Frame number and optional ball world-coordinates in the top-left corner."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), font, 0.7, _COLOUR_HUD, 2)
    if world_pt is not None:
        tag  = " [interp]" if interpolated else ""
        text = f"Ball: {world_pt[0]:.2f} ft, {world_pt[1]:.2f} ft{tag}"
        cv2.putText(frame, text, (10, 60), font, 0.7, _COLOUR_HUD, 2)


def render_tracking_video(
    video_path: str | Path,
    output_path: str | Path,
    calib_pts: np.ndarray,
    detections: list[BallDetection],
    detection_world_xy: np.ndarray,
    trail_length: int = 15,
) -> Path:
    """Write the original video to output_path with tracking overlays on every frame.

    Static overlays (every frame): yellow lane outline quad, green foul line.
    Per-detection overlays: circle at visual_center using the fitted radius (green for
    real detections, yellow for interpolated), fading cyan trail (last trail_length
    detected+interpolated positions), text HUD.

    detections           — list[BallDetection] sorted by frame_idx, may include
                           gap-filled frames (detected=False).
    detection_world_xy   — (N, 2) world coords aligned to detections.

    Returns output_path as a Path.
    """
    video_path  = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter: {output_path}")

    # Build per-frame lookup: frame_idx -> (BallDetection, world_pt)
    det_map: dict[int, tuple[BallDetection, np.ndarray]] = {
        det.frame_idx: (det, detection_world_xy[i])
        for i, det in enumerate(detections)
    }

    lane_poly = _lane_polygon(calib_pts)
    fl_l = tuple(calib_pts[3].astype(int))
    fl_r = tuple(calib_pts[4].astype(int))
    trail: deque[tuple[int, int]] = deque(maxlen=trail_length)

    print(f"Rendering tracking video ({total} frames)...", flush=True)
    try:
        for frame_idx in range(total):
            ok, frame = cap.read()
            if not ok:
                break

            current = det_map.get(frame_idx)

            # Update trail with visual centre (whether detected or interpolated)
            if current is not None:
                det, _ = current
                vc = det.visual_center
                trail.append((int(round(vc[0])), int(round(vc[1]))))

            _draw_static(frame, lane_poly, fl_l, fl_r)
            _draw_trail(frame, list(trail))

            if current is not None:
                det, world_pt = current
                vc = det.visual_center
                cx, cy = int(round(vc[0])), int(round(vc[1]))
                r = max(int(round(det.radius)), _MIN_RADIUS)
                # Use physics-based expected radius if the detected radius is
                # more than 40 % off (e.g. MOG2 underestimates, Hough noise).
                if det.expected_radius is not None:
                    exp_r = int(round(det.expected_radius))
                    if exp_r > 0 and abs(r - exp_r) / exp_r > 0.40:
                        r = max(exp_r, _MIN_RADIUS)
                colour = _COLOUR_BALL if det.detected else _COLOUR_INTERP
                cv2.circle(frame, (cx, cy), r, colour, 2)
                _draw_hud(frame, frame_idx, world_pt, interpolated=not det.detected)
            else:
                _draw_hud(frame, frame_idx, None)

            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    print(f"Done. Tracking video saved: {output_path}")
    return output_path
