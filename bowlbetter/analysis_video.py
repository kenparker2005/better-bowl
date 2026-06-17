"""Render a browser-playable analysis video: per-frame ball circle, the
trajectory drawing itself as the ball travels, and a top-down minimap that
fills in — all baked into one H.264 MP4 so it stays in sync during playback.

Driven from the GATED trajectory (frame -> image position + world position),
not raw detections, so it shows exactly the clean path the metrics use.
Encoded with libx264 + yuv420p via imageio-ffmpeg because this OpenCV build's
H.264 writer is broken and mp4v will not play in Chrome.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography

# BGR colours (frames are processed in BGR, converted to RGB at write time).
_COL_LANE = (0, 255, 255)     # yellow lane outline
_COL_FOUL = (0, 0, 255)       # red foul line
_COL_PATH = (255, 200, 0)     # cyan-ish accumulated path
_COL_BALL = (0, 255, 0)       # green current ball
_COL_HUD = (255, 255, 255)    # white text
_MIN_BALL_R = 8

_MM_W, _MM_H = 150, 380        # minimap size (px)
_MM_MARGIN = 12
_MM_X_HALF = 2.0               # world-x half-range shown (ft)
_MM_Y_MAX = 62.0               # world-y range shown (ft)


def world_to_minimap(
    wx: float, wy: float,
    mm_w: int = _MM_W, mm_h: int = _MM_H, margin: int = _MM_MARGIN,
) -> tuple[int, int]:
    """Map a world point (x ft across, y ft down-lane) to minimap pixel coords.

    x in [-_MM_X_HALF, _MM_X_HALF] spans the panel width; y in [0, _MM_Y_MAX]
    spans the height with the foul line at the bottom and pins at the top.
    """
    px = margin + (wx + _MM_X_HALF) / (2 * _MM_X_HALF) * (mm_w - 2 * margin)
    py = (mm_h - margin) - (wy / _MM_Y_MAX) * (mm_h - 2 * margin)
    return int(round(px)), int(round(py))


def _render_minimap(world_path: np.ndarray) -> np.ndarray:
    """Top-down lane panel with the world path drawn so far (BGR image)."""
    mm = np.full((_MM_H, _MM_W, 3), 40, dtype=np.uint8)  # dark background

    # Lane surface rectangle + foul line.
    bl = world_to_minimap(-HALF_LANE_FT, 0.0)
    br = world_to_minimap(HALF_LANE_FT, 0.0)
    tl = world_to_minimap(-HALF_LANE_FT, PIN_DISTANCE_FT)
    tr = world_to_minimap(HALF_LANE_FT, PIN_DISTANCE_FT)
    cv2.fillPoly(mm, [np.array([bl, br, tr, tl], np.int32)], (140, 175, 200))
    cv2.line(mm, bl, br, _COL_FOUL, 2)

    if len(world_path) >= 2:
        pts = np.array([world_to_minimap(x, y) for x, y in world_path], np.int32)
        cv2.polylines(mm, [pts], isClosed=False, color=_COL_PATH, thickness=2)
    if len(world_path) >= 1:
        cv2.circle(mm, world_to_minimap(*world_path[-1]), 4, _COL_BALL, -1)

    cv2.putText(mm, "TOP-DOWN", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, _COL_HUD, 1)
    return mm


def _lane_polygon(calib_pts: np.ndarray) -> np.ndarray:
    """Lane outline (BL, BR, TR, TL) in image space.

    Projected from the lane's WORLD rectangle — full lane width (±HALF_LANE_FT)
    at the foul line (y=0) and at the pins (y=60). Using the world rectangle
    keeps the corners on the actual lane edges; the earlier version used the
    7/10-pin positions, which sit inside the lane (±1.5 ft) and behind the
    foul-to-pin span, so the back corners cut in to the pins.
    """
    H_w2i = np.linalg.inv(compute_homography(calib_pts, WORLD_POINTS))
    world_corners = [
        (-HALF_LANE_FT, 0.0),
        (HALF_LANE_FT, 0.0),
        (HALF_LANE_FT, PIN_DISTANCE_FT),
        (-HALF_LANE_FT, PIN_DISTANCE_FT),
    ]
    return np.array(
        [apply_homography(H_w2i, np.array(c)) for c in world_corners], dtype=np.int32
    )


def render_analysis_video(
    video_path: str | Path,
    output_path: str | Path,
    calib_pts: np.ndarray,
    track: dict,
    expected_radius=None,
    fps: float = 30.0,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> Path:
    """Write an annotated H.264 MP4 to ``output_path`` and return it.

    track: {frame_idx: ((img_x, img_y), (world_x, world_y)[, radius_px])} for the
           gated ball positions. The optional 3rd element is the per-frame ball
           radius; when absent, ``expected_radius(img_y)`` (a callable) or a
           fixed fallback is used. Frames not in the track show only static
           overlays.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    lane_poly = _lane_polygon(calib_pts)
    fl_l = tuple(np.asarray(calib_pts[3]).astype(int))
    fl_r = tuple(np.asarray(calib_pts[4]).astype(int))

    import imageio.v2 as imageio  # lazy: only needed at render time

    # Track sorted by frame for cumulative drawing.
    ordered = sorted(track.items())
    track_frames = [f for f, _ in ordered]
    track_img = [np.array(v[0], float) for _, v in ordered]
    track_world = [np.array(v[1], float) for _, v in ordered]
    track_radius = [float(v[2]) if len(v) > 2 else None for _, v in ordered]

    writer = imageio.get_writer(
        str(output_path), fps=fps, codec="libx264",
        pixelformat="yuv420p", macro_block_size=1,
    )
    end = total if end_frame is None else min(int(end_frame) + 1, total)
    try:
        for frame_idx in range(total):
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx < start_frame:
                continue
            if frame_idx >= end:
                break

            # How many track points have occurred by this frame.
            k = sum(1 for f in track_frames if f <= frame_idx)

            cv2.polylines(frame, [lane_poly], True, _COL_LANE, 2)
            cv2.line(frame, fl_l, fl_r, _COL_FOUL, 2)

            if k >= 2:
                img_pts = np.array(track_img[:k], np.int32)
                cv2.polylines(frame, [img_pts], False, _COL_PATH, 3)

            if k >= 1 and track_frames[k - 1] == frame_idx:
                ix, iy = track_img[k - 1]
                wx, wy = track_world[k - 1]
                if track_radius[k - 1] is not None:
                    r = max(int(round(track_radius[k - 1])), _MIN_BALL_R)
                elif expected_radius is not None:
                    r = max(int(round(expected_radius(iy))), _MIN_BALL_R)
                else:
                    r = _MIN_BALL_R
                cv2.circle(frame, (int(ix), int(iy)), r, _COL_BALL, 3)
                cv2.drawMarker(frame, (int(ix), int(iy)), _COL_FOUL,
                               cv2.MARKER_CROSS, 12, 2)
                cv2.putText(
                    frame, f"{wy:.0f} ft  x={wx:+.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, _COL_HUD, 2,
                )

            cv2.putText(frame, f"Frame {frame_idx}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, _COL_HUD, 2)

            # Composite the top-down minimap into the top-right corner.
            mm = _render_minimap(np.array(track_world[:k]) if k else np.zeros((0, 2)))
            h, w = frame.shape[:2]
            x0 = w - _MM_W - 10
            y0 = 10
            if x0 > 0 and y0 + _MM_H < h:
                frame[y0:y0 + _MM_H, x0:x0 + _MM_W] = mm

            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
        writer.close()

    return output_path
