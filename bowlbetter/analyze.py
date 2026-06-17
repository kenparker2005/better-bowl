"""Headless shot analysis — detection -> physics gate -> metrics, no UI.

This is the core the Streamlit app wraps. Pulling it out of the app lets a
batch harness (and parameter sweeps) run the same analysis on many videos
without a browser, and keeps the app and the harness in lock-step.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bowlbetter.ball_detection import (
    detect_ball_in_window,
    refine_ball_center,
    search_box_from_calibration,
)
from bowlbetter.ball_size import BallSizeModel, fit_ball_size_model
from bowlbetter.geometry import WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography
from bowlbetter.kinematics import gate_detections, trajectory_metrics
from bowlbetter.physics import get_fps

# Default ball-size model — hand-tuned reference; vp_image_y is recomputed per
# video from calib_pts so foreshortening tracks the camera.
DEFAULT_CAL_IMAGE_Y = 664.8
DEFAULT_CAL_RADIUS_PX = 24.0


def vanishing_point_y_from_calib_pts(calib_pts: np.ndarray) -> float:
    """Image-y where the left and right lane edges converge."""
    _, pin7, pin10, fl_l, fl_r = calib_pts
    dx1 = float(pin7[0] - fl_l[0]); dy1 = float(pin7[1] - fl_l[1])
    dx2 = float(pin10[0] - fl_r[0]); dy2 = float(pin10[1] - fl_r[1])
    ddx = float(fl_r[0] - fl_l[0]); ddy = float(fl_r[1] - fl_l[1])
    det = dx1 * (-dy2) - (-dx2) * dy1
    if abs(det) < 1e-6:
        return float(min(pin7[1], pin10[1])) - 200.0
    t = (ddx * (-dy2) - (-dx2) * ddy) / det
    return float(fl_l[1]) + t * dy1


def default_ball_size_model(calib_pts: np.ndarray) -> BallSizeModel:
    """Perspective ball-size model from the reference defaults + this video's VP."""
    return BallSizeModel(
        cal_image_y=DEFAULT_CAL_IMAGE_Y,
        cal_radius_px=DEFAULT_CAL_RADIUS_PX,
        vp_image_y=vanishing_point_y_from_calib_pts(calib_pts),
    )


def detect_world_trajectory(
    video_path: str | Path,
    calib_pts: np.ndarray,
    *,
    early_box_x: tuple[int, int] = (500, 850),
    early_window: tuple[int, int] = (30, 60),
    refine_centers: bool = True,
) -> tuple[np.ndarray, np.ndarray, BallSizeModel, dict[int, float], dict[int, tuple[float, float]]]:
    """Two-pass detection -> data-fitted size model -> world contact trajectory.

    Returns (world_xy [N,2], frame_indices [N], size_model, radius_by_frame,
    center_by_frame) BEFORE gating. The keyword args expose the knobs a
    parameter sweep can vary. World positions use each detection's bottom-contact
    point (on the lane plane) so the homography/metrics stay accurate.
    """
    video_path = Path(video_path)
    H = compute_homography(calib_pts, WORLD_POINTS)
    default_model = default_ball_size_model(calib_pts)
    vp_y = vanishing_point_y_from_calib_pts(calib_pts)

    search_box = search_box_from_calibration(calib_pts)
    early_box = (early_box_x[0], search_box[1], early_box_x[1], search_box[3])

    dets = []
    try:
        dets += detect_ball_in_window(
            video_path, early_box, detect_start=early_window[0], detect_end=early_window[1],
            max_area=8000, stop_at_pin_deck=False, use_hough=False, size_model=default_model,
        )
    except RuntimeError:
        pass
    try:
        dets += detect_ball_in_window(video_path, search_box, size_model=default_model)
    except RuntimeError:
        pass

    dets.sort(key=lambda d: d.frame_idx)
    if not dets:
        return np.zeros((0, 2)), np.zeros(0, dtype=int), default_model, {}, {}

    world_all = [apply_homography(H, np.array(d.centroid)) for d in dets]
    frames_all = np.array([d.frame_idx for d in dets], dtype=int)
    radius_by_frame = {
        int(d.frame_idx): float(d.radius) for d in dets if d.radius and d.radius > 1.0
    }

    samples = [
        (d.visual_center[1], d.radius)
        for d, w in zip(dets, world_all)
        if d.radius and d.radius > 1.0 and abs(w[0]) < 2.0 and 0.0 < w[1] < 62.0
    ]
    model = fit_ball_size_model(samples, vp_y, fallback=default_model)

    center_by_frame: dict[int, tuple[float, float]] = {}
    if refine_centers:
        det_by_frame = {int(d.frame_idx): d for d in dets}
        last_frame = max(det_by_frame)
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        try:
            while idx <= last_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                d = det_by_frame.get(idx)
                if d is not None:
                    exp_r = model.expected_radius(d.visual_center[1])
                    (cx, cy), _ = refine_ball_center(frame, d.visual_center, exp_r)
                    vx, vy = d.visual_center
                    if np.hypot(cx - vx, cy - vy) > 1.2 * max(exp_r, 1.0):
                        cx, cy = vx, vy
                    center_by_frame[idx] = (float(cx), float(cy))
                idx += 1
        finally:
            cap.release()

    return np.array(world_all), frames_all, model, radius_by_frame, center_by_frame


def analyze_shot(
    video_path: str | Path,
    calib_pts: np.ndarray,
    **detect_kwargs,
) -> dict:
    """Full headless analysis of one shot.

    Returns a dict with the gated trajectory, frame indices, fps, raw/clean
    counts, the size model + per-frame radius/center, and the metrics dict.
    'ok' is False when too little survived to analyze.
    """
    video_path = Path(video_path)
    raw_xy, raw_frames, model, radius_by_frame, center_by_frame = detect_world_trajectory(
        video_path, calib_pts, **detect_kwargs
    )
    fps = get_fps(video_path)
    result = {
        "ok": False, "video": str(video_path), "fps": fps,
        "n_raw": int(len(raw_xy)), "n_clean": 0,
        "clean_xy": np.zeros((0, 2)), "clean_frames": np.zeros(0, dtype=int),
        "size_model": model, "radius_by_frame": radius_by_frame,
        "center_by_frame": center_by_frame, "metrics": {},
    }
    if len(raw_xy) == 0:
        return result

    clean_xy, clean_frames = gate_detections(raw_xy, raw_frames)
    result["n_clean"] = int(len(clean_xy))
    result["clean_xy"] = clean_xy
    result["clean_frames"] = clean_frames
    if len(clean_xy) < 4:
        return result

    result["metrics"] = trajectory_metrics(clean_xy, clean_frames, fps)
    result["ok"] = True
    return result
