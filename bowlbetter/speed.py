"""Average and per-segment ball speed from a smoothed world-coordinate trajectory."""

import numpy as np


_FT_PER_S_TO_MPH = 3_600.0 / 5_280.0  # ≈ 0.681818


def compute_speed(
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> dict:
    """Compute average + per-segment ball speed.

    world_xy:      (N, 2) world-coordinate trajectory in feet, ordered along the throw.
    frame_indices: (N,) source-video frame numbers, must be strictly increasing.
    fps:           source-video frame rate (Hz).

    Returns dict:
      avg_fps        average speed in ft/s
      avg_mph        average speed in mph
      per_frame_fps  (N-1,) speed between each consecutive pair (ft/s)
    """
    world_xy = np.asarray(world_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)

    if len(world_xy) < 2:
        raise ValueError(f"Need at least 2 trajectory points, got {len(world_xy)}.")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")
    if world_xy.shape != (len(frame_indices), 2):
        raise ValueError(
            f"Shape mismatch: world_xy {world_xy.shape}, "
            f"frame_indices ({len(frame_indices)},)."
        )

    dt = np.diff(frame_indices) / fps
    if np.any(dt <= 0):
        raise ValueError("frame_indices must be strictly increasing.")

    dists = np.linalg.norm(np.diff(world_xy, axis=0), axis=1)
    speeds_fps = dists / dt
    avg_fps = float(np.mean(speeds_fps))

    return {
        "avg_fps": avg_fps,
        "avg_mph": avg_fps * _FT_PER_S_TO_MPH,
        "per_frame_fps": speeds_fps,
    }
