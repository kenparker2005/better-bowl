"""Kinematic gating + trajectory fitting grounded in real bowling physics.

The auto-detector produces per-frame ball positions, but some are false
positives (motion outside the lane) or noisy (one-frame jumps). The legacy
``physics.suggest_corrections`` stage tries to repair these, but its
"early-hook" drift check measures from the FIRST detection — when that first
point is out-of-lane garbage, it wrongly deletes the genuine early-ball frames
and the trajectory ends up starting a third of the way down the lane.

This module replaces that with hard physical constraints applied up front:

  1. A bowling ball is inside the lane:        |world_x| < lane_margin
  2. A bowling ball is on the lane:            0 < world_y < max_y
  3. A bowling ball moves down-lane, never back: world_y monotonic in time

Whatever survives those gates is then fit with a smooth curve. Because the
gate removes the poison, the fit spans the full shot (foul line to pins) and
the breakpoint / entry-angle / speed come out physically sensible.
"""

from __future__ import annotations

import numpy as np

from bowlbetter.geometry import HALF_LANE_FT

# A real ball can ride the gutter edge but not leave the lane. HALF_LANE_FT is
# ~1.73; allow a small margin for the ball's radius at the boards' edge.
_DEFAULT_LANE_MARGIN_FT = HALF_LANE_FT + 0.3   # ≈ 2.03 ft
_DEFAULT_MAX_Y_FT = 62.0                        # pins sit at 60; allow a touch past
_DEFAULT_MONO_TOL_FT = 0.3                      # per-frame backward slack (noise)
_FT_PER_S_TO_MPH = 3_600.0 / 5_280.0
_ENTRY_WINDOW_FT = 15.0                         # span used to measure entry angle


def gate_detections(
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    *,
    lane_margin_ft: float = _DEFAULT_LANE_MARGIN_FT,
    max_y_ft: float = _DEFAULT_MAX_Y_FT,
    mono_tol_ft: float = _DEFAULT_MONO_TOL_FT,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only detections consistent with bowling kinematics.

    Steps, in order:
      1. In-lane / on-lane: |x| < lane_margin_ft and 0 < y < max_y_ft.
      2. Dedupe by frame: average any detections sharing a frame index
         (the two-pass detector can fire twice on one frame).
      3. Monotonic down-lane: greedy forward scan in frame order, keeping a
         detection only if its y has not gone backward by more than mono_tol_ft.

    Returns (clean_world_xy [M,2], clean_frame_indices [M]). M may be 0.
    """
    world_xy = np.asarray(world_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    if len(world_xy) == 0:
        return world_xy.reshape(0, 2), frame_indices.reshape(0)

    # 1. In-lane / on-lane gate.
    in_lane = (np.abs(world_xy[:, 0]) < lane_margin_ft) & (world_xy[:, 1] > 0.0) & (
        world_xy[:, 1] < max_y_ft
    )
    xy = world_xy[in_lane]
    fr = frame_indices[in_lane]
    if len(xy) == 0:
        return xy.reshape(0, 2), fr.reshape(0)

    # 2. Dedupe by frame (average duplicate-frame detections).
    order = np.argsort(fr, kind="stable")
    xy, fr = xy[order], fr[order]
    uniq_frames = np.unique(fr)
    deduped_xy = np.array([xy[fr == f].mean(axis=0) for f in uniq_frames])
    deduped_fr = uniq_frames

    # 3. Monotonic down-lane (greedy forward scan).
    keep_xy: list[np.ndarray] = []
    keep_fr: list[int] = []
    last_y = -np.inf
    for pt, f in zip(deduped_xy, deduped_fr):
        if pt[1] >= last_y - mono_tol_ft:
            keep_xy.append(pt)
            keep_fr.append(int(f))
            last_y = max(last_y, pt[1])

    return np.array(keep_xy), np.array(keep_fr, dtype=int)


def fit_trajectory(
    clean_xy: np.ndarray,
    n_points: int = 100,
    entry_window_ft: float = _ENTRY_WINDOW_FT,
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Fit a smooth x = f(y) curve and derive breakpoint + entry angle.

    Bowling physics: the ball skids fairly straight, then hooks. A cubic in
    x(y) captures that two-phase motion. Returns:
      smoothed_xy   (n_points, 2) sampled along the fit, foul-end to pin-end.
      breakpoint    (x, y) at max |x| on the fit — the most-outside point
                    before the ball hooks toward the pocket.
      entry_angle   degrees, from a LINEAR fit over the last entry_window_ft
                    of trajectory (robust; the cubic's endpoint derivative is
                    not). Magnitude only — a positive entry angle.

    Falls back gracefully when there are too few points to fit a cubic.
    """
    clean_xy = np.asarray(clean_xy, dtype=float)
    xs, ys = clean_xy[:, 0], clean_xy[:, 1]

    if len(clean_xy) < 4:
        # Not enough to fit a curve — return the raw points + crude metrics.
        bp_idx = int(np.argmax(np.abs(xs))) if len(xs) else 0
        bp = (float(xs[bp_idx]), float(ys[bp_idx])) if len(xs) else (0.0, 0.0)
        return clean_xy, bp, 0.0

    deg = 3 if len(clean_xy) >= 4 else 2
    coeffs = np.polyfit(ys, xs, deg=deg)
    ys_fit = np.linspace(ys.min(), ys.max(), n_points)
    xs_fit = np.polyval(coeffs, ys_fit)
    smoothed = np.column_stack([xs_fit, ys_fit])

    bp_idx = int(np.argmax(np.abs(xs_fit)))
    breakpoint = (float(xs_fit[bp_idx]), float(ys_fit[bp_idx]))

    # Entry angle: linear fit over the last entry_window_ft of real data.
    y_max = ys.max()
    tail = ys >= (y_max - entry_window_ft)
    if tail.sum() >= 2:
        slope = float(np.polyfit(ys[tail], xs[tail], 1)[0])  # dx/dy
    else:
        slope = float(np.polyval(np.polyder(coeffs), y_max))
    entry_angle = abs(float(np.degrees(np.arctan(slope))))
    return smoothed, breakpoint, entry_angle


def robust_speed_mph(
    clean_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> float:
    """Median per-segment ball speed in mph.

    Uses the MEDIAN of consecutive-point speeds, which rejects the inflated
    values that one-frame detection jitter produces in a mean. Speed is taken
    on gated data so backward/teleport segments are already gone.
    """
    clean_xy = np.asarray(clean_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    if len(clean_xy) < 2 or fps <= 0:
        return 0.0
    dt = np.diff(frame_indices) / fps
    dist = np.linalg.norm(np.diff(clean_xy, axis=0), axis=1)
    valid = dt > 0
    if not valid.any():
        return 0.0
    speeds_fps = dist[valid] / dt[valid]
    return float(np.median(speeds_fps) * _FT_PER_S_TO_MPH)


def _rolling_median(a: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling median, edge-padded. window is clamped to len(a)."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    if n == 0:
        return a
    window = max(1, min(window, n))
    half = window // 2
    padded = np.pad(a, (half, half), mode="edge")
    return np.array([np.median(padded[i:i + window]) for i in range(n)])


# 1 board = 41.5 in lane / 39 boards. Board 20 is the centerline (x = 0).
_BOARD_WIDTH_IN = 41.5 / 39.0


def _x_ft_to_board(x_ft: float) -> float:
    """Lane board number for a world-x in feet (board 20 = center, lower = right)."""
    return 20.0 - (x_ft * 12.0) / _BOARD_WIDTH_IN


def speed_profile(
    clean_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> dict:
    """Smooth speed along the shot from a constant-deceleration physics model.

    A bowling ball under (roughly constant) lane friction has position that is
    quadratic in time, so we fit x(t) and y(t) with degree-2 polynomials and
    take the speed as |d/dt (x, y)|. This is far more stable than differencing
    consecutive detections, which produces wild per-frame spikes.

    Returns a dict:
      y_ft           (N,) down-lane distance at each tracked point
      speed_mph      (N,) model speed at each point (smooth)
      raw_y_ft       (M,) midpoint distance of each raw segment (for a scatter)
      speed_mph_raw  (M,) raw per-segment speed (noisy; shown for honesty)
      release_mph    model speed at the foul-line end
      entry_mph      model speed at the pin end
      avg_mph, max_mph, min_mph  summaries of the model speed
    Arrays empty / speeds 0.0 when there are too few points.
    """
    clean_xy = np.asarray(clean_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    empty = {
        "y_ft": np.zeros(0), "speed_mph": np.zeros(0),
        "raw_y_ft": np.zeros(0), "speed_mph_raw": np.zeros(0),
        "release_mph": 0.0, "entry_mph": 0.0, "avg_mph": 0.0,
        "max_mph": 0.0, "min_mph": 0.0,
    }
    if len(clean_xy) < 3 or fps <= 0:
        return empty

    t = (frame_indices - frame_indices[0]) / fps
    ys = clean_xy[:, 1]

    # Constant-acceleration model: position quadratic in time. Speed = |velocity|.
    cx = np.polyfit(t, clean_xy[:, 0], 2)
    cy = np.polyfit(t, ys, 2)
    vx = np.polyval(np.polyder(cx), t)
    vy = np.polyval(np.polyder(cy), t)
    speed_mph = np.hypot(vx, vy) * _FT_PER_S_TO_MPH
    speed_mph = np.clip(speed_mph, 0.0, None)

    # Raw per-segment speeds, kept only for an honest scatter overlay.
    dt = np.diff(frame_indices) / fps
    dist = np.linalg.norm(np.diff(clean_xy, axis=0), axis=1)
    valid = dt > 0
    raw_y = ((clean_xy[:-1, 1] + clean_xy[1:, 1]) / 2.0)[valid]
    speed_raw = (dist[valid] / dt[valid]) * _FT_PER_S_TO_MPH

    # release = foul-line end (min y), entry = pin end (max y).
    i_release = int(np.argmin(ys))
    i_entry = int(np.argmax(ys))
    return {
        "y_ft": ys,
        "speed_mph": speed_mph,
        "raw_y_ft": raw_y,
        "speed_mph_raw": speed_raw,
        "release_mph": float(speed_mph[i_release]),
        "entry_mph": float(speed_mph[i_entry]),
        "avg_mph": float(np.mean(speed_mph)),
        "max_mph": float(np.max(speed_mph)),
        "min_mph": float(np.min(speed_mph)),
    }


def densify_trajectory(
    clean_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth world position at EVERY frame from first to last detection.

    Fits x(t) (cubic, the hook) and y(t) (quadratic, constant-deceleration
    down-lane motion) and evaluates them at every integer frame, so the ball
    glides along one clean curve instead of jumping between noisy detections.
    Also fills frames where detection failed.

    Returns (frames_dense [M], world_dense [M, 2]) sorted by frame.
    """
    clean_xy = np.asarray(clean_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    if len(clean_xy) < 3:
        return frame_indices, clean_xy

    f0, f1 = int(frame_indices.min()), int(frame_indices.max())
    t = (frame_indices - f0) / fps
    deg_x = min(3, len(t) - 1)
    deg_y = min(2, len(t) - 1)
    cx = np.polyfit(t, clean_xy[:, 0], deg_x)
    cy = np.polyfit(t, clean_xy[:, 1], deg_y)

    dense_frames = np.arange(f0, f1 + 1)
    td = (dense_frames - f0) / fps
    world_dense = np.column_stack([np.polyval(cx, td), np.polyval(cy, td)])

    # Trim endpoint overshoot: a polynomial fit can extrapolate past the real
    # data at the first/last frame (e.g. drawing the ball ahead of where it was
    # actually first detected). Keep only frames whose fitted down-lane position
    # lies within the observed range.
    y_lo, y_hi = float(clean_xy[:, 1].min()), float(clean_xy[:, 1].max())
    keep = (world_dense[:, 1] >= y_lo) & (world_dense[:, 1] <= y_hi)
    if keep.any():
        dense_frames, world_dense = dense_frames[keep], world_dense[keep]
    return dense_frames, world_dense


def smooth_radius_curve(
    world_y: np.ndarray,
    radii: np.ndarray,
    query_world_y: np.ndarray,
) -> np.ndarray:
    """Smooth, monotonic ball radius (px) vs down-lane distance.

    Fits ``radius = exp(a * world_y + b)`` — an exponential shrink that matches
    perspective foreshortening (the ball gets smaller fast when close, then
    levels off far away) with one robust outlier-rejection pass. Evaluated as a
    single curve, so the drawn circle changes size consistently instead of
    pulsing with the per-frame detection noise (which is ~25% at the back where
    the ball is only a few pixels wide).
    """
    world_y = np.asarray(world_y, dtype=float)
    radii = np.asarray(radii, dtype=float)
    query = np.asarray(query_world_y, dtype=float)

    valid = radii > 1.0
    wy, rr = world_y[valid], radii[valid]
    if len(rr) < 3:
        fill = float(np.median(radii)) if len(radii) else 0.0
        return np.full(len(query), fill)

    logr = np.log(rr)
    a, b = np.polyfit(wy, logr, 1)
    resid = logr - (a * wy + b)
    sd = np.std(resid)
    if sd > 0:
        keep = np.abs(resid) <= 2.0 * sd
        if keep.sum() >= 3:
            a, b = np.polyfit(wy[keep], logr[keep], 1)
    return np.exp(a * query + b)


def trajectory_metrics(
    clean_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> dict:
    """Full bowling metrics for a gated trajectory: shape + speed + board numbers.

    Combines fit_trajectory (breakpoint, entry angle) with speed_profile and
    derived bowling quantities. Returns a flat dict of floats plus the fitted
    curve under key 'smoothed_xy'.
    """
    clean_xy = np.asarray(clean_xy, dtype=float)
    smoothed_xy, breakpoint, entry_angle = fit_trajectory(clean_xy)
    sp = speed_profile(clean_xy, frame_indices, fps)

    xs, ys = clean_xy[:, 0], clean_xy[:, 1]
    entry_x = float(smoothed_xy[-1, 0])      # x where the ball reaches the pins
    release_x = float(smoothed_xy[0, 0])     # x near the foul line
    total_hook_ft = float(xs.max() - xs.min())

    return {
        "entry_angle_deg": entry_angle,
        "breakpoint_x_ft": breakpoint[0],
        "breakpoint_y_ft": breakpoint[1],
        "entry_x_ft": entry_x,
        "entry_board": _x_ft_to_board(entry_x),
        "release_x_ft": release_x,
        "release_board": _x_ft_to_board(release_x),
        "total_hook_ft": total_hook_ft,
        "release_speed_mph": sp["release_mph"],
        "entry_speed_mph": sp["entry_mph"],
        "avg_speed_mph": sp["avg_mph"],
        "max_speed_mph": sp["max_mph"],
        "min_speed_mph": sp["min_mph"],
        "n_points": int(len(clean_xy)),
        "y_min_ft": float(ys.min()),
        "y_max_ft": float(ys.max()),
        "smoothed_xy": smoothed_xy,
    }
