"""Plausibility score — grade a shot result 0-100 WITHOUT ground truth.

We can't check a result against the ball's true path (we don't have it), but a
real bowling shot must obey things we DO know: it slows down, stays in the lane,
covers most of the lane, moves down-lane only, has a sane speed and entry angle.
Each rule is scored 0..1; the weighted sum (x100) is the grade. A clean shot
scores high; the garbage "80 mph / 26 degrees" calibration failures score low.

This is the objective a parameter sweep maximizes — more physically believable
results, no labeling required. It is NOT a guarantee of true accuracy; for that
you eventually want ground-truth labels.
"""

from __future__ import annotations

import numpy as np

from bowlbetter.geometry import HALF_LANE_FT

# Component weights (sum to 1.0). Tuned so coverage, speed and angle — the
# things that scream "broken" when wrong — carry the most weight.
_WEIGHTS = {
    "coverage": 0.20,
    "speed_sanity": 0.20,
    "angle_sanity": 0.15,
    "deceleration": 0.15,
    "in_lane": 0.15,
    "enough_points": 0.15,
}


def _ramp(x: float, lo: float, hi: float) -> float:
    """0 at/below lo, 1 at/above hi, linear between."""
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _window(x: float, lo: float, hi: float, soft: float) -> float:
    """1 inside [lo, hi], ramping to 0 over a margin of ``soft`` outside."""
    if x < lo:
        return _ramp(x, lo - soft, lo)
    if x > hi:
        return 1.0 - _ramp(x, hi, hi + soft)
    return 1.0


def plausibility_score(
    metrics: dict,
    clean_xy: np.ndarray,
    n_raw: int = 0,
) -> dict:
    """Grade a shot result. Returns {score, components, notes}.

    metrics: the dict from kinematics.trajectory_metrics.
    clean_xy: the gated trajectory (N, 2) in world feet.
    n_raw: number of raw detections before gating (for a retention sanity note).
    """
    if not metrics or len(clean_xy) < 2:
        return {"score": 0.0, "components": {k: 0.0 for k in _WEIGHTS}, "notes": ["no usable trajectory"]}

    xs = np.asarray(clean_xy, dtype=float)[:, 0]
    span = metrics["y_max_ft"] - metrics["y_min_ft"]
    release = metrics["release_speed_mph"]
    entry = metrics["entry_speed_mph"]
    avg = metrics["avg_speed_mph"]
    angle = abs(metrics["entry_angle_deg"])
    n_pts = metrics["n_points"]
    max_abs_x = float(np.max(np.abs(xs)))

    c = {
        # spans most of the lane (0 at a 20 ft stub, 1 by 50 ft)
        "coverage": _ramp(span, 20.0, 50.0),
        # average speed in the bowling range ~12-22 mph
        "speed_sanity": _window(avg, 12.0, 22.0, 8.0),
        # entry angle in a sane range ~1-8 degrees
        "angle_sanity": _window(angle, 1.0, 8.0, 8.0),
        # ball slows from release to the pins (friction); reward decel >= ~2 mph
        "deceleration": _ramp(release - entry, -1.0, 2.0),
        # ball stays inside the lane (penalty once max|x| passes the edge)
        "in_lane": 1.0 - _ramp(max_abs_x - HALF_LANE_FT, 0.0, 0.6),
        # enough tracked points for a trustworthy fit
        "enough_points": _ramp(n_pts, 8.0, 25.0),
    }

    score = 100.0 * sum(_WEIGHTS[k] * c[k] for k in _WEIGHTS)

    notes: list[str] = []
    if c["coverage"] < 0.6:
        notes.append(f"short trajectory ({span:.0f} ft of ~60)")
    if c["speed_sanity"] < 0.6:
        notes.append(f"speed off ({avg:.0f} mph)")
    if c["angle_sanity"] < 0.6:
        notes.append(f"entry angle off ({angle:.0f} deg)")
    if c["deceleration"] < 0.4:
        notes.append("ball not decelerating (release < entry)")
    if c["in_lane"] < 0.8:
        notes.append(f"strays outside lane (max|x|={max_abs_x:.2f} ft)")
    if c["enough_points"] < 0.6:
        notes.append(f"few tracked points ({int(n_pts)})")
    if n_raw and metrics["n_points"] / max(n_raw, 1) < 0.25:
        notes.append(f"low retention ({metrics['n_points']}/{n_raw} detections kept)")

    return {"score": round(score, 1), "components": {k: round(v, 3) for k, v in c.items()}, "notes": notes}
