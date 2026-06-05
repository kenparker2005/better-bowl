"""Direct port of breakpoint and entry-angle calculations from BowlBetterV1.m."""

import numpy as np


def breakpoint_xy(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Return the (x, y) at the index of maximum |x| along the trajectory."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    idx = int(np.argmax(np.abs(xs)))
    return float(xs[idx]), float(ys[idx])


def entry_angle(xs: np.ndarray, ys: np.ndarray, n: int = 6) -> float:
    """Linear fit of x vs y over the last n points; return atan(slope) in degrees."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = min(n, len(xs))
    slope = np.polyfit(ys[-n:], xs[-n:], 1)[0]
    return float(np.degrees(np.arctan(slope)))
