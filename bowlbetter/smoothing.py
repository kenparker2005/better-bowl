"""Direct port of movingAverage from BowlBetterV1.m: edge-safe centered window."""

import numpy as np


def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered moving average with the window clamped at the array edges."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    y = np.zeros(n)
    half = window // 2
    for i in range(n):
        i1 = max(0, i - half)
        i2 = min(n, i + half + 1)
        y[i] = np.mean(x[i1:i2])
    return y
