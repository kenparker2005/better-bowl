"""Hampel-filter outlier rejection on the projected trajectory."""

from dataclasses import dataclass

import numpy as np

from bowlbetter.geometry import HALF_LANE_FT


@dataclass
class RejectionReport:
    """Summary of which clicks the rejection step dropped."""
    total: int
    rejected: int
    out_of_lane: int
    statistical: int
    raw_x_range: tuple[float, float]
    cleaned_x_range: tuple[float, float] | None


def reject_outliers(
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    window: int = 3,
    k: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, RejectionReport]:
    """Drop out-of-lane and Hampel-flagged points. Returns (kept_xy, kept_indices, report)."""
    world_xy = np.asarray(world_xy, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    n = len(world_xy)

    if n == 0:
        return world_xy, frame_indices, RejectionReport(0, 0, 0, 0, (0.0, 0.0), None)

    raw_x_range = (float(world_xy[:, 0].min()), float(world_xy[:, 0].max()))

    out_of_lane = np.abs(world_xy[:, 0]) > HALF_LANE_FT

    statistical = np.zeros(n, dtype=bool)
    if n >= 2 * window + 1:
        statistical |= _hampel_mask(world_xy[:, 0], window=window, k=k)
        statistical |= _hampel_mask(world_xy[:, 1], window=window, k=k)

    reject = out_of_lane | statistical
    keep = ~reject
    cleaned_xy = world_xy[keep]
    cleaned_indices = frame_indices[keep]

    cleaned_x_range = None
    if len(cleaned_xy) > 0:
        cleaned_x_range = (float(cleaned_xy[:, 0].min()), float(cleaned_xy[:, 0].max()))

    report = RejectionReport(
        total=n,
        rejected=int(reject.sum()),
        out_of_lane=int(out_of_lane.sum()),
        statistical=int((statistical & ~out_of_lane).sum()),
        raw_x_range=raw_x_range,
        cleaned_x_range=cleaned_x_range,
    )
    return cleaned_xy, cleaned_indices, report


def _hampel_mask(x: np.ndarray, window: int, k: float) -> np.ndarray:
    """Boolean mask of points deviating > k*MAD from local median. Edges never flagged."""
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    # 1.4826 scales MAD to match stddev under Gaussian noise, so k=3 acts like a 3-sigma rule.
    scale = 1.4826
    for i in range(window, n - window):
        local = x[i - window : i + window + 1]
        median = np.median(local)
        mad = np.median(np.abs(local - median))
        if mad == 0:
            continue
        if abs(x[i] - median) > k * scale * mad:
            mask[i] = True
    return mask
