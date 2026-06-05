"""Top-down trajectory plot, mirroring the figure section of BowlBetterV1.m."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT


def plot_top_down(
    raw_xy: np.ndarray,
    smoothed_xy: np.ndarray,
    breakpoint: tuple[float, float],
    entry_angle_deg: float,
    save_path: str | Path,
) -> Figure:
    """Build and save the top-down trajectory figure; return the Figure for further use."""
    raw_xy = np.asarray(raw_xy, dtype=float)
    smoothed_xy = np.asarray(smoothed_xy, dtype=float)

    fig, ax = plt.subplots()

    ax.plot([-HALF_LANE_FT, -HALF_LANE_FT], [0, PIN_DISTANCE_FT], "k--", label="Lane Edge")
    ax.plot([HALF_LANE_FT, HALF_LANE_FT], [0, PIN_DISTANCE_FT], "k--", label="Lane Edge")
    ax.plot(raw_xy[:, 0], raw_xy[:, 1], "bo-", label="Raw Clicks")
    ax.plot(smoothed_xy[:, 0], smoothed_xy[:, 1], "r-", linewidth=2, label="Smoothed Path")

    bx, by = breakpoint
    ax.plot(bx, by, "ks", markerfacecolor="y", label="Breakpoint")

    ax.set_xlabel("Lane Width (ft)")
    ax.set_ylabel("Downlane Distance (ft)")
    ax.set_title(f"Top-View Trajectory | Entry Angle {entry_angle_deg:.2f}°")
    # Equal aspect on a 60ft x 3.46ft lane squashes the box to a sliver; let x and y
    # use independent scales so the trajectory is visible. The title carries the true angle.
    ax.grid(True)
    ax.set_xlim(-HALF_LANE_FT, HALF_LANE_FT)
    # Extend upward if the trajectory or breakpoint goes past the pins (typical for follow-through).
    ymax = max(PIN_DISTANCE_FT, float(smoothed_xy[:, 1].max()) + 1.0, breakpoint[1] + 1.0)
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper right")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    return fig
