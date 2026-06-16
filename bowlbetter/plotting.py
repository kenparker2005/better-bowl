"""Top-down trajectory plot — rendered as a bowling lane."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT

# ── Physical constants (all in feet) ─────────────────────────────────────────
_GUTTER_W    = 2.0 / 12.0                   # 2-inch gutter channel on each side
_APPROACH_FT = 3.0                           # approach area shown below foul line
_ROW_DY      = (3.0 ** 0.5) / 2.0           # pin-row spacing ≈ 0.866 ft (12"·sin60°)
_PIN_DECK_LO = PIN_DISTANCE_FT - 1.5        # darker pin-deck shading starts here
_PIN_DECK_HI = PIN_DISTANCE_FT + 3.0 * _ROW_DY + 1.0  # ≈ 63.6 ft
_LANE_WIDTH  = 2.0 * HALF_LANE_FT           # ≈ 3.458 ft

# Board positions for targeting dots & arrows (board 1 = right edge, 39 boards total)
_TARGET_BOARDS = [5, 10, 15, 20, 25, 30, 35]

# ── Colours ───────────────────────────────────────────────────────────────────
_C_LANE     = "#E8C88A"    # light maple/pine
_C_APPROACH = "#D4B572"    # slightly darker approach wood
_C_PIN_DECK = "#D0B060"    # slightly darker pin-deck area
_C_GUTTER   = "#444444"    # dark-gray gutter channel
_C_FOUL     = "#CC0000"    # thick red foul line
_C_MARKING  = "#7A4E1A"    # dark-brown lane markings (dots & arrows)


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _board_x(board: int) -> float:
    """x (ft from centreline) for USBC board number (board 1 = right lane edge)."""
    return HALF_LANE_FT - (board - 0.5) / 39.0 * _LANE_WIDTH


# x positions for all 7 targeting marks (dots + arrows)
_TARGET_XS = [_board_x(b) for b in _TARGET_BOARDS]

# All 10 pin positions (USBC geometry)
_PIN_XY = np.array([
    ( 0.0,  PIN_DISTANCE_FT + 0 * _ROW_DY),  # 1
    (-0.5,  PIN_DISTANCE_FT + 1 * _ROW_DY),  # 2
    ( 0.5,  PIN_DISTANCE_FT + 1 * _ROW_DY),  # 3
    (-1.0,  PIN_DISTANCE_FT + 2 * _ROW_DY),  # 4
    ( 0.0,  PIN_DISTANCE_FT + 2 * _ROW_DY),  # 5
    ( 1.0,  PIN_DISTANCE_FT + 2 * _ROW_DY),  # 6
    (-1.5,  PIN_DISTANCE_FT + 3 * _ROW_DY),  # 7
    (-0.5,  PIN_DISTANCE_FT + 3 * _ROW_DY),  # 8
    ( 0.5,  PIN_DISTANCE_FT + 3 * _ROW_DY),  # 9
    ( 1.5,  PIN_DISTANCE_FT + 3 * _ROW_DY),  # 10
])


# ── Drawing helpers ───────────────────────────────────────────────────────────

def _draw_background(ax: plt.Axes, x_lo: float, x_hi: float,
                     y_lo: float, y_hi: float) -> None:
    """Paint the full axis area, then layer lane surfaces."""
    # Base: full view area in lane colour (covers anything behind the gutters too)
    ax.add_patch(mpatches.Rectangle(
        (x_lo, y_lo), x_hi - x_lo, y_hi - y_lo,
        color=_C_LANE, zorder=0,
    ))
    # Approach (behind foul line) — slightly darker
    ax.add_patch(mpatches.Rectangle(
        (x_lo, y_lo), x_hi - x_lo, abs(y_lo),
        color=_C_APPROACH, zorder=0,
    ))
    # Pin-deck area — slightly darker
    ax.add_patch(mpatches.Rectangle(
        (x_lo, _PIN_DECK_LO), x_hi - x_lo, y_hi - _PIN_DECK_LO,
        color=_C_PIN_DECK, zorder=0,
    ))
    # Left gutter  (from view edge to left lane edge)
    ax.add_patch(mpatches.Rectangle(
        (x_lo, y_lo), (-HALF_LANE_FT) - x_lo, y_hi - y_lo,
        color=_C_GUTTER, zorder=1,
    ))
    # Right gutter (from right lane edge to view edge)
    ax.add_patch(mpatches.Rectangle(
        (HALF_LANE_FT, y_lo), x_hi - HALF_LANE_FT, y_hi - y_lo,
        color=_C_GUTTER, zorder=1,
    ))
    # Foul line
    ax.axhline(0.0, color=_C_FOUL, linewidth=3, zorder=3)


def _draw_lane_marks(ax: plt.Axes) -> None:
    """Targeting dots (y=2 ft), arrows (y=15 ft), and pin circles."""
    xs = _TARGET_XS
    # Dots
    ax.scatter(xs, [2.0] * 7,
               s=28, color=_C_MARKING, zorder=4, linewidths=0)
    # Arrows (upward triangles)
    ax.scatter(xs, [15.0] * 7,
               marker="^", s=55, color=_C_MARKING, zorder=4, linewidths=0)
    # Pins
    ax.scatter(_PIN_XY[:, 0], _PIN_XY[:, 1],
               s=50, facecolors="white", edgecolors="black",
               linewidths=1.1, zorder=5)


# ── Public API ────────────────────────────────────────────────────────────────

def plot_top_down(
    raw_xy: np.ndarray,
    smoothed_xy: np.ndarray,
    breakpoint: tuple[float, float],
    entry_angle_deg: float,
    save_path: str | Path,
) -> Figure:
    """Build and save the top-down trajectory figure; return the Figure."""
    raw_xy      = np.asarray(raw_xy,      dtype=float)
    smoothed_xy = np.asarray(smoothed_xy, dtype=float)

    x_lo = -HALF_LANE_FT - _GUTTER_W - 0.05
    x_hi =  HALF_LANE_FT + _GUTTER_W + 0.05
    y_lo = -_APPROACH_FT
    y_hi = max(
        _PIN_DECK_HI,
        float(smoothed_xy[:, 1].max()) + 1.0,
        float(breakpoint[1]) + 1.0,
    )

    fig, ax = plt.subplots(figsize=(5, 14))

    # Lane background layers
    _draw_background(ax, x_lo, x_hi, y_lo, y_hi)
    _draw_lane_marks(ax)

    # Subtle white grid on top of background, below trajectory
    ax.grid(True, color="white", alpha=0.20, linewidth=0.5, zorder=2)

    # Trajectory
    ax.plot(raw_xy[:, 0], raw_xy[:, 1],
            "o", color="#2255CC", markersize=4, label="Raw detections", zorder=6)
    ax.plot(smoothed_xy[:, 0], smoothed_xy[:, 1],
            "-", color="#FF2222", linewidth=2.0, label="Smoothed path", zorder=7)
    bx, by = breakpoint
    ax.plot(bx, by,
            "D", color="gold", markeredgecolor="black",
            markersize=8, label="Breakpoint", zorder=8)

    # Axes
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("ft", labelpad=2)
    ax.set_ylabel("ft", labelpad=2)
    ax.set_title(f"Top-View Trajectory | Entry Angle {entry_angle_deg:.2f}°",
                 fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.80)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
