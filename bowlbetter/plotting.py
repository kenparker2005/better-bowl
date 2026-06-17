"""Top-down trajectory plot — rendered as a bowling lane with full markings."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT

# ── Physical constants (all in feet) ─────────────────────────────────────────
_GUTTER_W    = 2.0 / 12.0
_APPROACH_FT = 3.0
_ROW_DY      = (3.0 ** 0.5) / 2.0
_PIN_DECK_LO = PIN_DISTANCE_FT - 1.5
_PIN_DECK_HI = PIN_DISTANCE_FT + 3.0 * _ROW_DY + 1.0
_LANE_WIDTH  = 2.0 * HALF_LANE_FT
_BOARD_WIDTH_IN = 41.5 / 39.0   # ≈ 1.064 in per board

# Board positions for targeting dots & arrows (board 1 = right edge, 39 boards)
_TARGET_BOARDS = [5, 10, 15, 20, 25, 30, 35]
# Boards labelled on the top axis — every 5
_BOARD_TICKS   = [1, 5, 10, 15, 20, 25, 30, 35, 39]

# ── Colours ───────────────────────────────────────────────────────────────────
_C_LANE     = "#E8C88A"     # light maple/pine
_C_APPROACH = "#C9A45D"     # darker approach for contrast
_C_PIN_DECK = "#C9A552"     # subtly darker pin-deck
_C_GUTTER   = "#2F2F2F"     # near-black gutter
_C_FOUL     = "#C72121"     # red foul line
_C_MARKING  = "#5A3814"     # dark-brown dots & arrows
_C_PIN_FILL = "#FAFAFA"     # near-white pin
_C_PIN_EDGE = "#1A1A1A"
_C_PIN_TEXT = "#1A1A1A"
_C_RAW      = "#2A4FB8"     # deep blue raw detections
_C_SMOOTH   = "#D62C2C"     # red trajectory line
_C_BP       = "#FFD23F"     # gold breakpoint diamond


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _board_x(board: float) -> float:
    """x (ft from centreline) for USBC board number (board 1 = right lane edge)."""
    return HALF_LANE_FT - (board - 0.5) / 39.0 * _LANE_WIDTH


def x_ft_to_board(x_ft: float) -> float:
    """Lane board number for a world-x in feet (board 20 = center, lower = right)."""
    return 20.0 - (x_ft * 12.0) / _BOARD_WIDTH_IN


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
_PIN_LABELS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]


# ── Drawing helpers ───────────────────────────────────────────────────────────

def _draw_background(ax: plt.Axes, x_lo: float, x_hi: float,
                     y_lo: float, y_hi: float) -> None:
    """Paint the full axis area, then layer lane surfaces."""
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
    # Left gutter
    ax.add_patch(mpatches.Rectangle(
        (x_lo, y_lo), (-HALF_LANE_FT) - x_lo, y_hi - y_lo,
        color=_C_GUTTER, zorder=1,
    ))
    # Right gutter
    ax.add_patch(mpatches.Rectangle(
        (HALF_LANE_FT, y_lo), x_hi - HALF_LANE_FT, y_hi - y_lo,
        color=_C_GUTTER, zorder=1,
    ))
    # Foul line
    ax.axhline(0.0, color=_C_FOUL, linewidth=3, zorder=3)


def _draw_lane_marks(ax: plt.Axes) -> None:
    """Targeting dots (y=2 ft), arrows (y=15 ft), and numbered pin circles."""
    xs = _TARGET_XS
    ax.scatter(xs, [2.0] * 7,
               s=32, color=_C_MARKING, zorder=4, linewidths=0)
    ax.scatter(xs, [15.0] * 7,
               marker="^", s=60, color=_C_MARKING, zorder=4, linewidths=0)
    # Pins (slightly larger so the number fits cleanly)
    ax.scatter(_PIN_XY[:, 0], _PIN_XY[:, 1],
               s=110, facecolors=_C_PIN_FILL, edgecolors=_C_PIN_EDGE,
               linewidths=1.3, zorder=5)
    # Pin numbers (text — no scatter, doesn't add a collection)
    for (x, y), num in zip(_PIN_XY, _PIN_LABELS):
        ax.text(x, y, num,
                ha="center", va="center",
                fontsize=7.5, fontweight="bold",
                color=_C_PIN_TEXT, zorder=6)


def _draw_board_axis(ax: plt.Axes, x_lo: float, x_hi: float) -> plt.Axes:
    """Twin x-axis at the top showing board numbers (1 right edge → 39 left edge)."""
    ax2 = ax.twiny()
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_xticks([_board_x(b) for b in _BOARD_TICKS])
    ax2.set_xticklabels([str(b) for b in _BOARD_TICKS])
    ax2.set_xlabel("board number", labelpad=6, fontsize=9, color="#444")
    ax2.tick_params(axis="x", which="major", labelsize=8, colors="#444",
                    length=3, pad=2)
    for spine_name in ("top", "right", "left"):
        ax2.spines[spine_name].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    return ax2


def _draw_stats_panel(ax: plt.Axes, lines: list[str]) -> None:
    """Translucent info panel pinned to the lower-right corner."""
    text = "\n".join(lines)
    ax.text(
        0.98, 0.03, text,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=8.5,
        family="monospace",
        color="#1A1A1A",
        zorder=9,
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#999",
            linewidth=0.8,
            alpha=0.92,
        ),
    )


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

    fig, ax = plt.subplots(figsize=(5.6, 14))

    _draw_background(ax, x_lo, x_hi, y_lo, y_hi)
    _draw_lane_marks(ax)

    # Subtle white grid above the background, below trajectory
    ax.grid(True, color="white", alpha=0.20, linewidth=0.5, zorder=2)

    # Trajectory
    ax.plot(raw_xy[:, 0], raw_xy[:, 1],
            "o", color=_C_RAW, markersize=4.2, alpha=0.85,
            label="Raw detections", zorder=6)
    ax.plot(smoothed_xy[:, 0], smoothed_xy[:, 1],
            "-", color=_C_SMOOTH, linewidth=2.6,
            label="Smoothed path", zorder=7,
            solid_capstyle="round", solid_joinstyle="round")
    bx, by = breakpoint
    ax.plot(bx, by,
            "D", color=_C_BP, markeredgecolor="black",
            markeredgewidth=0.9, markersize=10,
            label="Breakpoint", zorder=8)

    # Axes
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("ft", labelpad=2)
    ax.set_ylabel("ft", labelpad=2)

    # Derived numbers shown to the bowler
    entry_x   = float(smoothed_xy[-1, 0])
    release_x = float(smoothed_xy[0, 0])
    entry_board   = x_ft_to_board(entry_x)
    release_board = x_ft_to_board(release_x)
    bp_board      = x_ft_to_board(bx)

    # Title — name + key result
    ax.set_title(
        f"Top-View Trajectory\n"
        f"Entry Angle  {entry_angle_deg:.2f}°    "
        f"Entry Board  {entry_board:.0f}",
        fontsize=10.5, pad=10,
    )

    # Board axis (twin) at top
    _draw_board_axis(ax, x_lo, x_hi)

    # Stats panel — pinned bottom-right so it never sits on the trajectory
    _draw_stats_panel(ax, [
        f"Entry Angle  : {entry_angle_deg:>5.2f} deg",
        f"Release Board: {release_board:>5.0f}",
        f"Breakpoint   : board {bp_board:.0f} @ {by:.0f} ft",
        f"Entry Board  : {entry_board:>5.0f}",
    ])

    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
