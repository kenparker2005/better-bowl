import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT
from bowlbetter.plotting import (
    _APPROACH_FT, _GUTTER_W, _PIN_DECK_HI, _PIN_XY, _TARGET_XS,
    plot_top_down,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _sample_data():
    raw = np.array([
        [0.1,  5.0],
        [0.2, 15.0],
        [0.3, 25.0],
        [0.4, 35.0],
        [0.5, 45.0],
        [0.6, 55.0],
    ])
    smoothed = raw.copy()
    return raw, smoothed


# ---------------------------------------------------------------------------
# File output
# ---------------------------------------------------------------------------

def test_creates_output_file(tmp_path):
    raw, smoothed = _sample_data()
    save_path = tmp_path / "plot.png"
    plot_top_down(raw, smoothed, (0.5, 45.0), 12.34, save_path)
    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_creates_parent_directory(tmp_path):
    raw, smoothed = _sample_data()
    save_path = tmp_path / "outputs" / "sub" / "plot.png"
    plot_top_down(raw, smoothed, (0.5, 45.0), 12.34, save_path)
    assert save_path.exists()


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------

def test_title_contains_entry_angle_to_two_decimals(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 12.345, tmp_path / "p.png")
    title = fig.axes[0].get_title()
    assert "Top-View Trajectory" in title
    assert "12.35" in title


# ---------------------------------------------------------------------------
# Axis labels — now just "ft" for both axes
# ---------------------------------------------------------------------------

def test_axis_labels(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    ax = fig.axes[0]
    assert ax.get_xlabel() == "ft"
    assert ax.get_ylabel() == "ft"


# ---------------------------------------------------------------------------
# Axis limits — lane view with gutters and approach area
# ---------------------------------------------------------------------------

def test_xlim_includes_gutters(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    xlo, xhi = fig.axes[0].get_xlim()
    # Both gutters should be inside the view
    assert xlo < -HALF_LANE_FT
    assert xhi >  HALF_LANE_FT


def test_ylim_starts_below_foul_line(tmp_path):
    """y_lo must be negative (approach area shown)."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    ylo, _ = fig.axes[0].get_ylim()
    assert ylo == pytest.approx(-_APPROACH_FT)


def test_ylim_reaches_pin_deck(tmp_path):
    """y_hi must always reach at least the pin-deck extent."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    _, yhi = fig.axes[0].get_ylim()
    assert yhi >= PIN_DISTANCE_FT


def test_ylim_extends_when_breakpoint_past_pins(tmp_path):
    """Breakpoint past the pin deck should not be clipped."""
    raw = np.array([[0.0, 10.0], [0.1, 30.0], [0.2, 50.0], [0.3, 62.0]])
    smoothed = raw.copy()
    fig = plot_top_down(raw, smoothed, (0.3, 62.59), 10.29, tmp_path / "p.png")
    _, yhi = fig.axes[0].get_ylim()
    assert yhi >= 62.59


# ---------------------------------------------------------------------------
# Trajectory elements — 3 ax.plot calls + 1 axhline (foul line)
# ---------------------------------------------------------------------------

def test_trajectory_lines_present(tmp_path):
    """Exactly 4 Line2D objects: foul line + raw + smoothed + breakpoint."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    assert len(fig.axes[0].lines) == 4


def test_trajectory_data_matches_input(tmp_path):
    """Raw and smoothed data arrays must appear in the plot lines."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    lines = fig.axes[0].lines
    # The line whose y-data spans 5-55 ft is the trajectory
    ydata_sets = [set(np.round(l.get_ydata(), 1)) for l in lines if len(l.get_ydata()) > 1]
    trajectory_ys = set(np.round(raw[:, 1], 1))
    assert any(trajectory_ys.issubset(ys) for ys in ydata_sets)


# ---------------------------------------------------------------------------
# Lane visual elements (scatter collections)
# ---------------------------------------------------------------------------

def test_three_scatter_collections_present(tmp_path):
    """Dots, arrows, and pins each produce one PathCollection — 3 total."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    n_collections = len(fig.axes[0].collections)
    assert n_collections == 3


def test_seven_targeting_positions(tmp_path):
    """Exactly 7 x-positions for both dot and arrow marks."""
    assert len(_TARGET_XS) == 7


def test_ten_pins(tmp_path):
    """_PIN_XY has exactly 10 rows."""
    assert len(_PIN_XY) == 10


def test_pins_span_correct_x_range(tmp_path):
    """Outermost pins (7 and 10) must sit at ±1.5 ft."""
    xs = _PIN_XY[:, 0]
    assert float(xs.min()) == pytest.approx(-1.5)
    assert float(xs.max()) == pytest.approx( 1.5)


def test_pins_y_starts_at_pin_distance(tmp_path):
    """1-pin must be at y=60 ft."""
    ys = _PIN_XY[:, 1]
    assert float(ys.min()) == pytest.approx(PIN_DISTANCE_FT)


def test_back_row_pins_at_correct_y(tmp_path):
    """7- and 10-pin must be at y = 60 + 3*√3/2 ≈ 62.598 ft."""
    expected_back_y = PIN_DISTANCE_FT + 3.0 * (3.0 ** 0.5) / 2.0
    back_y = float(_PIN_XY[:, 1].max())
    assert back_y == pytest.approx(expected_back_y, abs=1e-6)


# ---------------------------------------------------------------------------
# Pin numbering + board axis + stats panel (user-experience polish)
# ---------------------------------------------------------------------------

def test_pin_numbers_drawn_on_every_pin(tmp_path):
    """Each of the 10 pins must carry a text label "1".."10"."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    labels = {t.get_text() for t in fig.axes[0].texts}
    for n in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10"):
        assert n in labels


def test_board_axis_present_at_top(tmp_path):
    """A second axis (twin x) carries the board-number scale."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    assert len(fig.axes) >= 2
    board_ax = fig.axes[1]
    assert "board" in (board_ax.get_xlabel() or "").lower()
    # tick labels must include common board numbers
    tick_labels = {t.get_text() for t in board_ax.get_xticklabels()}
    assert {"5", "20", "35"}.issubset(tick_labels)


def test_title_includes_entry_board(tmp_path):
    """Title surfaces the entry board, the bowler-relevant number."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 1.6, tmp_path / "p.png")
    title = fig.axes[0].get_title()
    assert "Entry Board" in title


def test_stats_panel_shows_breakpoint_board(tmp_path):
    """The stats panel must include the breakpoint expressed as a board number."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    blob = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "Breakpoint" in blob
    assert "board" in blob


# ---------------------------------------------------------------------------
# Board math
# ---------------------------------------------------------------------------

def test_x_ft_to_board_center_is_twenty():
    from bowlbetter.plotting import x_ft_to_board
    assert x_ft_to_board(0.0) == pytest.approx(20.0)


def test_x_ft_to_board_right_edge_is_board_one():
    from bowlbetter.plotting import x_ft_to_board
    # Right edge of the lane (x = +HALF_LANE) should be very close to board 1.
    assert x_ft_to_board(HALF_LANE_FT) == pytest.approx(0.5, abs=0.1)


def test_x_ft_to_board_left_edge_is_board_thirtynine():
    from bowlbetter.plotting import x_ft_to_board
    assert x_ft_to_board(-HALF_LANE_FT) == pytest.approx(39.5, abs=0.1)
