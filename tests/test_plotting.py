import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT
from bowlbetter.plotting import plot_top_down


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


def test_creates_output_file(tmp_path):
    raw, smoothed = _sample_data()
    save_path = tmp_path / "plot.png"
    plot_top_down(raw, smoothed, (0.5, 45.0), 12.34, save_path)
    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_creates_parent_directory(tmp_path):
    """outputs/ may not exist yet; the function should create it."""
    raw, smoothed = _sample_data()
    save_path = tmp_path / "outputs" / "sub" / "plot.png"
    plot_top_down(raw, smoothed, (0.5, 45.0), 12.34, save_path)
    assert save_path.exists()


def test_title_contains_entry_angle_to_two_decimals(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 12.345, tmp_path / "p.png")
    title = fig.axes[0].get_title()
    assert "Top-View Trajectory" in title
    assert "12.35" in title


def test_axis_labels(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Lane Width (ft)"
    assert ax.get_ylabel() == "Downlane Distance (ft)"


def test_axis_limits_match_lane_geometry(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), [-HALF_LANE_FT, HALF_LANE_FT])
    np.testing.assert_allclose(ax.get_ylim(), [0, PIN_DISTANCE_FT])


def test_five_plotted_lines(tmp_path):
    """Lane edge L, lane edge R, raw clicks, smoothed path, breakpoint marker = 5."""
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    assert len(fig.axes[0].lines) == 5


def test_ylim_extends_when_breakpoint_past_pins(tmp_path):
    """Breakpoint past 60 ft (typical follow-through) should not be clipped."""
    raw = np.array([[0.0, 10.0], [0.1, 30.0], [0.2, 50.0], [0.3, 62.0]])
    smoothed = raw.copy()
    fig = plot_top_down(raw, smoothed, (0.3, 62.59), 10.29, tmp_path / "p.png")
    _, ymax = fig.axes[0].get_ylim()
    assert ymax >= 62.59


def test_ylim_stays_at_60_when_data_within_pins(tmp_path):
    raw, smoothed = _sample_data()
    fig = plot_top_down(raw, smoothed, (0.5, 45.0), 0.0, tmp_path / "p.png")
    np.testing.assert_allclose(fig.axes[0].get_ylim(), [0.0, PIN_DISTANCE_FT])
