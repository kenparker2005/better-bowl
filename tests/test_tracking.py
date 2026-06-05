import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bowlbetter import tracking
from bowlbetter.tracking import track_ball


VIDEO_PATH = "data/Img 5284.mp4"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def video_or_skip():
    if not os.path.exists(VIDEO_PATH):
        pytest.skip(f"Test video not present: {VIDEO_PATH}")
    return VIDEO_PATH


def _mock_actions(monkeypatch, actions):
    """Make _wait_for_input return the next action; default to ('enter', None) when exhausted."""
    it = iter(actions)
    monkeypatch.setattr(tracking, "_wait_for_input", lambda fig: next(it, ("enter", None)))


def test_records_clicks_with_zero_indexed_frame_indices(monkeypatch, video_or_skip):
    _mock_actions(monkeypatch, [
        ("click", (540.0, 200.0)),
        ("space", None),
        ("click", (542.0, 205.0)),
        ("enter", None),
    ])
    img_xy, frame_idx = track_ball(video_or_skip)
    np.testing.assert_array_equal(img_xy, [[540.0, 200.0], [542.0, 205.0]])
    np.testing.assert_array_equal(frame_idx, [0, 2])


def test_no_clicks_raises(monkeypatch, video_or_skip):
    _mock_actions(monkeypatch, [
        ("space", None),
        ("space", None),
        ("enter", None),
    ])
    with pytest.raises(RuntimeError, match="No ball clicks recorded"):
        track_ball(video_or_skip)


def test_single_click_then_enter(monkeypatch, video_or_skip):
    _mock_actions(monkeypatch, [
        ("click", (100.0, 200.0)),
        ("enter", None),
    ])
    img_xy, frame_idx = track_ball(video_or_skip)
    np.testing.assert_array_equal(img_xy, [[100.0, 200.0]])
    np.testing.assert_array_equal(frame_idx, [0])


def test_continues_until_video_ends_if_no_enter(monkeypatch, video_or_skip):
    """User clicks every frame and never presses enter; loop should end when frames run out."""
    _mock_actions(monkeypatch, [("click", (100.0, 100.0))] * 500)
    img_xy, frame_idx = track_ball(video_or_skip)
    assert len(img_xy) == len(frame_idx)
    assert len(img_xy) > 100
    assert frame_idx[0] == 0
    assert all(frame_idx[i] < frame_idx[i + 1] for i in range(len(frame_idx) - 1))


def test_missing_video_raises(tmp_path):
    with pytest.raises((FileNotFoundError, RuntimeError)):
        track_ball(tmp_path / "nonexistent.mp4")


def test_frame_indices_are_consecutive_when_no_skips(monkeypatch, video_or_skip):
    _mock_actions(monkeypatch, [
        ("click", (1.0, 1.0)),
        ("click", (2.0, 2.0)),
        ("click", (3.0, 3.0)),
        ("enter", None),
    ])
    _, frame_idx = track_ball(video_or_skip)
    np.testing.assert_array_equal(frame_idx, [0, 1, 2])


def test_skipped_frames_are_omitted(monkeypatch, video_or_skip):
    _mock_actions(monkeypatch, [
        ("click", (1.0, 1.0)),    # frame 0
        ("space", None),           # frame 1 — skipped
        ("space", None),           # frame 2 — skipped
        ("click", (3.0, 3.0)),    # frame 3
        ("enter", None),
    ])
    _, frame_idx = track_ball(video_or_skip)
    np.testing.assert_array_equal(frame_idx, [0, 3])
