import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bowlbetter.calibration import (
    calibrate,
    collect_calibration_clicks,
    read_first_frame,
)
from bowlbetter.geometry import WORLD_POINTS
from bowlbetter.homography import apply_homography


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


def test_read_first_frame_returns_rgb_array(video_or_skip):
    frame = read_first_frame(video_or_skip)
    assert frame.shape == (1080, 1080, 3)
    assert frame.dtype == np.uint8


def test_read_first_frame_missing_video_raises(tmp_path):
    with pytest.raises((FileNotFoundError, RuntimeError)):
        read_first_frame(tmp_path / "nonexistent.mp4")


def test_collect_calibration_clicks_returns_5x2_array(monkeypatch):
    fake_clicks = [(540, 200), (400, 180), (680, 180), (200, 900), (880, 900)]
    monkeypatch.setattr(plt, "ginput", lambda n, timeout: fake_clicks)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    pts = collect_calibration_clicks(frame)
    assert pts.shape == (5, 2)
    np.testing.assert_array_equal(pts, np.array(fake_clicks, dtype=float))


def test_collect_calibration_clicks_too_few_raises(monkeypatch):
    monkeypatch.setattr(plt, "ginput", lambda n, timeout: [(540, 200), (400, 220)])
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        collect_calibration_clicks(frame)


def test_calibrate_end_to_end(monkeypatch, capsys, video_or_skip):
    fake_clicks = [
        (540.0, 200.0),
        (400.0, 180.0),
        (680.0, 180.0),
        (200.0, 900.0),
        (880.0, 900.0),
    ]
    monkeypatch.setattr(plt, "ginput", lambda n, timeout: fake_clicks)

    H, pts = calibrate(video_or_skip)

    assert H.shape == (3, 3)
    assert pts.shape == (5, 2)
    np.testing.assert_array_equal(pts, np.array(fake_clicks))

    for img, world in zip(pts, WORLD_POINTS):
        projected = apply_homography(H, img)
        np.testing.assert_allclose(projected, world, atol=0.5)

    captured = capsys.readouterr()
    assert "Calibration clicks" in captured.out
    assert "1-pin" in captured.out
    assert "540.00" in captured.out
