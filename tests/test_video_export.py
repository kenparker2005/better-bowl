import json
import os

import cv2
import numpy as np
import pytest

from bowlbetter.ball_detection import BallDetection
from bowlbetter.video_export import _draw_trail, _lane_polygon, render_tracking_video


VIDEO_PATH = "data/Img 5284.mp4"

# Calibration points scaled to a 100x100 synthetic frame.
# 7/10-pin are above (smaller y) the 1-pin — matches real-video geometry.
SMALL_CALIB = np.array([
    [50.0, 30.0],  # 1-pin
    [30.0, 22.0],  # 7-pin  (further down lane → higher in image)
    [70.0, 22.0],  # 10-pin
    [10.0, 90.0],  # foul-left
    [90.0, 90.0],  # foul-right
])


def _make_test_video(path, num_frames=10, width=100, height=100, fps=30.0):
    """Write a minimal solid-colour video for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _count_frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count


def _det(frame_idx, cx=50.0, cy=60.0, radius=10.0, detected=True):
    """Minimal BallDetection for tests."""
    bx, by = int(cx - radius), int(cy - radius)
    bw = bh = int(2 * radius)
    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy + radius / 2),   # bottom-biased
        bbox=(bx, by, bw, bh),
        area=int(3.14 * radius ** 2),
        radius=radius,
        detected=detected,
    )


# ---------------------------------------------------------------------------
# _lane_polygon
# ---------------------------------------------------------------------------

def test_lane_polygon_shape():
    poly = _lane_polygon(SMALL_CALIB)
    assert poly.shape == (4, 2)
    assert poly.dtype == np.int32


def test_lane_polygon_order():
    poly = _lane_polygon(SMALL_CALIB)
    fl_l, fl_r, pin10, pin7 = poly
    np.testing.assert_array_equal(fl_l,  SMALL_CALIB[3].astype(int))
    np.testing.assert_array_equal(fl_r,  SMALL_CALIB[4].astype(int))
    np.testing.assert_array_equal(pin10, SMALL_CALIB[2].astype(int))
    np.testing.assert_array_equal(pin7,  SMALL_CALIB[1].astype(int))


# ---------------------------------------------------------------------------
# _draw_trail
# ---------------------------------------------------------------------------

def test_draw_trail_noop_on_single_point():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    original = frame.copy()
    _draw_trail(frame, [(50, 50)])
    np.testing.assert_array_equal(frame, original)


def test_draw_trail_noop_on_empty():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    original = frame.copy()
    _draw_trail(frame, [])
    np.testing.assert_array_equal(frame, original)


def test_draw_trail_two_points_changes_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    _draw_trail(frame, [(10, 10), (80, 80)])
    assert frame.sum() > 0


def test_draw_trail_does_not_raise_with_full_trail():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    trail = [(10 + i * 10, 10 + i * 5) for i in range(15)]
    _draw_trail(frame, trail)
    assert frame.sum() > 0


# ---------------------------------------------------------------------------
# render_tracking_video — synthetic video
# ---------------------------------------------------------------------------

def test_render_creates_output_file(tmp_path):
    src = tmp_path / "src.mp4"
    _make_test_video(src)
    out = tmp_path / "out.mp4"
    render_tracking_video(src, out, SMALL_CALIB, [], np.empty((0, 2)))
    assert out.exists()
    assert out.stat().st_size > 0


def test_render_frame_count_matches_input(tmp_path):
    src = tmp_path / "src.mp4"
    _make_test_video(src, num_frames=12)
    out = tmp_path / "out.mp4"
    render_tracking_video(src, out, SMALL_CALIB, [], np.empty((0, 2)))
    assert _count_frames(out) == 12


def test_render_resolution_matches_input(tmp_path):
    src = tmp_path / "src.mp4"
    _make_test_video(src, width=120, height=80)
    out = tmp_path / "out.mp4"
    render_tracking_video(src, out, SMALL_CALIB, [], np.empty((0, 2)))
    cap = cv2.VideoCapture(str(out))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert w == 120
    assert h == 80


def test_render_with_detections_does_not_crash(tmp_path):
    src = tmp_path / "src.mp4"
    _make_test_video(src, num_frames=10)
    out = tmp_path / "out.mp4"
    dets     = [_det(3), _det(5), _det(7)]
    world_xy = np.array([[0.1, 10.], [0.05, 15.], [0.0, 20.]])
    render_tracking_video(src, out, SMALL_CALIB, dets, world_xy)
    assert _count_frames(out) == 10


def test_render_with_interpolated_detections(tmp_path):
    """Interpolated detections (detected=False) should render without error."""
    src = tmp_path / "src.mp4"
    _make_test_video(src, num_frames=10)
    out = tmp_path / "out.mp4"
    dets = [
        _det(2, detected=True),
        _det(3, detected=False),   # interpolated
        _det(4, detected=True),
    ]
    world_xy = np.array([[0.0, 8.], [0.0, 10.], [0.0, 12.]])
    render_tracking_video(src, out, SMALL_CALIB, dets, world_xy)
    assert _count_frames(out) == 10


def test_render_detection_on_every_frame(tmp_path):
    src = tmp_path / "src.mp4"
    _make_test_video(src, num_frames=5)
    out = tmp_path / "out.mp4"
    dets     = [_det(i, cx=50.0 + i, cy=60.0 - i * 3) for i in range(5)]
    world_xy = np.array([[0.1 * i, 10. + i * 5] for i in range(5)])
    render_tracking_video(src, out, SMALL_CALIB, dets, world_xy, trail_length=3)
    assert _count_frames(out) == 5


def test_render_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        render_tracking_video(
            tmp_path / "nonexistent.mp4",
            tmp_path / "out.mp4",
            SMALL_CALIB,
            [],
            np.empty((0, 2)),
        )


# ---------------------------------------------------------------------------
# render_tracking_video — real video smoke test
# ---------------------------------------------------------------------------

@pytest.fixture
def video_or_skip():
    if not os.path.exists(VIDEO_PATH):
        pytest.skip(f"Test video not present: {VIDEO_PATH}")
    return VIDEO_PATH


def test_render_real_video_frame_count_and_resolution(video_or_skip, tmp_path):
    """Smoke test: run full auto-detection (with gap fill), render, check output shape."""
    with open("outputs/Img 5284.cache.json") as f:
        cache = json.load(f)
    calib_pts = np.array(cache["calibration_points"], dtype=float)

    from bowlbetter.ball_detection import (
        detect_ball_in_window, fill_detection_gaps, search_box_from_calibration,
    )
    from bowlbetter.geometry import WORLD_POINTS
    from bowlbetter.homography import apply_homography, compute_homography

    search_box = search_box_from_calibration(calib_pts)
    dets = detect_ball_in_window(video_or_skip, search_box)
    dets = fill_detection_gaps(dets, max_gap=3)

    H = compute_homography(calib_pts, WORLD_POINTS)
    world_xy = np.array([apply_homography(H, np.array(d.centroid)) for d in dets])

    out = tmp_path / "tracked.mp4"
    render_tracking_video(video_or_skip, out, calib_pts, dets, world_xy)

    assert out.exists()
    cap = cv2.VideoCapture(str(out))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert w == 1080
    assert h == 1080
    assert _count_frames(out) == 336
