import os

import cv2
import numpy as np
import pytest

import json

from bowlbetter.ball_detection import (
    BallDetection,
    BallDetector,
    _find_best_ball_blob,
    detect_ball_in_window,
    draw_ball_detection,
    draw_trajectory,
    search_box_from_calibration,
)
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT


VIDEO_PATH = "data/Img 5284.mp4"


def test_find_best_ball_blob_returns_none_on_empty_mask():
    mask = np.zeros((400, 400), dtype=np.uint8)
    det = _find_best_ball_blob(mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0)
    assert det is None


def test_find_best_ball_blob_finds_single_blob():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 20, 255, -1)
    det = _find_best_ball_blob(mask, frame_idx=42, min_area=100, max_area=5000, max_aspect_ratio=3.0)
    assert det is not None
    assert det.frame_idx == 42
    assert abs(det.centroid[0] - 200) < 5
    # Centroid y should be at the bottom of the bbox (~220)
    assert 215 <= det.centroid[1] <= 225


def test_find_best_ball_blob_picks_largest():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (100, 200), 10, 255, -1)  # smaller
    cv2.circle(mask, (300, 200), 30, 255, -1)  # larger
    det = _find_best_ball_blob(mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0)
    assert det is not None
    assert abs(det.centroid[0] - 300) < 5


def test_find_best_ball_blob_filters_too_small():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 4, 255, -1)
    det = _find_best_ball_blob(mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0)
    assert det is None


def test_find_best_ball_blob_filters_too_large():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (350, 350), 255, -1)  # area ~90000
    det = _find_best_ball_blob(mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=10.0)
    assert det is None


def test_find_best_ball_blob_search_box_keeps_blob_inside():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 20, 255, -1)
    det = _find_best_ball_blob(
        mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0,
        search_box=(150, 150, 250, 250),
    )
    assert det is not None


def test_find_best_ball_blob_search_box_rejects_blob_outside():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 20, 255, -1)  # centroid near (50, 69) — outside box
    det = _find_best_ball_blob(
        mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0,
        search_box=(150, 150, 250, 250),
    )
    assert det is None


def test_find_best_ball_blob_search_box_picks_correct_blob_when_two_present():
    """Two blobs: one inside the search box, one larger but outside. Should pick inside blob."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 20, 255, -1)  # inside box, smaller
    cv2.circle(mask, (50, 50), 30, 255, -1)    # outside box, larger
    det = _find_best_ball_blob(
        mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0,
        search_box=(150, 150, 250, 250),
    )
    assert det is not None
    assert abs(det.centroid[0] - 200) < 10


def test_find_best_ball_blob_filters_high_aspect_ratio():
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(mask, (100, 200), (300, 210), 255, -1)  # 200x10
    det = _find_best_ball_blob(mask, frame_idx=0, min_area=100, max_area=5000, max_aspect_ratio=3.0)
    assert det is None


def test_ball_detector_bootstrap_returns_none():
    lane_mask = np.full((400, 400), 255, dtype=np.uint8)
    detector = BallDetector(lane_mask)
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    assert detector.bootstrap(frame) is None


def test_ball_detector_detects_new_blob_after_bootstrap():
    """Bootstrap with uniform background, then a frame with a bright circle should produce a detection."""
    lane_mask = np.full((400, 400), 255, dtype=np.uint8)
    detector = BallDetector(lane_mask)

    static = np.full((400, 400, 3), 100, dtype=np.uint8)
    for _ in range(30):
        detector.bootstrap(static)

    frame_with_ball = static.copy()
    cv2.circle(frame_with_ball, (200, 200), 20, (255, 255, 255), -1)
    det = detector.detect(frame_with_ball, frame_idx=100)
    assert det is not None
    assert det.frame_idx == 100
    assert abs(det.centroid[0] - 200) < 15


def test_ball_detector_search_box_excludes_blob_outside():
    """Blob that passes size filters but falls outside search_box must not be returned."""
    lane_mask = np.full((400, 400), 255, dtype=np.uint8)
    detector = BallDetector(lane_mask, search_box=(150, 150, 250, 250))

    static = np.full((400, 400, 3), 100, dtype=np.uint8)
    for _ in range(30):
        detector.bootstrap(static)

    frame = static.copy()
    cv2.circle(frame, (50, 50), 20, (255, 255, 255), -1)  # outside search box
    det = detector.detect(frame, frame_idx=10)
    assert det is None


def test_ball_detector_search_box_keeps_blob_inside():
    lane_mask = np.full((400, 400), 255, dtype=np.uint8)
    detector = BallDetector(lane_mask, search_box=(150, 150, 250, 250))

    static = np.full((400, 400, 3), 100, dtype=np.uint8)
    for _ in range(30):
        detector.bootstrap(static)

    frame = static.copy()
    cv2.circle(frame, (200, 200), 20, (255, 255, 255), -1)  # inside search box
    det = detector.detect(frame, frame_idx=10)
    assert det is not None
    assert abs(det.centroid[0] - 200) < 15


def test_ball_detector_respects_lane_mask():
    """A ball outside the lane mask should not be detected."""
    lane_mask = np.zeros((400, 400), dtype=np.uint8)
    lane_mask[:, 200:300] = 255  # only the center column is allowed

    detector = BallDetector(lane_mask)
    static = np.full((400, 400, 3), 100, dtype=np.uint8)
    for _ in range(30):
        detector.bootstrap(static)

    frame = static.copy()
    cv2.circle(frame, (50, 200), 20, (255, 255, 255), -1)  # outside the lane column
    det = detector.detect(frame, frame_idx=10)
    assert det is None


def test_ball_detector_returns_none_when_no_change():
    """If the new frame matches the bootstrapped background, no detection should fire."""
    lane_mask = np.full((400, 400), 255, dtype=np.uint8)
    detector = BallDetector(lane_mask)
    static = np.full((400, 400, 3), 100, dtype=np.uint8)
    for _ in range(30):
        detector.bootstrap(static)
    assert detector.detect(static, frame_idx=100) is None


def test_draw_ball_detection_does_not_mutate_input():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    det = BallDetection(frame_idx=0, centroid=(200.0, 220.0), bbox=(180, 180, 40, 40), area=1200)
    annotated = draw_ball_detection(frame, det)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


def test_search_box_from_calibration_sensible_bounds():
    """search_box_from_calibration with real cached clicks for Img 5284 produces valid bounds."""
    with open("outputs/Img 5284.cache.json") as f:
        cache = json.load(f)
    calib_pts = np.array(cache["calibration_points"], dtype=float)
    x_min, y_min, x_max, y_max = search_box_from_calibration(calib_pts, x_margin=25)
    # x should bracket 7-pin (col ~675) and 10-pin (col ~783) plus margin
    assert x_min < 675
    assert x_max > 783
    # y_min = 1-pin row (~504, high in image); y_max = foul-line row (~813)
    assert y_min < y_max
    assert y_min < 550
    assert y_max > 800


def test_search_box_margin_widens_bounds():
    calib_pts = np.array([
        [540.0, 200.0],  # 1-pin
        [400.0, 220.0],  # 7-pin
        [680.0, 220.0],  # 10-pin
        [200.0, 900.0],  # foul-left
        [880.0, 900.0],  # foul-right
    ])
    x0, _, x1, _ = search_box_from_calibration(calib_pts, x_margin=0)
    xa, _, xb, _ = search_box_from_calibration(calib_pts, x_margin=50)
    assert xa == x0 - 50
    assert xb == x1 + 50


@pytest.fixture
def video_or_skip():
    if not os.path.exists(VIDEO_PATH):
        pytest.skip(f"Test video not present: {VIDEO_PATH}")
    return VIDEO_PATH


def test_detect_ball_in_window_returns_nonempty_on_real_video(video_or_skip):
    """Smoke test: at least one detection using real calibration from the cache file."""
    with open("outputs/Img 5284.cache.json") as f:
        cache = json.load(f)
    calib_pts = np.array(cache["calibration_points"], dtype=float)
    search_box = search_box_from_calibration(calib_pts)
    xy, idx = detect_ball_in_window(video_or_skip, search_box)
    assert len(xy) > 0
    assert len(xy) == len(idx)
    assert xy.shape[1] == 2
    assert all(60 <= f <= 120 for f in idx)


def test_detect_ball_in_window_raises_on_bad_search_box(video_or_skip):
    """A search box that covers nothing should raise RuntimeError."""
    bad_box = (0, 0, 1, 1)  # 1x1 pixel — ball will never be here
    with pytest.raises(RuntimeError, match="No ball detected"):
        detect_ball_in_window(video_or_skip, bad_box)


def test_draw_trajectory_skips_none_entries():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    dets = [
        BallDetection(frame_idx=0, centroid=(100.0, 200.0), bbox=(90, 180, 20, 20), area=400),
        None,
        BallDetection(frame_idx=2, centroid=(150.0, 195.0), bbox=(140, 175, 20, 20), area=400),
        BallDetection(frame_idx=3, centroid=(200.0, 190.0), bbox=(190, 170, 20, 20), area=400),
    ]
    annotated = draw_trajectory(frame, dets)
    assert annotated.sum() > 0
    assert frame.sum() == 0
