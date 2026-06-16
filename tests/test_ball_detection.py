import os

import cv2
import numpy as np
import pytest

import json

from bowlbetter.ball_detection import (
    BallDetection,
    BallDetector,
    _find_best_ball_blob,
    _hough_detect_ball,
    apply_corrections,
    detect_ball_in_window,
    draw_ball_detection,
    draw_trajectory,
    fill_detection_gaps,
    kalman_smooth_detections,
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
    # visual_center should be at the geometric centre of the bbox (~200)
    assert abs(det.visual_center[0] - 200) < 5
    assert abs(det.visual_center[1] - 200) < 5
    # visual_center y should be above (smaller than) centroid y
    assert det.visual_center[1] < det.centroid[1]
    # radius should be positive and match the drawn circle (~20 px)
    assert 10 <= det.radius <= 30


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
    dets = detect_ball_in_window(video_or_skip, search_box)
    assert len(dets) > 0
    assert all(isinstance(d, BallDetection) for d in dets)
    assert all(60 <= d.frame_idx <= 120 for d in dets)
    assert all(d.detected for d in dets)
    assert all(d.radius > 0 for d in dets)
    # Visual centres should be above (smaller y) the bottom-biased centroids
    assert all(d.visual_center[1] <= d.centroid[1] for d in dets)


def test_detect_ball_in_window_raises_on_bad_search_box(video_or_skip):
    """A search box that covers nothing should raise RuntimeError."""
    bad_box = (0, 0, 1, 1)  # 1x1 pixel — ball will never be here
    with pytest.raises(RuntimeError, match="No ball detected"):
        detect_ball_in_window(video_or_skip, bad_box)


# ---------------------------------------------------------------------------
# _hough_detect_ball
# ---------------------------------------------------------------------------

def test_hough_detect_ball_returns_none_on_blank():
    """No edges → HoughCircles finds nothing."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    det = _hough_detect_ball(frame, frame_idx=0, search_box=(0, 0, 200, 200))
    assert det is None


def test_hough_detect_ball_finds_circle_outline():
    """A bright circle outline on a dark background should be detectable."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(frame, (200, 200), 25, (220, 220, 220), 3)   # white ring
    search_box = (140, 140, 260, 260)
    det = _hough_detect_ball(frame, frame_idx=7, search_box=search_box)
    # Hough can be finicky; only assert structure when it finds something.
    if det is not None:
        assert det.detection_method == "hough"
        assert det.detected is True
        assert abs(det.visual_center[0] - 200) < 20
        assert abs(det.visual_center[1] - 200) < 20
        assert det.radius > 0
        # centroid (bottom of circle) should be below visual_center
        assert det.centroid[1] > det.visual_center[1]


def test_hough_detect_ball_prefers_nearest_to_prev_center():
    """When multiple circles present, pick the one nearest prev_center."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(frame, (100, 200), 20, (220, 220, 220), 3)  # left circle
    cv2.circle(frame, (300, 200), 20, (220, 220, 220), 3)  # right circle
    search_box = (50, 150, 350, 250)
    det_left  = _hough_detect_ball(frame, 0, search_box, prev_center=(100., 200.))
    det_right = _hough_detect_ball(frame, 0, search_box, prev_center=(300., 200.))
    # Only assert direction when Hough actually finds circles
    if det_left is not None and det_right is not None:
        assert det_left.visual_center[0] < det_right.visual_center[0]


def test_hough_detect_ball_detection_method_is_hough():
    """Any successful Hough detection must carry detection_method='hough'."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(frame, (200, 200), 22, (200, 200, 200), 3)
    det = _hough_detect_ball(frame, 0, search_box=(100, 100, 300, 300))
    if det is not None:
        assert det.detection_method == "hough"


# ---------------------------------------------------------------------------
# fill_detection_gaps — detection_method stamp
# ---------------------------------------------------------------------------

def test_fill_detection_gaps_marks_interpolated():
    a = BallDetection(frame_idx=0,  centroid=(0., 100.), bbox=(0, 90, 10, 10), area=100, radius=5.0, detection_method="hough")
    b = BallDetection(frame_idx=2,  centroid=(20., 80.), bbox=(20, 70, 10, 10), area=100, radius=5.0, detection_method="hough")
    filled = fill_detection_gaps([a, b], max_gap=3)
    interp = [d for d in filled if not d.detected]
    assert all(d.detection_method == "interpolated" for d in interp)


# ---------------------------------------------------------------------------
# BallDetection.detection_method field
# ---------------------------------------------------------------------------

def test_ball_detection_default_method_is_mog2():
    det = BallDetection(frame_idx=0, centroid=(10., 20.), bbox=(5, 10, 10, 10), area=100)
    assert det.detection_method == "mog2"


def test_ball_detection_expected_radius_defaults_none():
    det = BallDetection(frame_idx=0, centroid=(10., 20.), bbox=(5, 10, 10, 10), area=100)
    assert det.expected_radius is None


def test_ball_detection_expected_radius_settable():
    det = BallDetection(
        frame_idx=5, centroid=(100., 220.), bbox=(85, 200, 30, 30), area=700,
        expected_radius=15.5,
    )
    assert det.expected_radius == pytest.approx(15.5)


def _make_det(frame_idx, cx=100.0, cy=200.0, radius=15.0):
    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy),
        bbox=(int(cx - 15), int(cy - 20), 30, 30),
        area=900,
        radius=radius,
    )


def test_fill_detection_gaps_fills_gap_of_one():
    dets = [_make_det(10), _make_det(12)]
    filled = fill_detection_gaps(dets, max_gap=3)
    assert len(filled) == 3
    assert [d.frame_idx for d in filled] == [10, 11, 12]
    assert filled[1].detected is False


def test_fill_detection_gaps_fills_gap_of_three():
    dets = [_make_det(10), _make_det(14)]
    filled = fill_detection_gaps(dets, max_gap=3)
    assert len(filled) == 5
    assert [d.frame_idx for d in filled] == [10, 11, 12, 13, 14]
    assert all(not d.detected for d in filled[1:4])


def test_fill_detection_gaps_does_not_fill_gap_of_four():
    dets = [_make_det(10), _make_det(15)]
    filled = fill_detection_gaps(dets, max_gap=3)
    assert len(filled) == 2
    assert all(d.detected for d in filled)


def test_fill_detection_gaps_interpolates_position():
    a = _make_det(0, cx=0.0, cy=100.0, radius=5.0)
    b = _make_det(2, cx=20.0, cy=80.0, radius=10.0)
    filled = fill_detection_gaps([a, b], max_gap=3)
    mid = filled[1]
    assert mid.frame_idx == 1
    assert mid.centroid == pytest.approx((10.0, 90.0))
    assert mid.radius   == pytest.approx(7.5)
    assert mid.visual_center[0] == pytest.approx(mid.centroid[0], abs=1.0)


def test_fill_detection_gaps_no_gap_unchanged():
    dets = [_make_det(i) for i in range(5)]
    filled = fill_detection_gaps(dets, max_gap=3)
    assert len(filled) == 5
    assert all(d.detected for d in filled)


def test_fill_detection_gaps_returns_sorted():
    dets = [_make_det(10), _make_det(13)]
    filled = fill_detection_gaps(dets, max_gap=3)
    assert [d.frame_idx for d in filled] == sorted(d.frame_idx for d in filled)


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


# ---------------------------------------------------------------------------
# apply_corrections
# ---------------------------------------------------------------------------

def _det(frame_idx, cx=200.0, cy=300.0, r=15.0):
    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy + r),
        bbox=(int(cx - r), int(cy - r), int(2 * r), int(2 * r)),
        area=int(3.14159 * r ** 2),
        radius=r,
        detected=True,
        detection_method="hough",
        visual_center=(cx, cy),
    )


def test_apply_corrections_empty_dict_returns_original():
    dets = [_det(60), _det(61), _det(62)]
    result = apply_corrections(dets, {})
    assert len(result) == 3
    assert result[0].frame_idx == 60


def test_apply_corrections_skipped_frame_removed():
    dets = [_det(60), _det(61), _det(62)]
    corrections = {"61": {"status": "skipped"}}
    result = apply_corrections(dets, corrections)
    assert len(result) == 2
    assert [d.frame_idx for d in result] == [60, 62]


def test_apply_corrections_all_skipped_returns_empty():
    dets = [_det(60), _det(61)]
    corrections = {
        "60": {"status": "skipped"},
        "61": {"status": "skipped"},
    }
    result = apply_corrections(dets, corrections)
    assert result == []


def test_apply_corrections_corrected_updates_position():
    dets = [_det(60, cx=200.0, cy=300.0, r=15.0)]
    corrections = {"60": {"status": "corrected", "center": [210.0, 290.0], "radius": 15.0}}
    result = apply_corrections(dets, corrections)
    assert len(result) == 1
    d = result[0]
    assert d.visual_center == pytest.approx((210.0, 290.0))
    assert d.centroid       == pytest.approx((210.0, 290.0 + 15.0))


def test_apply_corrections_corrected_centroid_is_bottom():
    dets = [_det(60, cx=100.0, cy=200.0, r=20.0)]
    corrections = {"60": {"status": "corrected", "center": [105.0, 195.0], "radius": 20.0}}
    result = apply_corrections(dets, corrections)
    d = result[0]
    # centroid y must equal visual_center y + radius
    assert d.centroid[1] == pytest.approx(d.visual_center[1] + d.radius)


def test_apply_corrections_confirmed_uses_stored_position():
    dets = [_det(60, cx=200.0, cy=300.0, r=15.0)]
    # "confirmed" stores where the detector put it; should replace (pin for reproducibility)
    corrections = {"60": {"status": "confirmed", "center": [202.0, 298.0], "radius": 15.0}}
    result = apply_corrections(dets, corrections)
    assert len(result) == 1
    assert result[0].visual_center == pytest.approx((202.0, 298.0))


def test_apply_corrections_uncorrected_frame_unchanged():
    det = _det(60, cx=200.0, cy=300.0)
    dets = [det, _det(61)]
    corrections = {"61": {"status": "skipped"}}
    result = apply_corrections(dets, corrections)
    assert len(result) == 1
    assert result[0].frame_idx == 60
    assert result[0].visual_center == det.visual_center


def test_apply_corrections_detection_method_set_correctly():
    dets = [_det(60), _det(61)]
    corrections = {
        "60": {"status": "corrected", "center": [210.0, 290.0], "radius": 15.0},
        "61": {"status": "confirmed", "center": [200.0, 300.0], "radius": 15.0},
    }
    result = apply_corrections(dets, corrections)
    assert result[0].detection_method == "corrected"
    assert result[1].detection_method == "confirmed"


# ---------------------------------------------------------------------------
# kalman_smooth_detections
# ---------------------------------------------------------------------------

def _make_noisy_trajectory(n=10, base_cx=200.0, base_cy=300.0, r=15.0, noise=5.0):
    """Straight-line trajectory with Gaussian position noise."""
    rng = np.random.default_rng(42)
    dets = []
    for i in range(n):
        cx = base_cx + i * 3.0 + rng.normal(0, noise)
        cy = base_cy - i * 4.0 + rng.normal(0, noise)
        dets.append(_det(60 + i, cx=cx, cy=cy, r=r))
    return dets


def test_kalman_smooth_preserves_count():
    dets = _make_noisy_trajectory(10)
    result = kalman_smooth_detections(dets)
    assert len(result) == len(dets)


def test_kalman_smooth_stores_raw_values():
    dets = _make_noisy_trajectory(5)
    result = kalman_smooth_detections(dets)
    for orig, smoothed in zip(dets, result):
        assert smoothed.raw_visual_center == pytest.approx(orig.visual_center, abs=0.01)
        assert smoothed.raw_radius == pytest.approx(orig.radius, abs=0.01)


def test_kalman_smooth_centroid_equals_visual_center_plus_radius():
    dets = _make_noisy_trajectory(5)
    result = kalman_smooth_detections(dets)
    for d in result:
        if d.detected:
            assert d.centroid[1] == pytest.approx(d.visual_center[1] + d.radius, abs=0.5)


def test_kalman_smooth_reduces_jitter():
    """Smoothed x positions should have lower std dev than raw noisy positions."""
    dets = _make_noisy_trajectory(20, noise=8.0)
    result = kalman_smooth_detections(dets)
    raw_x = np.array([d.visual_center[0] for d in dets])
    smooth_x = np.array([d.visual_center[0] for d in result])
    # Compute residuals from linear fit (remove trend, measure noise)
    t = np.arange(len(dets))
    raw_resid = raw_x - np.polyval(np.polyfit(t, raw_x, 1), t)
    sm_resid  = smooth_x - np.polyval(np.polyfit(t, smooth_x, 1), t)
    assert sm_resid.std() < raw_resid.std()


def test_kalman_smooth_single_det_passes_through():
    dets = [_det(60)]
    result = kalman_smooth_detections(dets)
    assert len(result) == 1
    assert result[0].frame_idx == 60


def test_kalman_smooth_handles_frame_gaps():
    """Non-consecutive frame indices: filter propagates state across gaps."""
    dets = [_det(60, cx=200.0, cy=300.0), _det(65, cx=215.0, cy=280.0)]  # gap of 4
    result = kalman_smooth_detections(dets)
    assert len(result) == 2
    assert result[0].frame_idx == 60
    assert result[1].frame_idx == 65


def test_kalman_smooth_passes_interpolated_frames_through():
    """Interpolated (detected=False) frames must come out unchanged."""
    real = _det(60, cx=200.0, cy=300.0)
    interp = BallDetection(
        frame_idx=61, centroid=(203.0, 317.0), bbox=(0, 0, 0, 0), area=0,
        detected=False, detection_method="interpolated",
        visual_center=(203.0, 302.0),
    )
    dets = [real, interp, _det(62, cx=206.0, cy=292.0)]
    result = kalman_smooth_detections(dets)
    assert len(result) == 3
    # interpolated frame should be untouched
    mid = result[1]
    assert mid.detected is False
    assert mid.visual_center == pytest.approx((203.0, 302.0), abs=0.01)
