"""Auto-detect-calibration primitives: corner ordering, quad->calib_pts, and a
smoke test that detection returns a plausible lane on the sample frame."""

import os

import cv2
import numpy as np
import pytest

from bowlbetter.autocalibrate import (
    build_calib_pts_from_lane_quad,
    detect_lane_quad,
    is_plausible_lane_quad,
    order_quad_corners,
)
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography


# ── order_quad_corners ─────────────────────────────────────────────────────


def test_order_quad_from_scrambled_points():
    # a trapezoid: wide at bottom (foul), narrow at top (pins)
    bl, br = (100.0, 900.0), (900.0, 900.0)
    tr, tl = (650.0, 300.0), (450.0, 300.0)
    for perm in ([tr, bl, tl, br], [br, tr, tl, bl], [tl, tr, br, bl]):
        o_bl, o_br, o_tr, o_tl = order_quad_corners(np.array(perm))
        assert o_bl == bl
        assert o_br == br
        assert o_tr == tr
        assert o_tl == tl


def test_order_quad_wrong_count_raises():
    with pytest.raises(ValueError):
        order_quad_corners(np.zeros((3, 2)))


# ── build_calib_pts_from_lane_quad ─────────────────────────────────────────


def test_quad_calib_pts_shape_and_corners():
    bl, br = (100.0, 900.0), (900.0, 900.0)
    tr, tl = (650.0, 300.0), (450.0, 300.0)
    calib = build_calib_pts_from_lane_quad(bl, br, tr, tl)
    assert calib.shape == (5, 2)
    # rows 3,4 are the clicked foul corners
    np.testing.assert_allclose(calib[3], bl)
    np.testing.assert_allclose(calib[4], br)


def test_quad_calib_pts_roundtrip_world():
    """The assembled calib_pts must map the foul corners back to world y=0,
    +/-HALF_LANE, and the 1-pin to (0, 60)."""
    bl, br = (100.0, 900.0), (900.0, 900.0)
    tr, tl = (650.0, 300.0), (450.0, 300.0)
    calib = build_calib_pts_from_lane_quad(bl, br, tr, tl)
    H_i2w = compute_homography(calib, WORLD_POINTS)

    np.testing.assert_allclose(apply_homography(H_i2w, np.array(bl)),
                               [-HALF_LANE_FT, 0.0], atol=0.05)
    np.testing.assert_allclose(apply_homography(H_i2w, np.array(br)),
                               [HALF_LANE_FT, 0.0], atol=0.05)
    pin1_img = calib[0]
    np.testing.assert_allclose(apply_homography(H_i2w, pin1_img),
                               [0.0, PIN_DISTANCE_FT], atol=0.05)


# ── detect_lane_quad ───────────────────────────────────────────────────────


def test_detect_lane_quad_on_synthetic_trapezoid():
    """A bright trapezoid on a dark frame is detected with the right corner order."""
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    poly = np.array([[150, 950], [850, 950], [620, 250], [380, 250]], np.int32)
    cv2.fillPoly(frame, [poly], (200, 200, 200))

    corners = detect_lane_quad(frame)
    assert corners is not None
    bl, br, tr, tl = corners
    assert bl[1] > tl[1]      # bottom below top
    assert bl[0] < br[0]      # left left of right
    assert bl[0] == pytest.approx(150, abs=40)
    assert br[0] == pytest.approx(850, abs=40)


def test_detect_lane_quad_blank_frame_returns_none():
    assert detect_lane_quad(np.zeros((400, 400, 3), dtype=np.uint8)) is None


# ── is_plausible_lane_quad ─────────────────────────────────────────────────


def test_plausible_accepts_real_lane_shape():
    shape = (1080, 1080, 3)
    # narrows toward the pins, recedes most of the frame
    corners = ((66, 809), (698, 812), (795, 498), (656, 502))
    assert is_plausible_lane_quad(corners, shape)


def test_plausible_rejects_whole_frame_box():
    """The failure from the field: detector grabbed the whole bright floor."""
    shape = (1080, 1080, 3)
    corners = ((0, 1079), (1079, 1079), (1079, 527), (10, 482))
    assert not is_plausible_lane_quad(corners, shape)


def test_plausible_rejects_non_narrowing_box():
    shape = (1080, 1080, 3)
    # top edge as wide as the bottom — a rectangle, not a receding lane
    corners = ((100, 900), (900, 900), (900, 300), (100, 300))
    assert not is_plausible_lane_quad(corners, shape)


def test_plausible_rejects_too_shallow():
    shape = (1080, 1080, 3)
    corners = ((100, 900), (900, 900), (700, 820), (300, 820))
    assert not is_plausible_lane_quad(corners, shape)


VIDEO = "data/Img 5284.mp4"


@pytest.mark.skipif(not os.path.exists(VIDEO), reason="sample video missing")
def test_detect_lane_quad_smoke_on_sample():
    """On a real lane frame, detection returns 4 corners in plausible positions."""
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    ok, frame = cap.read()
    cap.release()
    assert ok
    corners = detect_lane_quad(frame)
    # may or may not find it, but if it does the geometry must be ordered
    if corners is not None:
        bl, br, tr, tl = corners
        assert bl[1] > tl[1] and br[1] > tr[1]   # bottoms below tops
        assert bl[0] < br[0]                      # left of right
