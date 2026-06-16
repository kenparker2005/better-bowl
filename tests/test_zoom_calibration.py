"""Zoom-calibration geometry: a rough click plus a precise click on a magnified
crop must recover the exact intended point, so the homography is accurate even
when the rough click is sloppy."""

import numpy as np
import pytest

# streamlit_app imports streamlit (available in the test env); importing the
# module is side-effect-free until main() is called.
from streamlit_app import (
    _REFERENCE_CALIB,
    _ZOOM_DISPLAY_WIDTH,
    fine_click_to_image,
    zoom_crop_box,
)
from bowlbetter.geometry import WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography


_FRAME_SHAPE = (1080, 1080, 3)


def _simulate_two_stage_click(true_pt, coarse_error_px, frame_shape=_FRAME_SHAPE):
    """Simulate: rough click near true_pt (off by coarse_error_px), then a
    PERFECT fine click on the magnified crop. Return the recovered point."""
    coarse = (true_pt[0] + coarse_error_px[0], true_pt[1] + coarse_error_px[1])
    box = zoom_crop_box(coarse, frame_shape)
    x0, y0, x1, _ = box
    # A perfect fine click lands on true_pt's position within the displayed crop.
    scale = (x1 - x0) / _ZOOM_DISPLAY_WIDTH
    fine_xy = ((true_pt[0] - x0) / scale, (true_pt[1] - y0) / scale)
    return fine_click_to_image(fine_xy, box, _ZOOM_DISPLAY_WIDTH)


def test_crop_box_is_square_and_in_bounds():
    box = zoom_crop_box((540, 540), _FRAME_SHAPE, half_size=100)
    x0, y0, x1, y1 = box
    assert (x1 - x0) == (y1 - y0) == 200
    assert 0 <= x0 and x1 <= 1080 and 0 <= y0 and y1 <= 1080


def test_crop_box_clamps_at_edges():
    """A center near the corner shifts the crop fully inside the frame."""
    box = zoom_crop_box((5, 5), _FRAME_SHAPE, half_size=100)
    x0, y0, x1, y1 = box
    assert x0 == 0 and y0 == 0
    assert (x1 - x0) == 200 and (y1 - y0) == 200


def test_fine_click_center_recovers_crop_center():
    box = (100, 100, 300, 300)  # 200px crop
    # center of displayed crop maps back to center of crop in original coords
    center_display = (_ZOOM_DISPLAY_WIDTH / 2, _ZOOM_DISPLAY_WIDTH / 2)
    x, y = fine_click_to_image(center_display, box, _ZOOM_DISPLAY_WIDTH)
    assert x == pytest.approx(200.0)
    assert y == pytest.approx(200.0)


def test_perfect_fine_click_recovers_true_point_despite_sloppy_coarse():
    """Even with a 60px-off rough click, a precise fine click recovers the point."""
    true_pt = (781.7, 495.5)  # the 10-pin in the reference calibration
    recovered = _simulate_two_stage_click(true_pt, coarse_error_px=(60, -45))
    assert recovered[0] == pytest.approx(true_pt[0], abs=0.6)
    assert recovered[1] == pytest.approx(true_pt[1], abs=0.6)


def test_zoom_flow_reconstructs_reference_homography():
    """Sloppy coarse clicks + precise fine clicks on all 5 points reproduce the
    reference homography, so world coordinates come out unchanged."""
    ref = _REFERENCE_CALIB["Img 5284"]
    H_ref = compute_homography(ref, WORLD_POINTS)

    rng = np.random.default_rng(7)
    recovered = np.array([
        _simulate_two_stage_click(tuple(pt), tuple(rng.uniform(-70, 70, 2)))
        for pt in ref
    ])
    H_rec = compute_homography(recovered, WORLD_POINTS)

    # Project a spread of lane points through both homographies; they must match.
    test_img_pts = np.array([
        [400, 800], [700, 700], [730, 550], [720, 520], [740, 510],
    ], dtype=float)
    for p in test_img_pts:
        w_ref = apply_homography(H_ref, p)
        w_rec = apply_homography(H_rec, p)
        np.testing.assert_allclose(w_ref, w_rec, atol=0.05)
