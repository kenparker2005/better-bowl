"""Tests for the analysis-video minimap geometry and (smoke) the full render."""

import os

import numpy as np
import pytest

from bowlbetter.analysis_video import (
    _MM_H,
    _MM_W,
    _lane_polygon,
    render_analysis_video,
    world_to_minimap,
)
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography


def test_minimap_foul_center_is_bottom_center():
    px, py = world_to_minimap(0.0, 0.0)
    assert px == pytest.approx(_MM_W / 2, abs=1)
    assert py > _MM_H * 0.9   # foul line near the bottom


def test_minimap_pins_center_is_top_center():
    px, py = world_to_minimap(0.0, 60.0)
    assert px == pytest.approx(_MM_W / 2, abs=1)
    assert py < _MM_H * 0.15  # pin deck near the top


def test_minimap_left_right_ordering():
    left, _ = world_to_minimap(-1.5, 30.0)
    right, _ = world_to_minimap(1.5, 30.0)
    assert left < right


def test_minimap_down_lane_moves_up():
    _, near = world_to_minimap(0.0, 5.0)
    _, far = world_to_minimap(0.0, 55.0)
    assert far < near   # further down-lane = higher up the panel


def test_lane_polygon_follows_lane_edges_not_pins():
    """The lane outline corners track the lane edges (world +/-HALF_LANE), not
    the 7/10-pin positions which sit inside the lane."""
    import numpy as np

    calib = np.array([
        [726.61, 499.85], [674.39, 498.40], [781.73, 495.50],   # 1,7,10 pins
        [65.20, 808.80], [699.05, 811.70],                       # BL, BR
    ])
    poly = _lane_polygon(calib)          # (BL, BR, TR, TL) image px
    assert poly.shape == (4, 2)

    H_i2w = compute_homography(calib, WORLD_POINTS)
    # each drawn corner must project to a lane-edge world point (x = +/-HALF_LANE).
    # Tolerances allow for the int pixel rounding in the polygon, amplified by
    # perspective at the far (pin) end.
    for img_pt in poly:
        wx, wy = apply_homography(H_i2w, img_pt.astype(float))
        assert abs(abs(wx) - HALF_LANE_FT) < 0.1       # on a lane edge, not at +/-1.5 pin
        assert (abs(wy) < 1.5) or (abs(wy - PIN_DISTANCE_FT) < 1.5)

    # the back corners (TR, TL) sit OUTSIDE the 10/7-pin x in the image (lane is
    # wider than the pin spacing), confirming we no longer cut in to the pins
    tr_x, tl_x = poly[2][0], poly[3][0]
    pin10_x, pin7_x = calib[2][0], calib[1][0]
    assert tr_x > pin10_x
    assert tl_x < pin7_x


VIDEO = "data/Img 5284.mp4"


@pytest.mark.skipif(not os.path.exists(VIDEO), reason="sample video missing")
def test_render_analysis_video_produces_playable_file(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("imageio_ffmpeg")
    import json

    with open("outputs/Img 5284.cache.json") as f:
        calib_pts = np.array(json.load(f)["calibration_points"])
    from bowlbetter.homography import apply_homography, compute_homography
    from bowlbetter.geometry import WORLD_POINTS

    H = compute_homography(calib_pts, WORLD_POINTS)
    H_w2i = np.linalg.inv(H)
    # a tiny synthetic 3-point track in world coords
    world = [(1.2, 10.0), (1.0, 30.0), (0.7, 50.0)]
    track = {}
    for i, w in enumerate(world):
        img = apply_homography(H_w2i, np.array(w))
        track[60 + i * 5] = ((float(img[0]), float(img[1])), w)

    out = tmp_path / "annot.mp4"
    result = render_analysis_video(VIDEO, out, calib_pts, track, fps=30.0)
    assert result.exists()
    assert result.stat().st_size > 1000   # non-empty encoded video
