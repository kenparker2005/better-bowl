import json
import math

import numpy as np
import pytest

from bowlbetter.ball_size import (
    BallSizeModel,
    _vanishing_point_y,
    load_ball_size_model,
    save_ball_size_model,
)


# ---------------------------------------------------------------------------
# BallSizeModel.expected_radius
# ---------------------------------------------------------------------------

def _model(cal_y=700.0, cal_r=20.0, vp_y=400.0):
    return BallSizeModel(cal_image_y=cal_y, cal_radius_px=cal_r, vp_image_y=vp_y)


def test_expected_radius_at_cal_point_equals_cal_radius():
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    assert m.expected_radius(700.0) == pytest.approx(20.0)


def test_expected_radius_closer_to_camera_is_larger():
    """image_y > cal_y means closer to camera → larger apparent radius."""
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    assert m.expected_radius(800.0) > m.expected_radius(700.0)


def test_expected_radius_farther_from_camera_is_smaller():
    """image_y < cal_y means farther from camera → smaller apparent radius."""
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    assert m.expected_radius(600.0) < m.expected_radius(700.0)


def test_expected_radius_linear_with_y():
    """Scale factor is linear in (y - vp_y)."""
    m = _model(cal_y=600.0, cal_r=15.0, vp_y=300.0)
    # At y=450: scale = (450-300)/(600-300) = 0.5  → r = 7.5
    assert m.expected_radius(450.0) == pytest.approx(7.5)


def test_expected_radius_never_below_one():
    """Returns at least 1.0 to avoid zero/negative radius."""
    m = _model(cal_y=700.0, cal_r=5.0, vp_y=690.0)  # near-degenerate
    # any y near vp_y → scale near 0 → clamped to 1.0
    assert m.expected_radius(695.0) >= 1.0


# ---------------------------------------------------------------------------
# BallSizeModel.radius_ok
# ---------------------------------------------------------------------------

def test_radius_ok_within_tolerance():
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    exp = m.expected_radius(700.0)          # = 20.0
    assert m.radius_ok(20.0 * 1.35, 700.0)  # 35 % over — within 40 %
    assert m.radius_ok(20.0 * 0.65, 700.0)  # 35 % under


def test_radius_ok_outside_tolerance():
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    assert not m.radius_ok(20.0 * 1.50, 700.0)  # 50 % over
    assert not m.radius_ok(20.0 * 0.50, 700.0)  # 50 % under


# ---------------------------------------------------------------------------
# BallSizeModel.radius_bounds
# ---------------------------------------------------------------------------

def test_radius_bounds_at_cal_point():
    m = _model(cal_y=700.0, cal_r=20.0, vp_y=400.0)
    lo, hi = m.radius_bounds(700.0)
    assert lo <= 20 <= hi
    assert lo > 0 and hi > lo


def test_radius_bounds_min_never_negative():
    m = _model(cal_y=700.0, cal_r=3.0, vp_y=600.0)  # small expected radius
    lo, hi = m.radius_bounds(400.0)
    assert lo >= 3 and hi > lo


# ---------------------------------------------------------------------------
# _vanishing_point_y
# ---------------------------------------------------------------------------

@pytest.fixture
def real_calib_pts():
    """Calibration points from the test video cache."""
    import json
    with open("outputs/Img 5284.cache.json") as f:
        d = json.load(f)
    return np.array(d["calibration_points"], dtype=float)


def test_vanishing_point_above_pin_row(real_calib_pts):
    """VP should be above (smaller y than) the pin row."""
    _, pin7, pin10, _, _ = real_calib_pts
    pin_row_y = min(pin7[1], pin10[1])
    vp_y = _vanishing_point_y(real_calib_pts)
    assert vp_y < pin_row_y, f"VP y={vp_y:.0f} not above pin row y={pin_row_y:.0f}"


def test_vanishing_point_is_finite(real_calib_pts):
    vp_y = _vanishing_point_y(real_calib_pts)
    assert math.isfinite(vp_y)


def test_vanishing_point_parallel_lines_fallback():
    """Degenerate (parallel) lane lines must not raise."""
    pts = np.array([
        [540.0, 500.0],   # 1-pin
        [400.0, 500.0],   # 7-pin
        [680.0, 500.0],   # 10-pin
        [400.0, 900.0],   # FL_L  (exactly vertical — parallel to right edge)
        [680.0, 900.0],   # FL_R
    ])
    vp_y = _vanishing_point_y(pts)
    assert math.isfinite(vp_y)


# ---------------------------------------------------------------------------
# save / load round-trip
# ---------------------------------------------------------------------------

def test_save_load_round_trip(tmp_path):
    model = _model(cal_y=650.5, cal_r=18.3, vp_y=412.1)
    path = tmp_path / "test.ballsize.json"
    save_ball_size_model(path, model)

    loaded = load_ball_size_model(path)
    assert loaded is not None
    assert loaded.cal_image_y   == pytest.approx(model.cal_image_y)
    assert loaded.cal_radius_px == pytest.approx(model.cal_radius_px)
    assert loaded.vp_image_y    == pytest.approx(model.vp_image_y)


def test_load_returns_none_when_missing(tmp_path):
    result = load_ball_size_model(tmp_path / "nonexistent.json")
    assert result is None


def test_save_creates_parent_dirs(tmp_path):
    nested = tmp_path / "a" / "b" / "c.json"
    save_ball_size_model(nested, _model())
    assert nested.exists()
    raw = json.loads(nested.read_text())
    assert "cal_image_y" in raw
