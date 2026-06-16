"""Accuracy primitives: fit_ball_size_model (data-driven size) and
refine_ball_center (snap to the true ball center)."""

import cv2
import numpy as np
import pytest

from bowlbetter.ball_detection import refine_ball_center
from bowlbetter.ball_size import BallSizeModel, fit_ball_size_model


# ── fit_ball_size_model ────────────────────────────────────────────────────


def test_fit_recovers_known_perspective_slope():
    """Samples from a known r = k*(y - vp) model recover that model."""
    vp = 400.0
    k = 0.05  # px radius per px below the vanishing point
    ys = np.linspace(450, 900, 30)
    rs = k * (ys - vp)
    samples = list(zip(ys, rs))

    model = fit_ball_size_model(samples, vp_image_y=vp)
    # expected_radius at a few depths matches the generating model
    for y in (500, 700, 850):
        assert model.expected_radius(y) == pytest.approx(k * (y - vp), rel=0.05)


def test_fit_is_robust_to_outliers():
    """A few wild radii must not move the fitted size much (median slope)."""
    vp = 400.0
    k = 0.05
    ys = np.linspace(450, 900, 30)
    rs = k * (ys - vp)
    rs[5] = 200.0   # garbage detection
    rs[20] = 1.5    # garbage detection
    samples = list(zip(ys, rs))

    model = fit_ball_size_model(samples, vp_image_y=vp)
    assert model.expected_radius(700) == pytest.approx(k * (700 - vp), rel=0.10)


def test_fit_falls_back_when_too_few_samples():
    fallback = BallSizeModel(cal_image_y=664.0, cal_radius_px=24.0, vp_image_y=400.0)
    model = fit_ball_size_model([(500, 5)], vp_image_y=400.0, fallback=fallback)
    assert model is fallback


# ── refine_ball_center ─────────────────────────────────────────────────────


def _frame_with_ball(center, radius, shape=(300, 300, 3)):
    frame = np.zeros(shape, dtype=np.uint8)
    cv2.circle(frame, (int(center[0]), int(center[1])), int(radius), (255, 255, 255), -1)
    return frame


def test_refine_snaps_to_true_center():
    """An approximate center offset from the real ball is pulled back onto it."""
    true_c, r = (150.0, 140.0), 20.0
    frame = _frame_with_ball(true_c, r)
    approx = (true_c[0] + 12, true_c[1] - 9)  # off by ~15px

    (cx, cy), rr = refine_ball_center(frame, approx, expected_radius=r)
    assert cx == pytest.approx(true_c[0], abs=3.0)
    assert cy == pytest.approx(true_c[1], abs=3.0)
    assert rr == pytest.approx(r, abs=4.0)


def test_refine_falls_back_when_no_circle():
    """On a blank frame, refinement returns the input unchanged (never worse)."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    approx = (100.0, 100.0)
    (cx, cy), rr = refine_ball_center(frame, approx, expected_radius=15.0)
    assert (cx, cy) == approx
    assert rr == 15.0


def test_refine_ignores_zero_radius():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    out = refine_ball_center(frame, (25.0, 25.0), expected_radius=0.0)
    assert out == ((25.0, 25.0), 0.0)
