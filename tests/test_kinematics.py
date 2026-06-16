import numpy as np
import pytest

from bowlbetter.kinematics import (
    fit_trajectory,
    gate_detections,
    robust_speed_mph,
)


# ── gate_detections ────────────────────────────────────────────────────────


def test_gate_removes_out_of_lane_garbage():
    """Detections with |x| beyond the lane margin are dropped."""
    world_xy = np.array([
        [-4.4, 49.0],   # garbage left of gutter
        [-5.0, 59.0],   # garbage
        [1.3, 3.0],     # real ball
        [1.2, 10.0],    # real ball
    ])
    frames = np.array([38, 52, 55, 60])
    clean_xy, clean_fr = gate_detections(world_xy, frames)
    assert len(clean_xy) == 2
    assert set(clean_fr.tolist()) == {55, 60}
    assert np.all(np.abs(clean_xy[:, 0]) < 2.1)


def test_gate_enforces_monotonic_down_lane():
    """A frame whose y jumps backward beyond tolerance is dropped."""
    world_xy = np.array([
        [1.0, 10.0],
        [1.0, 20.0],
        [1.0, 12.0],   # backward jump — drop
        [1.0, 30.0],
    ])
    frames = np.array([60, 61, 62, 63])
    clean_xy, clean_fr = gate_detections(world_xy, frames)
    assert clean_fr.tolist() == [60, 61, 63]
    assert np.all(np.diff(clean_xy[:, 1]) > 0)


def test_gate_dedupes_same_frame_detections():
    """Two detections on one frame (hough + mog2) are averaged to one point."""
    world_xy = np.array([
        [1.0, 10.0],
        [1.2, 14.0],   # same frame 61, different reading
        [1.0, 20.0],
    ])
    frames = np.array([61, 61, 62])
    clean_xy, clean_fr = gate_detections(world_xy, frames)
    assert clean_fr.tolist() == [61, 62]
    # frame 61 averaged: x=(1.0+1.2)/2=1.1, y=(10+14)/2=12
    np.testing.assert_allclose(clean_xy[0], [1.1, 12.0])


def test_gate_drops_below_foul_and_past_pins():
    world_xy = np.array([
        [0.5, -2.0],    # behind foul line
        [0.5, 30.0],    # ok
        [0.5, 70.0],    # past pins
    ])
    frames = np.array([55, 60, 65])
    clean_xy, clean_fr = gate_detections(world_xy, frames)
    assert clean_fr.tolist() == [60]


def test_gate_handles_empty():
    clean_xy, clean_fr = gate_detections(np.zeros((0, 2)), np.zeros(0, dtype=int))
    assert len(clean_xy) == 0
    assert len(clean_fr) == 0


# ── fit_trajectory ─────────────────────────────────────────────────────────


def test_fit_straight_shot_has_near_zero_entry_angle():
    """A perfectly straight shot has ~0 entry angle."""
    ys = np.linspace(3, 58, 30)
    xs = np.full_like(ys, 0.5)  # no lateral movement
    clean_xy = np.column_stack([xs, ys])
    _, _, entry = fit_trajectory(clean_xy)
    assert entry == pytest.approx(0.0, abs=0.5)


def test_fit_hook_shot_breakpoint_and_angle():
    """A skid-then-hook trajectory: breakpoint near the outside, real entry angle."""
    ys = np.linspace(3, 58, 40)
    # skid straight at x=1.3 until y=35, then hook toward x=0.3
    xs = np.where(ys < 35, 1.3, 1.3 - (ys - 35) * (1.0 / 23.0))
    clean_xy = np.column_stack([xs, ys])
    smoothed, bp, entry = fit_trajectory(clean_xy)

    assert smoothed.shape[1] == 2
    # breakpoint should be on the outside (x near 1.3), in the skid region
    assert bp[0] == pytest.approx(1.3, abs=0.2)
    assert bp[1] < 40
    # entry angle should be a real positive hook angle
    assert entry > 1.0


def test_fit_entry_angle_is_magnitude_positive():
    """Entry angle is reported as a positive magnitude regardless of hook side."""
    ys = np.linspace(3, 58, 30)
    xs = np.linspace(-1.0, -0.2, 30)  # hooking from the left side (lefty)
    clean_xy = np.column_stack([xs, ys])
    _, _, entry = fit_trajectory(clean_xy)
    assert entry > 0


def test_fit_too_few_points_falls_back():
    clean_xy = np.array([[1.0, 5.0], [0.8, 30.0]])
    smoothed, bp, entry = fit_trajectory(clean_xy)
    assert len(smoothed) == 2
    assert entry == 0.0


# ── robust_speed_mph ───────────────────────────────────────────────────────


def test_robust_speed_constant_velocity():
    """20 mph straight shot at 60 fps."""
    fps = 60.0
    target_mph = 20.0
    target_fps = target_mph * 5_280.0 / 3_600.0
    frames = np.arange(20)
    dy = target_fps / fps
    xy = np.column_stack([np.zeros(20), np.arange(20) * dy])
    assert robust_speed_mph(xy, frames, fps) == pytest.approx(target_mph, rel=0.02)


def test_robust_speed_rejects_single_jump():
    """One noisy frame should not move the median speed much."""
    fps = 60.0
    frames = np.arange(11)
    dy = 0.5
    ys = np.arange(11) * dy
    ys[5] += 3.0  # one frame jumps way ahead then the next recovers
    xy = np.column_stack([np.zeros(11), ys])
    clean = robust_speed_mph(xy, frames, fps)
    # median ignores the two outlier segments around frame 5
    expected = (dy / (1 / fps)) * _ft_to_mph()
    assert clean == pytest.approx(expected, rel=0.05)


def _ft_to_mph():
    return 3_600.0 / 5_280.0


def test_robust_speed_too_few_points():
    assert robust_speed_mph(np.array([[0.0, 0.0]]), np.array([0]), 60.0) == 0.0


# ── speed_profile ──────────────────────────────────────────────────────────


def test_speed_profile_decelerating_shot():
    """A ball slowing from ~20 to ~16 mph: release > entry, model recovers speeds."""
    from bowlbetter.kinematics import speed_profile

    fps = 60.0
    n = 40
    frames = np.arange(n)
    # speed decreases linearly 20 -> 16 mph; integrate to get y positions
    speeds_mph = np.linspace(20.0, 16.0, n - 1)
    dy = speeds_mph * (5280.0 / 3600.0) / fps
    ys = np.concatenate([[3.0], 3.0 + np.cumsum(dy)])
    xy = np.column_stack([np.full(n, 0.8), ys])

    prof = speed_profile(xy, frames, fps)
    assert len(prof["y_ft"]) == n              # model speed is per-point now
    assert prof["release_mph"] > prof["entry_mph"]
    assert prof["release_mph"] == pytest.approx(20.0, abs=1.0)
    assert prof["entry_mph"] == pytest.approx(16.0, abs=1.0)
    assert prof["max_mph"] >= prof["min_mph"]


def test_speed_profile_rejects_segment_noise():
    """One jittery frame must not blow up the model speeds the way differencing does."""
    from bowlbetter.kinematics import speed_profile

    fps = 60.0
    n = 30
    frames = np.arange(n)
    dy = 0.4
    ys = np.arange(n) * dy
    ys[15] += 2.0  # a single noisy detection
    xy = np.column_stack([np.zeros(n), ys])
    prof = speed_profile(xy, frames, fps)
    # constant-velocity ~ dy*fps ft/s; model stays near it despite the spike
    expected = dy * fps * (3600.0 / 5280.0)
    assert prof["max_mph"] < expected * 1.5


def test_speed_profile_too_few_points():
    from bowlbetter.kinematics import speed_profile

    prof = speed_profile(np.array([[0.0, 0.0]]), np.array([0]), 60.0)
    assert prof["avg_mph"] == 0.0
    assert len(prof["speed_mph"]) == 0


# ── trajectory_metrics ─────────────────────────────────────────────────────


def test_trajectory_metrics_hook_shot():
    from bowlbetter.kinematics import trajectory_metrics

    fps = 60.0
    ys = np.linspace(3, 58, 40)
    xs = np.where(ys < 35, 1.0, 1.0 - (ys - 35) * (0.7 / 23.0))  # skid then hook
    xy = np.column_stack([xs, ys])
    frames = np.arange(40) + 30

    m = trajectory_metrics(xy, frames, fps)
    # full-shot span
    assert m["y_min_ft"] == pytest.approx(3.0, abs=0.5)
    assert m["y_max_ft"] == pytest.approx(58.0, abs=0.5)
    # ball hooks left: entry x < release x
    assert m["entry_x_ft"] < m["release_x_ft"]
    # entry board is a real board number on the lane (1..39)
    assert 1 <= m["entry_board"] <= 39
    # hook is the lateral range
    assert m["total_hook_ft"] > 0
    assert "smoothed_xy" in m


def test_entry_board_center_is_twenty():
    """A ball entering dead center (x=0) is board 20."""
    from bowlbetter.kinematics import _x_ft_to_board

    assert _x_ft_to_board(0.0) == pytest.approx(20.0)
    # ~0.22 ft right of center is the righty pocket, ~board 17.5
    assert _x_ft_to_board(0.22) == pytest.approx(17.5, abs=0.3)


# ── densify_trajectory ─────────────────────────────────────────────────────


def test_densify_fills_every_frame_and_smooths():
    from bowlbetter.kinematics import densify_trajectory

    fps = 30.0
    # sparse, noisy samples from a smooth underlying hook
    frames = np.array([55, 58, 60, 65, 70, 80, 90, 100, 110, 119])
    t = (frames - 55) / fps
    x_true = 1.3 - 0.2 * t - 0.1 * t**2
    y_true = 3 + 26 * t
    rng = np.random.default_rng(1)
    xy = np.column_stack([x_true + rng.normal(0, 0.05, len(t)),
                          y_true + rng.normal(0, 0.3, len(t))])

    dframes, dworld = densify_trajectory(xy, frames, fps)
    # densely covers the throw, within a couple frames of the endpoints
    # (the very ends may be trimmed if the fit overshoots the observed range)
    assert 55 <= dframes[0] <= 57
    assert 117 <= dframes[-1] <= 119
    assert len(dframes) >= 60
    # y stays monotonic (ball never goes backward) and smooth
    assert np.all(np.diff(dworld[:, 1]) > 0)
    # never drawn outside the observed down-lane range (no endpoint overshoot)
    assert dworld[:, 1].min() >= xy[:, 1].min() - 1e-6
    assert dworld[:, 1].max() <= xy[:, 1].max() + 1e-6
    # the dense curve tracks the true underlying path within noise scale
    td = (dframes - dframes[0]) / fps
    assert np.allclose(dworld[:, 1], dworld[0, 1] + 26 * td, atol=1.5)


def test_densify_too_few_points_passthrough():
    from bowlbetter.kinematics import densify_trajectory

    xy = np.array([[1.0, 5.0], [0.9, 30.0]])
    frames = np.array([60, 70])
    df, dw = densify_trajectory(xy, frames, 30.0)
    assert len(df) == 2


# ── smooth_radius_curve ────────────────────────────────────────────────────


def test_smooth_radius_curve_is_smooth_and_monotonic():
    from bowlbetter.kinematics import smooth_radius_curve

    # exponential perspective shrink 55 -> 8 down the lane, with noise + a spike
    rng = np.random.default_rng(2)
    world_y = np.linspace(3, 58, 30)
    true_r = np.exp(-0.034 * world_y + 4.1)
    radii = true_r * rng.normal(1.0, 0.12, len(world_y))
    radii[15] = 90.0  # one bad detection

    query = np.linspace(3, 58, 80)
    out = smooth_radius_curve(world_y, radii, query)
    # strictly monotonic decreasing — no pulsing
    assert np.all(np.diff(out) < 0)
    # tracks the true curve (spike rejected)
    assert out[0] == pytest.approx(true_r[0], rel=0.15)
    assert out[-1] == pytest.approx(true_r[-1], rel=0.20)
    # back of lane stays tight (single digits), not oversized
    assert out[-1] < 12


def test_smooth_radius_curve_too_few_points():
    from bowlbetter.kinematics import smooth_radius_curve

    out = smooth_radius_curve(np.array([10.0]), np.array([20.0]), np.arange(5))
    assert len(out) == 5
    assert np.all(out == 20.0)
