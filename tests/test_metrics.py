import numpy as np

from bowlbetter.metrics import breakpoint_xy, entry_angle


def test_breakpoint_returns_max_abs_x_position():
    xs = np.array([0.0, 1.0, -2.0, 1.0, 0.0])
    ys = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert breakpoint_xy(xs, ys) == (-2.0, 30.0)


def test_breakpoint_preserves_signed_x():
    """Breakpoint x is the signed value, not abs(x). MATLAB does xS(idx) not abs(xS(idx))."""
    xs = np.array([0.0, -3.0, 1.0, 0.0])
    ys = np.array([1.0, 2.0, 3.0, 4.0])
    assert breakpoint_xy(xs, ys) == (-3.0, 2.0)


def test_breakpoint_positive_x():
    xs = np.array([0.5, 2.0, -1.0, 0.0])
    ys = np.array([10.0, 20.0, 30.0, 40.0])
    assert breakpoint_xy(xs, ys) == (2.0, 20.0)


def test_breakpoint_first_index_on_tie():
    """np.argmax and MATLAB max both return the first occurrence on ties."""
    xs = np.array([2.0, -2.0, 2.0])
    ys = np.array([10.0, 20.0, 30.0])
    assert breakpoint_xy(xs, ys) == (2.0, 10.0)


def test_entry_angle_45_degrees():
    ys = np.linspace(0.0, 50.0, 6)
    xs = ys.copy()
    np.testing.assert_allclose(entry_angle(xs, ys), 45.0, atol=1e-10)


def test_entry_angle_negative_45_degrees():
    ys = np.linspace(0.0, 50.0, 6)
    xs = -ys
    np.testing.assert_allclose(entry_angle(xs, ys), -45.0, atol=1e-10)


def test_entry_angle_zero_for_straight_downlane():
    ys = np.linspace(0.0, 50.0, 6)
    xs = np.full(6, 1.5)
    np.testing.assert_allclose(entry_angle(xs, ys), 0.0, atol=1e-10)


def test_entry_angle_arbitrary_slope():
    ys = np.linspace(0.0, 50.0, 6)
    xs = 2.0 * ys
    expected = float(np.degrees(np.arctan(2.0)))
    np.testing.assert_allclose(entry_angle(xs, ys), expected, atol=1e-10)


def test_entry_angle_uses_only_last_n_points():
    """Noisy early data should not affect the fit; only the last 6 points matter."""
    early_y = np.linspace(0.0, 30.0, 10)
    early_x = np.array([0, 5, -2, 3, -1, 4, -3, 2, 0, 1], dtype=float)
    late_y = np.array([40.0, 41.0, 42.0, 43.0, 44.0, 45.0])
    late_x = late_y - 40.0
    xs = np.concatenate([early_x, late_x])
    ys = np.concatenate([early_y, late_y])
    np.testing.assert_allclose(entry_angle(xs, ys), 45.0, atol=1e-10)


def test_entry_angle_short_input_uses_all_points():
    """When fewer than n points exist, fit uses everything available."""
    ys = np.array([0.0, 10.0, 20.0])
    xs = ys.copy()
    np.testing.assert_allclose(entry_angle(xs, ys), 45.0, atol=1e-10)
