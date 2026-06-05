import numpy as np

from bowlbetter.smoothing import moving_average


def test_default_window_is_5():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected = np.array([2.0, 2.5, 3.0, 3.5, 4.0])
    np.testing.assert_allclose(moving_average(x), expected)


def test_hand_computed_window_3():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected = np.array([1.5, 2.0, 3.0, 4.0, 4.5])
    np.testing.assert_allclose(moving_average(x, window=3), expected)


def test_window_1_returns_input():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0])
    np.testing.assert_allclose(moving_average(x, window=1), x)


def test_constant_signal_unchanged():
    x = np.array([7.0, 7.0, 7.0, 7.0, 7.0])
    np.testing.assert_allclose(moving_average(x, window=5), x)


def test_single_element():
    x = np.array([42.0])
    np.testing.assert_allclose(moving_average(x, window=5), x)


def test_two_elements_window_5():
    x = np.array([10.0, 20.0])
    np.testing.assert_allclose(moving_average(x, window=5), np.array([15.0, 15.0]))


def test_edge_handling_left():
    x = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(moving_average(x, window=5)[0], 10.0)


def test_edge_handling_right():
    x = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(moving_average(x, window=5)[-1], 40.0)
