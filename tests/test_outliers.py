import numpy as np

from bowlbetter.outliers import RejectionReport, reject_outliers


def _make(xs, ys):
    return np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)]), np.arange(len(xs))


def test_clean_trajectory_rejects_nothing():
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.rejected == 0
    assert report.out_of_lane == 0
    assert report.statistical == 0
    np.testing.assert_array_equal(cleaned_xy, xy)
    np.testing.assert_array_equal(cleaned_idx, idx)


def test_single_outlier_in_middle_is_rejected():
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    ys[10] = 200.0
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.statistical == 1
    assert 10 not in cleaned_idx


def test_two_consecutive_outliers_both_rejected():
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    ys[10] = 200.0
    ys[11] = 200.0
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.statistical == 2
    assert 10 not in cleaned_idx
    assert 11 not in cleaned_idx


def test_edge_points_skipped_by_hampel():
    """Edge points (within `window` of either end) are never statistical outliers."""
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    ys[0] = 100.0
    ys[19] = -100.0
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert 0 in cleaned_idx
    assert 19 in cleaned_idx
    assert report.statistical == 0


def test_short_input_skips_hampel_entirely():
    """With fewer than 2*window+1 points, Hampel never runs."""
    xy = np.array([[0.0, 5.0], [0.1, 200.0], [0.2, 25.0]])  # n=3, y[1] is a wild outlier
    idx = np.array([0, 1, 2])
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.statistical == 0
    assert report.rejected == 0  # in-lane, Hampel skipped → nothing rejected


def test_outlier_in_x_only_is_rejected():
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    xs[10] = 1.5  # in-lane but jumps in x
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert 10 not in cleaned_idx
    assert report.statistical == 1


def test_outlier_in_y_only_is_rejected():
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(5.0, 55.0, 20)
    ys[10] = 200.0
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert 10 not in cleaned_idx
    assert report.statistical == 1


def test_out_of_lane_click_rejected_via_gross_filter():
    """Out-of-lane points are dropped regardless of Hampel verdict."""
    xs = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, -5.0, 0.8])
    ys = np.linspace(5.0, 55.0, 10)
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.out_of_lane == 1
    assert 8 not in cleaned_idx


def test_out_of_lane_and_statistical_not_double_counted():
    """A click that's BOTH out of lane and statistically extreme counts once."""
    xs = np.linspace(0.0, 1.0, 20)
    xs[10] = 50.0  # outside lane AND extreme in x
    ys = np.linspace(5.0, 55.0, 20)
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert report.rejected == 1
    assert report.out_of_lane == 1
    assert report.statistical == 0


def test_all_rejected_returns_empty_with_no_cleaned_range():
    xs = np.array([100.0, 100.0])
    ys = np.array([5.0, 10.0])
    xy, idx = _make(xs, ys)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert len(cleaned_xy) == 0
    assert report.cleaned_x_range is None


def test_report_raw_x_range_matches_input():
    xs = np.array([-2.5, 0.0, 0.5, 0.8, 1.5])
    ys = np.linspace(5.0, 55.0, 5)
    xy, idx = _make(xs, ys)
    _, _, report = reject_outliers(xy, idx)
    assert report.raw_x_range == (-2.5, 1.5)


def test_report_is_dataclass_with_expected_fields():
    xy = np.array([[0.0, 5.0], [0.1, 10.0]])
    idx = np.array([0, 1])
    _, _, report = reject_outliers(xy, idx)
    assert isinstance(report, RejectionReport)
    assert hasattr(report, "total")
    assert hasattr(report, "rejected")
    assert hasattr(report, "out_of_lane")
    assert hasattr(report, "statistical")
    assert hasattr(report, "raw_x_range")
    assert hasattr(report, "cleaned_x_range")


def test_empty_input_returns_empty_and_zero_report():
    xy = np.empty((0, 2), dtype=float)
    idx = np.empty((0,), dtype=int)
    cleaned_xy, cleaned_idx, report = reject_outliers(xy, idx)
    assert len(cleaned_xy) == 0
    assert len(cleaned_idx) == 0
    assert report.total == 0
    assert report.rejected == 0
