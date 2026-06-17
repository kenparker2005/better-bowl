import numpy as np
import pytest

from bowlbetter.plausibility import plausibility_score


def _good_metrics():
    """A clean, believable shot: full lane, decelerating, sane angle/speed."""
    return {
        "y_min_ft": 3.0, "y_max_ft": 58.0,
        "release_speed_mph": 19.0, "entry_speed_mph": 16.5, "avg_speed_mph": 18.0,
        "entry_angle_deg": 4.5, "n_points": 45,
    }


def _good_xy():
    ys = np.linspace(3, 58, 45)
    xs = np.linspace(1.0, 0.3, 45)   # stays well inside the lane
    return np.column_stack([xs, ys])


def test_good_shot_scores_high():
    out = plausibility_score(_good_metrics(), _good_xy(), n_raw=50)
    assert out["score"] >= 90
    assert out["notes"] == []


def test_garbage_calibration_scores_low():
    """The real failure mode: wrong calibration -> 80 mph, 26 deg, stub path."""
    m = {
        "y_min_ft": 29.0, "y_max_ft": 54.0,        # short
        "release_speed_mph": 1.2, "entry_speed_mph": 2.5,  # speeding up + absurd
        "avg_speed_mph": 80.0, "entry_angle_deg": 26.0,
        "n_points": 12,
    }
    xy = np.column_stack([np.full(12, 0.5), np.linspace(29, 54, 12)])
    out = plausibility_score(m, xy, n_raw=60)
    assert out["score"] < 40
    assert len(out["notes"]) >= 3


def test_short_trajectory_penalized():
    m = _good_metrics()
    m["y_min_ft"], m["y_max_ft"] = 40.0, 58.0       # only 18 ft covered
    out = plausibility_score(m, _good_xy(), n_raw=50)
    assert out["components"]["coverage"] < 0.5
    assert any("short trajectory" in n for n in out["notes"])


def test_accelerating_ball_penalized():
    m = _good_metrics()
    m["release_speed_mph"], m["entry_speed_mph"] = 15.0, 19.0   # speeds up = wrong
    out = plausibility_score(m, _good_xy(), n_raw=50)
    assert out["components"]["deceleration"] < 0.4
    assert any("decelerat" in n for n in out["notes"])


def test_out_of_lane_penalized():
    m = _good_metrics()
    xy = np.column_stack([np.linspace(1.0, 2.6, 45), np.linspace(3, 58, 45)])  # into gutter
    out = plausibility_score(m, xy, n_raw=50)
    assert out["components"]["in_lane"] < 0.6


def test_empty_metrics_scores_zero():
    out = plausibility_score({}, np.zeros((0, 2)))
    assert out["score"] == 0.0


def test_score_is_bounded():
    for m, xy in [(_good_metrics(), _good_xy())]:
        out = plausibility_score(m, xy, n_raw=50)
        assert 0.0 <= out["score"] <= 100.0
