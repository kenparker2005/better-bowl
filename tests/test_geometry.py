import numpy as np

from bowlbetter.geometry import (
    HALF_LANE_FT,
    LANE_WIDTH_FT,
    PIN_DISTANCE_FT,
    WORLD_POINTS,
)


def test_lane_width_matches_usbc_standard():
    assert LANE_WIDTH_FT == 41.5 / 12


def test_half_lane_is_half_of_full_width():
    assert HALF_LANE_FT == LANE_WIDTH_FT / 2


def test_pin_distance_is_60_feet():
    assert PIN_DISTANCE_FT == 60.0


def test_world_points_shape():
    assert WORLD_POINTS.shape == (5, 2)


def test_world_points_match_usbc_layout():
    pin_depth = 1.5 * np.sqrt(3)   # 3 rows × (√3/2) ft/row
    expected = np.array([
        [0.0,        60.0],
        [-1.5,       60.0 + pin_depth],
        [1.5,        60.0 + pin_depth],
        [-41.5 / 24, 0.0],
        [41.5 / 24,  0.0],
    ])
    np.testing.assert_allclose(WORLD_POINTS, expected)
