"""Lane geometry constants (feet) and the 5 world-frame calibration points."""

import numpy as np

LANE_WIDTH_FT = 41.5 / 12
HALF_LANE_FT = LANE_WIDTH_FT / 2
PIN_DISTANCE_FT = 60.0

# Pin triangle depth: rows are spaced 12" * sin(60°) = 12"*(√3/2) apart.
# 7- and 10-pin are 3 rows behind the 1-pin: Δy = 3*(√3/2) ft = 1.5√3 ft ≈ 2.598 ft.
# x offset: ±3 pins * 6 inches = ±1.5 ft.
_PIN_DEPTH_FT = 1.5 * np.sqrt(3)   # ≈ 2.598 ft

WORLD_POINTS = np.array([
    [0.0,           PIN_DISTANCE_FT],                   # 1-pin  (0, 60)
    [-1.5,          PIN_DISTANCE_FT + _PIN_DEPTH_FT],   # 7-pin  (-1.5, ~62.598)
    [1.5,           PIN_DISTANCE_FT + _PIN_DEPTH_FT],   # 10-pin (+1.5, ~62.598)
    [-HALF_LANE_FT, 0.0],                               # foul-line left corner
    [HALF_LANE_FT,  0.0],                               # foul-line right corner
])
