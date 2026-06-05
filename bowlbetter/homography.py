"""Direct port of computeHomography and applyHomography from BowlBetterV1.m."""

import numpy as np


def compute_homography(image_points: np.ndarray, world_points: np.ndarray) -> np.ndarray:
    """Solve for H (3x3) such that H @ [x, y, 1] is the world point of image [x, y]."""
    image_points = np.asarray(image_points, dtype=float)
    world_points = np.asarray(world_points, dtype=float)

    rows = []
    for (x, y), (X, Y) in zip(image_points, world_points):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, x * X, y * X, X])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, x * Y, y * Y, Y])
    A = np.array(rows, dtype=float)

    # MATLAB returns V; numpy returns V^T. MATLAB takes V(:,end), the last column
    # of V, which is the last row of V^T. MATLAB then does column-major reshape
    # followed by transpose, which equals numpy's row-major reshape.
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    return h.reshape(3, 3)


def apply_homography(H: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Project an (x, y) point through 3x3 H, returning (x', y')."""
    x, y = point
    v = H @ np.array([x, y, 1.0])
    return np.array([v[0] / v[2], v[1] / v[2]])
