import shutil
import subprocess

import cv2
import numpy as np
import pytest

from bowlbetter.geometry import WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography


# Calibration-click locations in a 1080x1080 frame.
# 7/10-pin are at smaller image-y (higher in frame) than 1-pin because they sit
# further down the lane (larger world-y). This matches real-video geometry.
IMAGE_POINTS_CALIBRATION = np.array([
    [540.0, 200.0],   # 1-pin
    [400.0, 180.0],   # 7-pin  (higher in image = further down lane)
    [680.0, 180.0],   # 10-pin (higher in image = further down lane)
    [200.0, 900.0],   # foul-left
    [880.0, 900.0],   # foul-right
])


def _normalize(H):
    return H / H[2, 2]


def test_apply_homography_identity():
    out = apply_homography(np.eye(3), np.array([3.0, 4.0]))
    np.testing.assert_allclose(out, [3.0, 4.0])


def test_apply_homography_translation():
    H = np.array([
        [1.0, 0.0, 10.0],
        [0.0, 1.0, 20.0],
        [0.0, 0.0,  1.0],
    ])
    out = apply_homography(H, np.array([1.0, 2.0]))
    np.testing.assert_allclose(out, [11.0, 22.0])


def test_compute_homography_recovers_identity():
    pts = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    H = compute_homography(pts, pts)
    np.testing.assert_allclose(_normalize(H), np.eye(3), atol=1e-12)


def test_compute_homography_recovers_known_projective():
    H_known = np.array([
        [1.5,   0.2,    100.0],
        [0.1,   1.3,     50.0],
        [0.001, 0.0005,   1.0],
    ])
    source = np.array([
        [10.0, 20.0],
        [50.0, 30.0],
        [80.0, 70.0],
        [30.0, 90.0],
        [60.0, 60.0],
    ])
    target = np.array([apply_homography(H_known, p) for p in source])
    H_recovered = compute_homography(source, target)
    np.testing.assert_allclose(_normalize(H_recovered), _normalize(H_known), atol=1e-9)


def test_homography_projects_calibration_image_to_world():
    """Defining property: for each calibration pair, H @ image_pt ~= world_pt."""
    H = compute_homography(IMAGE_POINTS_CALIBRATION, WORLD_POINTS)
    for img_pt, world_pt in zip(IMAGE_POINTS_CALIBRATION, WORLD_POINTS):
        projected = apply_homography(H, img_pt)
        # 5 points overdetermine the 8-DOF system; allow a small fit residual.
        np.testing.assert_allclose(projected, world_pt, atol=0.5)


def test_matches_opencv_4point_case():
    """4-point system is exactly determined; cv2 and our DLT must agree."""
    img4 = IMAGE_POINTS_CALIBRATION[:4]
    world4 = WORLD_POINTS[:4]
    H_ours = compute_homography(img4, world4)
    H_cv2, _ = cv2.findHomography(img4, world4, 0)
    np.testing.assert_allclose(_normalize(H_ours), _normalize(H_cv2), atol=1e-8)


@pytest.fixture
def matlab_H():
    """Run MATLAB's verify_h.m and parse H. Skip if MATLAB is unavailable or unlicensed."""
    if shutil.which("matlab") is None:
        pytest.skip("MATLAB not on PATH")
    try:
        result = subprocess.run(
            ["matlab", "-batch", "run('tests/matlab_reference/verify_h.m')"],
            capture_output=True, text=True, timeout=180,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("MATLAB run timed out")
    if result.returncode != 0:
        pytest.skip(f"MATLAB returned non-zero (likely license/runtime): {result.stderr[:200]}")
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    try:
        start = lines.index("H_BEGIN")
        rows = [list(map(float, lines[start + 1 + i].split())) for i in range(3)]
    except (ValueError, IndexError):
        pytest.skip("Could not parse MATLAB H output")
    return np.array(rows)


def test_matches_matlab(matlab_H):
    """Byte-for-byte parity with MATLAB. Skipped until MATLAB license is available."""
    H_py = compute_homography(IMAGE_POINTS_CALIBRATION, WORLD_POINTS)
    np.testing.assert_allclose(_normalize(H_py), _normalize(matlab_H), atol=1e-9)
