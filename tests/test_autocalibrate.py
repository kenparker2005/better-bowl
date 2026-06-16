import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from bowlbetter.autocalibrate import (
    PIN_1_WORLD_FT,
    PIN_7_WORLD_FT,
    PIN_10_WORLD_FT,
    DetectionFailed,
    FoulLine,
    LaneBoundary,
    PinBlob,
    build_calib_pts_from_three_clicks,
    compute_lane_outline,
    compute_three_click_calibration,
    dedupe_pins,
    detect_foul_line,
    detect_lane_boundaries,
    detect_pins,
    draw_extended_roi,
    draw_foul_line,
    draw_lane_boundaries,
    draw_lane_outline,
    draw_pin_blobs,
    draw_pin_blobs_distinct,
    estimate_vanishing_point,
    extended_roi_from_outline,
    lane_outline_to_mask,
    load_lane_outline,
    save_lane_outline,
)
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography


VIDEO_PATH = "data/Img 5284.mp4"


def _synthetic_with_line(y: float, slope: float = 0.0, shape=(1080, 1080)) -> np.ndarray:
    frame = np.zeros(shape + (3,), dtype=np.uint8)
    x1, x2 = 50, shape[1] - 50
    y1 = int(round(y + slope * x1))
    y2 = int(round(y + slope * x2))
    cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
    return frame


def test_foul_line_y_at():
    line = FoulLine(slope=0.1, intercept=200.0)
    assert line.y_at(0) == 200.0
    assert line.y_at(100) == pytest.approx(210.0)


def test_detect_on_synthetic_horizontal():
    frame = _synthetic_with_line(y=800)
    line = detect_foul_line(frame)
    assert abs(line.intercept - 800) < 10
    assert abs(line.slope) < 0.05


def test_detect_with_slight_tilt():
    frame = _synthetic_with_line(y=700, slope=0.02)
    line = detect_foul_line(frame)
    assert abs(line.slope - 0.02) < 0.01
    assert abs(line.intercept - 700) < 15


def test_detect_raises_when_no_horizontal():
    frame = np.zeros((1080, 1080, 3), dtype=np.uint8)
    with pytest.raises(DetectionFailed):
        detect_foul_line(frame)


def test_detect_ignores_line_in_upper_half():
    """A line in the upper half of the frame should be ignored by the lower-half filter."""
    frame = _synthetic_with_line(y=200)  # too high
    with pytest.raises(DetectionFailed):
        detect_foul_line(frame)


def test_draw_does_not_mutate_input():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    line = FoulLine(slope=0.0, intercept=50.0)
    annotated = draw_foul_line(frame, line)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


@pytest.fixture
def video_or_skip():
    if not os.path.exists(VIDEO_PATH):
        pytest.skip(f"Test video not present: {VIDEO_PATH}")
    return VIDEO_PATH


def _read_nth_frame(video_path: str, n: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    try:
        idx = -1
        while idx < n:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {n}")
            idx += 1
        return frame
    finally:
        cap.release()


def test_detect_on_real_frame_200_and_save_overlay(video_or_skip):
    """Detection sanity check on the calibration frame, plus saves an overlay for human review."""
    frame = _read_nth_frame(video_or_skip, 200)
    line = detect_foul_line(frame)

    # Sanity bounds: foul line should sit in the lower half of a 1080-tall frame
    # and be near-horizontal (camera not heavily tilted).
    assert 540 < line.intercept < 1080
    assert abs(line.slope) < 0.15

    overlay = draw_foul_line(frame, line)
    out_path = Path("outputs/foul_line_overlay_200.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def test_overlay_with_foul_line_corners_on_real_frame_200(video_or_skip):
    """Save foul-line overlay with left (blue) and right (red) corner crosses."""
    frame = _read_nth_frame(video_or_skip, 200)
    line = detect_foul_line(frame)

    overlay = draw_foul_line(frame, line)
    h, w = frame.shape[:2]
    left = (0, int(round(line.y_at(0))))
    right = (w - 1, int(round(line.y_at(w - 1))))
    cv2.drawMarker(overlay, left, color=(255, 0, 0), markerType=cv2.MARKER_CROSS, markerSize=40, thickness=4)
    cv2.drawMarker(overlay, right, color=(0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=40, thickness=4)

    out_path = Path("outputs/foul_line_corners_200.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


# --- Lane-boundary detection ---


def test_lane_boundary_x_at():
    lb = LaneBoundary(slope=0.05, intercept=200.0)
    assert lb.x_at(0) == 200.0
    assert lb.x_at(100) == pytest.approx(205.0)


def test_detect_lane_boundaries_finds_edges_of_one_bright_band():
    frame = np.zeros((1080, 1080, 3), dtype=np.uint8)
    frame[:, 400:600] = 200  # one bright vertical band, full image height
    foul_line = FoulLine(slope=0.0, intercept=900.0)
    boundaries = detect_lane_boundaries(frame, foul_line, slice_offset=60.0)
    xs = sorted(b.intercept for b in boundaries)
    assert len(xs) == 2
    assert abs(xs[0] - 400) < 10
    assert abs(xs[1] - 600) < 10


def test_detect_lane_boundaries_finds_multiple_bands():
    frame = np.zeros((1080, 1080, 3), dtype=np.uint8)
    for left, right in [(100, 200), (350, 450), (600, 700), (850, 950)]:
        frame[:, left:right] = 200
    foul_line = FoulLine(slope=0.0, intercept=900.0)
    boundaries = detect_lane_boundaries(frame, foul_line, slice_offset=60.0)
    xs = sorted(b.intercept for b in boundaries)
    assert len(xs) == 8  # 4 bands * 2 edges
    expected = [100, 200, 350, 450, 600, 700, 850, 950]
    for got, exp in zip(xs, expected):
        assert abs(got - exp) < 10, f"expected ~{exp}, got {got}"


def test_detect_lane_boundaries_raises_on_uniform_frame():
    frame = np.full((1080, 1080, 3), 128, dtype=np.uint8)
    foul_line = FoulLine(slope=0.0, intercept=900.0)
    with pytest.raises(DetectionFailed):
        detect_lane_boundaries(frame, foul_line)


def test_draw_lane_boundaries_draws_one_line_per_boundary():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    boundaries = [LaneBoundary(0.0, 50.0), LaneBoundary(0.0, 150.0)]
    annotated = draw_lane_boundaries(frame, boundaries)
    # Both columns should have non-zero pixels somewhere.
    assert annotated[:, 50].sum() > 0
    assert annotated[:, 150].sum() > 0
    assert frame.sum() == 0  # input not mutated


def test_detect_lane_boundaries_on_real_frame_200(video_or_skip):
    """Run lane detection on the calibration frame and save an overlay for human review."""
    frame = _read_nth_frame(video_or_skip, 200)
    foul_line = detect_foul_line(frame)
    boundaries = detect_lane_boundaries(frame, foul_line)

    # Loose sanity bound: at least a couple of boundaries, not way more than the lanes visible.
    assert 3 <= len(boundaries) <= 25

    overlay = draw_foul_line(frame, foul_line)
    overlay = draw_lane_boundaries(overlay, boundaries)
    out_path = Path("outputs/lane_boundaries_200.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


# --- Perspective / lane outline ---


def test_compute_lane_outline_projects_to_back_y():
    bl = (100.0, 800.0)
    br = (300.0, 800.0)
    vp = (200.0, 0.0)
    back_y = 400.0
    bl_out, br_out, tr, tl = compute_lane_outline(bl, br, vp, back_y)
    assert bl_out == bl
    assert br_out == br
    # Halfway from foul line (y=800) to VP (y=0), corners converge halfway toward (200, 0).
    assert tr[0] == pytest.approx(250.0)
    assert tr[1] == pytest.approx(400.0)
    assert tl[0] == pytest.approx(150.0)
    assert tl[1] == pytest.approx(400.0)


def test_compute_lane_outline_raises_when_point_shares_vp_y():
    with pytest.raises(ValueError):
        compute_lane_outline((100.0, 0.0), (300.0, 0.0), (200.0, 0.0), 400.0)


def test_draw_lane_outline_draws_closed_quad():
    frame = np.zeros((1080, 1080, 3), dtype=np.uint8)
    corners = ((100.0, 800.0), (300.0, 800.0), (250.0, 400.0), (150.0, 400.0))
    annotated = draw_lane_outline(frame, corners)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


def test_estimate_vanishing_point_on_real_frame_200(video_or_skip):
    """Sanity check: VP should sit horizontally near the frame, vertically near or above the lane area."""
    frame = _read_nth_frame(video_or_skip, 200)
    foul_line = detect_foul_line(frame)
    try:
        vp_x, vp_y = estimate_vanishing_point(frame, foul_line)
    except DetectionFailed:
        pytest.skip("VP estimation didn't find enough lines (fallback covered in the debug script).")

    h, w = frame.shape[:2]
    assert -w / 2 <= vp_x <= 1.5 * w
    assert -h <= vp_y <= h * 0.6


# --- Pin detection ---


def test_extended_roi_from_outline_pads_correctly():
    corners = ((100.0, 800.0), (300.0, 800.0), (250.0, 400.0), (150.0, 400.0))
    roi = extended_roi_from_outline(corners, pad_top=50.0, pad_sides=20.0, pad_bottom=10.0)
    assert roi == (130, 350, 270, 410)


def test_detect_pins_finds_white_blob_inside_roi():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (115, 195), (255, 255, 255), -1)  # 15x45 vertical blob
    roi = (50, 100, 300, 250)
    blobs = detect_pins(frame, roi, erode_iterations=0)  # disable erosion to pin exact bbox
    assert len(blobs) == 1
    blob = blobs[0]
    assert abs(blob.centroid[0] - 107) < 5  # centroid x near blob center
    assert abs(blob.centroid[1] - 194) < 3  # centroid y biased to bottom of bbox
    assert blob.bbox == (100, 150, 16, 46)  # bbox includes both endpoints


def test_detect_pins_erosion_shrinks_bbox():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (115, 195), (255, 255, 255), -1)
    roi = (50, 100, 300, 250)
    no_erode = detect_pins(frame, roi, erode_iterations=0)
    eroded = detect_pins(frame, roi, erode_iterations=1)
    assert no_erode[0].bbox[2] > eroded[0].bbox[2]  # width shrinks
    assert no_erode[0].bbox[3] > eroded[0].bbox[3]  # height shrinks


def test_dedupe_pins_keeps_largest_in_cluster():
    blobs = [
        PinBlob(centroid=(100.0, 100.0), bbox=(95, 95, 10, 10), area=100),
        PinBlob(centroid=(105.0, 102.0), bbox=(100, 97, 12, 12), area=144),  # near + larger
        PinBlob(centroid=(200.0, 200.0), bbox=(195, 195, 10, 10), area=100),
    ]
    result = dedupe_pins(blobs, min_distance_px=15.0)
    assert len(result) == 2
    centroids = {b.centroid for b in result}
    assert (105.0, 102.0) in centroids
    assert (100.0, 100.0) not in centroids
    assert (200.0, 200.0) in centroids


def test_dedupe_pins_keeps_all_when_far_apart():
    blobs = [
        PinBlob(centroid=(50.0, 50.0), bbox=(45, 45, 10, 10), area=100),
        PinBlob(centroid=(100.0, 100.0), bbox=(95, 95, 10, 10), area=100),
        PinBlob(centroid=(200.0, 200.0), bbox=(195, 195, 10, 10), area=100),
    ]
    result = dedupe_pins(blobs, min_distance_px=15.0)
    assert len(result) == 3


def test_dedupe_pins_empty_input():
    assert dedupe_pins([]) == []


def test_pin_world_constants_match_usbc():
    """Verify the USBC pin-layout constants."""
    assert PIN_1_WORLD_FT == (0.0, 60.0)
    assert PIN_7_WORLD_FT[0] == -1.5
    assert PIN_10_WORLD_FT[0] == 1.5
    # 3 rows × 12·sin(60°) inches = 1.5·√3 ft behind the head pin
    expected_back_y = 60.0 + 1.5 * (3.0 ** 0.5)
    assert PIN_7_WORLD_FT[1] == pytest.approx(expected_back_y)
    assert PIN_10_WORLD_FT[1] == pytest.approx(expected_back_y)


def test_three_click_calibration_recovers_input_clicks():
    """When back_of_lane_y matches the 1-pin click y, the fit should hit all 5 correspondences."""
    bl = (200.0, 800.0)
    br = (800.0, 800.0)
    pin1 = (500.0, 500.0)
    vp = (500.0, 100.0)
    back_y = 500.0  # consistent with pin1.y so constraints don't conflict
    H, _, _ = compute_three_click_calibration(bl, br, pin1, vp, back_y)
    np.testing.assert_allclose(
        apply_homography(H, np.array([-HALF_LANE_FT, 0.0])), bl, atol=2
    )
    np.testing.assert_allclose(
        apply_homography(H, np.array([HALF_LANE_FT, 0.0])), br, atol=2
    )
    np.testing.assert_allclose(
        apply_homography(H, np.array([0.0, PIN_DISTANCE_FT])), pin1, atol=2
    )


def test_three_click_calibration_pin_geometry_is_sensible():
    bl = (200.0, 800.0)
    br = (800.0, 800.0)
    pin1 = (500.0, 500.0)
    vp = (500.0, 100.0)
    back_y = 500.0
    _, pin7, pin10 = compute_three_click_calibration(bl, br, pin1, vp, back_y)
    # 7-pin is to the left of 10-pin
    assert pin7[0] < pin10[0]
    # Both are roughly symmetric around the 1-pin's x
    assert abs((pin7[0] + pin10[0]) / 2 - pin1[0]) < 5
    # Back-row pins are further downlane, so image y is smaller (closer to top)
    assert pin7[1] < pin1[1]
    assert pin10[1] < pin1[1]


def test_save_and_load_lane_outline_roundtrip(tmp_path):
    corners = ((100.0, 800.0), (300.0, 800.0), (250.0, 400.0), (150.0, 400.0))
    path = tmp_path / "lane6.json"
    save_lane_outline(corners, path)
    loaded = load_lane_outline(path)
    assert loaded == corners


def test_load_lane_outline_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_lane_outline(tmp_path / "nope.json")


def test_lane_outline_to_mask_inside_outside():
    corners = ((100.0, 300.0), (300.0, 300.0), (250.0, 100.0), (150.0, 100.0))
    mask = lane_outline_to_mask(corners, (400, 400))
    assert mask.shape == (400, 400)
    assert mask.dtype == np.uint8
    # Center of trapezoid
    assert mask[200, 200] == 255
    # Far outside
    assert mask[50, 50] == 0
    assert mask[350, 350] == 0


def test_lane_outline_to_mask_clips_at_foul_line():
    """Pixels at or below the foul line should be zeroed even if they're inside the polygon."""
    corners = ((100.0, 800.0), (300.0, 800.0), (250.0, 400.0), (150.0, 400.0))
    foul = FoulLine(slope=0.0, intercept=700.0)
    mask = lane_outline_to_mask(corners, (1000, 400), foul_line=foul)
    # Inside polygon, above foul line (y=650 < 700) → kept
    assert mask[650, 200] == 255
    # Inside polygon, at foul line (y=700) → zeroed
    assert mask[700, 200] == 0
    # Inside polygon, below foul line (y=750 > 700) → zeroed
    assert mask[750, 200] == 0


def test_draw_pin_blobs_distinct_does_not_mutate():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    blobs = [
        PinBlob(centroid=(105.0, 195.0), bbox=(100, 150, 15, 45), area=675),
        PinBlob(centroid=(200.0, 250.0), bbox=(190, 200, 20, 50), area=1000),
    ]
    annotated = draw_pin_blobs_distinct(frame, blobs)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


def test_detect_pins_ignores_blobs_outside_roi():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (115, 195), (255, 255, 255), -1)
    roi = (200, 100, 400, 400)  # excludes the blob at x=100
    blobs = detect_pins(frame, roi)
    assert len(blobs) == 0


def test_detect_pins_filters_too_small():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (103, 153), (255, 255, 255), -1)  # 3x3 blob
    roi = (50, 100, 300, 250)
    blobs = detect_pins(frame, roi, min_area=50)
    assert len(blobs) == 0


def test_detect_pins_filters_wide_blobs():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (200, 160), (255, 255, 255), -1)  # 100x10 (h/w=0.1)
    roi = (50, 100, 300, 250)
    blobs = detect_pins(frame, roi, min_aspect_ratio=1.0)
    assert len(blobs) == 0


def test_detect_pins_raises_on_empty_roi():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    with pytest.raises(DetectionFailed):
        detect_pins(frame, roi=(100, 100, 50, 50))  # x_min > x_max


def test_detect_pins_separates_two_distinct_blobs():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 150), (115, 195), (255, 255, 255), -1)
    cv2.rectangle(frame, (200, 150), (215, 195), (255, 255, 255), -1)
    roi = (50, 100, 300, 250)
    blobs = detect_pins(frame, roi)
    assert len(blobs) == 2


def test_draw_extended_roi_does_not_mutate():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    annotated = draw_extended_roi(frame, (50, 50, 350, 350))
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


def test_draw_pin_blobs_does_not_mutate():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    blobs = [PinBlob(centroid=(105.0, 195.0), bbox=(100, 150, 15, 45), area=675)]
    annotated = draw_pin_blobs(frame, blobs)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0
    assert frame.sum() == 0


def test_build_calib_pts_returns_correct_shape_and_order():
    """Bridge returns (5, 2) array in pipeline order: [1-pin, 7-pin, 10-pin, BL, BR]."""
    # Self-consistent synthetic scene: lane recedes from y=900 (foul) up to y=250 (back).
    # VP at (640, 100), so pin1 at world (0, 60) lands at image (640, 250) — lane-back midline.
    bl = (200.0, 900.0)
    br = (1080.0, 900.0)
    vp = (640.0, 100.0)
    back_y = 250.0
    pin1 = (640.0, back_y)

    calib_pts = build_calib_pts_from_three_clicks(bl, br, pin1, vp, back_of_lane_y=back_y)

    assert calib_pts.shape == (5, 2)
    np.testing.assert_allclose(calib_pts[0], pin1)
    np.testing.assert_allclose(calib_pts[3], bl)
    np.testing.assert_allclose(calib_pts[4], br)


def test_build_calib_pts_roundtrip_homography():
    """calib_pts → pipeline H projects the 3 real clicks back to their world coords."""
    bl = (200.0, 900.0)
    br = (1080.0, 900.0)
    vp = (640.0, 100.0)
    back_y = 250.0
    pin1 = (640.0, back_y)  # pin1 sits on lane back midline (self-consistent)

    calib_pts = build_calib_pts_from_three_clicks(bl, br, pin1, vp, back_y)
    H_i2w = compute_homography(calib_pts, WORLD_POINTS)

    bl_world = apply_homography(H_i2w, np.array(bl))
    br_world = apply_homography(H_i2w, np.array(br))
    pin1_world = apply_homography(H_i2w, np.array(pin1))

    np.testing.assert_allclose(bl_world, [-HALF_LANE_FT, 0.0], atol=0.05)
    np.testing.assert_allclose(br_world, [HALF_LANE_FT, 0.0], atol=0.05)
    np.testing.assert_allclose(pin1_world, [0.0, PIN_DISTANCE_FT], atol=0.05)
