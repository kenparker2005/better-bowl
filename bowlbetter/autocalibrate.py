"""Calibration-point autodetection. Phase 2 — foul line first, then lanes, pins, identification."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT
from bowlbetter.homography import apply_homography, compute_homography


# USBC pin geometry in lane-plane world coords (feet), centerline x=0, foul line y=0.
# Pins form equilateral triangles with 12-inch sides; row-to-row spacing = 12·sin(60°) = 6√3 inches.
# Back row (7-8-9-10) is 3 rows behind the head pin; outer back-row pins are 18 inches off center.
_BACK_ROW_Y_FT = PIN_DISTANCE_FT + 3.0 * (3.0 ** 0.5) / 2.0  # ≈ 62.598
PIN_1_WORLD_FT: tuple[float, float] = (0.0, PIN_DISTANCE_FT)
PIN_7_WORLD_FT: tuple[float, float] = (-1.5, _BACK_ROW_Y_FT)
PIN_10_WORLD_FT: tuple[float, float] = (1.5, _BACK_ROW_Y_FT)


class DetectionFailed(Exception):
    """Raised when a feature can't be confidently detected from the frame."""


@dataclass
class FoulLine:
    """Image-space line: y = slope * x + intercept."""
    slope: float
    intercept: float

    def y_at(self, x: float) -> float:
        return self.slope * x + self.intercept


def detect_foul_line(
    frame: np.ndarray,
    lower_fraction: float = 0.5,
    max_angle_deg: float = 5.0,
) -> FoulLine:
    """Detect the foul line: strongest near-horizontal feature in the lower part of the frame."""
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    edges = cv2.Canny(gray, 50, 150)

    h = gray.shape[0]
    y_floor = h * (1.0 - lower_fraction)

    raw = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=100,
        maxLineGap=20,
    )
    if raw is None:
        raise DetectionFailed("Hough found no line segments at all.")

    horizontals: list[tuple[float, float, float, float]] = []
    for seg in raw:
        x1, y1, x2, y2 = (float(v) for v in seg[0])
        if x1 == x2:
            continue
        if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) > max_angle_deg:
            continue
        if y1 < y_floor or y2 < y_floor:
            continue
        horizontals.append((x1, y1, x2, y2))

    if not horizontals:
        raise DetectionFailed(
            f"No near-horizontal segments found below y={y_floor:.0f}."
        )

    # Greedy 1D cluster by midpoint y. Pick the cluster with the longest combined length.
    Y_TOL = 15.0
    clusters: list[list[tuple[float, float, float, float]]] = []
    cluster_means: list[float] = []
    for seg in horizontals:
        y_mid = (seg[1] + seg[3]) / 2
        matched = None
        for i, ym in enumerate(cluster_means):
            if abs(ym - y_mid) < Y_TOL:
                matched = i
                break
        if matched is None:
            clusters.append([seg])
            cluster_means.append(y_mid)
        else:
            clusters[matched].append(seg)
            cluster_means[matched] = float(
                np.mean([(s[1] + s[3]) / 2 for s in clusters[matched]])
            )

    def _total_length(segments: list[tuple[float, float, float, float]]) -> float:
        return float(sum(np.hypot(s[2] - s[0], s[3] - s[1]) for s in segments))

    best = max(clusters, key=_total_length)

    xs = np.array([s[0] for s in best] + [s[2] for s in best], dtype=float)
    ys = np.array([s[1] for s in best] + [s[3] for s in best], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return FoulLine(slope=float(slope), intercept=float(intercept))


def draw_foul_line(
    frame: np.ndarray,
    foul_line: FoulLine,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Return a copy of `frame` with the foul line drawn across it."""
    annotated = frame.copy()
    w = annotated.shape[1]
    p1 = (0, int(round(foul_line.y_at(0))))
    p2 = (w - 1, int(round(foul_line.y_at(w - 1))))
    cv2.line(annotated, p1, p2, color, thickness)
    return annotated


@dataclass
class LaneBoundary:
    """Near-vertical image-space line: x = slope * y + intercept."""
    slope: float
    intercept: float

    def x_at(self, y: float) -> float:
        return self.slope * y + self.intercept


def detect_lane_boundaries(
    frame: np.ndarray,
    foul_line: FoulLine,
    slice_offset: float = 60.0,
    smoothing: int = 15,
    gradient_percentile: float = 90.0,
    min_separation_px: int = 30,
    absolute_min_gradient: float = 5.0,
) -> list[LaneBoundary]:
    """Detect lane boundaries (gutter edges) via brightness-gradient peaks in a horizontal slice.

    Returns boundaries sorted left-to-right. First cut uses a single slice just above the foul line
    and represents each boundary as a perfectly vertical line.
    """
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    h, w = gray.shape
    y_slice = int(round(foul_line.y_at(w / 2) - slice_offset))
    if not (0 <= y_slice < h):
        raise DetectionFailed(f"Slice y={y_slice} out of bounds [0, {h}).")

    row = gray[y_slice].astype(np.float32)

    kernel = np.ones(smoothing, dtype=np.float32) / smoothing
    smoothed = np.convolve(row, kernel, mode="same")

    abs_grad = np.abs(np.gradient(smoothed))
    # np.convolve(mode='same') zero-pads, producing artifact gradient spikes near the edges.
    abs_grad[:smoothing] = 0.0
    abs_grad[-smoothing:] = 0.0

    threshold = max(float(np.percentile(abs_grad, gradient_percentile)), absolute_min_gradient)

    candidates: list[int] = []
    last_x = -min_separation_px
    half_win = 5
    for x in range(1, len(abs_grad) - 1):
        if abs_grad[x] < threshold:
            continue
        window = abs_grad[max(0, x - half_win):min(len(abs_grad), x + half_win + 1)]
        if abs_grad[x] != window.max():
            continue
        if x - last_x >= min_separation_px:
            candidates.append(x)
            last_x = x

    if not candidates:
        raise DetectionFailed("No lane-boundary transitions found in the slice.")

    candidates.sort()
    return [LaneBoundary(slope=0.0, intercept=float(x)) for x in candidates]


def draw_lane_boundaries(
    frame: np.ndarray,
    boundaries: list[LaneBoundary],
    color: tuple[int, int, int] = (255, 255, 0),  # cyan in BGR
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of `frame` with lane boundaries drawn as lines spanning the full image height."""
    annotated = frame.copy()
    h = annotated.shape[0]
    for lb in boundaries:
        p1 = (int(round(lb.x_at(0))), 0)
        p2 = (int(round(lb.x_at(h - 1))), h - 1)
        cv2.line(annotated, p1, p2, color, thickness)
    return annotated


def estimate_vanishing_point(
    frame: np.ndarray,
    foul_line: FoulLine,
    upper_fraction: float = 0.45,
    max_angle_from_vertical: float = 30.0,
) -> tuple[float, float]:
    """Estimate the image-space point where lane gutters converge.

    Runs Hough on near-vertical edges in the lane region, computes pairwise intersections
    of those lines, and returns the median intersection point. Raises DetectionFailed if too
    few candidate lines are found.
    """
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    edges = cv2.Canny(gray, 50, 150)
    h, w = gray.shape

    raw = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=80,
        maxLineGap=15,
    )
    if raw is None:
        raise DetectionFailed("Hough found no segments for VP estimation.")

    y_foul_center = foul_line.y_at(w / 2)
    y_upper = h * upper_fraction

    lines: list[tuple[float, float]] = []  # x = a*y + b
    for seg in raw:
        x1, y1, x2, y2 = (float(v) for v in seg[0])
        if y1 == y2:
            continue
        if abs(90 - abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) > max_angle_from_vertical:
            continue
        if min(y1, y2) > y_foul_center + 20 or max(y1, y2) < y_upper:
            continue
        a = (x2 - x1) / (y2 - y1)
        b = x1 - a * y1
        lines.append((a, b))

    if len(lines) < 3:
        raise DetectionFailed(
            f"Only {len(lines)} candidate vertical lines for VP (need >= 3)."
        )

    intersections: list[tuple[float, float]] = []
    for i in range(len(lines)):
        a1, b1 = lines[i]
        for j in range(i + 1, len(lines)):
            a2, b2 = lines[j]
            if abs(a1 - a2) < 1e-4:
                continue
            y_isect = (b1 - b2) / (a2 - a1)
            x_isect = a1 * y_isect + b1
            # Discard wildly off-frame intersections (parallel-ish lines with huge t).
            if -h <= y_isect <= h and -w / 2 <= x_isect <= 1.5 * w:
                intersections.append((x_isect, y_isect))

    if not intersections:
        raise DetectionFailed("No valid pairwise intersections for VP.")

    xs = np.array([p[0] for p in intersections])
    ys = np.array([p[1] for p in intersections])
    return float(np.median(xs)), float(np.median(ys))


def compute_lane_outline(
    bottom_left: tuple[float, float],
    bottom_right: tuple[float, float],
    vanishing_point: tuple[float, float],
    back_of_lane_y: float,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Project the lane's foul-line corners up to `back_of_lane_y` along lines toward the VP.

    Returns (BL, BR, TR, TL) — clockwise from bottom-left.
    """
    vx, vy = vanishing_point

    def _project(point: tuple[float, float]) -> tuple[float, float]:
        px, py = point
        if py == vy:
            raise ValueError("Source point and vanishing point share y; cannot project.")
        t = (back_of_lane_y - py) / (vy - py)
        return (px + t * (vx - px), back_of_lane_y)

    tl = _project(bottom_left)
    tr = _project(bottom_right)
    return (bottom_left, bottom_right, tr, tl)


def draw_lane_outline(
    frame: np.ndarray,
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    color: tuple[int, int, int] = (0, 255, 255),  # yellow in BGR
    thickness: int = 3,
) -> np.ndarray:
    """Draw a closed quadrilateral connecting the given corners onto a copy of `frame`."""
    annotated = frame.copy()
    pts = np.array(
        [[int(round(x)), int(round(y))] for (x, y) in corners],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=thickness)
    return annotated


# --- Pin detection ---


@dataclass
class PinBlob:
    """A detected pin's silhouette. Centroid y is biased to the bottom of the bbox."""
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x, y, width, height (image-space, top-left origin)
    area: int


def extended_roi_from_outline(
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    pad_top: float = 80.0,
    pad_sides: float = 30.0,
    pad_bottom: float = 20.0,
) -> tuple[int, int, int, int]:
    """Axis-aligned ROI around the lane's pin-deck end, padded to capture the full pin column."""
    _, _, tr, tl = corners
    top_y = min(tl[1], tr[1])
    x_min = int(round(tl[0] - pad_sides))
    x_max = int(round(tr[0] + pad_sides))
    y_min = int(round(top_y - pad_top))
    y_max = int(round(top_y + pad_bottom))
    return (x_min, y_min, x_max, y_max)


def detect_pins(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    min_value: int = 180,
    max_saturation: int = 80,
    min_area: int = 50,
    max_area: int = 2000,
    min_aspect_ratio: float = 1.0,
    erode_iterations: int = 1,
) -> list[PinBlob]:
    """Find white pin-like blobs inside the ROI. ROI is applied as a mask, not a crop.

    Erosion is applied after the morphological open to help separate touching pins;
    pass erode_iterations=0 to disable.
    """
    if frame.ndim != 3:
        raise ValueError("detect_pins expects a BGR color frame.")

    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < max_saturation) & (hsv[..., 2] > min_value)).astype(np.uint8) * 255

    x_min, y_min, x_max, y_max = roi
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)
    if x_min >= x_max or y_min >= y_max:
        raise DetectionFailed(f"Empty ROI after clamping: {(x_min, y_min, x_max, y_max)}")

    roi_mask = np.zeros_like(white)
    roi_mask[y_min:y_max, x_min:x_max] = 255
    masked = cv2.bitwise_and(white, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, kernel)
    if erode_iterations > 0:
        cleaned = cv2.erode(cleaned, kernel, iterations=erode_iterations)

    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

    blobs: list[PinBlob] = []
    for i in range(1, n_labels):  # skip label 0 = background
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        if bw == 0 or bh / bw < min_aspect_ratio:
            continue
        cx = float(centroids[i, 0])
        cy = float(by + bh - 1)  # bottom of bbox per click-bottom convention
        blobs.append(PinBlob(centroid=(cx, cy), bbox=(bx, by, bw, bh), area=area))

    blobs.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return blobs


def dedupe_pins(
    blobs: list[PinBlob],
    min_distance_px: float = 15.0,
) -> list[PinBlob]:
    """Drop near-duplicate detections; keep the largest-area blob in each cluster."""
    sorted_blobs = sorted(blobs, key=lambda b: -b.area)
    kept: list[PinBlob] = []
    for blob in sorted_blobs:
        cx, cy = blob.centroid
        if any(
            (cx - k.centroid[0]) ** 2 + (cy - k.centroid[1]) ** 2 < min_distance_px ** 2
            for k in kept
        ):
            continue
        kept.append(blob)
    kept.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return kept


_DISTINCT_PALETTE_BGR = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 255, 0),
    (0, 255, 128),
    (255, 0, 128),
    (128, 0, 255),
    (0, 128, 255),
)


LANE_OUTLINE_CACHE_PATH = "outputs/lane6_corners.json"


def save_lane_outline(
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    path: str | Path = LANE_OUTLINE_CACHE_PATH,
) -> None:
    """Persist the (BL, BR, TR, TL) lane outline to a small JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corners": [[float(x), float(y)] for (x, y) in corners],
        "order": ["BL", "BR", "TR", "TL"],
    }
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def load_lane_outline(
    path: str | Path = LANE_OUTLINE_CACHE_PATH,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Load a (BL, BR, TR, TL) lane outline from JSON. Raises FileNotFoundError if missing."""
    path = Path(path)
    with path.open() as f:
        data = json.load(f)
    corners = data["corners"]
    return (
        (float(corners[0][0]), float(corners[0][1])),
        (float(corners[1][0]), float(corners[1][1])),
        (float(corners[2][0]), float(corners[2][1])),
        (float(corners[3][0]), float(corners[3][1])),
    )


def lane_outline_to_mask(
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    image_shape: tuple[int, ...],
    foul_line: "FoulLine | None" = None,
) -> np.ndarray:
    """Build a binary uint8 mask (255 inside the lane quadrilateral, 0 outside).

    If `foul_line` is supplied, every pixel at or below the foul line (image y >= foul_y at
    that x) is zeroed — keeps the approach area / bowler's feet out of the ROI even when
    the clicked BL/BR corners sit slightly under the actual foul-line position.
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(
        [[int(round(x)), int(round(y))] for (x, y) in corners],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)

    if foul_line is not None:
        col_indices = np.arange(w)
        foul_y_per_col = foul_line.slope * col_indices + foul_line.intercept
        row_indices = np.arange(h).reshape(-1, 1)
        clip = row_indices >= foul_y_per_col[np.newaxis, :]
        mask[clip] = 0

    return mask


def compute_three_click_calibration(
    bl_image: tuple[float, float],
    br_image: tuple[float, float],
    pin1_image: tuple[float, float],
    vanishing_point: tuple[float, float],
    back_of_lane_y: float,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Fit a world->image homography from 3 clicks and the lane perspective; project 7- and 10-pin.

    Five correspondences feed the SVD-DLT fit: BL/BR (clicked, at world y=0), TL/TR
    (VP-projected to world y=60), and the 1-pin click (world (0, 60)).
    Returns (H_world_to_image, pin7_image, pin10_image).
    """
    corners = compute_lane_outline(bl_image, br_image, vanishing_point, back_of_lane_y)
    bl, br, tr, tl = corners

    world_points = np.array([
        [-HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, PIN_DISTANCE_FT],
        [-HALF_LANE_FT, PIN_DISTANCE_FT],
        [0.0, PIN_DISTANCE_FT],
    ], dtype=float)
    image_points = np.array([bl, br, tr, tl, pin1_image], dtype=float)

    H_w2i = compute_homography(world_points, image_points)

    pin7 = apply_homography(H_w2i, np.array(PIN_7_WORLD_FT))
    pin10 = apply_homography(H_w2i, np.array(PIN_10_WORLD_FT))
    return H_w2i, (float(pin7[0]), float(pin7[1])), (float(pin10[0]), float(pin10[1]))


def build_calib_pts_from_three_clicks(
    bl_click: tuple[float, float],
    br_click: tuple[float, float],
    pin1_click: tuple[float, float],
    vanishing_point: tuple[float, float],
    back_of_lane_y: float,
) -> np.ndarray:
    """Convert 3 clicks + auto-detected lane perspective to a 5-row calib_pts
    array in legacy-pipeline order: [1-pin, 7-pin, 10-pin, foul-L, foul-R].

    The 7-pin and 10-pin image positions are projected from world via the
    homography fit by ``compute_three_click_calibration``. Returned array
    matches the column order of ``geometry.WORLD_POINTS`` so it can be fed
    straight into ``homography.compute_homography(calib_pts, WORLD_POINTS)``.
    """
    _, pin7_img, pin10_img = compute_three_click_calibration(
        bl_click, br_click, pin1_click, vanishing_point, back_of_lane_y,
    )
    return np.array([
        list(pin1_click),
        list(pin7_img),
        list(pin10_img),
        list(bl_click),
        list(br_click),
    ], dtype=float)


def order_quad_corners(
    pts: np.ndarray,
) -> tuple[
    tuple[float, float], tuple[float, float],
    tuple[float, float], tuple[float, float],
]:
    """Order 4 image points as (BL, BR, TR, TL) — clockwise from bottom-left.

    Bottom = larger image y (nearer the camera / foul line); top = smaller y
    (toward the pins). Within each pair, smaller x is left.
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) != 4:
        raise ValueError(f"order_quad_corners expects 4 points, got {len(pts)}")
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2]          # smaller y
    bottom = by_y[2:]       # larger y
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return (
        (float(bl[0]), float(bl[1])),
        (float(br[0]), float(br[1])),
        (float(tr[0]), float(tr[1])),
        (float(tl[0]), float(tl[1])),
    )


def detect_lane_quad(
    frame: np.ndarray,
    roi_top_fraction: float = 0.15,
    min_area_fraction: float = 0.05,
) -> tuple[
    tuple[float, float], tuple[float, float],
    tuple[float, float], tuple[float, float],
] | None:
    """Auto-detect the lane as the dominant bright quadrilateral.

    The lane surface is a large, bright, smooth region receding to the pins.
    We threshold for bright pixels, take the largest region in the lower part
    of the frame, and fit a 4-corner polygon to it. Returns the corners as
    (BL, BR, TR, TL), or None if no plausible lane shape is found.

    This is a best-effort pre-fill; the app lets the user nudge any corner.
    """
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Ignore the very top of the frame (ceiling/back wall) — the lane is below.
    y_cut = int(h * roi_top_fraction)
    work = blurred.copy()
    work[:y_cut] = 0

    _, mask = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < min_area_fraction * h * w:
        return None

    # Try to approximate the contour with exactly 4 vertices; fall back to the
    # min-area rotated rectangle (always 4 corners) if that doesn't converge.
    peri = cv2.arcLength(biggest, True)
    quad: np.ndarray | None = None
    for eps_frac in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        approx = cv2.approxPolyDP(biggest, eps_frac * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(float)
            break
    if quad is None:
        box = cv2.boxPoints(cv2.minAreaRect(biggest))
        quad = np.asarray(box, dtype=float)

    ordered = order_quad_corners(quad)
    if not is_plausible_lane_quad(ordered, frame.shape):
        return None
    return ordered


def is_plausible_lane_quad(
    corners: tuple[
        tuple[float, float], tuple[float, float],
        tuple[float, float], tuple[float, float],
    ],
    frame_shape: tuple[int, ...],
) -> bool:
    """True if (BL, BR, TR, TL) looks like a lane seen from behind the bowler.

    Guards against the detector returning the whole bright floor (which is NOT a
    lane shape). A real lane: narrows sharply toward the pins (top edge much
    shorter than the foul edge), recedes a good fraction of the frame height,
    and doesn't fill the whole frame.
    """
    bl, br, tr, tl = (np.asarray(c, float) for c in corners)
    h, w = frame_shape[:2]

    bottom_w = abs(br[0] - bl[0])
    top_w = abs(tr[0] - tl[0])
    if bottom_w < 0.10 * w:                       # foul edge implausibly short
        return False
    if top_w > 0.75 * bottom_w:                   # not narrowing → not a receding lane
        return False

    vertical = (bl[1] + br[1]) / 2 - (tl[1] + tr[1]) / 2
    if vertical < 0.20 * h:                        # too shallow to be a full lane
        return False

    area = 0.5 * abs(
        (br[0] - bl[0]) * (tr[1] - bl[1]) - (tr[0] - bl[0]) * (br[1] - bl[1])
    ) + 0.5 * abs(
        (tr[0] - bl[0]) * (tl[1] - bl[1]) - (tl[0] - bl[0]) * (tr[1] - bl[1])
    )
    if area > 0.70 * w * h:                        # fills the frame → whole floor, not a lane
        return False
    return True


def build_calib_pts_from_lane_quad(
    bl: tuple[float, float],
    br: tuple[float, float],
    tr: tuple[float, float],
    tl: tuple[float, float],
) -> np.ndarray:
    """Convert the 4 lane corners to the 5-row calib_pts the pipeline expects.

    The lane is a known rectangle: foul corners at world y=0, back corners at
    world y=60, both +/- HALF_LANE_FT across. Fitting a homography to those 4
    well-spread corners is far better conditioned than clicking 3 distant pins.
    The 1/7/10 pin image positions are then projected from USBC world geometry.

    corners are image-space (BL, BR, TR, TL), clockwise from bottom-left.
    Returns calib_pts in WORLD_POINTS order: [1-pin, 7-pin, 10-pin, BL, BR].
    """
    world_corners = np.array([
        [-HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, PIN_DISTANCE_FT],
        [-HALF_LANE_FT, PIN_DISTANCE_FT],
    ], dtype=float)
    image_corners = np.array([bl, br, tr, tl], dtype=float)

    # world -> image, so we can place the pins from their USBC world coords.
    H_w2i = compute_homography(world_corners, image_corners)
    pin1 = apply_homography(H_w2i, np.array(PIN_1_WORLD_FT))
    pin7 = apply_homography(H_w2i, np.array(PIN_7_WORLD_FT))
    pin10 = apply_homography(H_w2i, np.array(PIN_10_WORLD_FT))

    return np.array([
        [float(pin1[0]), float(pin1[1])],
        [float(pin7[0]), float(pin7[1])],
        [float(pin10[0]), float(pin10[1])],
        list(bl),
        list(br),
    ], dtype=float)


def draw_pin_blobs_distinct(
    frame: np.ndarray,
    blobs: list[PinBlob],
    thickness: int = 2,
) -> np.ndarray:
    """Draw each blob with a unique color (cycling through a palette) and its index label."""
    annotated = frame.copy()
    for i, blob in enumerate(blobs):
        color = _DISTINCT_PALETTE_BGR[i % len(_DISTINCT_PALETTE_BGR)]
        x, y, w, h = blob.bbox
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(
            annotated,
            str(i),
            (x, max(y - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        cx, cy = blob.centroid
        cv2.drawMarker(
            annotated,
            (int(round(cx)), int(round(cy))),
            color,
            cv2.MARKER_CROSS,
            8,
            1,
        )
    return annotated


def draw_extended_roi(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    color: tuple[int, int, int] = (255, 255, 0),  # cyan
    thickness: int = 2,
) -> np.ndarray:
    """Draw the ROI rectangle on a copy of the frame."""
    annotated = frame.copy()
    x_min, y_min, x_max, y_max = roi
    cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, thickness)
    return annotated


def draw_pin_blobs(
    frame: np.ndarray,
    blobs: list[PinBlob],
    circle_color: tuple[int, int, int] = (0, 255, 255),  # yellow
    centroid_color: tuple[int, int, int] = (0, 0, 255),  # red
    circle_thickness: int = 2,
    cross_size: int = 12,
    cross_thickness: int = 2,
) -> np.ndarray:
    """Draw a yellow circle around each blob's bbox and a red cross at its centroid."""
    annotated = frame.copy()
    for blob in blobs:
        x, y, w, h = blob.bbox
        center = (x + w // 2, y + h // 2)
        radius = max(w, h) // 2 + 4
        cv2.circle(annotated, center, radius, circle_color, circle_thickness)
        cx, cy = blob.centroid
        cv2.drawMarker(
            annotated,
            (int(round(cx)), int(round(cy))),
            centroid_color,
            cv2.MARKER_CROSS,
            cross_size,
            cross_thickness,
        )
    return annotated
