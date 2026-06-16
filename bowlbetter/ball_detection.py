"""Per-frame ball detection — Hough circles primary, MOG2 blob fallback.

Primary detector (``_hough_detect_ball``): applies a Gaussian blur then
``cv2.HoughCircles`` on the lane-ROI crop.  The circle centre is the
``visual_center`` (used for drawing); the bottom of the circle is the
``centroid`` (used for homography math, matching the click-bottom convention).

Fallback detector (``_find_best_ball_blob``): MOG2 background subtraction
+ connected-component blob filtering.  Used by the early pass (frames 30-59)
and as a frame-level fallback when Hough finds nothing.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np

if TYPE_CHECKING:
    from bowlbetter.ball_size import BallSizeModel


@dataclass
class BallDetection:
    """A single-frame ball detection.

    centroid      — bottom-biased centroid (y at bbox bottom). Used for homography math.
                   After Kalman smoothing this holds the Kalman position.
    visual_center — geometric centre for visual overlays. After Kalman this is the
                   smoothed centre; the raw detector value moves to raw_visual_center.
    radius        — ball radius in px. After Kalman this is the smoothed radius;
                   raw value moves to raw_radius.
    raw_visual_center / raw_radius — original detector values preserved by the Kalman
                   pass. None when no Kalman smoothing has been applied.
    detected      — True = real detection; False = gap-filled interpolated frame.
    """
    frame_idx: int
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]    # x, y, width, height  (0,0,0,0 for interpolated)
    area: int
    radius: float = 0.0
    detected: bool = True
    detection_method: str = "mog2"          # "hough", "mog2", "corrected", "confirmed", or "interpolated"
    visual_center: tuple[float, float] | None = None
    raw_visual_center: tuple[float, float] | None = None
    raw_radius: float | None = None
    expected_radius: float | None = None   # physics-based size from BallSizeModel

    def __post_init__(self) -> None:
        if self.visual_center is None:
            bx, by, bw, bh = self.bbox
            self.visual_center = (bx + bw / 2.0, by + bh / 2.0)


def _hough_detect_ball(
    frame: np.ndarray,
    frame_idx: int,
    search_box: tuple[int, int, int, int],
    prev_center: Optional[tuple[float, float]] = None,
    size_model: Optional["BallSizeModel"] = None,
) -> Optional["BallDetection"]:
    """Detect ball via Hough circle transform on the search-box ROI.

    When ``size_model`` is provided the Hough radius search is constrained to
    ±40 % of the expected size at the search-box midpoint, and the returned
    detection carries ``expected_radius``.

    Returns a ``BallDetection`` with ``detection_method="hough"`` or None.
    Circle centre → ``visual_center``; bottom of circle → ``centroid``.
    """
    x_min, y_min, x_max, y_max = search_box
    h, w = frame.shape[:2]
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)
    if x_max <= x_min or y_max <= y_min:
        return None

    roi     = frame[y_min:y_max, x_min:x_max]
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # Use size model to constrain the radius search range when available.
    if size_model is not None:
        ref_y_full = (y_min + y_max) / 2.0  # rough midpoint in full-frame coords
        min_r, max_r = size_model.radius_bounds(ref_y_full)
    else:
        min_r, max_r = 8, 40

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=50,
        param1=50,
        param2=37,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None

    circles = np.round(circles[0]).astype(float)   # (N, 3): cx_roi, cy_roi, r

    # Pick the circle whose centre is closest to the reference point.
    if prev_center is not None:
        ref_x = prev_center[0] - x_min
        ref_y = prev_center[1] - y_min
    else:
        ref_x = (x_max - x_min) / 2.0
        ref_y = (y_max - y_min) / 2.0

    best = min(circles, key=lambda c: (c[0] - ref_x) ** 2 + (c[1] - ref_y) ** 2)
    cx_roi, cy_roi, radius = float(best[0]), float(best[1]), float(best[2])

    # Convert ROI coordinates back to full-frame.
    cx = cx_roi + x_min
    cy = cy_roi + y_min

    bx = int(round(cx - radius))
    by = int(round(cy - radius))
    bw = bh = int(round(2 * radius))

    exp_r = size_model.expected_radius(cy) if size_model is not None else None

    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy + radius),   # bottom of circle = lane contact point
        bbox=(bx, by, bw, bh),
        area=int(3.14159 * radius ** 2),
        radius=radius,
        detected=True,
        detection_method="hough",
        visual_center=(cx, cy),       # geometric circle centre
        expected_radius=exp_r,
    )


def refine_ball_center(
    frame: np.ndarray,
    approx_center: tuple[float, float],
    expected_radius: float,
    search_scale: float = 2.5,
    radius_tol: float = 0.30,
) -> tuple[tuple[float, float], float]:
    """Snap an approximate ball center onto the true center via a tight local Hough.

    Crops a window around ``approx_center`` (side ~ 2*search_scale*expected_radius),
    runs HoughCircles constrained to expected_radius * (1 +/- radius_tol), and
    returns the circle center closest to the approximate one. Falls back to the
    input center + expected_radius when no circle is found, so it never makes a
    detection worse — only sharper.

    Returns ((cx, cy), radius) in full-frame coordinates.
    """
    if expected_radius <= 1.0:
        return approx_center, expected_radius

    h, w = frame.shape[:2]
    cx, cy = approx_center
    win = max(int(round(search_scale * expected_radius)), 6)
    x0 = max(0, int(round(cx - win)))
    y0 = max(0, int(round(cy - win)))
    x1 = min(w, int(round(cx + win)))
    y1 = min(h, int(round(cy + win)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return approx_center, expected_radius

    roi = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    min_r = max(int(round(expected_radius * (1.0 - radius_tol))), 3)
    max_r = max(int(round(expected_radius * (1.0 + radius_tol))), min_r + 1)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=2 * min_r,
        param1=50, param2=20, minRadius=min_r, maxRadius=max_r,
    )
    if circles is None:
        return approx_center, expected_radius

    circles = np.round(circles[0]).astype(float)
    ref_x, ref_y = cx - x0, cy - y0
    best = min(circles, key=lambda c: (c[0] - ref_x) ** 2 + (c[1] - ref_y) ** 2)
    return (float(best[0] + x0), float(best[1] + y0)), float(best[2])


def _find_best_ball_blob(
    mask: np.ndarray,
    frame_idx: int,
    min_area: int,
    max_area: int,
    max_aspect_ratio: float,
    search_box: Optional[tuple[int, int, int, int]] = None,
    size_model: Optional["BallSizeModel"] = None,
) -> Optional[BallDetection]:
    """Pick the largest blob in `mask` that satisfies all filters.

    search_box, if given, is (x_min, y_min, x_max, y_max) in image coordinates.
    Blobs whose bottom-biased centroid falls outside this box are rejected.
    y_min < y_max (image coordinates: smaller y = higher in image = further down lane).

    When ``size_model`` is supplied, the chosen blob is rejected (returns None)
    if its radius is less than half the model's expected radius at that image y.
    This kills tiny pin-debris / shadow blobs near the back of the lane.
    """
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best: Optional[tuple[int, int, int, int, int, float, float]] = None
    best_area = 0
    best_label = 0
    for i in range(1, n_labels):  # skip background label 0
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        if bw == 0 or bh == 0:
            continue
        ar = max(bw, bh) / max(min(bw, bh), 1)
        if ar > max_aspect_ratio:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        cx = float(centroids[i, 0])
        cy = float(by + bh - 1)  # bottom-biased
        if search_box is not None:
            sb_x_min, sb_y_min, sb_x_max, sb_y_max = search_box
            if not (sb_x_min <= cx <= sb_x_max and sb_y_min <= cy <= sb_y_max):
                continue
        if area > best_area:
            best = (bx, by, bw, bh, area, cx, cy)
            best_area = area
            best_label = i

    if best is None:
        return None

    bx, by, bw, bh, area, cx, cy = best

    # Fit minimum enclosing circle to the blob contour for drawing.
    blob_mask = (labels == best_label).astype(np.uint8)
    contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        _, enc_radius = cv2.minEnclosingCircle(contours[0])
        radius = float(enc_radius)
    else:
        radius = float(max(bw, bh)) / 2.0

    # Radius sanity check — drop blobs much smaller than the size model expects.
    # These are pin debris, shadow shifts, etc., not the ball itself.
    if size_model is not None:
        expected = size_model.expected_radius(cy)
        if radius < 0.5 * expected:
            return None

    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy),
        bbox=(bx, by, bw, bh),
        area=area,
        radius=radius,
    )


class BallDetector:
    """Stateful MOG2-based ball detector with a lane-ROI mask filter.

    search_box=(x_min, y_min, x_max, y_max) defines a tight centroid filter in image coords.
    y_min should be back_of_lane_y (pin deck row) and y_max should be foul_line_y.
    x_min/x_max should bracket the lane (e.g. 7-pin x to 10-pin x with margin).
    """

    def __init__(
        self,
        lane_mask: np.ndarray,
        min_area: int = 100,
        max_area: int = 4000,
        max_aspect_ratio: float = 5.0,
        mog2_history: int = 60,
        mog2_var_threshold: float = 25.0,
        morph_kernel_size: int = 3,
        search_box: Optional[tuple[int, int, int, int]] = None,
        size_model: Optional["BallSizeModel"] = None,
    ):
        self._lane_mask = lane_mask
        self._min_area = min_area
        self._max_area = max_area
        self._max_aspect_ratio = max_aspect_ratio
        self._search_box = search_box
        self._size_model = size_model
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size)
        )
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=mog2_history,
            varThreshold=mog2_var_threshold,
            detectShadows=False,
        )

    def bootstrap(self, frame: np.ndarray) -> None:
        """Update the MOG2 background model without producing a detection."""
        self._mog2.apply(frame)

    def detect(self, frame: np.ndarray, frame_idx: int) -> Optional[BallDetection]:
        """Apply MOG2 + lane-ROI mask + size/aspect filters; return the best candidate or None."""
        detection, _ = self.detect_with_mask(frame, frame_idx)
        return detection

    def detect_with_mask(
        self, frame: np.ndarray, frame_idx: int
    ) -> tuple[Optional[BallDetection], np.ndarray]:
        """Like detect(), but also returns the cleaned post-morphology foreground mask used for blob finding."""
        fg = self._mog2.apply(frame)
        masked = cv2.bitwise_and(fg, self._lane_mask)
        cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, self._morph_kernel)
        detection = _find_best_ball_blob(
            cleaned,
            frame_idx=frame_idx,
            min_area=self._min_area,
            max_area=self._max_area,
            max_aspect_ratio=self._max_aspect_ratio,
            search_box=self._search_box,
            size_model=self._size_model,
        )
        return detection, cleaned

    def detect_hough_primary(
        self,
        frame: np.ndarray,
        frame_idx: int,
        prev_center: Optional[tuple[float, float]] = None,
    ) -> Optional[BallDetection]:
        """Hough circles primary, MOG2 blob fallback.

        Always runs MOG2 on the frame to keep the background model current.
        Returns a BallDetection with detection_method set to "hough" or "mog2",
        or None if neither method finds anything.
        """
        # Always update MOG2 (maintains model even if Hough succeeds).
        fg = self._mog2.apply(frame)

        # --- Primary: Hough circles ---
        sb = self._search_box if self._search_box is not None else (0, 0, frame.shape[1], frame.shape[0])
        det = _hough_detect_ball(frame, frame_idx, sb, prev_center, self._size_model)
        if det is not None:
            return det

        # --- Fallback: MOG2 blob ---
        masked  = cv2.bitwise_and(fg, self._lane_mask)
        cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, self._morph_kernel)
        blob_det = _find_best_ball_blob(
            cleaned,
            frame_idx=frame_idx,
            min_area=self._min_area,
            max_area=self._max_area,
            max_aspect_ratio=self._max_aspect_ratio,
            search_box=self._search_box,
            size_model=self._size_model,
        )
        # _find_best_ball_blob already defaults detection_method="mog2"
        return blob_det


def kalman_smooth_detections(
    detections: list["BallDetection"],
) -> list["BallDetection"]:
    """Return a Kalman-filtered copy of the real detections.

    State vector: [cx, cy, dx, dy, r]  (image-space position, velocity, radius).
    Measurement:  [cx, cy, r] from each real detection.
    Process model: constant velocity with 0.99 deceleration; radius constant.

    Smoothed values replace ``visual_center``, ``centroid``, and ``radius``.
    Original detector values are stored in ``raw_visual_center`` and ``raw_radius``.
    Interpolated (detected=False) frames are passed through unchanged.
    """
    real_dets = [d for d in detections if d.detected]
    if len(real_dets) < 2:
        return list(detections)

    kf = cv2.KalmanFilter(5, 3, 0, cv2.CV_64F)

    # Transition: position += velocity; velocity decays slightly; radius constant.
    d = 0.99
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, d, 0, 0],
        [0, 0, 0, d, 0],
        [0, 0, 0, 0, 1],
    ], dtype=np.float64)

    # Measurement: observe cx, cy, r directly.
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
    ], dtype=np.float64)

    # Process noise: position well-modelled, velocity can vary, radius slow.
    kf.processNoiseCov = np.diag([0.25, 0.25, 1.0, 1.0, 0.1]).astype(np.float64)

    # Measurement noise: ~5 px position, ~5 px radius.
    kf.measurementNoiseCov = np.diag([25.0, 25.0, 25.0]).astype(np.float64)

    # Initialise from first detection.
    first = real_dets[0]
    cx0, cy0 = first.visual_center
    r0 = max(first.radius, 5.0)
    kf.statePost = np.array([[cx0], [cy0], [0.0], [0.0], [r0]], dtype=np.float64)
    # Moderate position uncertainty, small velocity uncertainty (ball starts near rest),
    # moderate radius uncertainty.
    kf.errorCovPost = np.diag([100.0, 100.0, 25.0, 25.0, 25.0]).astype(np.float64)

    # cv2.KalmanFilter.correct() reads statePre, not statePost, so we must call
    # predict() at least once before the first correct().  Offset prev_idx by 1
    # so the first detection always gets one predict step.
    smoothed: dict[int, tuple[float, float, float]] = {}
    prev_idx = first.frame_idx - 1

    for det in real_dets:
        gap = det.frame_idx - prev_idx
        for _ in range(gap):
            kf.predict()
        meas = np.array(
            [[det.visual_center[0]], [det.visual_center[1]], [max(det.radius, 5.0)]],
            dtype=np.float64,
        )
        s = kf.correct(meas).flatten()
        smoothed[det.frame_idx] = (float(s[0]), float(s[1]), max(float(s[4]), 5.0))
        prev_idx = det.frame_idx

    result: list[BallDetection] = []
    for det in detections:
        if not det.detected or det.frame_idx not in smoothed:
            result.append(det)
            continue
        cx, cy, r = smoothed[det.frame_idx]
        bx = int(round(cx - r))
        by = int(round(cy - r))
        bw = bh = int(round(2 * r))
        result.append(BallDetection(
            frame_idx=det.frame_idx,
            centroid=(cx, cy + r),
            bbox=(bx, by, bw, bh),
            area=int(3.14159 * r ** 2),
            radius=r,
            detected=True,
            detection_method=det.detection_method,
            visual_center=(cx, cy),
            raw_visual_center=det.visual_center,
            raw_radius=det.radius,
        ))
    return result


def apply_corrections(
    detections: list["BallDetection"],
    corrections: dict[str, dict],
) -> list["BallDetection"]:
    """Apply a corrections dict to a list of BallDetections.

    corrections maps ``str(frame_idx)`` → ``{status, center, radius}``.

    - ``"skipped"``   → frame removed from the returned list.
    - ``"corrected"`` → visual_center and centroid replaced with stored position.
    - ``"confirmed"`` → stored position used (pins the result for reproducibility).
    Frames absent from corrections are returned unchanged.
    """
    if not corrections:
        return list(detections)
    result: list[BallDetection] = []
    for det in detections:
        corr = corrections.get(str(det.frame_idx))
        if corr is None:
            result.append(det)
            continue
        status = corr.get("status", "confirmed")
        if status == "skipped":
            continue
        if "center" in corr:
            cx = float(corr["center"][0])
            cy = float(corr["center"][1])
            r  = float(corr.get("radius", det.radius))
            bx = int(round(cx - r))
            by = int(round(cy - r))
            bw = bh = int(round(2 * r))
            result.append(BallDetection(
                frame_idx=det.frame_idx,
                centroid=(cx, cy + r),        # bottom of ball = lane contact point
                bbox=(bx, by, bw, bh),
                area=int(3.14159 * r ** 2),
                radius=r,
                detected=True,
                detection_method=status,      # "confirmed" or "corrected"
                visual_center=(cx, cy),
            ))
        else:
            result.append(det)
    return result


def search_box_from_calibration(
    calibration_points: np.ndarray,
    x_margin: int = 25,
) -> tuple[int, int, int, int]:
    """Derive the ball search box directly from the 5 clicked calibration image points.

    calibration_points rows: [1-pin, 7-pin, 10-pin, foul-left, foul-right] (image px).

    Returns (x_min, y_min, x_max, y_max) where y_min = pin-deck row (smaller image y,
    back of lane) and y_max = foul-line row (larger image y).
    """
    pin1, pin7, pin10, fl_l, fl_r = calibration_points
    x_min = int(min(pin7[0], pin10[0])) - x_margin
    x_max = int(max(pin7[0], pin10[0])) + x_margin
    y_min = int(pin1[1])
    y_max = int(max(fl_l[1], fl_r[1]))
    return (x_min, y_min, x_max, y_max)


def detect_ball_in_window(
    video_path: str | Path,
    search_box: tuple[int, int, int, int],
    detect_start: int = 60,
    detect_end: int = 120,
    max_area: int = 4000,
    stop_at_pin_deck: bool = True,
    use_hough: bool = True,
    size_model: Optional["BallSizeModel"] = None,
) -> list[BallDetection]:
    """Auto-detect ball positions in a frame window. Returns list[BallDetection].

    With ``use_hough=True`` (default) each frame tries Hough circle detection
    first and falls back to MOG2 blob detection.  Set ``use_hough=False`` to
    use MOG2 only (e.g. for the early-pass close-up frames).

    Bootstraps MOG2 on frames 0..detect_start-1, then detects on
    detect_start..detect_end-1. With stop_at_pin_deck=True (default) stops
    once the ball centroid exits the top of the search box (y <= y_min - 5 px).
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    _, y_min_lane, _, _ = search_box
    stop_y = y_min_lane - 5  # ball has exited top of search box → stop

    try:
        ok, frame0 = cap.read()
        if not ok:
            raise RuntimeError("Could not read frame 0 of video")
        h, w = frame0.shape[:2]
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        detector = BallDetector(
            full_mask, search_box=search_box, max_area=max_area,
            size_model=size_model,
        )
        detector.bootstrap(frame0)

        for _ in range(1, detect_start):
            ok, frame = cap.read()
            if not ok:
                break
            detector.bootstrap(frame)

        detections: list[BallDetection] = []
        prev_center: Optional[tuple[float, float]] = None

        for idx in range(detect_start, detect_end):
            ok, frame = cap.read()
            if not ok:
                break
            if use_hough:
                det = detector.detect_hough_primary(frame, frame_idx=idx, prev_center=prev_center)
            else:
                det = detector.detect(frame, frame_idx=idx)
            if det is not None:
                if stop_at_pin_deck and det.centroid[1] <= stop_y:
                    break
                prev_center = det.visual_center
                detections.append(det)
    finally:
        cap.release()

    if not detections:
        raise RuntimeError(
            f"No ball detected in frames {detect_start}-{detect_end - 1}. "
            "Search box may be misconfigured or ball not visible in that range."
        )
    return detections


def fill_detection_gaps(
    detections: list[BallDetection],
    max_gap: int = 3,
) -> list[BallDetection]:
    """Insert linearly-interpolated BallDetections (detected=False) for gaps ≤ max_gap frames.

    Only consecutive gaps of 1..max_gap missing frames between two real detections are
    filled. Larger gaps are left as-is. The returned list is sorted by frame_idx.
    """
    if len(detections) < 2:
        return list(detections)

    result = list(detections)
    for i in range(len(detections) - 1):
        a, b = detections[i], detections[i + 1]
        gap = b.frame_idx - a.frame_idx - 1   # number of missing frames
        if 1 <= gap <= max_gap:
            for step in range(1, gap + 1):
                t = step / (gap + 1)           # 0 < t < 1
                result.append(BallDetection(
                    frame_idx=a.frame_idx + step,
                    centroid=(
                        a.centroid[0] + t * (b.centroid[0] - a.centroid[0]),
                        a.centroid[1] + t * (b.centroid[1] - a.centroid[1]),
                    ),
                    bbox=(0, 0, 0, 0),
                    area=0,
                    radius=a.radius + t * (b.radius - a.radius),
                    detected=False,
                    detection_method="interpolated",
                    visual_center=(
                        a.visual_center[0] + t * (b.visual_center[0] - a.visual_center[0]),
                        a.visual_center[1] + t * (b.visual_center[1] - a.visual_center[1]),
                    ),
                ))

    return sorted(result, key=lambda d: d.frame_idx)


def draw_ball_detection(
    frame: np.ndarray,
    detection: BallDetection,
    circle_color: tuple[int, int, int] = (0, 255, 255),
    centroid_color: tuple[int, int, int] = (0, 0, 255),
    circle_thickness: int = 2,
    cross_size: int = 14,
    cross_thickness: int = 2,
) -> np.ndarray:
    """Draw a yellow circle around the ball bbox and a red cross at the bottom-biased centroid."""
    annotated = frame.copy()
    x, y, w, h = detection.bbox
    center = (x + w // 2, y + h // 2)
    radius = max(w, h) // 2 + 6
    cv2.circle(annotated, center, radius, circle_color, circle_thickness)
    cx, cy = detection.centroid
    cv2.drawMarker(
        annotated,
        (int(round(cx)), int(round(cy))),
        centroid_color,
        cv2.MARKER_CROSS,
        cross_size,
        cross_thickness,
    )
    return annotated


def draw_trajectory(
    frame: np.ndarray,
    detections: list[Optional[BallDetection]],
    color: tuple[int, int, int] = (255, 255, 0),  # cyan
    thickness: int = 2,
    dot_radius: int = 3,
    dot_color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Connect successive ball detections with line segments; mark each centroid as a dot."""
    annotated = frame.copy()
    points = [
        (int(round(d.centroid[0])), int(round(d.centroid[1])))
        for d in detections
        if d is not None
    ]
    for i in range(len(points) - 1):
        cv2.line(annotated, points[i], points[i + 1], color, thickness)
    for p in points:
        cv2.circle(annotated, p, dot_radius, dot_color, -1)
    return annotated
