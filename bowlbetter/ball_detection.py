"""Per-frame ball detection via MOG2 background subtraction + lane-ROI filtering.

Detector is stateful (MOG2 keeps a background model). `bootstrap` feeds frames into the
model without emitting detections — useful for pre-throw frames where there's no ball yet.
`detect` applies MOG2, masks to the lane outline, filters by size/aspect, and returns the
single best ball candidate (largest qualifying blob) or None.

Centroids are bottom-biased per the click-bottom convention: the centroid y is the bottom
of the bounding box (where the ball contacts the lane plane).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class BallDetection:
    """A single-frame ball detection. Centroid y is biased to the bottom of the bbox."""
    frame_idx: int
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x, y, width, height
    area: int


def _find_best_ball_blob(
    mask: np.ndarray,
    frame_idx: int,
    min_area: int,
    max_area: int,
    max_aspect_ratio: float,
    search_box: Optional[tuple[int, int, int, int]] = None,
) -> Optional[BallDetection]:
    """Pick the largest blob in `mask` that satisfies all filters.

    search_box, if given, is (x_min, y_min, x_max, y_max) in image coordinates.
    Blobs whose bottom-biased centroid falls outside this box are rejected.
    y_min < y_max (image coordinates: smaller y = higher in image = further down lane).
    """
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best: Optional[tuple[int, int, int, int, int, float]] = None
    best_area = 0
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

    if best is None:
        return None

    bx, by, bw, bh, area, cx, cy = best
    return BallDetection(
        frame_idx=frame_idx,
        centroid=(cx, cy),
        bbox=(bx, by, bw, bh),
        area=area,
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
    ):
        self._lane_mask = lane_mask
        self._min_area = min_area
        self._max_area = max_area
        self._max_aspect_ratio = max_aspect_ratio
        self._search_box = search_box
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
        )
        return detection, cleaned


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
    detect_end: int = 121,
) -> tuple[np.ndarray, np.ndarray]:
    """Auto-detect ball positions in a frame window. Returns (image_xy, frame_indices).

    Bootstraps MOG2 on frames 0..detect_start-1 (no ball in flight), then detects
    on detect_start..detect_end-1. Stops early when the ball centroid reaches the pin
    deck (y <= y_min of search_box + 15 px tolerance).

    Return shape matches track_ball(): (N,2) float array and (N,) int array.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    _, y_min_lane, _, _ = search_box
    stop_y = y_min_lane + 15  # ball within 15 px of pin deck → stop

    try:
        ok, frame0 = cap.read()
        if not ok:
            raise RuntimeError("Could not read frame 0 of video")
        h, w = frame0.shape[:2]
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        detector = BallDetector(full_mask, search_box=search_box)
        detector.bootstrap(frame0)

        for _ in range(1, detect_start):
            ok, frame = cap.read()
            if not ok:
                break
            detector.bootstrap(frame)

        image_xy: list[tuple[float, float]] = []
        frame_indices: list[int] = []

        for idx in range(detect_start, detect_end):
            ok, frame = cap.read()
            if not ok:
                break
            det = detector.detect(frame, frame_idx=idx)
            if det is not None:
                if det.centroid[1] <= stop_y:
                    break
                image_xy.append(det.centroid)
                frame_indices.append(idx)
    finally:
        cap.release()

    if not image_xy:
        raise RuntimeError(
            f"No ball detected in frames {detect_start}-{detect_end - 1}. "
            "Search box may be misconfigured or ball not visible in that range."
        )
    return np.array(image_xy, dtype=float), np.array(frame_indices, dtype=int)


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
